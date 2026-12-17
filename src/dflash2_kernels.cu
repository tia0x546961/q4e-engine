#include "q4e/dflash2.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace q4e {

namespace {

__constant__ int8_t c_df_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__constant__ float c_df_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float df_ue4m3_to_f32(uint8_t code) {
    uint32_t u = code & 0x7Fu;
    if (u == 0u || u == 0x7Fu) return 0.0f;
    uint32_t exp = (u >> 3) & 0x0Fu;
    uint32_t man = u & 0x07u;
    if (exp == 0u) return (float)man * (1.0f / 512.0f);
    uint32_t fbits = ((exp + 120u) << 23) | (man << 20);
    return __uint_as_float(fbits);
}

__device__ __forceinline__ float df_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float df_fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(uint16_t));
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t df_f32_to_fp16(float f) {
    __half hh = __float2half_rn(f);
    uint16_t u;
    memcpy(&u, &hh, sizeof(uint16_t));
    return u;
}

__device__ __forceinline__ float df_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t df_f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u;
    memcpy(&u, &b, sizeof(uint16_t));
    return u;
}

__device__ __forceinline__ float df_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void df_store_q8_1_warp(float v, DFlashQ8_1* dst_blk, int lane) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d  = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    dst_blk->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst_blk->d = d;
    }
}

__device__ __forceinline__ void df_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// Dequantize 1 element (col = blk32 * 32 + lane, K = 2048 -> blk32 in 0..63, lane in 0..31) of d_lm_head[row]
__device__ __forceinline__ float df_dequant_lm_elem2048(
    const void* __restrict__ d_lm_head, DType dt, int32_t row, int blk32, int lane) {
    constexpr int K = 2048;
    int col = blk32 * 32 + lane;
    switch (dt) {
        case DType::Q6_K: {
            const BlockQ6_K* b = static_cast<const BlockQ6_K*>(d_lm_head) + (size_t)row * 8 + (blk32 >> 3);
            int sub  = blk32 & 7;
            int half = sub >> 2;
            int qtr  = sub & 3;
            uint8_t ql_b = __ldg(&b->ql[half * 64 + (qtr & 1) * 32 + lane]);
            uint8_t q_lo = (qtr < 2) ? (ql_b & 0x0Fu) : (ql_b >> 4);
            uint8_t q_hi = (__ldg(&b->qh[half * 32 + lane]) >> (qtr * 2)) & 3u;
            int q  = (int)(q_lo | (q_hi << 4)) - 32;
            int sc = (int)__ldg(&b->scales[half * 8 + (lane >> 4) + qtr * 2]);
            return df_fp16_to_f32(__ldg(&b->d)) * (float)(sc * q);
        }
        case DType::Q8_0: {
            const BlockQ8_0* b = static_cast<const BlockQ8_0*>(d_lm_head) + (size_t)row * 64 + blk32;
            return df_fp16_to_f32(__ldg(&b->d)) * (float)__ldg(&b->qs[lane]);
        }
        case DType::Q4_0: {
            const BlockQ4_0* b = static_cast<const BlockQ4_0*>(d_lm_head) + (size_t)row * 64 + blk32;
            uint8_t qb = __ldg(&b->qs[lane & 15]);
            int q = (lane < 16) ? (qb & 0x0F) : (qb >> 4);
            return df_fp16_to_f32(__ldg(&b->d)) * (float)(q - 8);
        }
        case DType::Q4_K: {
            const BlockQ4_K* b = static_cast<const BlockQ4_K*>(d_lm_head) + (size_t)row * 8 + (blk32 >> 3);
            int sub = blk32 & 7;
            uint8_t sc, mn;
            df_get_scale_min_k4(sub, b->scales, sc, mn);
            uint8_t qb = __ldg(&b->qs[(sub >> 1) * 32 + lane]);
            int q = (sub & 1) ? (qb >> 4) : (qb & 0x0F);
            return df_fp16_to_f32(__ldg(&b->d)) * (float)sc * (float)q -
                   df_fp16_to_f32(__ldg(&b->dmin)) * (float)mn;
        }
        case DType::Q5_K: {
            const BlockQ5_K* b = static_cast<const BlockQ5_K*>(d_lm_head) + (size_t)row * 8 + (blk32 >> 3);
            int sub = blk32 & 7;
            uint8_t sc, mn;
            df_get_scale_min_k4(sub, b->scales, sc, mn);
            uint8_t qb = __ldg(&b->qs[(sub >> 1) * 32 + lane]);
            int q = ((sub & 1) ? (qb >> 4) : (qb & 0x0F)) | (((__ldg(&b->qh[lane]) >> sub) & 1) << 4);
            return df_fp16_to_f32(__ldg(&b->d)) * (float)sc * (float)q -
                   df_fp16_to_f32(__ldg(&b->dmin)) * (float)mn;
        }
        case DType::IQ4_XS: {
            const BlockIQ4_XS* b = static_cast<const BlockIQ4_XS*>(d_lm_head) + (size_t)row * 8 + (blk32 >> 3);
            int ib = blk32 & 7;
            int ls = ((b->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) |
                     (((b->scales_h >> (2 * ib)) & 3) << 4);
            uint8_t qb = __ldg(&b->qs[ib * 16 + (lane & 15)]);
            int nib = (lane < 16) ? (qb & 0x0F) : (qb >> 4);
            return df_fp16_to_f32(__ldg(&b->d)) * (float)(ls - 32) * (float)c_df_iq4nl[nib];
        }
        case DType::IQ4_NL: {
            const BlockIQ4_NL* b = static_cast<const BlockIQ4_NL*>(d_lm_head) + (size_t)row * 64 + blk32;
            uint8_t qb = __ldg(&b->qs[lane & 15]);
            int nib = (lane < 16) ? (qb & 0x0F) : (qb >> 4);
            return df_fp16_to_f32(__ldg(&b->d)) * (float)c_df_iq4nl[nib];
        }
        case DType::NVFP4: {
            const BlockNVFP4* b = static_cast<const BlockNVFP4*>(d_lm_head) + (size_t)row * 8 + (blk32 >> 3);
            int g = ((blk32 & 7) << 1) | (lane >> 4);
            int j = lane & 15;
            uint8_t qb = __ldg(&b->qs[g * 8 + (j >> 1)]);
            uint8_t nib = (j & 1) ? (qb >> 4) : (qb & 0x0Fu);
            return __ldg(&b->d) * df_ue4m3_to_f32(__ldg(&b->scales[g])) * c_df_e2m1[nib];
        }
        case DType::F16: {
            const uint16_t* p = static_cast<const uint16_t*>(d_lm_head) + (size_t)row * K + col;
            return df_fp16_to_f32(__ldg(p));
        }
        case DType::BF16: {
            const uint16_t* p = static_cast<const uint16_t*>(d_lm_head) + (size_t)row * K + col;
            return df_bf16_to_f32(__ldg(p));
        }
        case DType::F32:
        default: {
            const float* p = static_cast<const float*>(d_lm_head) + (size_t)row * K + col;
            return __ldg(p);
        }
    }
}

// One warp quantizes 1 full 2048-dim row `src_vid` of `d_lm_head` into 64 `BlockQ4_0` blocks with 3-point MSE scale search!
__device__ __forceinline__ void df_quantize_lm_row_q4_0_warp(
    const void* __restrict__ d_lm_head, DType dt, int32_t src_vid, BlockQ4_0* __restrict__ dst_row, int lane) {
    for (int b = 0; b < 64; ++b) {
        float v = df_dequant_lm_elem2048(d_lm_head, dt, src_vid, b, lane);
        float min_v = v;
        float max_v = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            min_v = fminf(min_v, __shfl_xor_sync(0xFFFFFFFFu, min_v, off));
            max_v = fmaxf(max_v, __shfl_xor_sync(0xFFFFFFFFu, max_v, off));
        }
        float d_base = fmaxf(-min_v * (1.0f / 8.0f), max_v * (1.0f / 7.0f));
        uint16_t best_dh = 0;
        float best_id = 0.0f;

        if (d_base > 0.0f) {
            float best_err = FLT_MAX;
            constexpr float c_mults[3] = {1.00f, 0.96f, 0.92f};
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                uint16_t dh = df_f32_to_fp16(d_base * c_mults[s]);
                float de = df_fp16_to_f32(dh);
                float id = (de > 0.0f) ? (1.0f / de) : 0.0f;
                int q = min(15, max(0, __float2int_rn(v * id) + 8));
                float diff = v - de * (float)(q - 8);
                float err = diff * diff;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    err += __shfl_xor_sync(0xFFFFFFFFu, err, off);
                }
                if (err < best_err) {
                    best_err = err;
                    best_dh  = dh;
                    best_id  = id;
                }
            }
        }

        int q = min(15, max(0, __float2int_rn(v * best_id) + 8));
        int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
        BlockQ4_0* blk = dst_row + b;
        if (lane == 0) blk->d = best_dh;
        if (lane < 16) blk->qs[lane] = (uint8_t)((q & 0x0F) | ((q_hi & 0x0F) << 4));
    }
}

// 1. Store Trunk Layer `d_mixed [n_rows, n_embd]` into `d_taps [n_rows, n_taps * n_embd]` at slice `tap_slot`
__global__ void dflash_store_tap_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int n_rows, int tap_slot, int n_taps, int n_embd) {
    int n4 = n_embd >> 2;
    int total4 = n_rows * n4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    int r = idx / n4;
    int c4 = idx - r * n4;
    const float4* s4 = reinterpret_cast<const float4*>(src + (size_t)r * n_embd);
    float4* d4 = reinterpret_cast<float4*>(dst + ((size_t)r * n_taps + tap_slot) * n_embd);
    d4[c4] = __ldg(s4 + c4);
}

// 2. Standard RMSNorm + optional fused DFlashQ8_1 output (use_gemma_norm = false -> y = x * rsqrt(mean(x^2) + eps) * w)
__global__ void dflash_rmsnorm_q8_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y_opt, DFlashQ8_1* __restrict__ q8_out,
    int n_embd, float eps, const DFlashGraphParams* __restrict__ d_params) {
    int row = blockIdx.x;
    if (d_params && row >= d_params->ctx_len) return;

    int tid  = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid  = tid >> 5;

    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)row * n_embd);
    int n4 = n_embd >> 2;

    float ss = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = __ldg(xr + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = df_warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        tot = df_warp_sum(tot);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = sm[0];

    if (q8_out == nullptr && y_opt != nullptr) {
        const float4* wr = reinterpret_cast<const float4*>(w);
        float4*       yr = reinterpret_cast<float4*>(y_opt + (size_t)row * n_embd);
        for (int i = tid; i < n4; i += 256) {
            float4 v  = __ldg(xr + i);
            float4 wv = __ldg(wr + i);
            yr[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        }
        return;
    }

    int nb = n_embd >> 5;
    const float* x_row = x + (size_t)row * n_embd;
    float*       y_row = y_opt ? (y_opt + (size_t)row * n_embd) : nullptr;
    DFlashQ8_1*  q_row = q8_out ? (q8_out + (size_t)row * nb) : nullptr;

    for (int b = wid; b < nb; b += 8) {
        int c = b * 32 + lane;
        float yv = __ldg(x_row + c) * inv * __ldg(w + c);
        if (y_row) y_row[c] = yv;
        if (q_row) df_store_q8_1_warp(yv, q_row + b, lane);
    }
}

__global__ void dflash_quantize_q8_1_kernel(
    const float* __restrict__ x, DFlashQ8_1* __restrict__ q8_out,
    int max_rows, int nb_per_row, const DFlashGraphParams* __restrict__ d_params) {
    int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    int total_blks = max_rows * nb_per_row;
    if (b >= total_blks) return;
    int row = b / nb_per_row;
    if (d_params && row >= d_params->ctx_len) return;
    int lane = threadIdx.x & 31;
    float v = __ldg(x + (size_t)b * 32 + lane);
    df_store_q8_1_warp(v, q8_out + b, lane);
}

__global__ void dflash_scale_inplace_kernel(float* __restrict__ x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

// 3. GroupedDynamicCausalConv::prepare (side = 0, kernel_size = 2, group_size = 16, num_groups = 128)
__global__ void dflash_conv_prepare_kernel(
    const float* __restrict__ x, const float* __restrict__ coeffs, const float* __restrict__ base0,
    float* __restrict__ out, int B, int n_embd) {
    int total = B * n_embd;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / n_embd;
    int c = idx - t * n_embd;
    int g = c >> 4;

    const float* ct = coeffs + (size_t)t * 512;
    float k0 = __ldg(base0 + c) + __ldg(ct + g);
    float v  = k0 * __ldg(x + (size_t)t * n_embd + c);
    if (t > 0) {
        float k1 = __ldg(base0 + n_embd + c) + __ldg(ct + 128 + g);
        v += k1 * __ldg(x + (size_t)(t - 1) * n_embd + c);
    }
    out[idx] = v;
}

// Fused GroupedDynamicCausalConv::prepare -> DFlashQ8_1 (eliminates d_conv_mid FP32 round-trip + quantize launch!)
__global__ void dflash_conv_prepare_q8_kernel(
    const float* __restrict__ x, const float* __restrict__ coeffs, const float* __restrict__ base0,
    DFlashQ8_1* __restrict__ q8_out, int n_embd) {
    int t    = blockIdx.x;
    int tid  = threadIdx.x; // 0..255
    int wid  = tid >> 5;
    int lane = tid & 31;
    int nb   = n_embd >> 5;

    const float* ct = coeffs + (size_t)t * 512;
    DFlashQ8_1*  qr = q8_out + (size_t)t * nb;

    for (int b = wid; b < nb; b += 8) {
        int c = b * 32 + lane;
        int g = c >> 4;
        float k0 = __ldg(base0 + c) + __ldg(ct + g);
        float v  = k0 * __ldg(x + (size_t)t * n_embd + c);
        if (t > 0) {
            float k1 = __ldg(base0 + n_embd + c) + __ldg(ct + 128 + g);
            v += k1 * __ldg(x + (size_t)(t - 1) * n_embd + c);
        }
        df_store_q8_1_warp(v, qr + b, lane);
    }
}

// 4. Fused GroupedDynamicCausalConv::finish (side = 1) + Residual Add + Next RMSNorm + optional DFlashQ8_1!
__global__ void dflash_conv_finish_add_rmsnorm_q8_kernel(
    const float* __restrict__ x, const float* __restrict__ coeffs, const float* __restrict__ base1,
    float* __restrict__ residual, const float* __restrict__ next_w,
    float* __restrict__ norm_out, DFlashQ8_1* __restrict__ q8_out,
    int n_embd, float eps) {
    int t    = blockIdx.x;
    int tid  = threadIdx.x; // 0..255 -> 8 channels per thread for n_embd = 2048
    int lane = tid & 31;
    int wid  = tid >> 5;

    const float* ct = coeffs + (size_t)t * 512 + 256; // side 1: [256..511]
    float r_loc[8];
    float ss = 0.0f;

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int c = tid + u * 256;
        int g = c >> 4;
        float k0 = __ldg(base1 + c) + __ldg(ct + g);
        float cv = k0 * __ldg(x + (size_t)t * n_embd + c);
        if (t > 0) {
            float k1 = __ldg(base1 + n_embd + c) + __ldg(ct + 128 + g);
            cv += k1 * __ldg(x + (size_t)(t - 1) * n_embd + c);
        }
        float rv = residual[(size_t)t * n_embd + c] + cv;
        residual[(size_t)t * n_embd + c] = rv;
        r_loc[u] = rv;
        ss += rv * rv;
    }

    ss = df_warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        tot = df_warp_sum(tot);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = sm[0];

    int nb = n_embd >> 5;
    DFlashQ8_1* qr = q8_out ? (q8_out + (size_t)t * nb) : nullptr;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int b_q8 = u * 8 + wid;
        int c    = tid + u * 256; // exact b_q8 * 32 + lane!
        float nv = r_loc[u] * inv * __ldg(next_w + c);
        if (norm_out) norm_out[(size_t)t * n_embd + c] = nv;
        if (qr) df_store_q8_1_warp(nv, qr + b_q8, lane);
    }
}

// 5. Store Context K/V (`d_ctx_kv [M_ctx, 512]` = `[K: 2x128 | V: 2x128]`) with k_norm + 128-dim NeOX RoPE into BF16 4096-Ring!
__global__ void dflash_store_ctx_kv_kernel(
    const float* __restrict__ ctx_kv, const float* __restrict__ k_norm, const float* __restrict__ inv_freq,
    uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
    int start_pos_arg, int M_ctx_arg, const DFlashGraphParams* __restrict__ d_params, float eps) {
    int m    = blockIdx.x >> 1;
    int hkv  = blockIdx.x & 1;
    int lane = threadIdx.x; // 0..31

    int start_pos = d_params ? d_params->ctx_pos : start_pos_arg;
    int M_ctx     = d_params ? d_params->ctx_len : M_ctx_arg;
    if (m >= M_ctx) return;

    int pos  = start_pos + m;
    int slot = pos & DFLASH_KV_MASK;

    const float* row_base = ctx_kv + (size_t)m * 512;
    const float* kh = row_base + hkv * 128;
    const float* vh = row_base + 256 + hkv * 128;

    float x0 = __ldg(kh + lane);
    float x1 = __ldg(kh + lane + 32);
    float x2 = __ldg(kh + lane + 64);
    float x3 = __ldg(kh + lane + 96);

    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss = df_warp_sum(ss);
    ss = __shfl_sync(0xFFFFFFFFu, ss, 0);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    x0 *= inv * __ldg(k_norm + lane);
    x1 *= inv * __ldg(k_norm + lane + 32);
    x2 *= inv * __ldg(k_norm + lane + 64);
    x3 *= inv * __ldg(k_norm + lane + 96);

    float ang0 = (float)pos * __ldg(inv_freq + lane);
    float ang1 = (float)pos * __ldg(inv_freq + lane + 32);
    float s0, c0, s1, c1;
    sincosf(ang0, &s0, &c0);
    sincosf(ang1, &s1, &c1);

    float r0 = x0 * c0 - x2 * s0;
    float r2 = x2 * c0 + x0 * s0;
    float r1 = x1 * c1 - x3 * s1;
    float r3 = x3 * c1 + x1 * s1;

    uint16_t* kd = k_ring + ((size_t)slot * 2 + hkv) * 128;
    kd[lane]      = df_f32_to_bf16(r0);
    kd[lane + 32] = df_f32_to_bf16(r1);
    kd[lane + 64] = df_f32_to_bf16(r2);
    kd[lane + 96] = df_f32_to_bf16(r3);

    uint16_t* vd = v_ring + ((size_t)slot * 2 + hkv) * 128;
    vd[lane]      = df_f32_to_bf16(__ldg(vh + lane));
    vd[lane + 32] = df_f32_to_bf16(__ldg(vh + lane + 32));
    vd[lane + 64] = df_f32_to_bf16(__ldg(vh + lane + 64));
    vd[lane + 96] = df_f32_to_bf16(__ldg(vh + lane + 96));
}

// 6. Noise Block QKV (`d_qkv [B, 2560]` = `[Q: 16x128 | K: 2x128 | V: 2x128]`)
__global__ void dflash_qkv_rope_kv_store_kernel(
    const float* __restrict__ qkv, const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq, float* __restrict__ q_out,
    uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
    const DFlashGraphParams* __restrict__ d_params, float eps) {
    int item = blockIdx.x;
    int j    = item / 18;
    int sub  = item - j * 18;
    int lane = threadIdx.x;

    int pos  = d_params->draft_pos + j;
    int slot = pos & DFLASH_KV_MASK;
    const float* row = qkv + (size_t)j * 2560;

    float ang0 = (float)pos * __ldg(inv_freq + lane);
    float ang1 = (float)pos * __ldg(inv_freq + lane + 32);
    float s0, c0, s1, c1;
    sincosf(ang0, &s0, &c0);
    sincosf(ang1, &s1, &c1);

    if (sub < 16) {
        const float* qh = row + sub * 128;
        float x0 = __ldg(qh + lane);
        float x1 = __ldg(qh + lane + 32);
        float x2 = __ldg(qh + lane + 64);
        float x3 = __ldg(qh + lane + 96);

        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss = df_warp_sum(ss);
        ss = __shfl_sync(0xFFFFFFFFu, ss, 0);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

        x0 *= inv * __ldg(q_norm + lane);
        x1 *= inv * __ldg(q_norm + lane + 32);
        x2 *= inv * __ldg(q_norm + lane + 64);
        x3 *= inv * __ldg(q_norm + lane + 96);

        float* qd = q_out + ((size_t)j * 16 + sub) * 128;
        qd[lane]      = x0 * c0 - x2 * s0;
        qd[lane + 32] = x1 * c1 - x3 * s1;
        qd[lane + 64] = x2 * c0 + x0 * s0;
        qd[lane + 96] = x3 * c1 + x1 * s1;
    } else {
        int hkv = sub - 16;
        const float* kh = row + 2048 + hkv * 128;
        const float* vh = row + 2304 + hkv * 128;

        float x0 = __ldg(kh + lane);
        float x1 = __ldg(kh + lane + 32);
        float x2 = __ldg(kh + lane + 64);
        float x3 = __ldg(kh + lane + 96);

        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss = df_warp_sum(ss);
        ss = __shfl_sync(0xFFFFFFFFu, ss, 0);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

        x0 *= inv * __ldg(k_norm + lane);
        x1 *= inv * __ldg(k_norm + lane + 32);
        x2 *= inv * __ldg(k_norm + lane + 64);
        x3 *= inv * __ldg(k_norm + lane + 96);

        uint16_t* kd = k_ring + ((size_t)slot * 2 + hkv) * 128;
        kd[lane]      = df_f32_to_bf16(x0 * c0 - x2 * s0);
        kd[lane + 32] = df_f32_to_bf16(x1 * c1 - x3 * s1);
        kd[lane + 64] = df_f32_to_bf16(x2 * c0 + x0 * s0);
        kd[lane + 96] = df_f32_to_bf16(x3 * c1 + x1 * s1);

        uint16_t* vd = v_ring + ((size_t)slot * 2 + hkv) * 128;
        vd[lane]      = df_f32_to_bf16(__ldg(vh + lane));
        vd[lane + 32] = df_f32_to_bf16(__ldg(vh + lane + 32));
        vd[lane + 64] = df_f32_to_bf16(__ldg(vh + lane + 64));
        vd[lane + 96] = df_f32_to_bf16(__ldg(vh + lane + 96));
    }
}

// 7. Split-KV GQA Sliding-Window Causal FlashDecoding (16 Q heads, 2 KV heads -> G = 8 warps/CTA!)
__global__ void __launch_bounds__(256, 3)
dflash_gqa_flash_split_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const DFlashGraphParams* __restrict__ d_params,
    int B, int sliding_window) {
    int sp   = blockIdx.x;
    int hkv  = blockIdx.y;
    int j0   = blockIdx.z * 4;
    int n_jq = min(4, B - j0);

    int tid  = threadIdx.x;
    int g    = tid >> 5;
    int lane = tid & 31;
    int hq   = hkv * 8 + g;

    int draft_pos = d_params->draft_pos;
    int win_beg   = max(0, draft_pos + j0 - (sliding_window - 1));
    int win_end   = draft_pos + j0 + n_jq;
    int total_kv  = win_end - win_beg;
    int chunk     = (total_kv + DFLASH_SPLITS - 1) / DFLASH_SPLITS;
    int t_beg     = win_beg + sp * chunk;
    int t_end     = min(win_end, t_beg + chunk);

    const float scale = rsqrtf(128.0f);

    float q_reg[4][4];
    float o_acc[4][4];
    float m_max[4];
    float l_sum[4];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        m_max[r] = -FLT_MAX;
        l_sum[r] = 0.0f;
        o_acc[r][0] = 0.0f; o_acc[r][1] = 0.0f; o_acc[r][2] = 0.0f; o_acc[r][3] = 0.0f;
        if (r < n_jq) {
            const float* qp = q + ((size_t)(j0 + r) * 16 + hq) * 128;
            q_reg[r][0] = __ldg(qp + lane)      * scale;
            q_reg[r][1] = __ldg(qp + lane + 32) * scale;
            q_reg[r][2] = __ldg(qp + lane + 64) * scale;
            q_reg[r][3] = __ldg(qp + lane + 96) * scale;
        } else {
            q_reg[r][0] = 0.0f; q_reg[r][1] = 0.0f; q_reg[r][2] = 0.0f; q_reg[r][3] = 0.0f;
        }
    }

    __shared__ float sm_k[8][128];
    __shared__ float sm_v[8][128];

    for (int tb = t_beg; tb < t_end; tb += 8) {
        int nt = min(8, t_end - tb);
        for (int idx = tid; idx < nt * 128; idx += 256) {
            int tt = idx >> 7;
            int d  = idx & 127;
            int slot = (tb + tt) & DFLASH_KV_MASK;
            size_t off = ((size_t)slot * 2 + hkv) * 128 + d;
            sm_k[tt][d] = df_bf16_to_f32(__ldg(k_ring + off));
            sm_v[tt][d] = df_bf16_to_f32(__ldg(v_ring + off));
        }
        __syncthreads();

        for (int tt = 0; tt < nt; ++tt) {
            int kv_pos = tb + tt;
            float k0 = sm_k[tt][lane];
            float k1 = sm_k[tt][lane + 32];
            float k2 = sm_k[tt][lane + 64];
            float k3 = sm_k[tt][lane + 96];
            float v0 = sm_v[tt][lane];
            float v1 = sm_v[tt][lane + 32];
            float v2 = sm_v[tt][lane + 64];
            float v3 = sm_v[tt][lane + 96];

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int q_pos = draft_pos + j0 + r;
                if (r < n_jq && kv_pos <= q_pos && (q_pos - kv_pos) < sliding_window) {
                    float dot = q_reg[r][0] * k0 + q_reg[r][1] * k1 + q_reg[r][2] * k2 + q_reg[r][3] * k3;
                    dot = df_warp_sum(dot);
                    dot = __shfl_sync(0xFFFFFFFFu, dot, 0);

                    float m_new = fmaxf(m_max[r], dot);
                    float alpha = (m_max[r] == -FLT_MAX) ? 0.0f : expf(m_max[r] - m_new);
                    float p     = expf(dot - m_new);
                    m_max[r] = m_new;
                    l_sum[r] = l_sum[r] * alpha + p;
                    o_acc[r][0] = o_acc[r][0] * alpha + p * v0;
                    o_acc[r][1] = o_acc[r][1] * alpha + p * v1;
                    o_acc[r][2] = o_acc[r][2] * alpha + p * v2;
                    o_acc[r][3] = o_acc[r][3] * alpha + p * v3;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < n_jq) {
            size_t hdr = ((size_t)(j0 + r) * 16 + hq) * DFLASH_SPLITS + sp;
            if (lane == 0) {
                part_m[hdr] = m_max[r];
                part_l[hdr] = l_sum[r];
            }
            float* op = part_o + hdr * 128;
            op[lane]      = o_acc[r][0];
            op[lane + 32] = o_acc[r][1];
            op[lane + 64] = o_acc[r][2];
            op[lane + 96] = o_acc[r][3];
        }
    }
}

// Reduce DFLASH_SPLITS = 16 partials per (j, hq) -> FP32 and/or DFlashQ8_1!
__global__ void dflash_gqa_flash_reduce_q8_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    float* __restrict__ out_opt,
    DFlashQ8_1* __restrict__ q8_out) {
    int hq = blockIdx.x;  // 0..15
    int j  = blockIdx.y;  // 0..B-1
    int d  = threadIdx.x; // 0..127

    size_t base = ((size_t)j * 16 + hq) * DFLASH_SPLITS;
    float m_glb = -FLT_MAX;
    #pragma unroll
    for (int s = 0; s < DFLASH_SPLITS; ++s) {
        m_glb = fmaxf(m_glb, part_m[base + s]);
    }

    float val = 0.0f;
    if (m_glb > -FLT_MAX) {
        float l_glb = 0.0f;
        float o_glb = 0.0f;
        #pragma unroll
        for (int s = 0; s < DFLASH_SPLITS; ++s) {
            float ms = part_m[base + s];
            float ls = part_l[base + s];
            if (ls > 0.0f && ms > -FLT_MAX * 0.5f) {
                float w = expf(ms - m_glb);
                l_glb += ls * w;
                o_glb += part_o[(base + s) * 128 + d] * w;
            }
        }
        if (l_glb > 0.0f) val = o_glb / l_glb;
    }

    if (out_opt) {
        out_opt[((size_t)j * 16 + hq) * 128 + d] = val;
    }
    if (q8_out) {
        df_store_q8_1_warp(val, q8_out + ((size_t)j * 16 + hq) * 4 + (d >> 5), d & 31);
    }
}

// 8. Dedicated Zero-Spill Zero-Bank-Conflict Multi-Row Q8_0 x DFlashQ8_1 DP4A GEMM (BM = 1..8)
template <int BM>
__global__ void __launch_bounds__(128, 5)
dflash_linear_q8_0_kernel(
    const BlockQ8_0* __restrict__ W,
    const DFlashQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K,
    const DFlashGraphParams* __restrict__ d_params) {
    int n_m = d_params ? min(M, (int)d_params->ctx_len) : M;
    if (n_m <= 0) return;

    int tid     = threadIdx.x; // 0..127 (4 warps = 4 rows/CTA)
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int nb      = K >> 5;

    int blk_in_warp = lane >> 3; // 0..3
    int word_in_blk = lane & 7;  // 0..7

    __shared__ int   sm_xqs[BM][64 * 8];
    __shared__ float sm_xd[BM][64];

    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    const BlockQ8_0* w_row = (row < N) ? (W + (size_t)row * nb) : nullptr;

    for (int kb = 0; kb < nb; kb += 64) {
        int cur_nb = min(64, nb - kb);
        int total_words = cur_nb * 8;
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (d_params == nullptr || t < n_m) {
                const DFlashQ8_1* x_base = X + (size_t)t * nb + kb;
                for (int idx = tid; idx < total_words; idx += 128) {
                    int b_loc = idx >> 3;
                    int w_loc = idx & 7;
                    sm_xqs[t][idx] = *reinterpret_cast<const int*>(x_base[b_loc].qs + w_loc * 4);
                    if (w_loc == 0) sm_xd[t][b_loc] = x_base[b_loc].d;
                }
            }
        }
        __syncthreads();

        if (row < N) {
            for (int b_loc = blk_in_warp; b_loc < cur_nb; b_loc += 4) {
                const BlockQ8_0* wb = w_row + kb + b_loc;
                const uint16_t* wp16 = reinterpret_cast<const uint16_t*>(wb->qs + word_in_blk * 4);
                int w4 = (int)((uint32_t)__ldg(wp16) | ((uint32_t)__ldg(wp16 + 1) << 16));
                float wd = df_fp16_to_f32(__ldg(&wb->d));
                int x_idx = b_loc * 8 + word_in_blk; // exact k_step * 32 + lane -> 0 bank conflicts!

                #pragma unroll
                for (int t = 0; t < BM; ++t) {
                    if (d_params == nullptr || t < n_m) {
                        acc[t] += (wd * sm_xd[t][b_loc]) * (float)__dp4a(w4, sm_xqs[t][x_idx], 0);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (d_params == nullptr || t < n_m) {
                float s = df_warp_sum(acc[t]);
                if (lane == 0) Y[(size_t)t * N + row] = s;
            }
        }
    }
}

// 9. Fused SwiGLU MLP (Gate + Up + SiLU + DFlashQ8_1 Quantize in 192 CTAs -> ZERO FP32 global write/read!)
template <int BM>
__global__ void __launch_bounds__(256, 4)
dflash_gate_up_silu_q8_kernel(
    const BlockQ8_0* __restrict__ Wg,
    const BlockQ8_0* __restrict__ Wu,
    const DFlashQ8_1* __restrict__ X,
    DFlashQ8_1* __restrict__ mlp_q8_out,
    int n_ff) {
    constexpr int NB_K = 64; // n_embd = 2048 -> 64 blocks
    int tid      = threadIdx.x; // 0..255 (8 warps)
    int warp_id  = tid >> 5;    // 0..7
    int lane     = tid & 31;    // 0..31
    int row_base = blockIdx.x * 32;

    int blk_in_warp = lane >> 3; // 0..3
    int word_in_blk = lane & 7;  // 0..7

    __shared__ int   sm_xqs[BM][NB_K * 8];
    __shared__ float sm_xd[BM][NB_K];
    __shared__ float sm_inter[BM][33];

    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        const DFlashQ8_1* x_base = X + (size_t)t * NB_K;
        for (int idx = tid; idx < NB_K * 8; idx += 256) {
            int b = idx >> 3;
            int w = idx & 7;
            sm_xqs[t][idx] = *reinterpret_cast<const int*>(x_base[b].qs + w * 4);
            if (w == 0) sm_xd[t][b] = x_base[b].d;
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int u = 0; u < 4; ++u) {
        int r_loc = warp_id * 4 + u;
        int row   = row_base + r_loc;
        const BlockQ8_0* wg_row = Wg + (size_t)row * NB_K;
        const BlockQ8_0* wu_row = Wu + (size_t)row * NB_K;

        float acc_g[BM];
        float acc_u[BM];
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            acc_g[t] = 0.0f;
            acc_u[t] = 0.0f;
        }

        for (int b = blk_in_warp; b < NB_K; b += 4) {
            const BlockQ8_0* wgb = wg_row + b;
            const uint16_t* gp16 = reinterpret_cast<const uint16_t*>(wgb->qs + word_in_blk * 4);
            int wg4   = (int)((uint32_t)__ldg(gp16) | ((uint32_t)__ldg(gp16 + 1) << 16));
            float wgd = df_fp16_to_f32(__ldg(&wgb->d));

            const BlockQ8_0* wub = wu_row + b;
            const uint16_t* up16 = reinterpret_cast<const uint16_t*>(wub->qs + word_in_blk * 4);
            int wu4   = (int)((uint32_t)__ldg(up16) | ((uint32_t)__ldg(up16 + 1) << 16));
            float wud = df_fp16_to_f32(__ldg(&wub->d));

            int x_idx = b * 8 + word_in_blk;
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                int x4   = sm_xqs[t][x_idx];
                float xd = sm_xd[t][b];
                acc_g[t] += (wgd * xd) * (float)__dp4a(wg4, x4, 0);
                acc_u[t] += (wud * xd) * (float)__dp4a(wu4, x4, 0);
            }
        }

        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            float g  = df_warp_sum(acc_g[t]);
            float up = df_warp_sum(acc_u[t]);
            if (lane == 0) {
                sm_inter[t][r_loc] = df_silu(g) * up;
            }
        }
    }
    __syncthreads();

    if (warp_id < BM) {
        float v = sm_inter[warp_id][lane];
        df_store_q8_1_warp(v, mlp_q8_out + (size_t)warp_id * (n_ff >> 5) + blockIdx.x, lane);
    }
}

__global__ void dflash_logits_transform_kernel(
    float* __restrict__ logits, float mult, float softcap, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = logits[i] * mult;
    if (softcap > 0.0f) {
        v = tanhf(v / softcap) * softcap;
    }
    logits[i] = v;
}

// 10. Startup LM Head Tail-Mean Cosine Cone Kernels (~1.4 ms on GPU for 248,320 x 2048!)
__global__ void dflash_lm_tail_mean_kernel(
    const void* __restrict__ d_lm_head, DType dt, int tail_beg, int tail_end, float* __restrict__ d_tail_mean) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int n_warps = (gridDim.x * blockDim.x) >> 5;
    int lane    = threadIdx.x & 31;

    for (int v = tail_beg + warp_id; v < tail_end; v += n_warps) {
        float vals[64];
        float ss = 0.0f;
        for (int b = 0; b < 64; ++b) {
            float w = df_dequant_lm_elem2048(d_lm_head, dt, v, b, lane);
            vals[b] = w;
            ss += w * w;
        }
        ss = df_warp_sum(ss);
        ss = __shfl_sync(0xFFFFFFFFu, ss, 0);
        float inv_n = rsqrtf(ss + 1e-12f);
        for (int b = 0; b < 64; ++b) {
            atomicAdd(d_tail_mean + b * 32 + lane, vals[b] * inv_n);
        }
    }
}

__global__ void dflash_lm_neg_cos_kernel(
    const void* __restrict__ d_lm_head, DType dt, int n_vocab,
    const float* __restrict__ d_tail_mean, float* __restrict__ d_neg_cos_out) {
    __shared__ float sm_tail[2048];
    __shared__ float sm_tnorm;
    int tid = threadIdx.x; // 0..127 (4 warps)
    for (int i = tid; i < 2048; i += 128) {
        sm_tail[i] = d_tail_mean[i];
    }
    __syncthreads();

    // Normalize sm_tail once in CTA
    if (tid < 32) {
        float tss = 0.0f;
        for (int i = tid; i < 2048; i += 32) {
            float tv = sm_tail[i];
            tss += tv * tv;
        }
        tss = df_warp_sum(tss);
        if (tid == 0) sm_tnorm = rsqrtf(tss + 1e-12f);
    }
    __syncthreads();
    float t_inv = sm_tnorm;

    int row  = blockIdx.x * 4 + (tid >> 5);
    int lane = tid & 31;
    if (row >= n_vocab) return;

    float dot = 0.0f;
    float ss  = 0.0f;
    for (int b = 0; b < 64; ++b) {
        float w  = df_dequant_lm_elem2048(d_lm_head, dt, row, b, lane);
        float tv = sm_tail[b * 32 + lane] * t_inv;
        dot += w * tv;
        ss  += w * w;
    }
    dot = df_warp_sum(dot);
    ss  = df_warp_sum(ss);
    if (lane == 0) {
        d_neg_cos_out[row] = -dot * rsqrtf(ss + 1e-12f);
    }
}

// 11. Startup & Dynamic-Ring One-Pass Q4_0 Shortlist Quantizers
__global__ void dflash_build_shortlist_q4_0_kernel(
    const void* __restrict__ d_lm_head, DType dt,
    const int32_t* __restrict__ d_short_ids, BlockQ4_0* __restrict__ d_short_q4, int shortlist_k) {
    int s    = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (s >= shortlist_k) return;
    int32_t vid = d_short_ids[s];
    df_quantize_lm_row_q4_0_warp(d_lm_head, dt, vid, d_short_q4 + (size_t)s * 64, lane);
}

__global__ void dflash_update_shortlist_slot_q4_0_kernel(
    const void* __restrict__ d_lm_head, DType dt, int32_t vocab_id, int32_t slot_idx,
    BlockQ4_0* __restrict__ d_short_q4, int32_t* __restrict__ d_short_ids) {
    int lane = threadIdx.x & 31;
    if (lane == 0) d_short_ids[slot_idx] = vocab_id;
    df_quantize_lm_row_q4_0_warp(d_lm_head, dt, vocab_id, d_short_q4 + (size_t)slot_idx * 64, lane);
}

// 12. Dedicated Blackwell sm_120a 2-Row/Warp Multi-Token (GAMMA = 1..7) Q4_0 Shortlist GEMM + Fused Softcap
template <int GAMMA>
__global__ void __launch_bounds__(128, 6)
dflash_shortlist_q4_0_gemm_kernel(
    const BlockQ4_0* __restrict__ W_q4,
    const DFlashQ8_1* __restrict__ X_q8,
    float* __restrict__ out_logits,
    int shortlist_k, float mult, float softcap) {
    int tid     = threadIdx.x; // 0..127 (4 warps = 8 shortlist rows/CTA)
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    __shared__ int   sm_xlo[GAMMA][256];
    __shared__ int   sm_xhi[GAMMA][256];
    __shared__ float sm_xd[GAMMA][64];

    #pragma unroll
    for (int t = 0; t < GAMMA; ++t) {
        const DFlashQ8_1* xr = X_q8 + (size_t)t * 64;
        for (int idx = tid; idx < 256; idx += 128) {
            int b   = idx >> 2;
            int sub = idx & 3;
            sm_xlo[t][idx] = *reinterpret_cast<const int*>(xr[b].qs + sub * 4);
            sm_xhi[t][idx] = *reinterpret_cast<const int*>(xr[b].qs + 16 + sub * 4);
            if (sub == 0) sm_xd[t][b] = xr[b].d;
        }
    }
    __syncthreads();

    int row0 = (blockIdx.x * 4 + warp_id) * 2;
    if (row0 >= shortlist_k) return;
    bool has1 = (row0 + 1 < shortlist_k);

    const BlockQ4_0* w_row0 = W_q4 + (size_t)row0 * 64;
    const BlockQ4_0* w_row1 = has1 ? (w_row0 + 64) : w_row0;

    int blk_in_warp = lane >> 2; // 0..7
    int sub         = lane & 3;  // 0..3

    float acc0[GAMMA];
    float acc1[GAMMA];
    #pragma unroll
    for (int t = 0; t < GAMMA; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    #pragma unroll
    for (int k_iter = 0; k_iter < 8; ++k_iter) {
        int b     = k_iter * 8 + blk_in_warp;
        int x_idx = k_iter * 32 + lane; // zero shared-memory bank conflicts!

        const BlockQ4_0* wb0 = w_row0 + b;
        float wd0 = df_fp16_to_f32(__ldg(&wb0->d));
        const uint16_t* qp0 = reinterpret_cast<const uint16_t*>(wb0->qs + sub * 4);
        uint32_t q4b0 = (uint32_t)__ldg(qp0) | ((uint32_t)__ldg(qp0 + 1) << 16);
        uint32_t qlo0 = q4b0 & 0x0F0F0F0Fu;
        uint32_t qhi0 = (q4b0 >> 4) & 0x0F0F0F0Fu;
        int wlo0 = (int)(((qlo0 | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
        int whi0 = (int)(((qhi0 | 0x80808080u) - 0x08080808u) ^ 0x80808080u);

        const BlockQ4_0* wb1 = w_row1 + b;
        float wd1 = df_fp16_to_f32(__ldg(&wb1->d));
        const uint16_t* qp1 = reinterpret_cast<const uint16_t*>(wb1->qs + sub * 4);
        uint32_t q4b1 = (uint32_t)__ldg(qp1) | ((uint32_t)__ldg(qp1 + 1) << 16);
        uint32_t qlo1 = q4b1 & 0x0F0F0F0Fu;
        uint32_t qhi1 = (q4b1 >> 4) & 0x0F0F0F0Fu;
        int wlo1 = (int)(((qlo1 | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
        int whi1 = (int)(((qhi1 | 0x80808080u) - 0x08080808u) ^ 0x80808080u);

        #pragma unroll
        for (int t = 0; t < GAMMA; ++t) {
            int xlo4 = sm_xlo[t][x_idx];
            int xhi4 = sm_xhi[t][x_idx];
            float xd = sm_xd[t][b];
            int dp0  = __dp4a(wlo0, xlo4, __dp4a(whi0, xhi4, 0));
            int dp1  = __dp4a(wlo1, xlo4, __dp4a(whi1, xhi4, 0));
            acc0[t] += (wd0 * xd) * (float)dp0;
            acc1[t] += (wd1 * xd) * (float)dp1;
        }
    }

    float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    #pragma unroll
    for (int t = 0; t < GAMMA; ++t) {
        float s0 = df_warp_sum(acc0[t]);
        float s1 = df_warp_sum(acc1[t]);
        if (lane == 0) {
            float v0 = s0 * mult;
            if (softcap > 0.0f) v0 = tanhf(v0 * inv_sc) * softcap;
            out_logits[(size_t)t * shortlist_k + row0] = v0;
            if (has1) {
                float v1 = s1 * mult;
                if (softcap > 0.0f) v1 = tanhf(v1 * inv_sc) * softcap;
                out_logits[(size_t)t * shortlist_k + row0 + 1] = v1;
            }
        }
    }
}

// 12b. Stage 4.1: Fused Blackwell sm_120a INT8 TC Q4_0 Shortlist + Warp-Bitonic Top-32 (0 DRAM logits write/read!)
__device__ __forceinline__ bool df_better_pair(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia >= 0 && (ib < 0 || ia < ib));
}

__device__ __forceinline__ void df_bitonic_sort32(float& v, int32_t& id, int lane, bool final_asc) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool want_desc = final_asc ? ((lane & k) != 0) : ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, j);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, j);
            const bool is_hi = ((lane & j) != 0);
            const bool keep_better = (want_desc != is_hi);
            const bool swap = keep_better ? df_better_pair(ov, oi, v, id) : df_better_pair(v, id, ov, oi);
            if (swap) { v = ov; id = oi; }
        }
    }
}

__device__ __forceinline__ void df_bitonic_merge32_desc(float& v, int32_t& id, int lane) {
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, j);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, j);
        const bool is_hi = ((lane & j) != 0);
        const bool swap = is_hi ? df_better_pair(v, id, ov, oi) : df_better_pair(ov, oi, v, id);
        if (swap) { v = ov; id = oi; }
    }
}

// Merges 32 unsorted candidates (cv, ci) into descending top-32 (top_v, top_i) with 1-cycle ballot fast-skip!
__device__ __forceinline__ void df_warp_top32_merge_unsorted(
    float& top_v, int32_t& top_i, float cv, int32_t ci, int lane) {
    const float thresh = __shfl_sync(0xFFFFFFFFu, top_v, 31);
    if (__ballot_sync(0xFFFFFFFFu, cv > thresh || (cv == thresh && ci >= 0)) == 0u) return;
    df_bitonic_sort32(cv, ci, lane, /*final_asc=*/true);
    if (df_better_pair(cv, ci, top_v, top_i)) {
        top_v = cv;
        top_i = ci;
    }
    df_bitonic_merge32_desc(top_v, top_i, lane);
}

// Merges 32 ALREADY-DESCENDING candidates (cv, ci) into descending top-32 (top_v, top_i) in 6 shuffles!
__device__ __forceinline__ void df_warp_top32_merge_desc_batch(
    float& top_v, int32_t& top_i, float cv, int32_t ci, int lane) {
    const float thresh = __shfl_sync(0xFFFFFFFFu, top_v, 31);
    const float cmax   = __shfl_sync(0xFFFFFFFFu, cv, 0);
    if (cmax < thresh) return;
    const float   rv = __shfl_sync(0xFFFFFFFFu, cv, 31 - lane);
    const int32_t ri = __shfl_sync(0xFFFFFFFFu, ci, 31 - lane);
    if (df_better_pair(rv, ri, top_v, top_i)) {
        top_v = rv;
        top_i = ri;
    }
    df_bitonic_merge32_desc(top_v, top_i, lane);
}

__device__ __forceinline__ void df_transpose4x4_lanes(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, int t,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
    const uint32_t p0 = (t & 1) ? v0 : v1;
    const uint32_t p1 = (t & 1) ? v2 : v3;
    const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
    const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
    const uint32_t a0 = (t & 1) ? q0 : v0;
    const uint32_t a1 = (t & 1) ? v1 : q0;
    const uint32_t a2 = (t & 1) ? q1 : v2;
    const uint32_t a3 = (t & 1) ? v3 : q1;
    const uint32_t r0 = (t & 2) ? a0 : a2;
    const uint32_t r1 = (t & 2) ? a1 : a3;
    const uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFu, r0, 2);
    const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, r1, 2);
    w0 = (t & 2) ? s0 : a0;
    w1 = (t & 2) ? s1 : a1;
    w2 = (t & 2) ? a2 : s0;
    w3 = (t & 2) ? a3 : s1;
}

__device__ __forceinline__ uint32_t df_ld_u32_2b(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(p16) | ((uint32_t)__ldg(p16 + 1) << 16);
}

template <int GAMMA>
__global__ void __launch_bounds__(256, 2)
dflash_shortlist_q4_tc_topk_stage1_kernel(
    const BlockQ4_0* __restrict__ W_q4,
    const DFlashQ8_1* __restrict__ X_q8,
    TopKLogitPair* __restrict__ cand_out,
    int shortlist_k, float mult, float softcap) {
    const int tid  = (int)threadIdx.x; // 0..255 (8 warps)
    const int wid  = tid >> 5;         // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;        // 0..7
    const int t    = lane & 3;         // 0..3

    // Bank-conflict-free layout: sm_xlo[b][g][t] -> word (b*32 + lane) hits lane's unique bank!
    __shared__ uint32_t sm_xlo[64][8][4];
    __shared__ uint32_t sm_xhi[64][8][4];
    __shared__ float    sm_xd[64][8];
    __shared__ float    sm_tile[GAMMA][128];

    for (int idx = tid; idx < 64 * 32; idx += 256) {
        const int b   = idx >> 5;
        const int tok = (idx >> 2) & 7;
        const int tt  = idx & 3;
        if (tok < GAMMA) {
            const DFlashQ8_1* xb = X_q8 + (size_t)tok * 64 + b;
            sm_xlo[b][tok][tt] = *reinterpret_cast<const uint32_t*>(xb->qs + tt * 4);
            sm_xhi[b][tok][tt] = *reinterpret_cast<const uint32_t*>(xb->qs + 16 + tt * 4);
            if (tt == 0) sm_xd[b][tok] = xb->d;
        } else {
            sm_xlo[b][tok][tt] = 0u;
            sm_xhi[b][tok][tt] = 0u;
            if (tt == 0) sm_xd[b][tok] = 0.0f;
        }
    }
    __syncthreads();

    float   top_v = -FLT_MAX;
    int32_t top_i = -1;

    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const int n_tiles_128 = (shortlist_k + 127) >> 7;
    const int col0 = 2 * t;
    const int col1 = col0 + 1;
    const int lr0  = wid * 16 + g;
    const int lr1  = lr0 + 8;

    for (int tile = (int)blockIdx.x; tile < n_tiles_128; tile += DFLASH_SHORT_CHUNKS) {
        const int r_tile = tile << 7;
        const int r0     = r_tile + wid * 16;
        const int row0   = r0 + g;
        const int row1   = r0 + g + 8;
        const bool ok0   = (row0 < shortlist_k);
        const bool ok1   = (row1 < shortlist_k);
        const BlockQ4_0* w_row0 = W_q4 + (size_t)(ok0 ? row0 : (shortlist_k - 1)) * 64;
        const BlockQ4_0* w_row1 = W_q4 + (size_t)(ok1 ? row1 : (shortlist_k - 1)) * 64;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        // Coalesced 4-block load (4 lanes x 18B = 72 contiguous bytes/row!) + 4-shuffle in-register transpose!
        #pragma unroll 2
        for (int b = 0; b < 64; b += 4) {
            const BlockQ4_0* wb0 = w_row0 + b + t;
            const BlockQ4_0* wb1 = w_row1 + b + t;
            const float my_d0 = df_fp16_to_f32(__ldg(&wb0->d));
            const float my_d1 = df_fp16_to_f32(__ldg(&wb1->d));

            uint32_t q0_k[4], q1_k[4];
            df_transpose4x4_lanes(
                df_ld_u32_2b(wb0->qs + 0), df_ld_u32_2b(wb0->qs + 4),
                df_ld_u32_2b(wb0->qs + 8), df_ld_u32_2b(wb0->qs + 12),
                t, q0_k[0], q0_k[1], q0_k[2], q0_k[3]);
            df_transpose4x4_lanes(
                df_ld_u32_2b(wb1->qs + 0), df_ld_u32_2b(wb1->qs + 4),
                df_ld_u32_2b(wb1->qs + 8), df_ld_u32_2b(wb1->qs + 12),
                t, q1_k[0], q1_k[1], q1_k[2], q1_k[3]);

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float d0 = __shfl_sync(0xFFFFFFFFu, my_d0, g * 4 + k);
                const float d1 = __shfl_sync(0xFFFFFFFFu, my_d1, g * 4 + k);
                const uint32_t q4_0 = q0_k[k];
                const uint32_t q4_1 = q1_k[k];

                const uint32_t a0 = (((q4_0 & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                const uint32_t a2 = ((((q4_0 >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                const uint32_t a1 = (((q4_1 & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                const uint32_t a3 = ((((q4_1 >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;

                const uint32_t b0 = sm_xlo[b + k][g][t];
                const uint32_t b1 = sm_xhi[b + k][g][t];

                int c0, c1, c2, c3;
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));

                const float xd0 = sm_xd[b + k][col0];
                const float xd1 = sm_xd[b + k][col1];
                acc0 = fmaf(d0 * xd0, (float)c0, acc0);
                acc1 = fmaf(d0 * xd1, (float)c1, acc1);
                acc2 = fmaf(d1 * xd0, (float)c2, acc2);
                acc3 = fmaf(d1 * xd1, (float)c3, acc3);
            }
        }

        if (col0 < GAMMA) {
            float v0 = ok0 ? (acc0 * mult) : -FLT_MAX;
            float v2 = ok1 ? (acc2 * mult) : -FLT_MAX;
            if (softcap > 0.0f) {
                if (ok0) v0 = tanhf(v0 * inv_sc) * softcap;
                if (ok1) v2 = tanhf(v2 * inv_sc) * softcap;
            }
            sm_tile[col0][lr0] = v0;
            sm_tile[col0][lr1] = v2;
        }
        if (col1 < GAMMA) {
            float v1 = ok0 ? (acc1 * mult) : -FLT_MAX;
            float v3 = ok1 ? (acc3 * mult) : -FLT_MAX;
            if (softcap > 0.0f) {
                if (ok0) v1 = tanhf(v1 * inv_sc) * softcap;
                if (ok1) v3 = tanhf(v3 * inv_sc) * softcap;
            }
            sm_tile[col1][lr0] = v1;
            sm_tile[col1][lr1] = v3;
        }
        __syncthreads();

        // Warps 0..GAMMA-1 merge all 128 new logits for their assigned token in parallel (0 barriers!)
        if (wid < GAMMA) {
            #pragma unroll
            for (int seg = 0; seg < 4; ++seg) {
                const int local_r = seg * 32 + lane;
                const int gi      = r_tile + local_r;
                const float cv    = (gi < shortlist_k) ? sm_tile[wid][local_r] : -FLT_MAX;
                const int32_t ci  = (gi < shortlist_k) ? gi : -1;
                df_warp_top32_merge_unsorted(top_v, top_i, cv, ci, lane);
            }
        }
        __syncthreads();
    }

    if (wid < GAMMA) {
        TopKLogitPair* dst = cand_out + (size_t)(wid * DFLASH_SHORT_CHUNKS + (int)blockIdx.x) * K_TOPK_FAST;
        dst[lane] = {top_v, top_i};
    }
}

__global__ void dflash_short_topk32_bitonic_stage2_kernel(
    const TopKLogitPair* __restrict__ cand_in,
    const int32_t* __restrict__ d_short_ids,
    TopKLogitPair* __restrict__ out,
    int n_chunks) {
    const int m    = (int)blockIdx.x;
    const int lane = (int)threadIdx.x; // 0..31 (1 warp/token!)
    const TopKLogitPair* src = cand_in + (size_t)m * n_chunks * K_TOPK_FAST;

    TopKLogitPair p0 = src[lane];
    float   top_v = p0.val;
    int32_t top_i = p0.id;

    for (int c = 1; c < n_chunks; ++c) {
        TopKLogitPair p = src[(size_t)c * K_TOPK_FAST + lane];
        df_warp_top32_merge_desc_batch(top_v, top_i, p.val, p.id, lane);
    }

    const int32_t real_id = (top_i >= 0) ? __ldg(d_short_ids + top_i) : 0;
    out[(size_t)m * K_TOPK_FAST + lane] = {top_v, real_id};
}

// 13. Fast L2-Hot Top-32 Extractor over K_short with Direct Mapping through `d_short_ids`!
__global__ void dflash_short_topk32_stage1_kernel(
    const float* __restrict__ logits, int V_short, TopKLogitPair* __restrict__ cand_out) {
    int bid = blockIdx.x;  // 0..31
    int m   = blockIdx.y;  // 0..gamma-1
    int tid = threadIdx.x; // 0..255
    constexpr int STRIDE = 32 * 256; // 8192 -> 5 elems/thread at K_short=40960, 8 elems up to 65536!
    const float* row = logits + (size_t)m * V_short;

    float   rv[8];
    int32_t ri[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = j * STRIDE + bid * 256 + tid;
        if (idx < V_short) {
            rv[j] = __ldg(row + idx);
            ri[j] = idx;
        } else {
            rv[j] = -FLT_MAX;
            ri[j] = -1;
        }
    }
    for (int idx = 8 * STRIDE + bid * 256 + tid; idx < V_short; idx += STRIDE) {
        float v = __ldg(row + idx);
        float min_v = rv[0];
        int   min_j = 0;
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (rv[j] < min_v) { min_v = rv[j]; min_j = j; }
        }
        if (v > min_v) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j == min_j) { rv[j] = v; ri[j] = idx; }
            }
        }
    }

    __shared__ float   sm_m[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t sm_win_i;

    TopKLogitPair* dst = cand_out + (size_t)(m * 32 + bid) * K_TOPK_FAST;
    for (int k = 0; k < K_TOPK_FAST; ++k) {
        float   mx = -FLT_MAX;
        int32_t id = -1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (rv[j] > mx || (rv[j] == mx && ri[j] >= 0 && (id < 0 || ri[j] < id))) {
                mx = rv[j];
                id = ri[j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   om = __shfl_down_sync(0xFFFFFFFFu, mx, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
            if (om > mx || (om == mx && oi >= 0 && (id < 0 || oi < id))) { mx = om; id = oi; }
        }
        if ((tid & 31) == 0) { sm_m[tid >> 5] = mx; sm_i[tid >> 5] = id; }
        __syncthreads();
        if (tid == 0) {
            float   gm = -FLT_MAX;
            int32_t gi = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float   om = sm_m[w];
                int32_t oi = sm_i[w];
                if (om > gm || (om == gm && oi >= 0 && (gi < 0 || oi < gi))) { gm = om; gi = oi; }
            }
            dst[k]   = {gm, gi};
            sm_win_i = gi;
        }
        __syncthreads();
        int32_t wi = sm_win_i;
        if (wi >= 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (ri[j] == wi) { rv[j] = -FLT_MAX; ri[j] = -1; }
            }
        }
    }
}

__global__ void dflash_short_topk32_stage2_kernel(
    const TopKLogitPair* __restrict__ cand_in,
    const int32_t* __restrict__ d_short_ids,
    TopKLogitPair* __restrict__ out) {
    int m   = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 4 candidates/thread = 1024 candidates!
    const TopKLogitPair* src = cand_in + (size_t)m * (32 * K_TOPK_FAST);

    float   rv[4];
    int32_t ri[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        TopKLogitPair p = src[j * 256 + tid];
        rv[j] = p.val;
        ri[j] = p.id;
    }

    __shared__ float   sm_m[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t sm_win_i;

    TopKLogitPair* dst = out + (size_t)m * K_TOPK_FAST;
    for (int k = 0; k < K_TOPK_FAST; ++k) {
        float   mx = -FLT_MAX;
        int32_t id = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (rv[j] > mx || (rv[j] == mx && ri[j] >= 0 && (id < 0 || ri[j] < id))) {
                mx = rv[j];
                id = ri[j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   om = __shfl_down_sync(0xFFFFFFFFu, mx, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
            if (om > mx || (om == mx && oi >= 0 && (id < 0 || oi < id))) { mx = om; id = oi; }
        }
        if ((tid & 31) == 0) { sm_m[tid >> 5] = mx; sm_i[tid >> 5] = id; }
        __syncthreads();
        if (tid == 0) {
            float   gm = -FLT_MAX;
            int32_t gi = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float   om = sm_m[w];
                int32_t oi = sm_i[w];
                if (om > gm || (om == gm && oi >= 0 && (gi < 0 || oi < gi))) { gm = om; gi = oi; }
            }
            int32_t real_id = (gi >= 0) ? __ldg(d_short_ids + gi) : 0;
            dst[k]   = {gm, real_id};
            sm_win_i = gi;
        }
        __syncthreads();
        int32_t wi = sm_win_i;
        if (wi >= 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (ri[j] == wi) { rv[j] = -FLT_MAX; ri[j] = -1; }
            }
        }
    }
}

} // namespace

void gpu_dflash_store_tap(
    const float* d_mixed_src, float* d_taps_dst,
    int n_rows, int tap_slot, int n_taps, int n_embd, cudaStream_t stream) {
    if (n_rows <= 0) return;
    int total4 = n_rows * (n_embd >> 2);
    dflash_store_tap_kernel<<<(total4 + 255) / 256, 256, 0, stream>>>(
        d_mixed_src, d_taps_dst, n_rows, tap_slot, n_taps, n_embd);
}

void gpu_dflash_rmsnorm(
    const float* d_x, const float* d_w, float* d_y,
    int n_rows, int n_embd, float eps, cudaStream_t stream) {
    if (n_rows <= 0) return;
    dflash_rmsnorm_q8_kernel<<<n_rows, 256, 0, stream>>>(d_x, d_w, d_y, nullptr, n_embd, eps, nullptr);
}

void gpu_dflash_rmsnorm_q8(
    const float* d_x, const float* d_w, float* d_y_opt, DFlashQ8_1* d_q8_out,
    int n_rows, int n_embd, float eps, const DFlashGraphParams* d_params, cudaStream_t stream) {
    if (n_rows <= 0) return;
    dflash_rmsnorm_q8_kernel<<<n_rows, 256, 0, stream>>>(d_x, d_w, d_y_opt, d_q8_out, n_embd, eps, d_params);
}

void gpu_dflash_quantize_q8_1(
    const float* d_x, DFlashQ8_1* d_q8_out,
    int max_rows, int n_cols, const DFlashGraphParams* d_params, cudaStream_t stream) {
    if (max_rows <= 0 || n_cols <= 0) return;
    int nb_row = n_cols >> 5;
    int total_blks = max_rows * nb_row;
    dflash_quantize_q8_1_kernel<<<(total_blks + 3) / 4, 128, 0, stream>>>(
        d_x, d_q8_out, max_rows, nb_row, d_params);
}

void gpu_dflash_scale_inplace(
    float* d_x, float scale, int n_elems, cudaStream_t stream) {
    if (n_elems <= 0 || scale == 1.0f) return;
    dflash_scale_inplace_kernel<<<(n_elems + 255) / 256, 256, 0, stream>>>(d_x, scale, n_elems);
}

void gpu_dflash_conv_prepare(
    const float* d_x, const float* d_coeffs, const float* d_base0,
    float* d_out, int B, int n_embd, cudaStream_t stream) {
    int total = B * n_embd;
    dflash_conv_prepare_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        d_x, d_coeffs, d_base0, d_out, B, n_embd);
}

void gpu_dflash_conv_prepare_q8(
    const float* d_x, const float* d_coeffs, const float* d_base0,
    DFlashQ8_1* d_q8_out, int B, int n_embd, cudaStream_t stream) {
    if (B <= 0) return;
    dflash_conv_prepare_q8_kernel<<<B, 256, 0, stream>>>(d_x, d_coeffs, d_base0, d_q8_out, n_embd);
}

void gpu_dflash_conv_finish_add_rmsnorm(
    const float* d_x, const float* d_coeffs, const float* d_base1,
    float* d_residual_inout, const float* d_next_norm_w, float* d_norm_out,
    int B, int n_embd, float eps, cudaStream_t stream) {
    dflash_conv_finish_add_rmsnorm_q8_kernel<<<B, 256, 0, stream>>>(
        d_x, d_coeffs, d_base1, d_residual_inout, d_next_norm_w, d_norm_out, nullptr, n_embd, eps);
}

void gpu_dflash_conv_finish_add_rmsnorm_q8(
    const float* d_x, const float* d_coeffs, const float* d_base1,
    float* d_residual_inout, const float* d_next_norm_w, float* d_norm_out,
    DFlashQ8_1* d_q8_out, int B, int n_embd, float eps, cudaStream_t stream) {
    dflash_conv_finish_add_rmsnorm_q8_kernel<<<B, 256, 0, stream>>>(
        d_x, d_coeffs, d_base1, d_residual_inout, d_next_norm_w, d_norm_out, d_q8_out, n_embd, eps);
}

void gpu_dflash_store_ctx_kv(
    const float* d_ctx_kv, const float* d_k_norm, const float* d_inv_freq,
    uint16_t* d_k_ring, uint16_t* d_v_ring,
    int start_pos, int M_ctx, const DFlashGraphParams* d_params,
    int max_rows, float eps, cudaStream_t stream) {
    if (max_rows <= 0) return;
    dflash_store_ctx_kv_kernel<<<max_rows * 2, 32, 0, stream>>>(
        d_ctx_kv, d_k_norm, d_inv_freq, d_k_ring, d_v_ring,
        start_pos, M_ctx, d_params, eps);
}

void gpu_dflash_qkv_rope_kv_store(
    const float* d_qkv, const float* d_q_norm, const float* d_k_norm, const float* d_inv_freq,
    float* d_q_out, uint16_t* d_k_ring, uint16_t* d_v_ring,
    const DFlashGraphParams* d_params, int B, float eps, cudaStream_t stream) {
    dflash_qkv_rope_kv_store_kernel<<<B * 18, 32, 0, stream>>>(
        d_qkv, d_q_norm, d_k_norm, d_inv_freq, d_q_out, d_k_ring, d_v_ring, d_params, eps);
}

void gpu_dflash_gqa_attn(
    const float* d_q, const uint16_t* d_k_ring, const uint16_t* d_v_ring,
    float* d_part_m, float* d_part_l, float* d_part_o, float* d_attn_out,
    const DFlashGraphParams* d_params, int B, int sliding_window, cudaStream_t stream) {
    dim3 sgrid(DFLASH_SPLITS, 2, (B + 3) / 4);
    dflash_gqa_flash_split_kernel<<<sgrid, 256, 0, stream>>>(
        d_q, d_k_ring, d_v_ring, d_part_m, d_part_l, d_part_o, d_params, B, sliding_window);
    dim3 rgrid(16, B);
    dflash_gqa_flash_reduce_q8_kernel<<<rgrid, 128, 0, stream>>>(
        d_part_m, d_part_l, d_part_o, d_attn_out, nullptr);
}

void gpu_dflash_gqa_attn_q8(
    const float* d_q, const uint16_t* d_k_ring, const uint16_t* d_v_ring,
    float* d_part_m, float* d_part_l, float* d_part_o, DFlashQ8_1* d_q8_out,
    const DFlashGraphParams* d_params, int B, int sliding_window, cudaStream_t stream) {
    dim3 sgrid(DFLASH_SPLITS, 2, (B + 3) / 4);
    dflash_gqa_flash_split_kernel<<<sgrid, 256, 0, stream>>>(
        d_q, d_k_ring, d_v_ring, d_part_m, d_part_l, d_part_o, d_params, B, sliding_window);
    dim3 rgrid(16, B);
    dflash_gqa_flash_reduce_q8_kernel<<<rgrid, 128, 0, stream>>>(
        d_part_m, d_part_l, d_part_o, nullptr, d_q8_out);
}

void gpu_dflash_linear_q8_0(
    const void* d_w_q8, const DFlashQ8_1* d_x_q8, float* d_y,
    int M, int N, int K, const DFlashGraphParams* d_params, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const auto* W = static_cast<const BlockQ8_0*>(d_w_q8);
    int grid = (N + 3) / 4;
    switch (M) {
        case 1: dflash_linear_q8_0_kernel<1><<<grid, 128, 0, stream>>>(W, d_x_q8, d_y, M, N, K, d_params); break;
        case 2: dflash_linear_q8_0_kernel<2><<<grid, 128, 0, stream>>>(W, d_x_q8, d_y, M, N, K, d_params); break;
        case 3: dflash_linear_q8_0_kernel<3><<<grid, 128, 0, stream>>>(W, d_x_q8, d_y, M, N, K, d_params); break;
        case 4: dflash_linear_q8_0_kernel<4><<<grid, 128, 0, stream>>>(W, d_x_q8, d_y, M, N, K, d_params); break;
        case 5: dflash_linear_q8_0_kernel<5><<<grid, 128, 0, stream>>>(W, d_x_q8, d_y, M, N, K, d_params); break;
        case 6: dflash_linear_q8_0_kernel<6><<<grid, 128, 0, stream>>>(W, d_x_q8, d_y, M, N, K, d_params); break;
        case 7: dflash_linear_q8_0_kernel<7><<<grid, 128, 0, stream>>>(W, d_x_q8, d_y, M, N, K, d_params); break;
        default: dflash_linear_q8_0_kernel<8><<<grid, 128, 0, stream>>>(W, d_x_q8, d_y, M, N, K, d_params); break;
    }
}

void gpu_dflash_gate_up_silu_q8(
    const void* d_w_gate_q8, const void* d_w_up_q8,
    const DFlashQ8_1* d_x_q8, DFlashQ8_1* d_mlp_q8_out,
    int B, int n_ff, int /*n_embd*/, cudaStream_t stream) {
    if (B <= 0 || n_ff <= 0) return;
    const auto* Wg = static_cast<const BlockQ8_0*>(d_w_gate_q8);
    const auto* Wu = static_cast<const BlockQ8_0*>(d_w_up_q8);
    int grid = n_ff >> 5; // 6144 / 32 = 192 CTAs
    switch (B) {
        case 1: dflash_gate_up_silu_q8_kernel<1><<<grid, 256, 0, stream>>>(Wg, Wu, d_x_q8, d_mlp_q8_out, n_ff); break;
        case 2: dflash_gate_up_silu_q8_kernel<2><<<grid, 256, 0, stream>>>(Wg, Wu, d_x_q8, d_mlp_q8_out, n_ff); break;
        case 3: dflash_gate_up_silu_q8_kernel<3><<<grid, 256, 0, stream>>>(Wg, Wu, d_x_q8, d_mlp_q8_out, n_ff); break;
        case 4: dflash_gate_up_silu_q8_kernel<4><<<grid, 256, 0, stream>>>(Wg, Wu, d_x_q8, d_mlp_q8_out, n_ff); break;
        case 5: dflash_gate_up_silu_q8_kernel<5><<<grid, 256, 0, stream>>>(Wg, Wu, d_x_q8, d_mlp_q8_out, n_ff); break;
        case 6: dflash_gate_up_silu_q8_kernel<6><<<grid, 256, 0, stream>>>(Wg, Wu, d_x_q8, d_mlp_q8_out, n_ff); break;
        case 7: dflash_gate_up_silu_q8_kernel<7><<<grid, 256, 0, stream>>>(Wg, Wu, d_x_q8, d_mlp_q8_out, n_ff); break;
        default: dflash_gate_up_silu_q8_kernel<8><<<grid, 256, 0, stream>>>(Wg, Wu, d_x_q8, d_mlp_q8_out, n_ff); break;
    }
}

void gpu_dflash_logits_transform(
    float* d_logits, float multiplier, float softcap, int n_elems, cudaStream_t stream) {
    if (n_elems <= 0 || (multiplier == 1.0f && softcap <= 0.0f)) return;
    dflash_logits_transform_kernel<<<(n_elems + 255) / 256, 256, 0, stream>>>(
        d_logits, multiplier, softcap, n_elems);
}

void gpu_dflash_compute_lm_head_cone(
    const void* d_lm_head, DType lm_head_dt, int n_vocab,
    float* d_tail_mean_scratch, float* d_neg_cos_out, cudaStream_t stream) {
    if (n_vocab <= 0) return;
    cudaMemsetAsync(d_tail_mean_scratch, 0, 2048 * sizeof(float), stream);
    int tail_end = (n_vocab > 1024) ? (n_vocab - 320) : n_vocab;
    int tail_beg = (n_vocab >= 200000) ? 160000 : (tail_end * 2) / 3;
    if (tail_beg >= tail_end) tail_beg = 0;
    dflash_lm_tail_mean_kernel<<<256, 128, 0, stream>>>(
        d_lm_head, lm_head_dt, tail_beg, tail_end, d_tail_mean_scratch);
    dflash_lm_neg_cos_kernel<<<(n_vocab + 3) / 4, 128, 0, stream>>>(
        d_lm_head, lm_head_dt, n_vocab, d_tail_mean_scratch, d_neg_cos_out);
}

void gpu_dflash_build_shortlist_q4_0(
    const void* d_lm_head, DType lm_head_dt, const int32_t* d_short_ids,
    BlockQ4_0* d_short_q4_out, int shortlist_k, cudaStream_t stream) {
    if (shortlist_k <= 0) return;
    dflash_build_shortlist_q4_0_kernel<<<(shortlist_k + 3) / 4, 128, 0, stream>>>(
        d_lm_head, lm_head_dt, d_short_ids, d_short_q4_out, shortlist_k);
}

void gpu_dflash_update_shortlist_slot_q4_0(
    const void* d_lm_head, DType lm_head_dt, int32_t vocab_id, int32_t slot_idx,
    BlockQ4_0* d_short_q4_inout, int32_t* d_short_ids_inout, cudaStream_t stream) {
    dflash_update_shortlist_slot_q4_0_kernel<<<1, 32, 0, stream>>>(
        d_lm_head, lm_head_dt, vocab_id, slot_idx, d_short_q4_inout, d_short_ids_inout);
}

void gpu_dflash_shortlist_lm_head_topk32(
    const BlockQ4_0* d_short_q4, const int32_t* d_short_ids, const DFlashQ8_1* d_pred_h_q8,
    float* d_short_logits_scratch, TopKLogitPair* d_cand_scratch, TopKLogitPair* d_topk_out,
    int gamma, int shortlist_k, float multiplier, float softcap, cudaStream_t stream) {
    if (gamma <= 0 || shortlist_k <= 0) return;
    static const bool use_tc_fused = [] {
        const char* e = std::getenv("Q4E_DF_SHORT_TC");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    if (use_tc_fused && gamma >= 3) {
        switch (gamma) {
            case 1: dflash_shortlist_q4_tc_topk_stage1_kernel<1><<<DFLASH_SHORT_CHUNKS, 256, 0, stream>>>(d_short_q4, d_pred_h_q8, d_cand_scratch, shortlist_k, multiplier, softcap); break;
            case 2: dflash_shortlist_q4_tc_topk_stage1_kernel<2><<<DFLASH_SHORT_CHUNKS, 256, 0, stream>>>(d_short_q4, d_pred_h_q8, d_cand_scratch, shortlist_k, multiplier, softcap); break;
            case 3: dflash_shortlist_q4_tc_topk_stage1_kernel<3><<<DFLASH_SHORT_CHUNKS, 256, 0, stream>>>(d_short_q4, d_pred_h_q8, d_cand_scratch, shortlist_k, multiplier, softcap); break;
            case 4: dflash_shortlist_q4_tc_topk_stage1_kernel<4><<<DFLASH_SHORT_CHUNKS, 256, 0, stream>>>(d_short_q4, d_pred_h_q8, d_cand_scratch, shortlist_k, multiplier, softcap); break;
            case 5: dflash_shortlist_q4_tc_topk_stage1_kernel<5><<<DFLASH_SHORT_CHUNKS, 256, 0, stream>>>(d_short_q4, d_pred_h_q8, d_cand_scratch, shortlist_k, multiplier, softcap); break;
            case 6: dflash_shortlist_q4_tc_topk_stage1_kernel<6><<<DFLASH_SHORT_CHUNKS, 256, 0, stream>>>(d_short_q4, d_pred_h_q8, d_cand_scratch, shortlist_k, multiplier, softcap); break;
            default: dflash_shortlist_q4_tc_topk_stage1_kernel<7><<<DFLASH_SHORT_CHUNKS, 256, 0, stream>>>(d_short_q4, d_pred_h_q8, d_cand_scratch, shortlist_k, multiplier, softcap); break;
        }
        dflash_short_topk32_bitonic_stage2_kernel<<<gamma, 32, 0, stream>>>(
            d_cand_scratch, d_short_ids, d_topk_out, DFLASH_SHORT_CHUNKS);
        return;
    }
    int g_gemm = (shortlist_k + 7) / 8;
    switch (gamma) {
        case 1: dflash_shortlist_q4_0_gemm_kernel<1><<<g_gemm, 128, 0, stream>>>(d_short_q4, d_pred_h_q8, d_short_logits_scratch, shortlist_k, multiplier, softcap); break;
        case 2: dflash_shortlist_q4_0_gemm_kernel<2><<<g_gemm, 128, 0, stream>>>(d_short_q4, d_pred_h_q8, d_short_logits_scratch, shortlist_k, multiplier, softcap); break;
        case 3: dflash_shortlist_q4_0_gemm_kernel<3><<<g_gemm, 128, 0, stream>>>(d_short_q4, d_pred_h_q8, d_short_logits_scratch, shortlist_k, multiplier, softcap); break;
        case 4: dflash_shortlist_q4_0_gemm_kernel<4><<<g_gemm, 128, 0, stream>>>(d_short_q4, d_pred_h_q8, d_short_logits_scratch, shortlist_k, multiplier, softcap); break;
        case 5: dflash_shortlist_q4_0_gemm_kernel<5><<<g_gemm, 128, 0, stream>>>(d_short_q4, d_pred_h_q8, d_short_logits_scratch, shortlist_k, multiplier, softcap); break;
        case 6: dflash_shortlist_q4_0_gemm_kernel<6><<<g_gemm, 128, 0, stream>>>(d_short_q4, d_pred_h_q8, d_short_logits_scratch, shortlist_k, multiplier, softcap); break;
        default: dflash_shortlist_q4_0_gemm_kernel<7><<<g_gemm, 128, 0, stream>>>(d_short_q4, d_pred_h_q8, d_short_logits_scratch, shortlist_k, multiplier, softcap); break;
    }
    dim3 g_tk1(32, gamma);
    dflash_short_topk32_stage1_kernel<<<g_tk1, 256, 0, stream>>>(
        d_short_logits_scratch, shortlist_k, d_cand_scratch);
    dflash_short_topk32_stage2_kernel<<<gamma, 256, 0, stream>>>(
        d_cand_scratch, d_short_ids, d_topk_out);
}

} // namespace q4e
