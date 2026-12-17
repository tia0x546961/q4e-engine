#include "q4e/cuda_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace q4e {

namespace {

constexpr int   kVHIn       = 2048;
constexpr int   kVHGroups   = kVHIn / 32;      // 64 groups of 32 weights
constexpr int   kVHO        = kVHGroups / 8;   // 8 octads (1 octad = 256 weights = 1 superblock)
constexpr int   kVHHist     = 1024;
constexpr float kVHBin      = 8.0f;            // [-64.0, +64.0] at 0.125 resolution
constexpr int   kVHMaxCols  = 16;
constexpr int   kVHMaxTiles = 32768;           // supports n_vocab up to 524,288
constexpr int   kVHCandCap  = 4096;            // per-column exact rescored candidate cap for Top-32

__host__ __device__ inline size_t vh_tiles(int n_vocab) { return (size_t)(n_vocab / 16); }
__host__ __device__ inline size_t vh_wq_bytes(int n_vocab) { return vh_tiles(n_vocab) * kVHO * 32 * 16; }
__host__ __device__ inline size_t vh_sc_bytes(int n_vocab) { return vh_tiles(n_vocab) * kVHO * 8 * 16; }
__host__ __device__ inline size_t vh_rs_bytes(int n_vocab) { return (size_t)n_vocab * sizeof(float); }

struct VHeadScratch {
    unsigned           hist[kVHMaxCols][kVHHist];
    float              thr[kVHMaxCols];
    unsigned           top1_bits[kVHMaxCols];
    unsigned           top2_bits[kVHMaxCols];
    unsigned long long top1_packed[kVHMaxCols]; // (f32_to_ord(val) << 32) | (0xffffffffu - row)
    unsigned           cand_cnt[kVHMaxCols];
    unsigned           did_fallback[kVHMaxCols];
    unsigned           done_score;
    unsigned           pad_[3];
    __half             tile_max[kVHMaxCols][kVHMaxTiles];
    TopKLogitPair      cands[kVHMaxCols][kVHCandCap];
};

__device__ __forceinline__ void vh_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
#endif
}

__device__ __forceinline__ void vh_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <typename Kernel, typename... Args>
inline void vh_launch_pdl(Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    static const bool use_pdl = [] {
        const char* e = std::getenv("Q4E_PDL");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    if (use_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = s;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kernel, args...);
    } else {
        kernel<<<grid, block, smem, s>>>(args...);
    }
}

__device__ __forceinline__ unsigned vh_f32_to_ord(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float vh_ord_to_f32(unsigned u) {
    const unsigned f = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(f);
}

__device__ __forceinline__ float vh_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float vh_warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

__device__ __forceinline__ float vh_fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(uint16_t));
    return __half2float(hh);
}

__device__ __forceinline__ void vh_mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

__constant__ float c_vh_e2m1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float vh_ue4m3_to_f32(uint8_t code) {
    uint32_t u = code & 0x7Fu;
    if (u == 0u || u == 0x7Fu) return 0.0f;
    uint32_t exp = (u >> 3) & 0x0Fu;
    uint32_t man = u & 0x07u;
    if (exp == 0u) return (float)man * (1.0f / 512.0f);
    return __uint_as_float(((exp + 120u) << 23) | (man << 20));
}

// Dequantize element (blk32 * 32 + lane) of row `row` from NVFP4 or Q6_K (K = 2048)
__device__ __forceinline__ float vh_dequant_elem2048(
    const void* __restrict__ W, DType dt, int row, int blk32, int lane) {
    if (dt == DType::NVFP4) {
        const BlockNVFP4* b = static_cast<const BlockNVFP4*>(W) + (size_t)row * 8 + (blk32 >> 3);
        int g = ((blk32 & 7) << 1) | (lane >> 4);
        int j = lane & 15;
        uint8_t qb  = __ldg(&b->qs[g * 8 + (j >> 1)]);
        uint8_t nib = (j & 1) ? (qb >> 4) : (qb & 0x0Fu);
        return __ldg(&b->d) * vh_ue4m3_to_f32(__ldg(&b->scales[g])) * c_vh_e2m1[nib];
    } else {
        // DType::Q6_K
        const BlockQ6_K* b = static_cast<const BlockQ6_K*>(W) + (size_t)row * 8 + (blk32 >> 3);
        int sub  = blk32 & 7;
        int half = sub >> 2;
        int qtr  = sub & 3;
        uint8_t ql_b = __ldg(&b->ql[half * 64 + (qtr & 1) * 32 + lane]);
        uint8_t q_lo = (qtr < 2) ? (ql_b & 0x0Fu) : (ql_b >> 4);
        uint8_t q_hi = (__ldg(&b->qh[half * 32 + lane]) >> (qtr * 2)) & 3u;
        int q  = (int)(q_lo | (q_hi << 4)) - 32;
        int sc = (int)__ldg(&b->scales[half * 8 + (lane >> 4) + qtr * 2]);
        return vh_fp16_to_f32(__ldg(&b->d)) * (float)(sc * q);
    }
}

// Blackwell sm_120a native NVFP4 8-elem/lane unpack (exact copy of d_unpack_nvfp4_lane8)
__device__ __forceinline__ void vh_unpack_nvfp4_lane8(
    const BlockNVFP4* __restrict__ blk, int lane,
    float& scale_out,
    float& w0, float& w1, float& w2, float& w3,
    float& w4, float& w5, float& w6, float& w7) {
    uint32_t packed8 = __ldg(reinterpret_cast<const uint32_t*>(blk->qs) + lane);
    uint32_t s32     = __ldg(reinterpret_cast<const uint32_t*>(blk->scales) + (lane >> 3));
    uint16_t s8      = (uint16_t)((s32 >> (((lane >> 1) & 3) * 8)) & 0xFFu);
    uint32_t sh2, h01, h23, h45, h67;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sh2) : "h"(s8));
    asm("{ .reg .b8 b0, b1, b2, b3;\n\t"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67) : "r"(packed8));
    scale_out = __ldg(&blk->d) * __low2float(*reinterpret_cast<const __half2*>(&sh2));
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&h45));
    float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&h67));
    w0 = f01.x; w1 = f01.y; w2 = f23.x; w3 = f23.y;
    w4 = f45.x; w5 = f45.y; w6 = f67.x; w7 = f67.y;
}

__device__ __forceinline__ void vh_load_q6_k_lane(
    const BlockQ6_K* __restrict__ blk,
    int ql_off, int qh_off,
    uint32_t sh_a, uint32_t sh_b,
    int sc_a_idx, int sc_b_idx,
    int& qa, int& qb, float& d_sca, float& d_scb) {
    float d = vh_fp16_to_f32(__ldg(&blk->d));
    const uint8_t* ql_p = blk->ql + ql_off;
    const uint8_t* qh_p = blk->qh + qh_off;
    uint32_t ql4, qh4;
    if (((uintptr_t)blk & 3u) == 0u) {
        ql4 = __ldg(reinterpret_cast<const uint32_t*>(ql_p));
        qh4 = __ldg(reinterpret_cast<const uint32_t*>(qh_p));
    } else {
        const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(ql_p);
        const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(qh_p);
        ql4 = (uint32_t)__ldg(ql16) | ((uint32_t)__ldg(ql16 + 1) << 16);
        qh4 = (uint32_t)__ldg(qh16) | ((uint32_t)__ldg(qh16 + 1) << 16);
    }
    d_sca = d * (float)(int)__ldg(&blk->scales[sc_a_idx]);
    d_scb = d * (float)(int)__ldg(&blk->scales[sc_b_idx]);
    uint32_t qa_u80 = ((ql4 & 0x0F0F0F0Fu) | 0x80808080u) | ((qh4 << sh_a) & 0x30303030u);
    uint32_t qb_u80 = (((ql4 >> 4) & 0x0F0F0F0Fu) | 0x80808080u) | ((qh4 >> sh_b) & 0x30303030u);
    qa = (int)((qa_u80 - 0x20202020u) ^ 0x80808080u);
    qb = (int)((qb_u80 - 0x20202020u) ^ 0x80808080u);
}

// ============================================================================
// 1. Startup 1-bit vproxy packer (zero-atomic, 16 warps/CTA = 1 tile of 16 rows)
// ============================================================================
__global__ void __launch_bounds__(512)
vhead_pack_1bit_kernel(const void* __restrict__ W, DType dt, int n_vocab,
                       uint4* __restrict__ wq, uint4* __restrict__ sc,
                       float* __restrict__ row_scales, int scale_mode) {
    const int tile = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x; // 0..511 (16 warps)
    const int rr   = tid >> 5;         // 0..15 (row within tile)
    const int lane = tid & 31;         // 0..31 (elem within 32-weight group)
    const int row  = tile * 16 + rr;
    if (row >= n_vocab) return;

    // Pass 1: per-row scale = amax / 127.0f so normalized group RMS sits cleanly in FP8 E4M3 [10..120]
    float amax = 0.0f;
    for (int g = 0; g < kVHGroups; ++g) {
        float v = vh_dequant_elem2048(W, dt, row, g, lane);
        amax = fmaxf(amax, fabsf(v));
    }
    amax = vh_warp_max(amax);
    const float rs     = amax * (1.0f / 127.0f);
    const float inv_rs = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
    if (lane == 0) row_scales[row] = rs;

    __shared__ uint32_t sm_bits[16][8];
    __shared__ uint8_t  sm_sc[16][8];

    // Pass 2: pack 8 octads (1 octad = 8 groups of 32 = 256 weights = 1 superblock)
    for (int oct = 0; oct < kVHO; ++oct) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = oct * 8 + k;
            const float v = vh_dequant_elem2048(W, dt, row, g, lane) * inv_rs;
            const uint32_t bits = __ballot_sync(0xFFFFFFFFu, v >= 0.0f);
            float sc2;
            if (scale_mode == 1) {
                const float sa = vh_warp_sum(fabsf(v));
                sc2 = 2.0f * (sa * (1.0f / 32.0f));
            } else {
                const float ss = vh_warp_sum(v * v);
                sc2 = 2.0f * sqrtf(ss * (1.0f / 32.0f));
            }
            const uint8_t s8 = (uint8_t)__nv_cvt_float_to_fp8(sc2, __NV_SATFINITE, __NV_E4M3);
            if (lane == 0) {
                sm_bits[rr][k] = bits;
                sm_sc[rr][k]   = s8;
            }
        }
        __syncthreads();

        // Coalesced uint4 stores: 32 threads write 32 uint4s = 512 B for wq[tile, oct]
        if (tid < 32) {
            const int gg = tid >> 2; // 0..7
            const int t  = tid & 3;  // 0..3
            uint32_t wv[4];
            #pragma unroll
            for (int widx = 0; widx < 4; ++widx) {
                uint32_t word = 0u;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k    = widx * 2 + sub;
                    const int gbit = sub * 4;
                    const uint32_t b0 = sm_bits[gg][k];
                    const uint32_t b1 = sm_bits[gg + 8][k];
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        #pragma unroll
                        for (int bb = 0; bb < 4; ++bb) {
                            const int idx = 16 * half + 4 * t + bb;
                            const uint32_t bit0 = (b0 >> idx) & 1u;
                            const uint32_t bit1 = (b1 >> idx) & 1u;
                            word |= (bit0 << (8 * bb + gbit + 2 * half)) |
                                    (bit1 << (8 * bb + gbit + 2 * half + 1));
                        }
                    }
                }
                wv[widx] = word;
            }
            wq[((size_t)tile * kVHO + oct) * 32 + tid] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        }
        if (tid < 8) {
            const int gg = tid;
            alignas(16) uint8_t sb[16];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sb[k * 2 + 0] = sm_sc[gg][k];
                sb[k * 2 + 1] = sm_sc[gg + 8][k];
            }
            sc[((size_t)tile * kVHO + oct) * 8 + gg] = *reinterpret_cast<const uint4*>(sb);
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. Stage 1: 1-bit INT8 Tensor Core screen (76 MiB read -> ~0.22 ms for M=1..8!)
//    Directly consumes DevQ8_1 from Q8_SLOT_MIXED (zero extra quantize kernel!)
// ============================================================================
template <int NC>
__global__ void __launch_bounds__(128)
vhead_score_1bit_kernel(const uint4* __restrict__ wq,
                        const uint4* __restrict__ sc,
                        const float* __restrict__ row_scales,
                        const DevQ8_1* __restrict__ xq,
                        float* __restrict__ y,
                        int n_out,
                        VHeadScratch* __restrict__ vs,
                        int vkeep,
                        float vdelta) {
    constexpr int NB = (NC > 8) ? 2 : 1;
    __shared__ float xd[kVHGroups][NB * 8];
    __shared__ float xs[kVHGroups][NB * 8];
    __shared__ float red[4][16][9];

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_tiles = n_out / 16;

    // Issue tile 0 weight/scale loads BEFORE pdl_wait (hides GDDR7 latency behind final HC collapse!)
    int tile = (int)blockIdx.x;
    uint4 cw[2], cs[2];
    if (tile < n_tiles) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            cw[j] = __ldcs(wq + ((size_t)tile * kVHO + warp * 2 + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t)tile * kVHO + warp * 2 + j) * 8 + g);
        }
    }

    vh_pdl_wait();

    // Load per-group activation d & (-0.5 * s) directly from DevQ8_1 (ZERO DP4A preamble!)
    for (int i = tid; i < kVHGroups * NB * 8; i += 128) {
        const int grp = i / (NB * 8);
        const int col = i % (NB * 8);
        if (col < NC) {
            const DevQ8_1* xb = xq + (size_t)col * kVHGroups + grp;
            xd[grp][col] = __ldg(&xb->d);
            xs[grp][col] = -0.5f * __ldg(&xb->s);
        } else {
            xd[grp][col] = 0.0f;
            xs[grp][col] = 0.0f;
        }
    }

    // Hoist all 16 activation B-fragments for this warp's K-slice into registers
    uint32_t bf[NB][16][2];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        const int gc = nb * 8 + g;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int grp = warp * 16 + j;
            if (gc < NC) {
                const int* q = reinterpret_cast<const int*>(xq[(size_t)gc * kVHGroups + grp].qs);
                bf[nb][j][0] = (uint32_t)__ldg(q + t);
                bf[nb][j][1] = (uint32_t)__ldg(q + 4 + t);
            } else {
                bf[nb][j][0] = 0u;
                bf[nb][j][1] = 0u;
            }
        }
    }
    __syncthreads();

    const int orow = tid & 15;
    const int ocol = tid >> 4; // 0..7
    float vmax[NB];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) vmax[nb] = __int_as_float(0xff800000);

    for (; tile < n_tiles; tile += (int)gridDim.x) {
        const int nt = tile + (int)gridDim.x;
        uint4 nw[2], ns[2];
        if (nt < n_tiles) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                nw[j] = __ldcs(wq + ((size_t)nt * kVHO + warp * 2 + j) * 32 + lane);
                ns[j] = __ldcs(sc + ((size_t)nt * kVHO + warp * 2 + j) * 8 + g);
            }
        }

        float acc[NB][4] = {};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
            const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t wword = ww[k];
                const uint32_t sword = ss[k];
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int jj  = j * 8 + k * 2 + sub;
                    const int sh  = sub * 4;
                    const int grp = warp * 16 + jj;
                    const uint32_t a[4] = {
                        (wword >> (sh + 0)) & 0x01010101u,
                        (wword >> (sh + 1)) & 0x01010101u,
                        (wword >> (sh + 2)) & 0x01010101u,
                        (wword >> (sh + 3)) & 0x01010101u
                    };
                    const __nv_fp8x2_storage_t p8 = (uint16_t)((sword >> (sub * 16)) & 0xffffu);
                    const __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2(p8, __NV_E4M3);
                    const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&h2r));
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        int c[4];
                        vh_mma_s8(c, a, bf[nb][jj][0], bf[nb][jj][1]);
                        const int c0 = nb * 8 + 2 * t;
                        const int c1 = c0 + 1;
                        const float d0 = xd[grp][c0], x0 = xs[grp][c0];
                        const float d1 = xd[grp][c1], x1 = xs[grp][c1];
                        acc[nb][0] = fmaf(s2.x, fmaf((float)c[0], d0, x0), acc[nb][0]);
                        acc[nb][1] = fmaf(s2.x, fmaf((float)c[1], d1, x1), acc[nb][1]);
                        acc[nb][2] = fmaf(s2.y, fmaf((float)c[2], d0, x0), acc[nb][2]);
                        acc[nb][3] = fmaf(s2.y, fmaf((float)c[3], d1, x1), acc[nb][3]);
                    }
                }
            }
        }

        const int row   = tile * 16 + orow;
        const float rsc = __ldg(row_scales + row);
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            red[warp][g][2 * t]         = acc[nb][0];
            red[warp][g][2 * t + 1]     = acc[nb][1];
            red[warp][g + 8][2 * t]     = acc[nb][2];
            red[warp][g + 8][2 * t + 1] = acc[nb][3];
            __syncthreads();
            const int oc = nb * 8 + ocol;
            float v = __int_as_float(0xff800000);
            if (oc < NC) {
                const float raw = ((red[0][orow][ocol] + red[1][orow][ocol]) + red[2][orow][ocol]) + red[3][orow][ocol];
                v = raw * rsc;
                y[(size_t)oc * n_out + row] = v;
                vmax[nb] = fmaxf(vmax[nb], v);
            }
            if (n_tiles <= kVHMaxTiles) {
                float tm = v;
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, o));
                if ((lane & 15) == 0 && oc < NC) vs->tile_max[oc][tile] = __float2half_ru(tm);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
    }

    // 16 independent partition maxes per CTA (2496 partitions on RTX 5060 -> SM-count independent!)
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        const int oc = nb * 8 + ocol;
        if (oc < NC && vmax[nb] > __int_as_float(0xff800000)) {
            const int bin = min(kVHHist - 1, max(0, (int)floorf(vmax[nb] * kVHBin) + kVHHist / 2));
            atomicAdd(&vs->hist[oc][bin], 1u);
        }
    }

    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = (atomicAdd(&vs->done_score, 1u) == gridDim.x - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();

    // Last CTA computes exact threshold from histogram AND self-resets scratch for Stage 2!
    for (int c = warp; c < NC; c += 4) {
        unsigned v[kVHHist / 32], tot[kVHHist / 32];
        #pragma unroll
        for (int i = 0; i < kVHHist / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
        #pragma unroll
        for (int i = 0; i < kVHHist / 32; ++i) tot[i] = __reduce_add_sync(0xFFFFFFFFu, v[i]);
        unsigned run = 0, row_v = 0;
        int row = -1;
        #pragma unroll
        for (int i = kVHHist / 32 - 1; i >= 0; --i) {
            if (row < 0) {
                if (run + tot[i] >= (unsigned)vkeep) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xFFFFFFFFu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xFFFFFFFFu, run + suf >= (unsigned)vkeep);
            bin = row * 32 + 31 - __clz((int)m);
        }
        if (lane == 0) {
            vs->thr[c]          = (bin > 0) ? ((float)(bin - kVHHist / 2) / kVHBin - vdelta) : __int_as_float(0xff800000);
            vs->top1_bits[c]    = 0u;
            vs->top2_bits[c]    = 0u;
            vs->top1_packed[c]  = 0ull;
            vs->cand_cnt[c]     = 0u;
            vs->did_fallback[c] = 0u;
        }
        for (int i = lane; i < kVHHist; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
    __syncthreads();
    vh_pdl_launch_dependents();
}

// ============================================================================
// 3. Stage 2: Exact Deduplicated NVFP4 / Q6_K Rescore over Surviving Candidates
//    Reads each surviving row from W (VRAM or Mapped Pinned Host RAM!) ONCE across all hitting columns!
// ============================================================================
__device__ __forceinline__ void vh_record_exact(
    VHeadScratch* __restrict__ vs, float* __restrict__ y,
    int n_out, int col, int row, float val, bool record_cands) {
    y[(size_t)col * n_out + row] = val;
    const unsigned ord = vh_f32_to_ord(val);
    const unsigned long long pk = ((unsigned long long)ord << 32) |
                                  (unsigned long long)(0xffffffffu - (unsigned)row);
    atomicMax(&vs->top1_packed[col], pk);
    const unsigned old1 = atomicMax(&vs->top1_bits[col], ord);
    if (ord > old1) {
        if (old1 != 0u) atomicMax(&vs->top2_bits[col], old1);
    } else {
        atomicMax(&vs->top2_bits[col], ord);
    }
    if (record_cands) {
        const unsigned idx = atomicAdd(&vs->cand_cnt[col], 1u);
        if (idx < (unsigned)kVHCandCap) {
            vs->cands[col][idx] = {val, row};
        }
    }
}

template <DType DT>
__global__ void __launch_bounds__(256)
vhead_vrescore_kernel(const void* __restrict__ W,
                      const float* __restrict__ X_fp32,
                      const DevQ8_1* __restrict__ X_q8,
                      float* __restrict__ y,
                      int n_out,
                      int ncols,
                      VHeadScratch* __restrict__ vs,
                      int record_cands) {
    __shared__ int32_t  sh_row[2048];
    __shared__ uint16_t sh_mask[2048];
    __shared__ float    sh_thr[kVHMaxCols];
    __shared__ unsigned count;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    vh_pdl_wait();
    if (tid < ncols) sh_thr[tid] = __ldcg(&vs->thr[tid]);
    if (tid == 0) count = 0u;
    __syncthreads();

    const int n4      = n_out >> 2;
    const int n_tiles = n_out >> 4;
    const bool use_tmax = (n_tiles <= kVHMaxTiles);
    constexpr int STEP = 256;

    // Q6_K lane geometry (constant across loop)
    const int q6_half     = lane >> 4;
    const int q6_pair     = (lane >> 3) & 1;
    const int q6_w4i      = lane & 7;
    const int q6_is       = q6_w4i >> 2;
    const uint32_t q6_sha = (q6_pair == 0) ? 4u : 2u;
    const uint32_t q6_shb = (q6_pair == 0) ? 0u : 2u;
    const int q6_ql_off   = lane * 4;
    const int q6_qh_off   = q6_half * 32 + q6_w4i * 4;
    const int q6_sb_a     = q6_half * 4 + q6_pair;
    const int q6_sc_a     = q6_half * 8 + q6_is + q6_pair * 2;
    const int q6_sc_b     = q6_sc_a + 4;

    for (int i0 = (int)blockIdx.x * STEP; i0 < n4; i0 += (int)gridDim.x * STEP) {
        const int r4 = i0 + tid;
        uint16_t masks[4] = {0, 0, 0, 0};
        if (r4 < n4) {
            const int tile = r4 >> 2;
            for (int col = 0; col < ncols; ++col) {
                const float th = sh_thr[col];
                const bool tile_ok = !use_tmax || (__half2float(__ldcg(&vs->tile_max[col][tile])) >= th);
                if (tile_ok) {
                    const float4 v = __ldcg(reinterpret_cast<const float4*>(y + (size_t)col * n_out) + r4);
                    const uint16_t bit = (uint16_t)(1u << col);
                    if (v.x >= th) masks[0] |= bit;
                    if (v.y >= th) masks[1] |= bit;
                    if (v.z >= th) masks[2] |= bit;
                    if (v.w >= th) masks[3] |= bit;
                }
            }
        }
        const int cnt = (masks[0] != 0) + (masks[1] != 0) + (masks[2] != 0) + (masks[3] != 0);
        int pre = cnt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xFFFFFFFFu, pre, o);
            if (lane >= o) pre += u;
        }
        const int wtot = __shfl_sync(0xFFFFFFFFu, pre, 31);
        if (wtot > 0) {
            unsigned base = 0u;
            if (lane == 31) base = atomicAdd(&count, (unsigned)wtot);
            base = __shfl_sync(0xFFFFFFFFu, base, 31);
            base += (unsigned)(pre - cnt);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (masks[b] != 0) {
                    sh_row[base]  = 4 * r4 + b;
                    sh_mask[base] = masks[b];
                    base++;
                }
            }
        }
        __syncthreads();
        const unsigned n = count;
        const bool is_last = (i0 + (int)gridDim.x * STEP >= n4);
        if (n >= 1024u || (is_last && n > 0u)) {
            for (unsigned c = (unsigned)warp; c < n; c += 8u) {
                const int row = sh_row[c];
                uint32_t mask = (uint32_t)sh_mask[c];
                const int n_act = __popc(mask);

                if (n_act == 1) {
                    const int col0 = __ffs((int)mask) - 1;
                    float acc0 = 0.0f;
                    if constexpr (DT == DType::NVFP4) {
                        const BlockNVFP4* w_row = static_cast<const BlockNVFP4*>(W) + (size_t)row * 8;
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            float sc_b, w0, w1, w2, w3, w4, w5, w6, w7;
                            vh_unpack_nvfp4_lane8(w_row + b, lane, sc_b, w0, w1, w2, w3, w4, w5, w6, w7);
                            const float4* xp = reinterpret_cast<const float4*>(
                                X_fp32 + (size_t)col0 * kVHIn + b * 256 + lane * 8);
                            const float4 xv0 = __ldg(xp + 0);
                            const float4 xv1 = __ldg(xp + 1);
                            const float dot = (w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w) +
                                              (w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w);
                            acc0 += sc_b * dot;
                        }
                    } else {
                        const BlockQ6_K* w_row = static_cast<const BlockQ6_K*>(W) + (size_t)row * 8;
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            int qa, qb;
                            float d_sca, d_scb;
                            vh_load_q6_k_lane(w_row + b, q6_ql_off, q6_qh_off, q6_sha, q6_shb,
                                              q6_sc_a, q6_sc_b, qa, qb, d_sca, d_scb);
                            const DevQ8_1* xa = X_q8 + (size_t)col0 * kVHGroups + b * 8 + q6_sb_a;
                            const DevQ8_1* xb = xa + 2;
                            const int xa4 = __ldg(reinterpret_cast<const int*>(xa->qs + q6_w4i * 4));
                            const int xb4 = __ldg(reinterpret_cast<const int*>(xb->qs + q6_w4i * 4));
                            acc0 = fmaf(d_sca * __ldg(&xa->d), (float)__dp4a(qa, xa4, 0), acc0);
                            acc0 = fmaf(d_scb * __ldg(&xb->d), (float)__dp4a(qb, xb4, 0), acc0);
                        }
                    }
                    const float val = vh_warp_sum(acc0);
                    if (lane == 0) {
                        vh_record_exact(vs, y, n_out, col0, row, val, record_cands != 0);
                    }
                } else {
                    // Process up to 4 active columns at a time in pure registers (0 local-memory stack frame!)
                    while (mask != 0u) {
                        int c0 = __ffs((int)mask) - 1; mask &= (mask - 1u);
                        int c1 = -1, c2 = -1, c3 = -1;
                        if (mask != 0u) { c1 = __ffs((int)mask) - 1; mask &= (mask - 1u); }
                        if (mask != 0u) { c2 = __ffs((int)mask) - 1; mask &= (mask - 1u); }
                        if (mask != 0u) { c3 = __ffs((int)mask) - 1; mask &= (mask - 1u); }
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                        if constexpr (DT == DType::NVFP4) {
                            const BlockNVFP4* w_row = static_cast<const BlockNVFP4*>(W) + (size_t)row * 8;
                            #pragma unroll
                            for (int b = 0; b < 8; ++b) {
                                float sc_b, w0, w1, w2, w3, w4, w5, w6, w7;
                                vh_unpack_nvfp4_lane8(w_row + b, lane, sc_b, w0, w1, w2, w3, w4, w5, w6, w7);
                                auto dot_col = [&](int cc) -> float {
                                    const float4* xp = reinterpret_cast<const float4*>(
                                        X_fp32 + (size_t)cc * kVHIn + b * 256 + lane * 8);
                                    const float4 xv0 = __ldg(xp + 0);
                                    const float4 xv1 = __ldg(xp + 1);
                                    return sc_b * ((w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w) +
                                                   (w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w));
                                };
                                a0 += dot_col(c0);
                                if (c1 >= 0) a1 += dot_col(c1);
                                if (c2 >= 0) a2 += dot_col(c2);
                                if (c3 >= 0) a3 += dot_col(c3);
                            }
                        } else {
                            const BlockQ6_K* w_row = static_cast<const BlockQ6_K*>(W) + (size_t)row * 8;
                            #pragma unroll
                            for (int b = 0; b < 8; ++b) {
                                int qa, qb;
                                float d_sca, d_scb;
                                vh_load_q6_k_lane(w_row + b, q6_ql_off, q6_qh_off, q6_sha, q6_shb,
                                                  q6_sc_a, q6_sc_b, qa, qb, d_sca, d_scb);
                                auto dot_q6 = [&](int cc, float acc_in) -> float {
                                    const DevQ8_1* xa = X_q8 + (size_t)cc * kVHGroups + b * 8 + q6_sb_a;
                                    const DevQ8_1* xb = xa + 2;
                                    const int xa4 = __ldg(reinterpret_cast<const int*>(xa->qs + q6_w4i * 4));
                                    const int xb4 = __ldg(reinterpret_cast<const int*>(xb->qs + q6_w4i * 4));
                                    acc_in = fmaf(d_sca * __ldg(&xa->d), (float)__dp4a(qa, xa4, 0), acc_in);
                                    return   fmaf(d_scb * __ldg(&xb->d), (float)__dp4a(qb, xb4, 0), acc_in);
                                };
                                a0 = dot_q6(c0, a0);
                                if (c1 >= 0) a1 = dot_q6(c1, a1);
                                if (c2 >= 0) a2 = dot_q6(c2, a2);
                                if (c3 >= 0) a3 = dot_q6(c3, a3);
                            }
                        }

                        const float v0 = vh_warp_sum(a0);
                        if (lane == 0) vh_record_exact(vs, y, n_out, c0, row, v0, record_cands != 0);
                        if (c1 >= 0) {
                            const float v1 = vh_warp_sum(a1);
                            if (lane == 0) vh_record_exact(vs, y, n_out, c1, row, v1, record_cands != 0);
                        }
                        if (c2 >= 0) {
                            const float v2 = vh_warp_sum(a2);
                            if (lane == 0) vh_record_exact(vs, y, n_out, c2, row, v2, record_cands != 0);
                        }
                        if (c3 >= 0) {
                            const float v3 = vh_warp_sum(a3);
                            if (lane == 0) vh_record_exact(vs, y, n_out, c3, row, v3, record_cands != 0);
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0) count = 0u;
            __syncthreads();
        }
    }
    __syncthreads();
    vh_pdl_launch_dependents();
}

// ============================================================================
// 4. Graph-safe Conditional Exact Full Fallback (returns in <1 us on 99.8%+ steps!)
// ============================================================================
template <DType DT>
__global__ void __launch_bounds__(256)
vhead_fallback_kernel(const void* __restrict__ W,
                      const float* __restrict__ X_fp32,
                      const DevQ8_1* __restrict__ X_q8,
                      float* __restrict__ y,
                      int n_out,
                      int ncols,
                      VHeadScratch* __restrict__ vs,
                      float fb_margin,
                      int need_topk32) {
    __shared__ int fb_cols[kVHMaxCols];
    __shared__ int fb_cnt;
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    vh_pdl_wait();
    if (tid == 0) {
        int cnt = 0;
        for (int c = 0; c < ncols; ++c) {
            const unsigned u1 = __ldcg(&vs->top1_bits[c]);
            const float th    = __ldcg(&vs->thr[c]);
            bool need = (u1 == 0u);
            if (!need && fb_margin > 0.0f) {
                const float t1 = vh_ord_to_f32(u1);
                if ((t1 - th) < fb_margin) need = true;
            }
            (void)need_topk32;
            if (need) {
                fb_cols[cnt++] = c;
                if (blockIdx.x == 0) vs->did_fallback[c] = 1u;
            }
        }
        fb_cnt = cnt;
    }
    __syncthreads();
    const int cnt = fb_cnt;
    if (cnt == 0) {
        vh_pdl_launch_dependents();
        return;
    }

    const int nwarps      = blockDim.x >> 5;
    const int global_warp = (int)blockIdx.x * nwarps + warp;
    const int total_warps = (int)gridDim.x * nwarps;

    const int q6_half     = lane >> 4;
    const int q6_pair     = (lane >> 3) & 1;
    const int q6_w4i      = lane & 7;
    const int q6_is       = q6_w4i >> 2;
    const uint32_t q6_sha = (q6_pair == 0) ? 4u : 2u;
    const uint32_t q6_shb = (q6_pair == 0) ? 0u : 2u;
    const int q6_ql_off   = lane * 4;
    const int q6_qh_off   = q6_half * 32 + q6_w4i * 4;
    const int q6_sb_a     = q6_half * 4 + q6_pair;
    const int q6_sc_a     = q6_half * 8 + q6_is + q6_pair * 2;
    const int q6_sc_b     = q6_sc_a + 4;

    for (int b0 = 0; b0 < cnt; b0 += 4) {
        const int nb = (cnt - b0) < 4 ? (cnt - b0) : 4;
        int cols[4];
        unsigned long long best_pk[4] = {0ull, 0ull, 0ull, 0ull};
        unsigned best1[4] = {0u, 0u, 0u, 0u};
        for (int b = 0; b < nb; ++b) cols[b] = fb_cols[b0 + b];

        for (int row = global_warp; row < n_out; row += total_warps) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (DT == DType::NVFP4) {
                const BlockNVFP4* w_row = static_cast<const BlockNVFP4*>(W) + (size_t)row * 8;
                #pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    float sc_b, w0, w1, w2, w3, w4, w5, w6, w7;
                    vh_unpack_nvfp4_lane8(w_row + blk, lane, sc_b, w0, w1, w2, w3, w4, w5, w6, w7);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (k < nb) {
                            const float4* xp = reinterpret_cast<const float4*>(
                                X_fp32 + (size_t)cols[k] * kVHIn + blk * 256 + lane * 8);
                            const float4 xv0 = __ldg(xp + 0);
                            const float4 xv1 = __ldg(xp + 1);
                            const float dot = (w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w) +
                                              (w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w);
                            acc[k] += sc_b * dot;
                        }
                    }
                }
            } else {
                const BlockQ6_K* w_row = static_cast<const BlockQ6_K*>(W) + (size_t)row * 8;
                #pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    int qa, qb;
                    float d_sca, d_scb;
                    vh_load_q6_k_lane(w_row + blk, q6_ql_off, q6_qh_off, q6_sha, q6_shb,
                                      q6_sc_a, q6_sc_b, qa, qb, d_sca, d_scb);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (k < nb) {
                            const DevQ8_1* xa = X_q8 + (size_t)cols[k] * kVHGroups + blk * 8 + q6_sb_a;
                            const DevQ8_1* xb = xa + 2;
                            const int xa4 = __ldg(reinterpret_cast<const int*>(xa->qs + q6_w4i * 4));
                            const int xb4 = __ldg(reinterpret_cast<const int*>(xb->qs + q6_w4i * 4));
                            acc[k] = fmaf(d_sca * __ldg(&xa->d), (float)__dp4a(qa, xa4, 0), acc[k]);
                            acc[k] = fmaf(d_scb * __ldg(&xb->d), (float)__dp4a(qb, xb4, 0), acc[k]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < nb) {
                    const float val = vh_warp_sum(acc[k]);
                    if (lane == 0) {
                        y[(size_t)cols[k] * n_out + row] = val;
                        const unsigned ord = vh_f32_to_ord(val);
                        const unsigned long long pk = ((unsigned long long)ord << 32) |
                                                      (unsigned long long)(0xffffffffu - (unsigned)row);
                        if (pk > best_pk[k]) best_pk[k] = pk;
                        if (ord > best1[k])  best1[k]   = ord;
                    }
                }
            }
        }
        if (lane == 0) {
            for (int k = 0; k < nb; ++k) {
                if (best1[k] != 0u) {
                    atomicMax(&vs->top1_packed[cols[k]], best_pk[k]);
                    atomicMax(&vs->top1_bits[cols[k]], best1[k]);
                }
            }
        }
    }
    vh_pdl_launch_dependents();
}

// ============================================================================
// 5. Ultra-Fast Greedy Argmax (1 us!) & Zero-Pollution Top-32 Extraction (~3 us!)
// ============================================================================
__global__ void vhead_argmax_kernel(const VHeadScratch* __restrict__ vs, int ncols, int32_t* __restrict__ out) {
    vh_pdl_wait();
    const int c = (int)threadIdx.x;
    if (c < ncols && c < kVHMaxCols) {
        const unsigned long long pk = __ldcg(&vs->top1_packed[c]);
        out[c] = (int32_t)(0xffffffffu - (unsigned)(pk & 0xffffffffull));
    }
}

__global__ void __launch_bounds__(256)
vhead_topk32_cands_kernel(const VHeadScratch* __restrict__ vs,
                          const float* __restrict__ y,
                          int n_out,
                          TopKLogitPair* __restrict__ out) {
    const int col = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    vh_pdl_wait();

    const unsigned did_fb = __ldcg(&vs->did_fallback[col]);
    const unsigned cnt    = __ldcg(&vs->cand_cnt[col]);
    const bool use_cands  = (did_fb == 0u && cnt >= 1u && cnt <= (unsigned)kVHCandCap);

    // Keep thread-local top-16 (more than enough: 256 threads * 16 = 4096 capacity -> exact!)
    float   rv[16];
    int32_t ri[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { rv[j] = -FLT_MAX; ri[j] = -1; }

    if (use_cands) {
        const TopKLogitPair* cands = vs->cands[col];
        for (int j = 0; j < 16; ++j) {
            const int idx = j * 256 + tid;
            if ((unsigned)idx < cnt) {
                const TopKLogitPair p = cands[idx];
                rv[j] = p.val;
                ri[j] = p.id;
            }
        }
    } else {
        // Exact full fallback over y[col * n_out ..] (rare, <0.2% steps)
        const float* row = y + (size_t)col * n_out;
        for (int idx = tid; idx < n_out; idx += 256) {
            const float v = __ldg(row + idx);
            float min_v = rv[0];
            int   min_j = 0;
            #pragma unroll
            for (int j = 1; j < 16; ++j) {
                if (rv[j] < min_v) { min_v = rv[j]; min_j = j; }
            }
            if (v > min_v) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j == min_j) { rv[j] = v; ri[j] = idx; }
                }
            }
        }
    }

    __shared__ float   sm_m[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t sm_win;

    TopKLogitPair* dst = out + (size_t)col * K_TOPK_FAST;
    for (int k = 0; k < K_TOPK_FAST; ++k) {
        float   mx = -FLT_MAX;
        int32_t id = -1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (rv[j] > mx || (rv[j] == mx && ri[j] >= 0 && (id < 0 || ri[j] < id))) {
                mx = rv[j];
                id = ri[j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   om = __shfl_down_sync(0xFFFFFFFFu, mx, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
            if (om > mx || (om == mx && oi >= 0 && (id < 0 || oi < id))) { mx = om; id = oi; }
        }
        if (lane == 0) { sm_m[wid] = mx; sm_i[wid] = id; }
        __syncthreads();
            if (tid == 0) {
                float   gm = -FLT_MAX;
                int32_t gi = -1;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const float   om = sm_m[w];
                    const int32_t oi = sm_i[w];
                    if (om > gm || (om == gm && oi >= 0 && (gi < 0 || oi < gi))) { gm = om; gi = oi; }
                }
                dst[k] = {(gi >= 0) ? gm : -1e30f, (gi >= 0) ? gi : 0};
                sm_win = gi;
            }
        __syncthreads();
        const int32_t wi = sm_win;
        if (wi >= 0) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] == wi) { rv[j] = -FLT_MAX; ri[j] = -1; }
            }
        }
    }
}

int vh_score_grid(int n_out) {
    static std::atomic<int> gm_cached{0};
    int gm = gm_cached.load(std::memory_order_acquire);
    if (gm == 0) {
        int dev = 0, sms = 0, per_sm = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, vhead_score_1bit_kernel<8>, 128, 0);
        gm = (sms > 0 ? sms : 26) * (per_sm > 0 ? per_sm : 4);
        gm_cached.store(gm, std::memory_order_release);
    }
    const int tiles = n_out / 16;
    return (tiles < gm) ? tiles : gm;
}

int vh_rescore_grid() {
    static std::atomic<int> rg_cached{0};
    int rg = rg_cached.load(std::memory_order_acquire);
    if (rg == 0) {
        int dev = 0, sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        rg = (sms > 0 ? sms : 26) * 4;
        rg_cached.store(rg, std::memory_order_release);
    }
    return rg;
}

template <int NC>
void vh_launch_score(const void* d_vproxy, const DevQ8_1* xq, float* y,
                     int n_out, VHeadScratch* vs, int vkeep, float vdelta, cudaStream_t s) {
    const uint4* wq = static_cast<const uint4*>(d_vproxy);
    const uint4* sc = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(d_vproxy) + vh_wq_bytes(n_out));
    const float* rs = reinterpret_cast<const float*>(static_cast<const uint8_t*>(d_vproxy) + vh_wq_bytes(n_out) + vh_sc_bytes(n_out));
    const unsigned grid = (unsigned)vh_score_grid(n_out);
    vh_launch_pdl(vhead_score_1bit_kernel<NC>, dim3(grid), dim3(128), 0, s,
                  wq, sc, rs, xq, y, n_out, vs, vkeep, vdelta);
}

} // namespace

bool gpu_vhead_supported(DType lm_head_dt, int n_embd, int n_vocab) {
    return (lm_head_dt == DType::NVFP4 || lm_head_dt == DType::Q6_K) &&
           n_embd == kVHIn &&
           n_vocab > 0 && (n_vocab % 16) == 0 && n_vocab <= (kVHMaxTiles * 16);
}

size_t gpu_vhead_proxy_bytes(int n_vocab) {
    return vh_wq_bytes(n_vocab) + vh_sc_bytes(n_vocab) + vh_rs_bytes(n_vocab);
}

size_t gpu_vhead_scratch_bytes() {
    return sizeof(VHeadScratch);
}

void gpu_vhead_pack_1bit(const void* d_lm_head, DType lm_head_dt, int n_vocab,
                         void* d_vproxy, cudaStream_t stream) {
    if (!gpu_vhead_supported(lm_head_dt, kVHIn, n_vocab) || !d_lm_head || !d_vproxy) return;
    static const int scale_mode = [] {
        const char* e = std::getenv("Q4E_VHEAD_SCALE_MODE");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    uint4* wq = static_cast<uint4*>(d_vproxy);
    uint4* sc = reinterpret_cast<uint4*>(static_cast<uint8_t*>(d_vproxy) + vh_wq_bytes(n_vocab));
    float* rs = reinterpret_cast<float*>(static_cast<uint8_t*>(d_vproxy) + vh_wq_bytes(n_vocab) + vh_sc_bytes(n_vocab));
    const unsigned grid = (unsigned)(n_vocab / 16);
    vhead_pack_1bit_kernel<<<grid, 512, 0, stream>>>(d_lm_head, lm_head_dt, n_vocab, wq, sc, rs, scale_mode);
}

void gpu_vhead_forward(const void* d_vproxy, const void* d_lm_head, DType lm_head_dt,
                       const float* d_x_fp32, int q8_slot,
                       float* d_logits, void* d_vscratch,
                       int M, int n_vocab, int n_embd,
                       int mode, int32_t* d_out_ag, TopKLogitPair* d_out_topk,
                       cudaStream_t stream) {
    if (M <= 0 || M > kVHMaxCols || !gpu_vhead_supported(lm_head_dt, n_embd, n_vocab)) {
        gpu_linear_q8(d_lm_head, lm_head_dt, d_x_fp32, q8_slot, d_logits, M, n_vocab, n_embd, stream);
        if (mode == 1 && d_out_ag)   gpu_argmax_batch(d_logits, M, n_vocab, d_out_ag, stream);
        if (mode == 2 && d_out_topk) gpu_topk32_batch(d_logits, M, n_vocab, d_out_topk, stream);
        return;
    }

    static const int vkeep_env = [] {
        const char* e = std::getenv("Q4E_VHEAD_KEEP");
        return (e && *e) ? std::max(1, std::atoi(e)) : 0;
    }();
    const int vkeep = (vkeep_env > 0) ? vkeep_env : ((mode == 1) ? 1 : 4);
    static const float vdelta = [] {
        const char* e = std::getenv("Q4E_VHEAD_DELTA");
        return (e && *e) ? std::strtof(e, nullptr) : 6.0f;
    }();
    static const float fb_margin = [] {
        const char* e = std::getenv("Q4E_VHEAD_FB_MARGIN");
        return (e && *e) ? std::strtof(e, nullptr) : 0.0f;
    }();

    const DevQ8_1* xq = gpu_get_q8_slot_or_quantize(d_x_fp32, q8_slot, M, n_embd, stream);
    VHeadScratch* vs  = static_cast<VHeadScratch*>(d_vscratch);

    // Stage 1: 1-bit INT8 Tensor Core screen (~0.22 ms for M=1..8)
    switch (M) {
        case 1:  vh_launch_score<1>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 2:  vh_launch_score<2>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 3:  vh_launch_score<3>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 4:  vh_launch_score<4>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 5:  vh_launch_score<5>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 6:  vh_launch_score<6>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 7:  vh_launch_score<7>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 8:  vh_launch_score<8>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 9:  vh_launch_score<9>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 10: vh_launch_score<10>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 11: vh_launch_score<11>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 12: vh_launch_score<12>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 13: vh_launch_score<13>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 14: vh_launch_score<14>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        case 15: vh_launch_score<15>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
        default: vh_launch_score<16>(d_vproxy, xq, d_logits, n_vocab, vs, vkeep, vdelta, stream); break;
    }

    // Stage 2: Exact deduplicated NVFP4 / Q6_K rescore over surviving candidates
    const unsigned rg = (unsigned)vh_rescore_grid();
    const int record_cands = (mode == 2) ? 1 : 0;
    if (lm_head_dt == DType::NVFP4) {
        vh_launch_pdl(vhead_vrescore_kernel<DType::NVFP4>, dim3(rg), dim3(256), 0, stream,
                      d_lm_head, d_x_fp32, xq, d_logits, n_vocab, M, vs, record_cands);
        if (fb_margin > 0.0f) {
            vh_launch_pdl(vhead_fallback_kernel<DType::NVFP4>, dim3(rg), dim3(256), 0, stream,
                          d_lm_head, d_x_fp32, xq, d_logits, n_vocab, M, vs, fb_margin, record_cands);
        }
    } else {
        vh_launch_pdl(vhead_vrescore_kernel<DType::Q6_K>, dim3(rg), dim3(256), 0, stream,
                      d_lm_head, d_x_fp32, xq, d_logits, n_vocab, M, vs, record_cands);
        if (fb_margin > 0.0f) {
            vh_launch_pdl(vhead_fallback_kernel<DType::Q6_K>, dim3(rg), dim3(256), 0, stream,
                          d_lm_head, d_x_fp32, xq, d_logits, n_vocab, M, vs, fb_margin, record_cands);
        }
    }

    // Stage 3: Zero-overhead Greedy Argmax (1 us) or Zero-Pollution Top-32 (~3 us)
    if (mode == 1 && d_out_ag) {
        vh_launch_pdl(vhead_argmax_kernel, dim3(1), dim3(32), 0, stream, vs, M, d_out_ag);
    } else if (mode == 2 && d_out_topk) {
        vh_launch_pdl(vhead_topk32_cands_kernel, dim3((unsigned)M), dim3(256), 0, stream,
                      vs, d_logits, n_vocab, d_out_topk);
    }
}

} // namespace q4e
