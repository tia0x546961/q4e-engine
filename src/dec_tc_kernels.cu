#include "q4e/cuda_kernels.cuh"

#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace q4e {

namespace {

__device__ __forceinline__ void dtc_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
#endif
}

__device__ __forceinline__ void dtc_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <typename Kernel, typename... Args>
inline void dtc_launch_pdl(Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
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

__device__ __forceinline__ float dtc_fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(uint16_t));
    return __half2float(hh);
}

__device__ __forceinline__ void dtc_mma_m16n8k32_s8(
    int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void dtc_mma_m16n8k16_s8(
    int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

__device__ __forceinline__ uint32_t dtc_ld_u32_2b(const uint8_t* p, bool aligned4) {
    if (aligned4) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(p16) | ((uint32_t)__ldg(p16 + 1) << 16);
}

__device__ __forceinline__ void dtc_get_scale_min_k4(
    int j, uint32_t s0, uint32_t s1, uint32_t s2, float& sc_f, float& mn_f) {
    uint8_t sc, mn;
    if (j < 4) {
        sc = (uint8_t)((s0 >> (j * 8)) & 63u);
        mn = (uint8_t)((s1 >> (j * 8)) & 63u);
    } else {
        int jj = j - 4;
        uint8_t q8 = (uint8_t)((s2 >> (jj * 8)) & 0xFFu);
        uint8_t d4 = (uint8_t)((s0 >> (jj * 8)) & 0xFFu);
        uint8_t m4 = (uint8_t)((s1 >> (jj * 8)) & 0xFFu);
        sc = (uint8_t)((q8 & 0x0Fu) | ((d4 >> 6) << 4));
        mn = (uint8_t)((q8 >> 4)    | ((m4 >> 6) << 4));
    }
    sc_f = (float)sc;
    mn_f = (float)mn;
}

// ============================================================================
// 1. Blackwell INT8 Tensor Core Q6_K Decode Kernel (M = 2..16, m16n8k16)
//    SPLIT_K = true : 4 warps split K over 16 rows/CTA (nb >= 4: attn_q/k/v, ssm_out, attn_o, hc_down, shexp_g/u)
//    SPLIT_K = false: 4 warps = 64 rows/CTA, 0 SMEM reduction, 0 __syncthreads() (nb <= 2: hc_up 8192x256, shexp_down 2048x512!)
// ============================================================================
template <bool ACCUM, int NB, bool SPLIT_K>
__global__ void __launch_bounds__(128)
dec_tc_q6_k_kernel(const BlockQ6_K* __restrict__ W,
                   const DevQ8_1* __restrict__ X,
                   float* __restrict__ Y,
                   int M, int N, int K, float scale) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const int nb   = K >> 8;    // number of 256-elem Q6_K superblocks
    const int x_row_stride = nb * 8;

    const int r_base = SPLIT_K ? ((int)blockIdx.x * 16) : ((int)blockIdx.x * 64 + warp * 16);
    if (r_base >= N) return;

    const int row0 = r_base + g;
    const int row1 = r_base + g + 8;
    const bool ok0 = (row0 < N);
    const bool ok1 = (row1 < N);
    const BlockQ6_K* w_row0 = W + (size_t)(ok0 ? row0 : (N - 1)) * nb;
    const BlockQ6_K* w_row1 = W + (size_t)(ok1 ? row1 : (N - 1)) * nb;

    dtc_pdl_wait();

    float acc[NB][4] = {};

    const int b_start = SPLIT_K ? warp : 0;
    const int b_step  = SPLIT_K ? 4 : 1;

    for (int b = b_start; b < nb; b += b_step) {
        const BlockQ6_K* blk0 = w_row0 + b;
        const BlockQ6_K* blk1 = w_row1 + b;
        const bool al0 = (((uintptr_t)blk0 & 3u) == 0u);
        const bool al1 = (((uintptr_t)blk1 & 3u) == 0u);
        const float d0 = ok0 ? dtc_fp16_to_f32(__ldg(&blk0->d)) : 0.0f;
        const float d1 = ok1 ? dtc_fp16_to_f32(__ldg(&blk1->d)) : 0.0f;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql0 = blk0->ql + h * 64;
            const uint8_t* ql1 = blk1->ql + h * 64;
            const uint8_t* qh0 = blk0->qh + h * 32;
            const uint8_t* qh1 = blk1->qh + h * 32;
            const uint8_t* sc0 = reinterpret_cast<const uint8_t*>(blk0->scales + h * 8);
            const uint8_t* sc1 = reinterpret_cast<const uint8_t*>(blk1->scales + h * 8);

            // Load ALL 128 weights & 8 scales for half `h` of row0 & row1 ONCE!
            const uint32_t l0_00 = dtc_ld_u32_2b(ql0 +  0 + 4 * t, al0);
            const uint32_t l0_01 = dtc_ld_u32_2b(ql0 + 16 + 4 * t, al0);
            const uint32_t l0_10 = dtc_ld_u32_2b(ql0 + 32 + 4 * t, al0);
            const uint32_t l0_11 = dtc_ld_u32_2b(ql0 + 48 + 4 * t, al0);
            const uint32_t h0_0  = dtc_ld_u32_2b(qh0 +  0 + 4 * t, al0);
            const uint32_t h0_1  = dtc_ld_u32_2b(qh0 + 16 + 4 * t, al0);
            const uint32_t s0_w0 = dtc_ld_u32_2b(sc0 + 0, al0);
            const uint32_t s0_w1 = dtc_ld_u32_2b(sc0 + 4, al0);

            const uint32_t l1_00 = dtc_ld_u32_2b(ql1 +  0 + 4 * t, al1);
            const uint32_t l1_01 = dtc_ld_u32_2b(ql1 + 16 + 4 * t, al1);
            const uint32_t l1_10 = dtc_ld_u32_2b(ql1 + 32 + 4 * t, al1);
            const uint32_t l1_11 = dtc_ld_u32_2b(ql1 + 48 + 4 * t, al1);
            const uint32_t h1_0  = dtc_ld_u32_2b(qh1 +  0 + 4 * t, al1);
            const uint32_t h1_1  = dtc_ld_u32_2b(qh1 + 16 + 4 * t, al1);
            const uint32_t s1_w0 = dtc_ld_u32_2b(sc1 + 0, al1);
            const uint32_t s1_w1 = dtc_ld_u32_2b(sc1 + 4, al1);

            #pragma unroll
            for (int qtr = 0; qtr < 4; ++qtr) {
                const uint32_t ql0_lo = (qtr & 1) ? l0_10 : l0_00;
                const uint32_t ql0_hi = (qtr & 1) ? l0_11 : l0_01;
                const uint32_t ql1_lo = (qtr & 1) ? l1_10 : l1_00;
                const uint32_t ql1_hi = (qtr & 1) ? l1_11 : l1_01;
                const int nib_sh = (qtr < 2) ? 0 : 4;
                const int qh_sh  = qtr * 2;

                const uint32_t u0_lo = ((ql0_lo >> nib_sh) & 0x0F0F0F0Fu) | (((h0_0 >> qh_sh) & 0x03030303u) << 4);
                const uint32_t u0_hi = ((ql0_hi >> nib_sh) & 0x0F0F0F0Fu) | (((h0_1 >> qh_sh) & 0x03030303u) << 4);
                const uint32_t u1_lo = ((ql1_lo >> nib_sh) & 0x0F0F0F0Fu) | (((h1_0 >> qh_sh) & 0x03030303u) << 4);
                const uint32_t u1_hi = ((ql1_hi >> nib_sh) & 0x0F0F0F0Fu) | (((h1_1 >> qh_sh) & 0x03030303u) << 4);

                const uint32_t a0_lo = ((u0_lo | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                const uint32_t a1_lo = ((u1_lo | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                const uint32_t a0_hi = ((u0_hi | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                const uint32_t a1_hi = ((u1_hi | 0x80808080u) - 0x20202020u) ^ 0x80808080u;

                const uint32_t sw0 = (qtr < 2) ? s0_w0 : s0_w1;
                const uint32_t sw1 = (qtr < 2) ? s1_w0 : s1_w1;
                const int sc_sh = (qtr & 1) * 16;
                const float f0_lo = d0 * (float)(int8_t)((sw0 >> (sc_sh + 0)) & 0xFFu);
                const float f0_hi = d0 * (float)(int8_t)((sw0 >> (sc_sh + 8)) & 0xFFu);
                const float f1_lo = d1 * (float)(int8_t)((sw1 >> (sc_sh + 0)) & 0xFFu);
                const float f1_hi = d1 * (float)(int8_t)((sw1 >> (sc_sh + 8)) & 0xFFu);

                const int grp = b * 8 + h * 4 + qtr;

                #pragma unroll
                for (int nb_i = 0; nb_i < NB; ++nb_i) {
                    const int col_b = nb_i * 8 + g;
                    uint32_t b_lo = 0u, b_hi = 0u;
                    if (col_b < M) {
                        const int* xqs = reinterpret_cast<const int*>(X[(size_t)col_b * x_row_stride + grp].qs);
                        b_lo = (uint32_t)xqs[t];
                        b_hi = (uint32_t)xqs[4 + t];
                    }
                    int c_lo[4], c_hi[4];
                    dtc_mma_m16n8k16_s8(c_lo, a0_lo, a1_lo, b_lo);
                    dtc_mma_m16n8k16_s8(c_hi, a0_hi, a1_hi, b_hi);

                    const int col0 = nb_i * 8 + 2 * t;
                    const int col1 = col0 + 1;
                    const float xd0 = (col0 < M) ? X[(size_t)col0 * x_row_stride + grp].d : 0.0f;
                    const float xd1 = (col1 < M) ? X[(size_t)col1 * x_row_stride + grp].d : 0.0f;

                    acc[nb_i][0] = fmaf(xd0, fmaf(f0_lo, (float)c_lo[0], f0_hi * (float)c_hi[0]), acc[nb_i][0]);
                    acc[nb_i][1] = fmaf(xd1, fmaf(f0_lo, (float)c_lo[1], f0_hi * (float)c_hi[1]), acc[nb_i][1]);
                    acc[nb_i][2] = fmaf(xd0, fmaf(f1_lo, (float)c_lo[2], f1_hi * (float)c_hi[2]), acc[nb_i][2]);
                    acc[nb_i][3] = fmaf(xd1, fmaf(f1_lo, (float)c_lo[3], f1_hi * (float)c_hi[3]), acc[nb_i][3]);
                }
            }
        }
    }

    if constexpr (SPLIT_K) {
        __shared__ float red[4][16][9];
        const int orow = tid & 15;
        const int ocol = tid >> 4; // 0..7
        const int out_row = r_base + orow;
        #pragma unroll
        for (int nb_i = 0; nb_i < NB; ++nb_i) {
            red[warp][g][2 * t]         = acc[nb_i][0];
            red[warp][g][2 * t + 1]     = acc[nb_i][1];
            red[warp][g + 8][2 * t]     = acc[nb_i][2];
            red[warp][g + 8][2 * t + 1] = acc[nb_i][3];
            __syncthreads();
            const int oc = nb_i * 8 + ocol;
            if (oc < M && out_row < N) {
                const float v = ((red[0][orow][ocol] + red[1][orow][ocol]) + red[2][orow][ocol]) + red[3][orow][ocol];
                if constexpr (ACCUM) Y[(size_t)oc * N + out_row] += scale * v;
                else                 Y[(size_t)oc * N + out_row]  = v;
            }
            if constexpr (NB > 1) __syncthreads();
        }
    } else {
        #pragma unroll
        for (int nb_i = 0; nb_i < NB; ++nb_i) {
            const int c0 = nb_i * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (ok0) {
                if (c0 < M) {
                    if constexpr (ACCUM) Y[(size_t)c0 * N + row0] += scale * acc[nb_i][0];
                    else                 Y[(size_t)c0 * N + row0]  = acc[nb_i][0];
                }
                if (c1 < M) {
                    if constexpr (ACCUM) Y[(size_t)c1 * N + row0] += scale * acc[nb_i][1];
                    else                 Y[(size_t)c1 * N + row0]  = acc[nb_i][1];
                }
            }
            if (ok1) {
                if (c0 < M) {
                    if constexpr (ACCUM) Y[(size_t)c0 * N + row1] += scale * acc[nb_i][2];
                    else                 Y[(size_t)c0 * N + row1]  = acc[nb_i][2];
                }
                if (c1 < M) {
                    if constexpr (ACCUM) Y[(size_t)c1 * N + row1] += scale * acc[nb_i][3];
                    else                 Y[(size_t)c1 * N + row1]  = acc[nb_i][3];
                }
            }
        }
    }
    __syncthreads();
    dtc_pdl_launch_dependents();
}

// ============================================================================
// 2. Blackwell INT8 Tensor Core Q5_K Decode Kernel (M = 2..16, m16n8k32)
//    Targets attn_qkv_gate (12288x2048 x 30 SSM layers!) with 100% 16B-aligned uint4 loads!
// ============================================================================
template <bool ACCUM, int NB, bool SPLIT_K>
__global__ void __launch_bounds__(128)
dec_tc_q5_k_kernel(const BlockQ5_K* __restrict__ W,
                   const DevQ8_1* __restrict__ X,
                   float* __restrict__ Y,
                   int M, int N, int K, float scale) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nb   = K >> 8;
    const int x_row_stride = nb * 8;

    const int r_base = SPLIT_K ? ((int)blockIdx.x * 16) : ((int)blockIdx.x * 64 + warp * 16);
    if (r_base >= N) return;

    const int row0 = r_base + g;
    const int row1 = r_base + g + 8;
    const bool ok0 = (row0 < N);
    const bool ok1 = (row1 < N);
    const BlockQ5_K* w_row0 = W + (size_t)(ok0 ? row0 : (N - 1)) * nb;
    const BlockQ5_K* w_row1 = W + (size_t)(ok1 ? row1 : (N - 1)) * nb;

    dtc_pdl_wait();

    float acc[NB][4] = {};
    const int b_start = SPLIT_K ? warp : 0;
    const int b_step  = SPLIT_K ? 4 : 1;

    for (int b = b_start; b < nb; b += b_step) {
        const BlockQ5_K* blk0 = w_row0 + b;
        const BlockQ5_K* blk1 = w_row1 + b;
        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        const float d0   = ok0 ? dtc_fp16_to_f32((uint16_t)(hdr0.x & 0xFFFFu)) : 0.0f;
        const float dm0  = ok0 ? dtc_fp16_to_f32((uint16_t)(hdr0.x >> 16))     : 0.0f;
        const float d1   = ok1 ? dtc_fp16_to_f32((uint16_t)(hdr1.x & 0xFFFFu)) : 0.0f;
        const float dm1  = ok1 ? dtc_fp16_to_f32((uint16_t)(hdr1.x >> 16))     : 0.0f;

        const uint32_t qh0_lo = __ldg(reinterpret_cast<const uint32_t*>(blk0->qh) + t);
        const uint32_t qh0_hi = __ldg(reinterpret_cast<const uint32_t*>(blk0->qh) + 4 + t);
        const uint32_t qh1_lo = __ldg(reinterpret_cast<const uint32_t*>(blk1->qh) + t);
        const uint32_t qh1_hi = __ldg(reinterpret_cast<const uint32_t*>(blk1->qh) + 4 + t);

        #pragma unroll
        for (int sbg = 0; sbg < 4; ++sbg) {
            const uint32_t* qs0_p = reinterpret_cast<const uint32_t*>(blk0->qs + sbg * 32);
            const uint32_t* qs1_p = reinterpret_cast<const uint32_t*>(blk1->qs + sbg * 32);
            const uint32_t q0_lo = __ldg(qs0_p + t);
            const uint32_t q0_hi = __ldg(qs0_p + 4 + t);
            const uint32_t q1_lo = __ldg(qs1_p + t);
            const uint32_t q1_hi = __ldg(qs1_p + 4 + t);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int j = sbg * 2 + sub;
                const int nib_sh = sub * 4;
                const uint32_t a0 = ((q0_lo >> nib_sh) & 0x0F0F0F0Fu) | (((qh0_lo >> j) & 0x01010101u) << 4);
                const uint32_t a1 = ((q1_lo >> nib_sh) & 0x0F0F0F0Fu) | (((qh1_lo >> j) & 0x01010101u) << 4);
                const uint32_t a2 = ((q0_hi >> nib_sh) & 0x0F0F0F0Fu) | (((qh0_hi >> j) & 0x01010101u) << 4);
                const uint32_t a3 = ((q1_hi >> nib_sh) & 0x0F0F0F0Fu) | (((qh1_hi >> j) & 0x01010101u) << 4);

                float sc0, mn0, sc1, mn1;
                dtc_get_scale_min_k4(j, hdr0.y, hdr0.z, hdr0.w, sc0, mn0);
                dtc_get_scale_min_k4(j, hdr1.y, hdr1.z, hdr1.w, sc1, mn1);
                const float f0 = d0 * sc0, m0 = dm0 * mn0;
                const float f1 = d1 * sc1, m1 = dm1 * mn1;
                const int grp = b * 8 + j;

                #pragma unroll
                for (int nb_i = 0; nb_i < NB; ++nb_i) {
                    const int col_b = nb_i * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (col_b < M) {
                        const int* xqs = reinterpret_cast<const int*>(X[(size_t)col_b * x_row_stride + grp].qs);
                        b0 = (uint32_t)xqs[t];
                        b1 = (uint32_t)xqs[4 + t];
                    }
                    int c[4];
                    dtc_mma_m16n8k32_s8(c, a0, a1, a2, a3, b0, b1);

                    const int col0 = nb_i * 8 + 2 * t;
                    const int col1 = col0 + 1;
                    float xd0 = 0.0f, xs0 = 0.0f, xd1 = 0.0f, xs1 = 0.0f;
                    if (col0 < M) {
                        const float2 ds = *reinterpret_cast<const float2*>(&X[(size_t)col0 * x_row_stride + grp].d);
                        xd0 = ds.x; xs0 = ds.y;
                    }
                    if (col1 < M) {
                        const float2 ds = *reinterpret_cast<const float2*>(&X[(size_t)col1 * x_row_stride + grp].d);
                        xd1 = ds.x; xs1 = ds.y;
                    }
                    acc[nb_i][0] = fmaf(f0 * xd0, (float)c[0], fmaf(-m0, xs0, acc[nb_i][0]));
                    acc[nb_i][1] = fmaf(f0 * xd1, (float)c[1], fmaf(-m0, xs1, acc[nb_i][1]));
                    acc[nb_i][2] = fmaf(f1 * xd0, (float)c[2], fmaf(-m1, xs0, acc[nb_i][2]));
                    acc[nb_i][3] = fmaf(f1 * xd1, (float)c[3], fmaf(-m1, xs1, acc[nb_i][3]));
                }
            }
        }
    }

    if constexpr (SPLIT_K) {
        __shared__ float red[4][16][9];
        const int orow = tid & 15;
        const int ocol = tid >> 4;
        const int out_row = r_base + orow;
        #pragma unroll
        for (int nb_i = 0; nb_i < NB; ++nb_i) {
            red[warp][g][2 * t]         = acc[nb_i][0];
            red[warp][g][2 * t + 1]     = acc[nb_i][1];
            red[warp][g + 8][2 * t]     = acc[nb_i][2];
            red[warp][g + 8][2 * t + 1] = acc[nb_i][3];
            __syncthreads();
            const int oc = nb_i * 8 + ocol;
            if (oc < M && out_row < N) {
                const float v = ((red[0][orow][ocol] + red[1][orow][ocol]) + red[2][orow][ocol]) + red[3][orow][ocol];
                if constexpr (ACCUM) Y[(size_t)oc * N + out_row] += scale * v;
                else                 Y[(size_t)oc * N + out_row]  = v;
            }
            if constexpr (NB > 1) __syncthreads();
        }
    } else {
        #pragma unroll
        for (int nb_i = 0; nb_i < NB; ++nb_i) {
            const int c0 = nb_i * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (ok0) {
                if (c0 < M) {
                    if constexpr (ACCUM) Y[(size_t)c0 * N + row0] += scale * acc[nb_i][0];
                    else                 Y[(size_t)c0 * N + row0]  = acc[nb_i][0];
                }
                if (c1 < M) {
                    if constexpr (ACCUM) Y[(size_t)c1 * N + row0] += scale * acc[nb_i][1];
                    else                 Y[(size_t)c1 * N + row0]  = acc[nb_i][1];
                }
            }
            if (ok1) {
                if (c0 < M) {
                    if constexpr (ACCUM) Y[(size_t)c0 * N + row1] += scale * acc[nb_i][2];
                    else                 Y[(size_t)c0 * N + row1]  = acc[nb_i][2];
                }
                if (c1 < M) {
                    if constexpr (ACCUM) Y[(size_t)c1 * N + row1] += scale * acc[nb_i][3];
                    else                 Y[(size_t)c1 * N + row1]  = acc[nb_i][3];
                }
            }
        }
    }
    __syncthreads();
    dtc_pdl_launch_dependents();
}

// ============================================================================
// 3. Blackwell INT8 Tensor Core Q8_0 Decode Kernel (M = 2..16, m16n8k32)
// ============================================================================
template <bool ACCUM, int NB>
__global__ void __launch_bounds__(128)
dec_tc_q8_0_kernel(const BlockQ8_0* __restrict__ W,
                   const DevQ8_1* __restrict__ X,
                   float* __restrict__ Y,
                   int M, int N, int K, float scale) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nb32 = K >> 5;

    const int r_base = (int)blockIdx.x * 16;
    if (r_base >= N) return;

    const int row0 = r_base + g;
    const int row1 = r_base + g + 8;
    const bool ok0 = (row0 < N);
    const bool ok1 = (row1 < N);
    const BlockQ8_0* w_row0 = W + (size_t)(ok0 ? row0 : (N - 1)) * nb32;
    const BlockQ8_0* w_row1 = W + (size_t)(ok1 ? row1 : (N - 1)) * nb32;

    dtc_pdl_wait();

    float acc[NB][4] = {};
    for (int b = warp; b < nb32; b += 4) {
        const BlockQ8_0* blk0 = w_row0 + b;
        const BlockQ8_0* blk1 = w_row1 + b;
        const bool al0 = (((uintptr_t)blk0->qs & 3u) == 0u);
        const bool al1 = (((uintptr_t)blk1->qs & 3u) == 0u);
        const float d0 = ok0 ? dtc_fp16_to_f32(__ldg(&blk0->d)) : 0.0f;
        const float d1 = ok1 ? dtc_fp16_to_f32(__ldg(&blk1->d)) : 0.0f;

        const uint32_t a0 = dtc_ld_u32_2b(reinterpret_cast<const uint8_t*>(blk0->qs) + 4 * t, al0);
        const uint32_t a2 = dtc_ld_u32_2b(reinterpret_cast<const uint8_t*>(blk0->qs) + 16 + 4 * t, al0);
        const uint32_t a1 = dtc_ld_u32_2b(reinterpret_cast<const uint8_t*>(blk1->qs) + 4 * t, al1);
        const uint32_t a3 = dtc_ld_u32_2b(reinterpret_cast<const uint8_t*>(blk1->qs) + 16 + 4 * t, al1);

        #pragma unroll
        for (int nb_i = 0; nb_i < NB; ++nb_i) {
            const int col_b = nb_i * 8 + g;
            uint32_t b0 = 0u, b1 = 0u;
            if (col_b < M) {
                const int* xqs = reinterpret_cast<const int*>(X[(size_t)col_b * nb32 + b].qs);
                b0 = (uint32_t)xqs[t];
                b1 = (uint32_t)xqs[4 + t];
            }
            int c[4];
            dtc_mma_m16n8k32_s8(c, a0, a1, a2, a3, b0, b1);

            const int col0 = nb_i * 8 + 2 * t;
            const int col1 = col0 + 1;
            const float xd0 = (col0 < M) ? X[(size_t)col0 * nb32 + b].d : 0.0f;
            const float xd1 = (col1 < M) ? X[(size_t)col1 * nb32 + b].d : 0.0f;
            acc[nb_i][0] = fmaf(d0 * xd0, (float)c[0], acc[nb_i][0]);
            acc[nb_i][1] = fmaf(d0 * xd1, (float)c[1], acc[nb_i][1]);
            acc[nb_i][2] = fmaf(d1 * xd0, (float)c[2], acc[nb_i][2]);
            acc[nb_i][3] = fmaf(d1 * xd1, (float)c[3], acc[nb_i][3]);
        }
    }

    __shared__ float red[4][16][9];
    const int orow = tid & 15;
    const int ocol = tid >> 4;
    const int out_row = r_base + orow;
    #pragma unroll
    for (int nb_i = 0; nb_i < NB; ++nb_i) {
        red[warp][g][2 * t]         = acc[nb_i][0];
        red[warp][g][2 * t + 1]     = acc[nb_i][1];
        red[warp][g + 8][2 * t]     = acc[nb_i][2];
        red[warp][g + 8][2 * t + 1] = acc[nb_i][3];
        __syncthreads();
        const int oc = nb_i * 8 + ocol;
        if (oc < M && out_row < N) {
            const float v = ((red[0][orow][ocol] + red[1][orow][ocol]) + red[2][orow][ocol]) + red[3][orow][ocol];
            if constexpr (ACCUM) Y[(size_t)oc * N + out_row] += scale * v;
            else                 Y[(size_t)oc * N + out_row]  = v;
        }
        if constexpr (NB > 1) __syncthreads();
    }
    __syncthreads();
    dtc_pdl_launch_dependents();
}

// ============================================================================
// 4. Stage 4: Blackwell sm_120a Native NVFP4 FP16-TC Decode Kernels (M = 2..15)
//    Hardware cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2 + mma.sync.aligned.m16n8k16.f32.f16.f16.f32
//    100% coalesced 4-lane uint32 qs loads + single-accumulator across all 16 sub-blocks per BlockNVFP4!
// ============================================================================
__device__ __forceinline__ uint32_t dtc_e2m1x2_to_f16x2(uint32_t byte_low8) {
    uint32_t out;
    asm("{ .reg .b8 b0, b1, b2, b3;\n\t"
        "  mov.b32 {b0, b1, b2, b3}, %1;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(out) : "r"(byte_low8));
    return out;
}

__device__ __forceinline__ uint32_t dtc_ue4m3_dup_to_f16x2(uint32_t sc_byte) {
    const uint32_t s8 = sc_byte & 0xFFu;
    const uint16_t dup = (uint16_t)(s8 | (s8 << 8));
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(dup));
    return out;
}

__device__ __forceinline__ uint32_t dtc_hmul2_u32(uint32_t a, uint32_t b) {
    __half2 ha, hb, hc;
    memcpy(&ha, &a, 4);
    memcpy(&hb, &b, 4);
    hc = __hmul2(ha, hb);
    uint32_t out;
    memcpy(&out, &hc, 4);
    return out;
}

__device__ __forceinline__ uint32_t dtc_pack_h2_clamped(float a, float b) {
    __half2 h2 = __float22half2_rn(make_float2(
        fminf(fmaxf(a, -65504.0f), 65504.0f),
        fminf(fmaxf(b, -65504.0f), 65504.0f)));
    uint32_t u;
    memcpy(&u, &h2, 4);
    return u;
}

__device__ __forceinline__ void dtc_mma_m16n8k16_f32_f16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool ACCUM, int NB, bool SPLIT_K>
__global__ void __launch_bounds__(128)
dec_tc_nvfp4_kernel(const BlockNVFP4* __restrict__ W,
                    const float* __restrict__ X,
                    float* __restrict__ Y,
                    int M, int N, int K, float scale) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const int nb   = K >> 8;

    const int r_base = SPLIT_K ? ((int)blockIdx.x * 16) : ((int)blockIdx.x * 64 + warp * 16);
    if (r_base >= N) return;

    const int row0 = r_base + g;
    const int row1 = r_base + g + 8;
    const bool ok0 = (row0 < N);
    const bool ok1 = (row1 < N);
    const BlockNVFP4* w_row0 = W + (size_t)(ok0 ? row0 : (N - 1)) * nb;
    const BlockNVFP4* w_row1 = W + (size_t)(ok1 ? row1 : (N - 1)) * nb;

    dtc_pdl_wait();

    float acc[NB][4] = {};
    const int b_start = SPLIT_K ? warp : 0;
    const int b_step  = SPLIT_K ? 4 : 1;

    for (int b = b_start; b < nb; b += b_step) {
        const BlockNVFP4* blk0 = w_row0 + b;
        const BlockNVFP4* blk1 = w_row1 + b;
        const float d0 = ok0 ? __ldg(&blk0->d) : 0.0f;
        const float d1 = ok1 ? __ldg(&blk1->d) : 0.0f;
        const uint32_t* qs0_u32 = reinterpret_cast<const uint32_t*>(blk0->qs);
        const uint32_t* qs1_u32 = reinterpret_cast<const uint32_t*>(blk1->qs);
        const uint32_t* sc0_u32 = reinterpret_cast<const uint32_t*>(blk0->scales);
        const uint32_t* sc1_u32 = reinterpret_cast<const uint32_t*>(blk1->scales);

        float blk_c[NB][4] = {};

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t q0 = __ldg(qs0_u32 + p * 4 + t);
            const uint32_t q1 = __ldg(qs1_u32 + p * 4 + t);
            const uint32_t sw0 = __ldg(sc0_u32 + (p >> 1));
            const uint32_t sw1 = __ldg(sc1_u32 + (p >> 1));
            const int sc_base_sh = (p & 1) * 16;

            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t lo0 = __shfl_sync(0xFFFFFFFFu, q0, g * 4 + 2 * u);
                const uint32_t hi0 = __shfl_sync(0xFFFFFFFFu, q0, g * 4 + 2 * u + 1);
                const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, q1, g * 4 + 2 * u);
                const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, q1, g * 4 + 2 * u + 1);

                const uint32_t s0_h2 = dtc_ue4m3_dup_to_f16x2(sw0 >> (sc_base_sh + u * 8));
                const uint32_t s1_h2 = dtc_ue4m3_dup_to_f16x2(sw1 >> (sc_base_sh + u * 8));

                const uint32_t a0 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(lo0 >> (t * 8)), s0_h2);
                const uint32_t a2 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(hi0 >> (t * 8)), s0_h2);
                const uint32_t a1 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(lo1 >> (t * 8)), s1_h2);
                const uint32_t a3 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(hi1 >> (t * 8)), s1_h2);

                const int k_base = b * 256 + (2 * p + u) * 16;

                #pragma unroll
                for (int nb_i = 0; nb_i < NB; ++nb_i) {
                    const int col = nb_i * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (col < M) {
                        const float2* xp = reinterpret_cast<const float2*>(X + (size_t)col * K + k_base);
                        const float2 xv0 = xp[t];
                        const float2 xv1 = xp[4 + t];
                        b0 = dtc_pack_h2_clamped(xv0.x, xv0.y);
                        b1 = dtc_pack_h2_clamped(xv1.x, xv1.y);
                    }
                    dtc_mma_m16n8k16_f32_f16(blk_c[nb_i], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        #pragma unroll
        for (int nb_i = 0; nb_i < NB; ++nb_i) {
            acc[nb_i][0] = fmaf(d0, blk_c[nb_i][0], acc[nb_i][0]);
            acc[nb_i][1] = fmaf(d0, blk_c[nb_i][1], acc[nb_i][1]);
            acc[nb_i][2] = fmaf(d1, blk_c[nb_i][2], acc[nb_i][2]);
            acc[nb_i][3] = fmaf(d1, blk_c[nb_i][3], acc[nb_i][3]);
        }
    }

    if constexpr (SPLIT_K) {
        __shared__ float red[4][16][9];
        const int orow = tid & 15;
        const int ocol = tid >> 4;
        const int out_row = r_base + orow;
        #pragma unroll
        for (int nb_i = 0; nb_i < NB; ++nb_i) {
            red[warp][g][2 * t]         = acc[nb_i][0];
            red[warp][g][2 * t + 1]     = acc[nb_i][1];
            red[warp][g + 8][2 * t]     = acc[nb_i][2];
            red[warp][g + 8][2 * t + 1] = acc[nb_i][3];
            __syncthreads();
            const int oc = nb_i * 8 + ocol;
            if (oc < M && out_row < N) {
                const float v = ((red[0][orow][ocol] + red[1][orow][ocol]) + red[2][orow][ocol]) + red[3][orow][ocol];
                if constexpr (ACCUM) Y[(size_t)oc * N + out_row] += scale * v;
                else                 Y[(size_t)oc * N + out_row]  = v;
            }
            if constexpr (NB > 1) __syncthreads();
        }
    } else {
        #pragma unroll
        for (int nb_i = 0; nb_i < NB; ++nb_i) {
            const int c0 = nb_i * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (ok0) {
                if (c0 < M) {
                    if constexpr (ACCUM) Y[(size_t)c0 * N + row0] += scale * acc[nb_i][0];
                    else                 Y[(size_t)c0 * N + row0]  = acc[nb_i][0];
                }
                if (c1 < M) {
                    if constexpr (ACCUM) Y[(size_t)c1 * N + row0] += scale * acc[nb_i][1];
                    else                 Y[(size_t)c1 * N + row0]  = acc[nb_i][1];
                }
            }
            if (ok1) {
                if (c0 < M) {
                    if constexpr (ACCUM) Y[(size_t)c0 * N + row1] += scale * acc[nb_i][2];
                    else                 Y[(size_t)c0 * N + row1]  = acc[nb_i][2];
                }
                if (c1 < M) {
                    if constexpr (ACCUM) Y[(size_t)c1 * N + row1] += scale * acc[nb_i][3];
                    else                 Y[(size_t)c1 * N + row1]  = acc[nb_i][3];
                }
            }
        }
    }
    __syncthreads();
    dtc_pdl_launch_dependents();
}

// Fused Blackwell NVFP4 FP16-TC Gate+Up+SiLU (reads X ONCE across both gate & up MMAs -> massive speedup on DFlash2 6144x2048!)
template <int NB>
__global__ void __launch_bounds__(128)
dec_tc_nvfp4_gate_up_silu_kernel(const BlockNVFP4* __restrict__ Wg,
                                 const BlockNVFP4* __restrict__ Wu,
                                 const float* __restrict__ X,
                                 float* __restrict__ inter_out,
                                 int M, int N, int K) {
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nb   = K >> 8;

    const int r_base = (int)blockIdx.x * 16;
    if (r_base >= N) return;

    const int row0 = r_base + g;
    const int row1 = r_base + g + 8;
    const bool ok0 = (row0 < N);
    const bool ok1 = (row1 < N);
    const size_t r0_off = (size_t)(ok0 ? row0 : (N - 1)) * nb;
    const size_t r1_off = (size_t)(ok1 ? row1 : (N - 1)) * nb;

    dtc_pdl_wait();

    float acc_g[NB][4] = {};
    float acc_u[NB][4] = {};

    for (int b = warp; b < nb; b += 4) {
        const BlockNVFP4* bg0 = Wg + r0_off + b;
        const BlockNVFP4* bg1 = Wg + r1_off + b;
        const BlockNVFP4* bu0 = Wu + r0_off + b;
        const BlockNVFP4* bu1 = Wu + r1_off + b;
        const float dg0 = ok0 ? __ldg(&bg0->d) : 0.0f;
        const float dg1 = ok1 ? __ldg(&bg1->d) : 0.0f;
        const float du0 = ok0 ? __ldg(&bu0->d) : 0.0f;
        const float du1 = ok1 ? __ldg(&bu1->d) : 0.0f;

        const uint32_t* gqs0 = reinterpret_cast<const uint32_t*>(bg0->qs);
        const uint32_t* gqs1 = reinterpret_cast<const uint32_t*>(bg1->qs);
        const uint32_t* uqs0 = reinterpret_cast<const uint32_t*>(bu0->qs);
        const uint32_t* uqs1 = reinterpret_cast<const uint32_t*>(bu1->qs);
        const uint32_t* gsc0 = reinterpret_cast<const uint32_t*>(bg0->scales);
        const uint32_t* gsc1 = reinterpret_cast<const uint32_t*>(bg1->scales);
        const uint32_t* usc0 = reinterpret_cast<const uint32_t*>(bu0->scales);
        const uint32_t* usc1 = reinterpret_cast<const uint32_t*>(bu1->scales);

        float cg[NB][4] = {};
        float cu[NB][4] = {};

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t gq0  = __ldg(gqs0 + p * 4 + t);
            const uint32_t gq1  = __ldg(gqs1 + p * 4 + t);
            const uint32_t uq0  = __ldg(uqs0 + p * 4 + t);
            const uint32_t uq1  = __ldg(uqs1 + p * 4 + t);
            const uint32_t gsw0 = __ldg(gsc0 + (p >> 1));
            const uint32_t gsw1 = __ldg(gsc1 + (p >> 1));
            const uint32_t usw0 = __ldg(usc0 + (p >> 1));
            const uint32_t usw1 = __ldg(usc1 + (p >> 1));
            const int sc_base_sh = (p & 1) * 16;

            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t glo0 = __shfl_sync(0xFFFFFFFFu, gq0, g * 4 + 2 * u);
                const uint32_t ghi0 = __shfl_sync(0xFFFFFFFFu, gq0, g * 4 + 2 * u + 1);
                const uint32_t glo1 = __shfl_sync(0xFFFFFFFFu, gq1, g * 4 + 2 * u);
                const uint32_t ghi1 = __shfl_sync(0xFFFFFFFFu, gq1, g * 4 + 2 * u + 1);
                const uint32_t gs0_h2 = dtc_ue4m3_dup_to_f16x2(gsw0 >> (sc_base_sh + u * 8));
                const uint32_t gs1_h2 = dtc_ue4m3_dup_to_f16x2(gsw1 >> (sc_base_sh + u * 8));
                const uint32_t ga0 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(glo0 >> (t * 8)), gs0_h2);
                const uint32_t ga2 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(ghi0 >> (t * 8)), gs0_h2);
                const uint32_t ga1 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(glo1 >> (t * 8)), gs1_h2);
                const uint32_t ga3 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(ghi1 >> (t * 8)), gs1_h2);

                const uint32_t ulo0 = __shfl_sync(0xFFFFFFFFu, uq0, g * 4 + 2 * u);
                const uint32_t uhi0 = __shfl_sync(0xFFFFFFFFu, uq0, g * 4 + 2 * u + 1);
                const uint32_t ulo1 = __shfl_sync(0xFFFFFFFFu, uq1, g * 4 + 2 * u);
                const uint32_t uhi1 = __shfl_sync(0xFFFFFFFFu, uq1, g * 4 + 2 * u + 1);
                const uint32_t us0_h2 = dtc_ue4m3_dup_to_f16x2(usw0 >> (sc_base_sh + u * 8));
                const uint32_t us1_h2 = dtc_ue4m3_dup_to_f16x2(usw1 >> (sc_base_sh + u * 8));
                const uint32_t ua0 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(ulo0 >> (t * 8)), us0_h2);
                const uint32_t ua2 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(uhi0 >> (t * 8)), us0_h2);
                const uint32_t ua1 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(ulo1 >> (t * 8)), us1_h2);
                const uint32_t ua3 = dtc_hmul2_u32(dtc_e2m1x2_to_f16x2(uhi1 >> (t * 8)), us1_h2);

                const int k_base = b * 256 + (2 * p + u) * 16;

                #pragma unroll
                for (int nb_i = 0; nb_i < NB; ++nb_i) {
                    const int col = nb_i * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (col < M) {
                        const float2* xp = reinterpret_cast<const float2*>(X + (size_t)col * K + k_base);
                        const float2 xv0 = xp[t];
                        const float2 xv1 = xp[4 + t];
                        b0 = dtc_pack_h2_clamped(xv0.x, xv0.y);
                        b1 = dtc_pack_h2_clamped(xv1.x, xv1.y);
                    }
                    dtc_mma_m16n8k16_f32_f16(cg[nb_i], ga0, ga1, ga2, ga3, b0, b1);
                    dtc_mma_m16n8k16_f32_f16(cu[nb_i], ua0, ua1, ua2, ua3, b0, b1);
                }
            }
        }

        #pragma unroll
        for (int nb_i = 0; nb_i < NB; ++nb_i) {
            acc_g[nb_i][0] = fmaf(dg0, cg[nb_i][0], acc_g[nb_i][0]);
            acc_g[nb_i][1] = fmaf(dg0, cg[nb_i][1], acc_g[nb_i][1]);
            acc_g[nb_i][2] = fmaf(dg1, cg[nb_i][2], acc_g[nb_i][2]);
            acc_g[nb_i][3] = fmaf(dg1, cg[nb_i][3], acc_g[nb_i][3]);

            acc_u[nb_i][0] = fmaf(du0, cu[nb_i][0], acc_u[nb_i][0]);
            acc_u[nb_i][1] = fmaf(du0, cu[nb_i][1], acc_u[nb_i][1]);
            acc_u[nb_i][2] = fmaf(du1, cu[nb_i][2], acc_u[nb_i][2]);
            acc_u[nb_i][3] = fmaf(du1, cu[nb_i][3], acc_u[nb_i][3]);
        }
    }

    __shared__ float red_g[4][16][9];
    __shared__ float red_u[4][16][9];
    const int orow = tid & 15;
    const int ocol = tid >> 4;
    const int out_row = r_base + orow;
    #pragma unroll
    for (int nb_i = 0; nb_i < NB; ++nb_i) {
        red_g[warp][g][2 * t]         = acc_g[nb_i][0];
        red_g[warp][g][2 * t + 1]     = acc_g[nb_i][1];
        red_g[warp][g + 8][2 * t]     = acc_g[nb_i][2];
        red_g[warp][g + 8][2 * t + 1] = acc_g[nb_i][3];
        red_u[warp][g][2 * t]         = acc_u[nb_i][0];
        red_u[warp][g][2 * t + 1]     = acc_u[nb_i][1];
        red_u[warp][g + 8][2 * t]     = acc_u[nb_i][2];
        red_u[warp][g + 8][2 * t + 1] = acc_u[nb_i][3];
        __syncthreads();
        const int oc = nb_i * 8 + ocol;
        if (oc < M && out_row < N) {
            const float gv = ((red_g[0][orow][ocol] + red_g[1][orow][ocol]) + red_g[2][orow][ocol]) + red_g[3][orow][ocol];
            const float uv = ((red_u[0][orow][ocol] + red_u[1][orow][ocol]) + red_u[2][orow][ocol]) + red_u[3][orow][ocol];
            inter_out[(size_t)oc * N + out_row] = (gv / (1.0f + expf(-gv))) * uv;
        }
        if constexpr (NB > 1) __syncthreads();
    }
    __syncthreads();
    dtc_pdl_launch_dependents();
}

} // namespace

template <bool ACCUM>
bool gpu_dec_tc_nvfp4_dispatch(const void* W, const float* X, float* Y,
                               int M, int N, int K, float scale, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("Q4E_NVFP4_TC");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    if (!enabled || M < 2 || M > 15 || N < 256 || (K & 255) != 0) return false;
    const int nb = K >> 8;
    const bool split_k = (nb >= 4);
    const dim3 grid = split_k ? dim3((unsigned)((N + 15) / 16)) : dim3((unsigned)((N + 63) / 64));
    if (M <= 8) {
        if (split_k) dtc_launch_pdl(dec_tc_nvfp4_kernel<ACCUM, 1, true>,  grid, dim3(128), 0, s, (const BlockNVFP4*)W, X, Y, M, N, K, scale);
        else         dtc_launch_pdl(dec_tc_nvfp4_kernel<ACCUM, 1, false>, grid, dim3(128), 0, s, (const BlockNVFP4*)W, X, Y, M, N, K, scale);
    } else {
        if (split_k) dtc_launch_pdl(dec_tc_nvfp4_kernel<ACCUM, 2, true>,  grid, dim3(128), 0, s, (const BlockNVFP4*)W, X, Y, M, N, K, scale);
        else         dtc_launch_pdl(dec_tc_nvfp4_kernel<ACCUM, 2, false>, grid, dim3(128), 0, s, (const BlockNVFP4*)W, X, Y, M, N, K, scale);
    }
    return true;
}

bool gpu_dec_tc_nvfp4_gate_up_silu(const void* W_gate, const void* W_up,
                                   const float* X, float* inter_out,
                                   int M, int N, int K, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("Q4E_NVFP4_TC");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    if (!enabled || M < 2 || M > 15 || N < 256 || (K & 255) != 0 || (K >> 8) < 4) return false;
    const dim3 grid((unsigned)((N + 15) / 16));
    if (M <= 8) dtc_launch_pdl(dec_tc_nvfp4_gate_up_silu_kernel<1>, grid, dim3(128), 0, s, (const BlockNVFP4*)W_gate, (const BlockNVFP4*)W_up, X, inter_out, M, N, K);
    else        dtc_launch_pdl(dec_tc_nvfp4_gate_up_silu_kernel<2>, grid, dim3(128), 0, s, (const BlockNVFP4*)W_gate, (const BlockNVFP4*)W_up, X, inter_out, M, N, K);
    return true;
}

template bool gpu_dec_tc_nvfp4_dispatch<false>(const void*, const float*, float*, int, int, int, float, cudaStream_t);
template bool gpu_dec_tc_nvfp4_dispatch<true>(const void*, const float*, float*, int, int, int, float, cudaStream_t);

template <bool ACCUM>
bool gpu_dec_tc_linear_dispatch(const void* W, DType dt, const DevQ8_1* xq, float* Y,
                                int M, int N, int K, float scale, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("Q4E_DEC_TC");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    static const int min_m = [] {
        const char* e = std::getenv("Q4E_DEC_TC_MIN_M");
        return (e && *e) ? std::atoi(e) : 5;
    }();
    if (!enabled || M < min_m || M > 16 || N < 512) return false;

    if (dt == DType::Q6_K && (K & 255) == 0) {
        const int nb = K >> 8;
        const bool split_k = (nb >= 4);
        const dim3 grid = split_k ? dim3((unsigned)((N + 15) / 16)) : dim3((unsigned)((N + 63) / 64));
        if (M <= 8) {
            if (split_k) dtc_launch_pdl(dec_tc_q6_k_kernel<ACCUM, 1, true>,  grid, dim3(128), 0, s, (const BlockQ6_K*)W, xq, Y, M, N, K, scale);
            else         dtc_launch_pdl(dec_tc_q6_k_kernel<ACCUM, 1, false>, grid, dim3(128), 0, s, (const BlockQ6_K*)W, xq, Y, M, N, K, scale);
        } else {
            if (split_k) dtc_launch_pdl(dec_tc_q6_k_kernel<ACCUM, 2, true>,  grid, dim3(128), 0, s, (const BlockQ6_K*)W, xq, Y, M, N, K, scale);
            else         dtc_launch_pdl(dec_tc_q6_k_kernel<ACCUM, 2, false>, grid, dim3(128), 0, s, (const BlockQ6_K*)W, xq, Y, M, N, K, scale);
        }
        return true;
    }
    if (dt == DType::Q5_K && (K & 255) == 0 && (((uintptr_t)W & 15u) == 0u)) {
        const int nb = K >> 8;
        const bool split_k = (nb >= 4);
        const dim3 grid = split_k ? dim3((unsigned)((N + 15) / 16)) : dim3((unsigned)((N + 63) / 64));
        if (M <= 8) {
            if (split_k) dtc_launch_pdl(dec_tc_q5_k_kernel<ACCUM, 1, true>,  grid, dim3(128), 0, s, (const BlockQ5_K*)W, xq, Y, M, N, K, scale);
            else         dtc_launch_pdl(dec_tc_q5_k_kernel<ACCUM, 1, false>, grid, dim3(128), 0, s, (const BlockQ5_K*)W, xq, Y, M, N, K, scale);
        } else {
            if (split_k) dtc_launch_pdl(dec_tc_q5_k_kernel<ACCUM, 2, true>,  grid, dim3(128), 0, s, (const BlockQ5_K*)W, xq, Y, M, N, K, scale);
            else         dtc_launch_pdl(dec_tc_q5_k_kernel<ACCUM, 2, false>, grid, dim3(128), 0, s, (const BlockQ5_K*)W, xq, Y, M, N, K, scale);
        }
        return true;
    }
    if (dt == DType::Q8_0 && (K & 31) == 0 && (K >> 5) >= 4) {
        const dim3 grid((unsigned)((N + 15) / 16));
        if (M <= 8) dtc_launch_pdl(dec_tc_q8_0_kernel<ACCUM, 1>, grid, dim3(128), 0, s, (const BlockQ8_0*)W, xq, Y, M, N, K, scale);
        else        dtc_launch_pdl(dec_tc_q8_0_kernel<ACCUM, 2>, grid, dim3(128), 0, s, (const BlockQ8_0*)W, xq, Y, M, N, K, scale);
        return true;
    }
    return false;
}

template bool gpu_dec_tc_linear_dispatch<false>(const void*, DType, const DevQ8_1*, float*, int, int, int, float, cudaStream_t);
template bool gpu_dec_tc_linear_dispatch<true>(const void*, DType, const DevQ8_1*, float*, int, int, int, float, cudaStream_t);

} // namespace q4e
