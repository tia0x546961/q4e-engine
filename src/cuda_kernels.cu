#include "q4e/cuda_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstdlib>

namespace q4e {

namespace {

// Reusable per-device Q8_1 scratch buffer (allocated lazily, max 64 x 16384 = 1.3 MB)
static DevQ8_1* g_q8_1_buf = nullptr;
static size_t   g_q8_1_cap = 0;
static DevQ8_1* g_q8_1_inter_buf = nullptr;
static size_t   g_q8_1_inter_cap = 0;
static DevQ8_1* g_q8_slots[4] = {nullptr, nullptr, nullptr, nullptr};
static size_t   g_q8_slot_cap = 0;
static uint64_t g_q8_alloc_gen = 0;

// Preallocated FlashDecoding split-K partial reduction buffers (for M <= 12, up to 16 heads x 16 splits)
static constexpr int FD_MAX_M      = 12;
static constexpr int FD_MAX_HEADS  = 16;
static constexpr int FD_MAX_SPLITS = 16;
static float* g_fd_m = nullptr;
static float* g_fd_l = nullptr;
static float* g_fd_o = nullptr;

static DevQ8_1* g_pf_q8_borrowed = nullptr;
static size_t   g_pf_q8_borrowed_cap = 0;
static DevQ8_1* g_pf_q8_mixed = nullptr;
static size_t   g_pf_q8_mixed_cap = 0;
static DevQ8_1* g_pf_q8_work = nullptr;
static size_t   g_pf_q8_work_cap = 0;
static bool     g_pf_slot_valid[4] = {false, false, false, false};

__device__ __forceinline__ void q4e_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
#endif
}

__device__ __forceinline__ void q4e_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <typename Kernel, typename... Args>
inline void q4e_launch_pdl(Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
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

static inline void pf_invalidate_work_slots() {
    g_pf_slot_valid[Q8_SLOT_XN]       = false;
    g_pf_slot_valid[Q8_SLOT_LO]       = false;
    g_pf_slot_valid[Q8_SLOT_ATTN_OUT] = false;
}

static DevQ8_1* get_pf_producer_slot_buf(int slot, size_t n_blocks) {
    if (!g_pf_q8_borrowed) return nullptr;
    if (slot == Q8_SLOT_MIXED) {
        if (g_pf_q8_mixed && n_blocks <= g_pf_q8_mixed_cap) {
            g_pf_slot_valid[Q8_SLOT_MIXED] = true;
            return g_pf_q8_mixed;
        }
        g_pf_slot_valid[Q8_SLOT_MIXED] = false;
        return nullptr;
    }
    if (slot >= 0 && slot < 4 && g_pf_q8_work && n_blocks <= g_pf_q8_work_cap) {
        pf_invalidate_work_slots();
        g_pf_slot_valid[slot] = true;
        return g_pf_q8_work;
    }
    return nullptr;
}

static const DevQ8_1* get_pf_consumer_slot_buf(int slot, size_t n_blocks) {
    if (!g_pf_q8_borrowed || slot < 0 || slot >= 4 || !g_pf_slot_valid[slot]) return nullptr;
    if (slot == Q8_SLOT_MIXED) {
        return (g_pf_q8_mixed && n_blocks <= g_pf_q8_mixed_cap) ? g_pf_q8_mixed : nullptr;
    }
    return (g_pf_q8_work && n_blocks <= g_pf_q8_work_cap) ? g_pf_q8_work : nullptr;
}

static DevQ8_1* get_q8_1_buf(size_t n_blocks) {
    if (g_pf_q8_work && n_blocks <= g_pf_q8_work_cap) {
        pf_invalidate_work_slots();
        return g_pf_q8_work;
    }
    if (g_pf_q8_borrowed && n_blocks <= g_pf_q8_borrowed_cap) {
        pf_invalidate_work_slots();
        g_pf_slot_valid[Q8_SLOT_MIXED] = false;
        return g_pf_q8_borrowed;
    }
    if (n_blocks > g_q8_1_cap) {
        if (g_q8_1_buf) cudaFree(g_q8_1_buf);
        g_q8_1_cap = std::max<size_t>(n_blocks, 131072);
        cudaMalloc(&g_q8_1_buf, g_q8_1_cap * sizeof(DevQ8_1));
        ++g_q8_alloc_gen;
    }
    return g_q8_1_buf;
}

static DevQ8_1* get_q8_1_inter_buf(size_t n_blocks) {
    if (n_blocks > g_q8_1_inter_cap) {
        if (g_q8_1_inter_buf) cudaFree(g_q8_1_inter_buf);
        g_q8_1_inter_cap = std::max<size_t>(n_blocks, 4096);
        cudaMalloc(&g_q8_1_inter_buf, g_q8_1_inter_cap * sizeof(DevQ8_1));
        ++g_q8_alloc_gen;
    }
    return g_q8_1_inter_buf;
}

static DevQ8_1* get_q8_slot_buf(int slot, size_t n_blocks) {
    if (n_blocks > g_q8_slot_cap || g_q8_slots[slot] == nullptr) {
        size_t new_cap = std::max<size_t>(n_blocks, 4096);
        for (int s = 0; s < 4; ++s) {
            if (g_q8_slots[s]) cudaFree(g_q8_slots[s]);
            cudaMalloc(&g_q8_slots[s], new_cap * sizeof(DevQ8_1));
        }
        g_q8_slot_cap = new_cap;
        ++g_q8_alloc_gen;
    }
    return g_q8_slots[slot];
}

static void ensure_fd_buffers() {
    if (!g_fd_m) {
        size_t n_hdr = (size_t)FD_MAX_M * FD_MAX_HEADS * FD_MAX_SPLITS;
        cudaMalloc(&g_fd_m, n_hdr * sizeof(float));
        cudaMalloc(&g_fd_l, n_hdr * sizeof(float));
        cudaMalloc(&g_fd_o, n_hdr * 256 * sizeof(float));
    }
}

__device__ __forceinline__ void d_store_q8_1_warp(float v, DevQ8_1* dst_blk, int lane) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d  = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    dst_blk->qs[lane] = (int8_t)q;
    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, off);
    if (lane == 0) {
        dst_blk->d = d;
        dst_blk->s = d * (float)qsum;
    }
}

// 8-thread float4 -> DevQ8_1 quantizer (8 threads x 4 floats = 32 elems: 3 shuffles, 1 uint32 + 1 float2 store!)
__device__ __forceinline__ void d_store_q8_1_8t_v4(float4 v, DevQ8_1* dst_blk, int sub8) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float d  = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = __float2int_rn(v.x * id);
    int q1 = __float2int_rn(v.y * id);
    int q2 = __float2int_rn(v.z * id);
    int q3 = __float2int_rn(v.w * id);
    uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                    | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                    | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                    | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    *reinterpret_cast<uint32_t*>(dst_blk->qs + sub8 * 4) = packed;
    int qsum = (q0 + q1) + (q2 + q3);
    qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, 4);
    qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, 2);
    qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, 1);
    if (sub8 == 0) {
        *reinterpret_cast<float2*>(&dst_blk->d) = make_float2(d, d * (float)qsum);
    }
}

__device__ __forceinline__ float d_fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, 2);
    return __half2float(hh);
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t d_f32_to_fp16(float f) {
    __half hh = __float2half(f);
    uint16_t u;
    memcpy(&u, &hh, 2);
    return u;
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u;
    memcpy(&u, &b, 2);
    return u;
}

// Blackwell sm_120a Native Hardware Zero-LUT NVFP4 Unpack (4x F2FP.F16.E2M1.UNPACK_B + 1x F2FP.F16.E4M3.UNPACK_B!)
__device__ __forceinline__ void d_unpack_nvfp4_lane8(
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

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void d_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

__device__ __forceinline__ void d_get_scale_min_k4_u32(int j, uint32_t s0, uint32_t s1, uint32_t s2,
                                                       uint8_t& d, uint8_t& m) {
    if (j < 4) {
        int sh = j * 8;
        d = (uint8_t)((s0 >> sh) & 63u);
        m = (uint8_t)((s1 >> sh) & 63u);
    } else {
        int sh = (j - 4) * 8;
        uint32_t b0 = (s0 >> sh) & 0xFFu;
        uint32_t b1 = (s1 >> sh) & 0xFFu;
        uint32_t b2 = (s2 >> sh) & 0xFFu;
        d = (uint8_t)((b2 & 0x0Fu) | ((b0 >> 6) << 4));
        m = (uint8_t)((b2 >> 4)    | ((b1 >> 6) << 4));
    }
}

// Register-only Zero-Shuffle IQ4_NL 4-byte LUT via Blackwell full-rate PRMT (__byte_perm)!
// Eliminates ALL __shfl_sync MIO serialization -> 2x PRMT + 1x IMAD + 1x LOP3 per 4 weights!
__device__ __forceinline__ int d_iq4nl_lut_init(int /*lane*/) {
    return 0;
}

__device__ __forceinline__ int d_iq4nl_pack4(uint32_t nibbles4, int /*unused*/) {
    constexpr uint32_t lut0 = (uint8_t)-127 | ((uint32_t)(uint8_t)-104 << 8) | ((uint32_t)(uint8_t)-83 << 16) | ((uint32_t)(uint8_t)-65 << 24);
    constexpr uint32_t lut1 = (uint8_t)-49  | ((uint32_t)(uint8_t)-35  << 8) | ((uint32_t)(uint8_t)-22 << 16) | ((uint32_t)(uint8_t)-10 << 24);
    constexpr uint32_t lut2 = (uint8_t)1    | ((uint32_t)(uint8_t)13   << 8) | ((uint32_t)(uint8_t)25  << 16) | ((uint32_t)(uint8_t)38  << 24);
    constexpr uint32_t lut3 = (uint8_t)53   | ((uint32_t)(uint8_t)69   << 8) | ((uint32_t)(uint8_t)89  << 16) | ((uint32_t)(uint8_t)113 << 24);

    uint32_t t   = nibbles4 & 0x07070707u;
    uint32_t u   = (t & 0x00070007u) | ((t >> 4) & 0x00700070u);
    uint32_t sel = (u & 0xFFu) | (u >> 8);

    uint32_t lo_pack = __byte_perm(lut0, lut1, sel);
    uint32_t hi_pack = __byte_perm(lut2, lut3, sel);
    uint32_t hi_flag = (nibbles4 >> 3) & 0x01010101u;
    uint32_t mask    = hi_flag * 255u;
    return (int)((lo_pack & ~mask) | (hi_pack & mask));
}

// Fast FP32 -> DevQ8_1 activation quantizer (1 warp per 32-element block, < 1.5 us!)
__global__ void quantize_q8_1_kernel(const float* __restrict__ X, DevQ8_1* __restrict__ dst, int n_blocks) {
    int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    int lane = threadIdx.x & 31;

    float v = X[(size_t)b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    dst[b].qs[lane] = (int8_t)q;

    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, off);
    if (lane == 0) {
        dst[b].d = d;
        dst[b].s = d * (float)qsum;
    }
}

// ============================================================================
// High-BW Blackwell sm_120 Linear Kernels (DP4A + Coalesced Loads + Split-K!)
// ============================================================================

constexpr int WARPS_PER_BLK = 4;

template <bool ACCUM>
__global__ void linear_f32_kernel(const float* __restrict__ W, const float* __restrict__ X,
                                  float* __restrict__ Y, int N, int K, float scale) {
    int row = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    int m   = blockIdx.y;
    if (row >= N) return;
    int lane = threadIdx.x & 31;

    float acc = 0.0f;
    if ((K & 3) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
        const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)m * K);
        int k4 = K >> 2;
        for (int i = lane; i < k4; i += 32) {
            float4 wv = __ldg(w4 + i);
            float4 xv = __ldg(x4 + i);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        const float* wr = W + (size_t)row * K;
        const float* xr = X + (size_t)m * K;
        for (int i = lane; i < K; i += 32) acc += __ldg(wr + i) * __ldg(xr + i);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (ACCUM) Y[(size_t)m * N + row] += scale * acc;
        else Y[(size_t)m * N + row] = acc;
    }
}

template <bool ACCUM, bool IS_BF16>
__global__ void linear_f16_bf16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                       float* __restrict__ Y, int N, int K, float scale) {
    int row = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    int m   = blockIdx.y;
    if (row >= N) return;
    int lane = threadIdx.x & 31;

    float acc = 0.0f;
    if ((K & 3) == 0) {
        const uint2*  w4 = reinterpret_cast<const uint2*>(W + (size_t)row * K);
        const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)m * K);
        int k4 = K >> 2;
        for (int i = lane; i < k4; i += 32) {
            uint2  wv = __ldg(w4 + i);
            float4 xv = __ldg(x4 + i);
            float w0, w1, w2, w3;
            if constexpr (IS_BF16) {
                w0 = d_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu));
                w1 = d_bf16_to_f32((uint16_t)(wv.x >> 16));
                w2 = d_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu));
                w3 = d_bf16_to_f32((uint16_t)(wv.y >> 16));
            } else {
                w0 = d_fp16_to_f32((uint16_t)(wv.x & 0xFFFFu));
                w1 = d_fp16_to_f32((uint16_t)(wv.x >> 16));
                w2 = d_fp16_to_f32((uint16_t)(wv.y & 0xFFFFu));
                w3 = d_fp16_to_f32((uint16_t)(wv.y >> 16));
            }
            acc += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        }
    } else {
        const uint16_t* wr = W + (size_t)row * K;
        const float*    xr = X + (size_t)m * K;
        for (int i = lane; i < K; i += 32) {
            uint16_t h = __ldg(wr + i);
            float w = IS_BF16 ? d_bf16_to_f32(h) : d_fp16_to_f32(h);
            acc += w * __ldg(xr + i);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (ACCUM) Y[(size_t)m * N + row] += scale * acc;
        else Y[(size_t)m * N + row] = acc;
    }
}

// High-BW Q8_0 DP4A GEMV: 8 lanes per BlockQ8_0 (4 blocks per warp step -> coalesced 128B reads!)
// Supports N_WARPS_PER_ROW (1 or 4) so even small-N layers (N=260, K=8192) saturate all 26 SMs!
template <bool ACCUM, int WARPS_PER_ROW>
__global__ void linear_q8_0_dp4a_kernel(const BlockQ8_0* __restrict__ W, const DevQ8_1* __restrict__ X,
                                        float* __restrict__ Y, int N, int K, float scale) {
    constexpr int ROWS_PER_BLK = WARPS_PER_BLK / WARPS_PER_ROW;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int local_r = warp_id / WARPS_PER_ROW;
    int k_warp  = warp_id % WARPS_PER_ROW;
    int row     = blockIdx.x * ROWS_PER_BLK + local_r;
    int m       = blockIdx.y;
    if (row >= N) return;

    int nb = K >> 5; // K / 32
    const BlockQ8_0* w_row = W + (size_t)row * nb;
    const DevQ8_1*   x_row = X + (size_t)m * nb;

    // 8 consecutive lanes cooperate on 1 BlockQ8_0 (each lane loads 4 int8 = 1 int32!)
    // So 32 lanes process 4 consecutive BlockQ8_0 (136 bytes contiguous -> 100% cacheline coalesced!)
    int blk_in_warp = lane >> 3; // 0..3
    int word_in_blk = lane & 7;  // 0..7 (4 bytes each = 32 bytes total!)

    float acc = 0.0f;
    int b_start = k_warp * 4 + blk_in_warp;
    int b_step  = WARPS_PER_ROW * 4;
    for (int b = b_start; b < nb; b += b_step) {
        const BlockQ8_0* wb = w_row + b;
        const DevQ8_1*   xb = x_row + b;
        const uint16_t* wp16 = reinterpret_cast<const uint16_t*>(wb->qs + word_in_blk * 4);
        int w4 = (int)((uint32_t)__ldg(wp16) | ((uint32_t)__ldg(wp16 + 1) << 16));
        int x4 = *reinterpret_cast<const int*>(xb->qs + word_in_blk * 4);
        acc += (d_fp16_to_f32(__ldg(&wb->d)) * xb->d) * (float)__dp4a(w4, x4, 0);
    }
    acc = warp_sum(acc);

    if constexpr (WARPS_PER_ROW == 1) {
        if (lane == 0) {
            if constexpr (ACCUM) Y[(size_t)m * N + row] += scale * acc;
            else Y[(size_t)m * N + row] = acc;
        }
    } else {
        __shared__ float smem[ROWS_PER_BLK][WARPS_PER_ROW];
        if (lane == 0) smem[local_r][k_warp] = acc;
        __syncthreads();
        if (k_warp == 0 && lane == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) tot += smem[local_r][w];
            if constexpr (ACCUM) Y[(size_t)m * N + row] += scale * tot;
            else Y[(size_t)m * N + row] = tot;
        }
    }
}

// High-BW Q4_K DP4A GEMV: 32 lanes per 256-elem superblock -> 1 uint32 load + 2 __dp4a!
template <bool ACCUM>
__global__ void linear_q4_k_dp4a_kernel(const BlockQ4_K* __restrict__ W, const DevQ8_1* __restrict__ X,
                                        float* __restrict__ Y, int N, int K, float scale) {
    int row = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    int m   = blockIdx.y;
    if (row >= N) return;
    int lane = threadIdx.x & 31;

    int nb = K >> 8; // K / 256
    const BlockQ4_K* w_row = W + (size_t)row * nb;
    const DevQ8_1*   x_row = X + (size_t)m * (nb * 8);

    int sb_group = lane >> 3;  // 0..3 (which 64-elem chunk)
    int sub_lane = lane & 7;   // 0..7 (4 bytes of qs = 4 lo + 4 hi!)

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ4_K* blk = w_row + b;
        float d    = d_fp16_to_f32(blk->d);
        float dmin = d_fp16_to_f32(blk->dmin);
        uint8_t sc1, mn1, sc2, mn2;
        d_get_scale_min_k4(sb_group * 2 + 0, blk->scales, sc1, mn1);
        d_get_scale_min_k4(sb_group * 2 + 1, blk->scales, sc2, mn2);

        // BlockQ4_K is 16-byte aligned (sizeof=144, qs offset=16)! Direct LDG.E.32!
        uint32_t q4b = __ldg(reinterpret_cast<const uint32_t*>(blk->qs + sb_group * 32 + sub_lane * 4));
        int qlo = (int)(q4b & 0x0F0F0F0Fu);
        int qhi = (int)((q4b >> 4) & 0x0F0F0F0Fu);

        const DevQ8_1* xlo_b = x_row + b * 8 + sb_group * 2;
        const DevQ8_1* xhi_b = xlo_b + 1;
        int xlo4 = *reinterpret_cast<const int*>(xlo_b->qs + sub_lane * 4);
        int xhi4 = *reinterpret_cast<const int*>(xhi_b->qs + sub_lane * 4);

        int dlo = __dp4a(qlo, xlo4, 0);
        int dhi = __dp4a(qhi, xhi4, 0);
        acc += (d * (float)sc1 * xlo_b->d) * (float)dlo + (d * (float)sc2 * xhi_b->d) * (float)dhi;
        if (sub_lane == 0) {
            acc -= dmin * ((float)mn1 * xlo_b->s + (float)mn2 * xhi_b->s);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (ACCUM) Y[(size_t)m * N + row] += scale * acc;
        else Y[(size_t)m * N + row] = acc;
    }
}

// Fast Q5_K scale/min pair unpack from 3x uint32 scales (sizeof(BlockQ5_K)=176 == 0 mod 16!)
__device__ __forceinline__ void d_unpack_q5_k_scale_min_pair(
    int sb_group, uint32_t d_dm, uint32_t s0, uint32_t s1, uint32_t s2,
    float& d_sc1, float& d_sc2, float& m_mn1, float& m_mn2) {
    uint32_t sc1, mn1, sc2, mn2;
    if (sb_group < 2) {
        int sh = sb_group * 16;
        uint32_t u_sc = s0 >> sh;
        uint32_t u_mn = s1 >> sh;
        sc1 = u_sc & 63u;
        sc2 = (u_sc >> 8) & 63u;
        mn1 = u_mn & 63u;
        mn2 = (u_mn >> 8) & 63u;
    } else {
        int sh = (sb_group - 2) * 16;
        uint32_t u0 = s0 >> sh;
        uint32_t u1 = s1 >> sh;
        uint32_t u2 = s2 >> sh;
        sc1 = (u2 & 0x0Fu) | ((u0 & 0xC0u) >> 2);
        mn1 = ((u2 >> 4) & 0x0Fu) | ((u1 & 0xC0u) >> 2);
        sc2 = ((u2 >> 8) & 0x0Fu) | ((u0 >> 10) & 0x30u);
        mn2 = ((u2 >> 12) & 0x0Fu) | ((u1 >> 10) & 0x30u);
    }
    float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&d_dm));
    d_sc1 = dd.x * (float)sc1;
    d_sc2 = dd.x * (float)sc2;
    m_mn1 = dd.y * (float)mn1;
    m_mn2 = dd.y * (float)mn2;
}

// 4B-aligned Q5_K 32-lane loader (safe for any 4B-aligned BlockQ5_K*, 176 == 0 mod 4!)
__device__ __forceinline__ void d_load_q5_k_lane(
    const BlockQ5_K* __restrict__ blk, int sb_group, int sub_lane, int lane, int shift1,
    int& qlo, int& qhi, float& d_sc1, float& d_sc2, float& m_mn1, float& m_mn2) {
    uint32_t d_dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
    uint32_t s0   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 0));
    uint32_t s1   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 4));
    uint32_t s2   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 8));
    uint32_t qh4  = __ldg(reinterpret_cast<const uint32_t*>(blk->qh + sub_lane * 4));
    uint32_t ql4  = __ldg(reinterpret_cast<const uint32_t*>(blk->qs + lane * 4));
    uint32_t qhs  = qh4 >> shift1;
    qlo = (int)((ql4 & 0x0F0F0F0Fu) | ((qhs << 4) & 0x10101010u));
    qhi = (int)(((ql4 >> 4) & 0x0F0F0F0Fu) | ((qhs << 3) & 0x10101010u));
    d_unpack_q5_k_scale_min_pair(sb_group, d_dm, s0, s1, s2, d_sc1, d_sc2, m_mn1, m_mn2);
}

// 16B-aligned Q5_K 8-lane/block loader (3x LDG.E.128 uint4 -> 4x chained dp4a per I2F!)
__device__ __forceinline__ void d_load_q5_k_4x(
    const BlockQ5_K* __restrict__ blk, int sb_group, int half16, int shift1,
    int qlo[4], int qhi[4], float& d_sc1, float& d_sc2, float& m_mn1, float& m_mn2) {
    uint4 h  = __ldg(reinterpret_cast<const uint4*>(blk));
    uint4 qh = __ldg(reinterpret_cast<const uint4*>(blk->qh + half16 * 16));
    uint4 ql = __ldg(reinterpret_cast<const uint4*>(blk->qs + sb_group * 32 + half16 * 16));
    auto up1 = [&](uint32_t ql4, uint32_t qh4, int& lo, int& hi) {
        uint32_t qs = qh4 >> shift1;
        lo = (int)((ql4 & 0x0F0F0F0Fu) | ((qs << 4) & 0x10101010u));
        hi = (int)(((ql4 >> 4) & 0x0F0F0F0Fu) | ((qs << 3) & 0x10101010u));
    };
    up1(ql.x, qh.x, qlo[0], qhi[0]);
    up1(ql.y, qh.y, qlo[1], qhi[1]);
    up1(ql.z, qh.z, qlo[2], qhi[2]);
    up1(ql.w, qh.w, qlo[3], qhi[3]);
    d_unpack_q5_k_scale_min_pair(sb_group, h.x, h.y, h.z, h.w, d_sc1, d_sc2, m_mn1, m_mn2);
}

// High-BW Q5_K DP4A GEMV (2 rows/warp -> shared X_q8 + coalesced 4B loads + explicit fmaf!)
template <bool ACCUM>
__global__ void __launch_bounds__(128)
linear_q5_k_dp4a_kernel(const BlockQ5_K* __restrict__ W, const DevQ8_1* __restrict__ X,
                        float* __restrict__ Y, int N, int K, float scale) {
    int row0 = (blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5)) * 2;
    int m    = blockIdx.y;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int lane = threadIdx.x & 31;

    int nb = K >> 8;
    const BlockQ5_K* w_row0 = W + (size_t)row0 * nb;
    const BlockQ5_K* w_row1 = has1 ? (w_row0 + nb) : w_row0;
    const DevQ8_1*   x_row  = X + (size_t)m * (nb * 8);

    int sb_group = lane >> 3; // 0..3
    int sub_lane = lane & 7;  // 0..7
    int shift1   = sb_group * 2;

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        // Issue BOTH rows' weight loads back-to-back, then load X ONCE shared across both rows!
        int qlo0, qhi0, qlo1, qhi1;
        float d_sc1_0, d_sc2_0, m_mn1_0, m_mn2_0;
        float d_sc1_1, d_sc2_1, m_mn1_1, m_mn2_1;
        d_load_q5_k_lane(w_row0 + b, sb_group, sub_lane, lane, shift1, qlo0, qhi0, d_sc1_0, d_sc2_0, m_mn1_0, m_mn2_0);
        d_load_q5_k_lane(w_row1 + b, sb_group, sub_lane, lane, shift1, qlo1, qhi1, d_sc1_1, d_sc2_1, m_mn1_1, m_mn2_1);

        const DevQ8_1* xlo_b = x_row + b * 8 + sb_group * 2;
        const DevQ8_1* xhi_b = xlo_b + 1;
        int xlo4 = __ldg(reinterpret_cast<const int*>(xlo_b->qs + sub_lane * 4));
        int xhi4 = __ldg(reinterpret_cast<const int*>(xhi_b->qs + sub_lane * 4));
        float2 ds_lo = __ldg(reinterpret_cast<const float2*>(&xlo_b->d));
        float2 ds_hi = __ldg(reinterpret_cast<const float2*>(&xhi_b->d));

        acc0 = fmaf(d_sc1_0 * ds_lo.x, (float)__dp4a(qlo0, xlo4, 0), acc0);
        acc0 = fmaf(d_sc2_0 * ds_hi.x, (float)__dp4a(qhi0, xhi4, 0), acc0);
        acc1 = fmaf(d_sc1_1 * ds_lo.x, (float)__dp4a(qlo1, xlo4, 0), acc1);
        acc1 = fmaf(d_sc2_1 * ds_hi.x, (float)__dp4a(qhi1, xhi4, 0), acc1);
        if (sub_lane == 0) {
            acc0 = fmaf(-m_mn1_0, ds_lo.y, fmaf(-m_mn2_0, ds_hi.y, acc0));
            acc1 = fmaf(-m_mn1_1, ds_lo.y, fmaf(-m_mn2_1, ds_hi.y, acc1));
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        if constexpr (ACCUM) {
            Y[(size_t)m * N + row0] += scale * acc0;
            if (has1) Y[(size_t)m * N + row0 + 1] += scale * acc1;
        } else {
            Y[(size_t)m * N + row0] = acc0;
            if (has1) Y[(size_t)m * N + row0 + 1] = acc1;
        }
    }
}

// High-BW Q6_K DP4A GEMV (2 rows/warp -> shared X_q8, used by LM Head 417 MB + hc_up!)
template <bool ACCUM>
__global__ void linear_q6_k_dp4a_kernel(const BlockQ6_K* __restrict__ W, const DevQ8_1* __restrict__ X,
                                        float* __restrict__ Y, int N, int K, float scale) {
    int row0 = (blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5)) * 2;
    int m    = blockIdx.y;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int lane = threadIdx.x & 31;

    int nb = K >> 8;
    const BlockQ6_K* w_row0 = W + (size_t)row0 * nb;
    const BlockQ6_K* w_row1 = has1 ? (w_row0 + nb) : w_row0;
    const DevQ8_1*   x_row  = X + (size_t)m * (nb * 8);

    int half = lane >> 4;
    int pair = (lane >> 3) & 1;
    int w4i  = lane & 7;
    int is   = w4i >> 2;
    uint32_t sh_lo = (pair == 0) ? 0 : 2;
    uint32_t sh_hi = (pair == 0) ? 4 : 6;
    int sb_a = half * 4 + pair;
    int sb_b = half * 4 + pair + 2;
    int sc_a_idx = half * 8 + is + pair * 2;
    int sc_b_idx = sc_a_idx + 4;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const DevQ8_1* xa = x_row + b * 8 + sb_a;
        const DevQ8_1* xb = x_row + b * 8 + sb_b;
        int xa4 = *reinterpret_cast<const int*>(xa->qs + w4i * 4);
        int xb4 = *reinterpret_cast<const int*>(xb->qs + w4i * 4);
        float xad = xa->d, xbd = xb->d;

        // Row 0
        {
            const BlockQ6_K* blk = w_row0 + b;
            float d = d_fp16_to_f32(__ldg(&blk->d));
            const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(blk->ql + half * 64 + pair * 32 + w4i * 4);
            const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(blk->qh + half * 32 + w4i * 4);
            uint32_t ql4 = (uint32_t)__ldg(ql16) | ((uint32_t)__ldg(ql16 + 1) << 16);
            uint32_t qh4 = (uint32_t)__ldg(qh16) | ((uint32_t)__ldg(qh16 + 1) << 16);
            uint32_t q_a_u = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh_lo) & 0x03030303u) << 4);
            uint32_t q_b_u = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh_hi) & 0x03030303u) << 4);
            int q_a = (int)(((q_a_u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            int q_b = (int)(((q_b_u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            int dpa = __dp4a(q_a, xa4, 0) * (int)__ldg(&blk->scales[sc_a_idx]);
            int dpb = __dp4a(q_b, xb4, 0) * (int)__ldg(&blk->scales[sc_b_idx]);
            acc0 += d * (xad * (float)dpa + xbd * (float)dpb);
        }
        // Row 1
        if (has1) {
            const BlockQ6_K* blk = w_row1 + b;
            float d = d_fp16_to_f32(__ldg(&blk->d));
            const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(blk->ql + half * 64 + pair * 32 + w4i * 4);
            const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(blk->qh + half * 32 + w4i * 4);
            uint32_t ql4 = (uint32_t)__ldg(ql16) | ((uint32_t)__ldg(ql16 + 1) << 16);
            uint32_t qh4 = (uint32_t)__ldg(qh16) | ((uint32_t)__ldg(qh16 + 1) << 16);
            uint32_t q_a_u = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh_lo) & 0x03030303u) << 4);
            uint32_t q_b_u = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh_hi) & 0x03030303u) << 4);
            int q_a = (int)(((q_a_u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            int q_b = (int)(((q_b_u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            int dpa = __dp4a(q_a, xa4, 0) * (int)__ldg(&blk->scales[sc_a_idx]);
            int dpb = __dp4a(q_b, xb4, 0) * (int)__ldg(&blk->scales[sc_b_idx]);
            acc1 += d * (xad * (float)dpa + xbd * (float)dpb);
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        if constexpr (ACCUM) {
            Y[(size_t)m * N + row0] += scale * acc0;
            if (has1) Y[(size_t)m * N + row0 + 1] += scale * acc1;
        } else {
            Y[(size_t)m * N + row0] = acc0;
            if (has1) Y[(size_t)m * N + row0 + 1] = acc1;
        }
    }
}

template <bool ACCUM>
__global__ void linear_iq4_xs_dp4a_kernel(const BlockIQ4_XS* __restrict__ W, const DevQ8_1* __restrict__ X,
                                          float* __restrict__ Y, int N, int K, float scale) {
    int row = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    int m   = blockIdx.y;
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    int lut_val = d_iq4nl_lut_init(lane);

    int nb = K >> 8;
    const BlockIQ4_XS* w_row = W + (size_t)row * nb;
    const DevQ8_1*     x_row = X + (size_t)m * (nb * 8);

    int ib  = lane >> 2; // 0..7 sub-block
    int sub = lane & 3;  // 0..3 -> 4 bytes of qs (4 lo + 4 hi elems!)

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockIQ4_XS* blk = w_row + b;
        float d = d_fp16_to_f32(blk->d);
        int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) |
                 (((blk->scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);

        uint32_t q4b;
        memcpy(&q4b, blk->qs + ib * 16 + sub * 4, 4);
        int wlo = d_iq4nl_pack4(q4b, lut_val);
        int whi = d_iq4nl_pack4(q4b >> 4, lut_val);

        const DevQ8_1* xb = x_row + b * 8 + ib;
        int xlo4, xhi4;
        memcpy(&xlo4, xb->qs + sub * 4, 4);
        memcpy(&xhi4, xb->qs + 16 + sub * 4, 4);

        int dp = __dp4a(wlo, xlo4, 0) + __dp4a(whi, xhi4, 0);
        acc += (dl * xb->d) * (float)dp;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (ACCUM) Y[(size_t)m * N + row] += scale * acc;
        else Y[(size_t)m * N + row] = acc;
    }
}

// ============================================================================
// High-BW SOA-Packed MoE Expert GPU Kernels (Warp-Reg LUT + DP4A!)
// Jumps from 29 GB/s -> 240-300 GB/s (~10x faster)!
// ============================================================================

__device__ __forceinline__ float soa_dot_iq4_xs_dp4a(
    const uint8_t* qs, const MetaIQ4_XS* meta, const DevQ8_1* x_row, int K, int lane, int lut_val) {
    int nb = K >> 8;
    int ib = lane >> 2;
    int sub = lane & 3;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const MetaIQ4_XS m = meta[b];
        float d = d_fp16_to_f32(m.d);
        int ls = ((m.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) |
                 (((m.scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);

        uint32_t q4b = __ldg(reinterpret_cast<const uint32_t*>(qs + b * 128 + ib * 16 + sub * 4));
        int wlo = d_iq4nl_pack4(q4b, lut_val);
        int whi = d_iq4nl_pack4(q4b >> 4, lut_val);

        const DevQ8_1* xb = x_row + b * 8 + ib;
        int xlo4 = *reinterpret_cast<const int*>(xb->qs + sub * 4);
        int xhi4 = *reinterpret_cast<const int*>(xb->qs + 16 + sub * 4);

        int dp = __dp4a(wlo, xlo4, 0) + __dp4a(whi, xhi4, 0);
        acc += (dl * xb->d) * (float)dp;
    }
    return warp_sum(acc);
}

__device__ __forceinline__ void soa_dot_iq4_xs_pair_dp4a(
    const uint8_t* g_qs, const MetaIQ4_XS* g_meta,
    const uint8_t* u_qs, const MetaIQ4_XS* u_meta,
    const DevQ8_1* x_row, int K, int lane, float& out_g, float& out_u) {
    int nb = K >> 8;
    int ib = lane >> 2;
    int sub = lane & 3;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = 0; b < nb; ++b) {
        // Load X once and share across Gate and Up!
        const DevQ8_1* xb = x_row + b * 8 + ib;
        int xlo4 = *reinterpret_cast<const int*>(xb->qs + sub * 4);
        int xhi4 = *reinterpret_cast<const int*>(xb->qs + 16 + sub * 4);
        float xd = xb->d;

        // Gate
        {
            const uint32_t* gm32 = reinterpret_cast<const uint32_t*>(g_meta + b);
            uint32_t d_sh = __ldg(gm32);
            uint32_t sl32 = __ldg(gm32 + 1);
            float d = d_fp16_to_f32((uint16_t)(d_sh & 0xFFFFu));
            uint32_t sh = d_sh >> 16;
            int ls = (int)(((sl32 >> (4 * ib)) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4));
            float dl = d * (float)(ls - 32);

            uint32_t q4b = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + ib * 16 + sub * 4));
            int wlo = d_iq4nl_pack4(q4b, 0);
            int whi = d_iq4nl_pack4(q4b >> 4, 0);
            int dp = __dp4a(wlo, xlo4, 0) + __dp4a(whi, xhi4, 0);
            acc_g += (dl * xd) * (float)dp;
        }
        // Up
        {
            const uint32_t* um32 = reinterpret_cast<const uint32_t*>(u_meta + b);
            uint32_t d_sh = __ldg(um32);
            uint32_t sl32 = __ldg(um32 + 1);
            float d = d_fp16_to_f32((uint16_t)(d_sh & 0xFFFFu));
            uint32_t sh = d_sh >> 16;
            int ls = (int)(((sl32 >> (4 * ib)) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4));
            float dl = d * (float)(ls - 32);

            uint32_t q4b = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + ib * 16 + sub * 4));
            int wlo = d_iq4nl_pack4(q4b, 0);
            int whi = d_iq4nl_pack4(q4b >> 4, 0);
            int dp = __dp4a(wlo, xlo4, 0) + __dp4a(whi, xhi4, 0);
            acc_u += (dl * xd) * (float)dp;
        }
    }
    out_g = warp_sum(acc_g);
    out_u = warp_sum(acc_u);
}

__device__ __forceinline__ float soa_dot_q4_k_dp4a(
    const uint8_t* qs, const MetaQ4_K* meta, const DevQ8_1* x_row, int K, int lane) {
    int nb = K >> 8;
    int sb_group = lane >> 3;
    int sub_lane = lane & 7;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint32_t* m32 = reinterpret_cast<const uint32_t*>(meta + b);
        uint32_t d_dm = __ldg(m32 + 0);
        uint32_t s0   = __ldg(m32 + 1);
        uint32_t s1   = __ldg(m32 + 2);
        uint32_t s2   = __ldg(m32 + 3);

        uint32_t q4b = __ldg(reinterpret_cast<const uint32_t*>(qs + b * 128 + sb_group * 32 + sub_lane * 4));
        int qlo = (int)(q4b & 0x0F0F0F0Fu);
        int qhi = (int)((q4b >> 4) & 0x0F0F0F0Fu);

        const DevQ8_1* xlo_b = x_row + b * 8 + sb_group * 2;
        const DevQ8_1* xhi_b = xlo_b + 1;
        int xlo4 = *reinterpret_cast<const int*>(xlo_b->qs + sub_lane * 4);
        int xhi4 = *reinterpret_cast<const int*>(xhi_b->qs + sub_lane * 4);

        int dlo = __dp4a(qlo, xlo4, 0);
        int dhi = __dp4a(qhi, xhi4, 0);
        dlo += __shfl_down_sync(0xFFFFFFFFu, dlo, 4);
        dlo += __shfl_down_sync(0xFFFFFFFFu, dlo, 2);
        dlo += __shfl_down_sync(0xFFFFFFFFu, dlo, 1);
        dhi += __shfl_down_sync(0xFFFFFFFFu, dhi, 4);
        dhi += __shfl_down_sync(0xFFFFFFFFu, dhi, 2);
        dhi += __shfl_down_sync(0xFFFFFFFFu, dhi, 1);

        if (sub_lane == 0) {
            uint8_t sc1, mn1, sc2, mn2;
            d_get_scale_min_k4_u32(sb_group * 2 + 0, s0, s1, s2, sc1, mn1);
            d_get_scale_min_k4_u32(sb_group * 2 + 1, s0, s1, s2, sc2, mn2);
            float d    = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu));
            float dmin = d_fp16_to_f32((uint16_t)(d_dm >> 16));
            acc += d * ((float)sc1 * xlo_b->d * (float)dlo + (float)sc2 * xhi_b->d * (float)dhi)
                 - dmin * ((float)mn1 * xlo_b->s + (float)mn2 * xhi_b->s);
        }
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    return acc;
}

__device__ __forceinline__ float soa_dot_q5_k_dp4a(
    const uint8_t* qs, const MetaQ5_K* meta, const DevQ8_1* x_row, int K, int lane) {
    int nb = K >> 8;
    int sb_group = lane >> 3;
    int sub_lane = lane & 7;
    int shift1 = sb_group * 2;
    int shift2 = sb_group * 2 + 1;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const MetaQ5_K& m = meta[b];
        float d = d_fp16_to_f32(m.d), dmin = d_fp16_to_f32(m.dmin);
        uint8_t sc1, mn1, sc2, mn2;
        d_get_scale_min_k4(sb_group * 2 + 0, m.scales, sc1, mn1);
        d_get_scale_min_k4(sb_group * 2 + 1, m.scales, sc2, mn2);

        uint32_t ql4 = *reinterpret_cast<const uint32_t*>(qs + b * 128 + sb_group * 32 + sub_lane * 4);
        uint32_t qh4;
        memcpy(&qh4, m.qh + sub_lane * 4, 4);
        int qlo = (int)((ql4 & 0x0F0F0F0Fu) | (((qh4 >> shift1) & 0x01010101u) << 4));
        int qhi = (int)(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> shift2) & 0x01010101u) << 4));

        const DevQ8_1* xlo_b = x_row + b * 8 + sb_group * 2;
        const DevQ8_1* xhi_b = xlo_b + 1;
        int xlo4, xhi4;
        memcpy(&xlo4, xlo_b->qs + sub_lane * 4, 4);
        memcpy(&xhi4, xhi_b->qs + sub_lane * 4, 4);

        int dlo = __dp4a(qlo, xlo4, 0);
        int dhi = __dp4a(qhi, xhi4, 0);
        dlo += __shfl_down_sync(0xFFFFFFFFu, dlo, 4);
        dlo += __shfl_down_sync(0xFFFFFFFFu, dlo, 2);
        dlo += __shfl_down_sync(0xFFFFFFFFu, dlo, 1);
        dhi += __shfl_down_sync(0xFFFFFFFFu, dhi, 4);
        dhi += __shfl_down_sync(0xFFFFFFFFu, dhi, 2);
        dhi += __shfl_down_sync(0xFFFFFFFFu, dhi, 1);

        if (sub_lane == 0) {
            acc += d * ((float)sc1 * xlo_b->d * (float)dlo + (float)sc2 * xhi_b->d * (float)dhi)
                 - dmin * ((float)mn1 * xlo_b->s + (float)mn2 * xhi_b->s);
        }
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    return acc;
}

__global__ void expert_gate_up_swiglu_soa_kernel(
    const uint8_t* __restrict__ blob, ExpertLayerLayout L,
    const DevQ8_1* __restrict__ X_q8, float* __restrict__ inter,
    int n_ff, int n_embd) {
    int r = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    if (r >= n_ff) return;
    int lane = threadIdx.x & 31;
    int lut_val = d_iq4nl_lut_init(lane);

    int nb = n_embd >> 8;
    size_t qs_row = (size_t)nb * 128;
    size_t meta_sz = (L.gu_dtype == DType::IQ4_XS) ? sizeof(MetaIQ4_XS) :
                     (L.gu_dtype == DType::Q4_K)   ? sizeof(MetaQ4_K) : sizeof(MetaQ5_K);
    size_t meta_row = (size_t)nb * meta_sz;

    const uint8_t* g_qs = blob + L.gu_qs_off + (size_t)(2 * r) * qs_row;
    const uint8_t* g_m  = blob + L.gu_meta_off + (size_t)(2 * r) * meta_row;
    const uint8_t* u_qs = g_qs + qs_row;
    const uint8_t* u_m  = g_m  + meta_row;

    float g = 0.0f, u = 0.0f;
    if (L.gu_dtype == DType::IQ4_XS) {
        soa_dot_iq4_xs_pair_dp4a(g_qs, reinterpret_cast<const MetaIQ4_XS*>(g_m),
                                 u_qs, reinterpret_cast<const MetaIQ4_XS*>(u_m), X_q8, n_embd, lane, g, u);
    } else if (L.gu_dtype == DType::Q4_K) {
        g = soa_dot_q4_k_dp4a(g_qs, reinterpret_cast<const MetaQ4_K*>(g_m), X_q8, n_embd, lane);
        u = soa_dot_q4_k_dp4a(u_qs, reinterpret_cast<const MetaQ4_K*>(u_m), X_q8, n_embd, lane);
    } else {
        g = soa_dot_q5_k_dp4a(g_qs, reinterpret_cast<const MetaQ5_K*>(g_m), X_q8, n_embd, lane);
        u = soa_dot_q5_k_dp4a(u_qs, reinterpret_cast<const MetaQ5_K*>(u_m), X_q8, n_embd, lane);
    }
    if (lane == 0) inter[r] = d_silu(g) * u;
}

__global__ void expert_down_accum_soa_kernel(
    const uint8_t* __restrict__ blob, ExpertLayerLayout L,
    const DevQ8_1* __restrict__ inter_q8, float* __restrict__ Y_accum, float router_w,
    int n_embd, int n_ff) {
    int r = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    if (r >= n_embd) return;
    int lane = threadIdx.x & 31;
    int lut_val = d_iq4nl_lut_init(lane);

    int nb = n_ff >> 8;
    size_t qs_row = (size_t)nb * 128;
    size_t meta_sz = (L.d_dtype == DType::IQ4_XS) ? sizeof(MetaIQ4_XS) :
                     (L.d_dtype == DType::Q4_K)   ? sizeof(MetaQ4_K) : sizeof(MetaQ5_K);
    size_t meta_row = (size_t)nb * meta_sz;

    const uint8_t* qs = blob + L.d_qs_off + (size_t)r * qs_row;
    const uint8_t* m  = blob + L.d_meta_off + (size_t)r * meta_row;

    float v = 0.0f;
    if (L.d_dtype == DType::IQ4_XS) {
        v = soa_dot_iq4_xs_dp4a(qs, reinterpret_cast<const MetaIQ4_XS*>(m), inter_q8, n_ff, lane, lut_val);
    } else if (L.d_dtype == DType::Q4_K) {
        v = soa_dot_q4_k_dp4a(qs, reinterpret_cast<const MetaQ4_K*>(m), inter_q8, n_ff, lane);
    } else {
        v = soa_dot_q5_k_dp4a(qs, reinterpret_cast<const MetaQ5_K*>(m), inter_q8, n_ff, lane);
    }
    if (lane == 0) Y_accum[r] += router_w * v;
}

// ============================================================================
// Hyper-Connections (mHC, k=4) Kernels
// ============================================================================

__global__ void hc_init_kernel(const float* __restrict__ embd, float* __restrict__ res_hc,
                               int M, int n_embd, int hc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * hc * n_embd;
    if (idx >= total) return;
    int i = idx % n_embd;
    int m = idx / (hc * n_embd);
    res_hc[idx] = embd[m * n_embd + i];
}

__global__ void hc_grouped_rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w_norm,
                                           float* __restrict__ xn, DevQ8_1* __restrict__ q8_xn,
                                           int M, int hc, int n_embd, float eps) {
    int stream_id = blockIdx.x;
    int c = stream_id % hc;
    const float* xs = x  + (size_t)stream_id * n_embd;
    const float* ws = w_norm + (size_t)c * n_embd;
    float* ys       = xn + (size_t)stream_id * n_embd;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb   = n_embd >> 5;

    __shared__ float smem[8];
    float ss = 0.0f;
    for (int b = wid; b < nb; b += 8) {
        float v = xs[b * 32 + lane];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = smem[0];
    DevQ8_1* q8_dst = q8_xn ? (q8_xn + (size_t)stream_id * nb) : nullptr;
    for (int b = wid; b < nb; b += 8) {
        int i = b * 32 + lane;
        float yv = xs[i] * inv * ws[i];
        ys[i] = yv;
        if (q8_dst) d_store_q8_1_warp(yv, q8_dst + b, lane);
    }
}

// Fused Post-Attn HC Combine + Next Pre-FFN HC Grouped RMSNorm + Q8_1 Quantize (1 kernel instead of 3!)
__global__ void hc_combine_and_norm_kernel(float* __restrict__ res_hc, const float* __restrict__ block_out,
                                           const float* __restrict__ inject, const float* __restrict__ next_w_norm,
                                           float* __restrict__ xn, DevQ8_1* __restrict__ q8_xn,
                                           int M, int hc, int n_embd, float eps) {
    int stream_id = blockIdx.x;
    int m = stream_id / hc;
    int c = stream_id % hc;
    float* rs       = res_hc + (size_t)stream_id * n_embd;
    const float* bo = block_out + (size_t)m * n_embd;
    const float* ws = next_w_norm + (size_t)c * n_embd;
    float* ys       = xn + (size_t)stream_id * n_embd;
    float w_inj     = 2.0f * d_sigmoid(inject[m * hc + c]);

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb   = n_embd >> 5; // 64 for n_embd=2048 -> 8 blocks per warp!

    float v_reg[8];
    __shared__ float smem[8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int b = wid + k * 8;
        if (b < nb) {
            int i = b * 32 + lane;
            float v = rs[i] + bo[i] * w_inj;
            rs[i] = v;
            v_reg[k] = v;
            ss += v * v;
        }
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = smem[0];
    DevQ8_1* q8_dst = q8_xn ? (q8_xn + (size_t)stream_id * nb) : nullptr;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int b = wid + k * 8;
        if (b < nb) {
            int i = b * 32 + lane;
            float yv = v_reg[k] * inv * ws[i];
            ys[i] = yv;
            if (q8_dst) d_store_q8_1_warp(yv, q8_dst + b, lane);
        }
    }
}

__global__ void hc_scale_silu_split_kernel(const float* __restrict__ lo_inject,
                                           float* __restrict__ lo_silu, float* __restrict__ inject,
                                           DevQ8_1* __restrict__ q8_lo, int M, int hc_lr, int hc) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int total_cols = hc_lr + hc;
    float inv_hc = 1.0f / (float)hc;
    const float* src = lo_inject + (size_t)m * total_cols;
    if (tid < hc_lr) {
        float yv = d_silu(src[tid] * inv_hc);
        lo_silu[(size_t)m * hc_lr + tid] = yv;
        if (q8_lo) d_store_q8_1_warp(yv, q8_lo + (size_t)m * (hc_lr >> 5) + (tid >> 5), tid & 31);
    }
    if (tid < hc) {
        inject[(size_t)m * hc + tid] = src[hc_lr + tid] * inv_hc;
    }
}

__global__ void hc_scale_silu_kernel(const float* __restrict__ lo_in, float* __restrict__ lo_silu,
                                     DevQ8_1* __restrict__ q8_lo, int M, int hc_lr, float inv_hc) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    if (tid < hc_lr) {
        float yv = d_silu(lo_in[(size_t)m * hc_lr + tid] * inv_hc);
        lo_silu[(size_t)m * hc_lr + tid] = yv;
        if (q8_lo) d_store_q8_1_warp(yv, q8_lo + (size_t)m * (hc_lr >> 5) + (tid >> 5), tid & 31);
    }
}

__global__ void hc_gate_collapse_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                        float* __restrict__ mixed, DevQ8_1* __restrict__ q8_mixed,
                                        int M, int hc, int n_embd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * n_embd) return;
    int m = idx / n_embd;
    int i = idx % n_embd;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        int off = (m * hc + c) * n_embd + i;
        sum += xn[off] * d_sigmoid(gate[off]);
    }
    float yv = sum * (1.0f / (float)hc);
    mixed[idx] = yv;
    if (q8_mixed) d_store_q8_1_warp(yv, q8_mixed + (idx >> 5), threadIdx.x & 31);
}

__global__ void hc_combine_kernel(float* __restrict__ res_hc, const float* __restrict__ block_out,
                                  const float* __restrict__ inject, int M, int hc, int n_embd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * hc * n_embd) return;
    int i = idx % n_embd;
    int tmp = idx / n_embd;
    int c = tmp % hc;
    int m = tmp / hc;
    float w = 2.0f * d_sigmoid(inject[m * hc + c]);
    res_hc[idx] += block_out[m * n_embd + i] * w;
}

// Single-CTA Fused HC Scale + SiLU + Optional Split + Direct DevQ8_1 Quantization (hc_lr == 256, M <= 8)
template <bool HAS_INJECT>
__global__ void __launch_bounds__(256)
hc_scale_silu_split_q8_single_cta_kernel(
    const float* __restrict__ lo_inject,
    float* __restrict__ lo_silu,
    DevQ8_1* __restrict__ q8_lo,
    float* __restrict__ inject,
    int M, int hc) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int total_cols = HAS_INJECT ? (256 + hc) : 256;
    const float inv_hc = 1.0f / (float)hc;

    for (int m = 0; m < M; ++m) {
        const float* src = lo_inject + (size_t)m * total_cols;
        float yv = d_silu(__ldg(src + tid) * inv_hc);
        lo_silu[(size_t)m * 256 + tid] = yv;
        if (q8_lo) {
            d_store_q8_1_warp(yv, q8_lo + (size_t)m * 8 + wid, lane);
        }
        if constexpr (HAS_INJECT) {
            if (tid < hc) {
                inject[(size_t)m * hc + tid] = __ldg(src + 256 + tid) * inv_hc;
            }
        }
    }
}

// 4-word (16B) Q6_K loader for 8-lanes-per-column fused hc_up + gate_collapse + Q8_1
// ALIGN_MODE == 1: 4B-aligned BlockQ6_K* (4x uint32); ALIGN_MODE == 2: 2 mod 4 (lo16 + 3x uint32 + hi16)
template <int ALIGN_MODE>
__device__ __forceinline__ void d_load_q6_k_4x(
    const BlockQ6_K* __restrict__ blk, int ql_base, int qh_base,
    uint32_t sh_a, uint32_t sh_b, int sc_a_idx, int sc_b_idx,
    int qa[4], int qb[4], float& d_sca, float& d_scb) {
    float d = d_fp16_to_f32(__ldg(&blk->d));
    d_sca = d * (float)(int)__ldg(&blk->scales[sc_a_idx]);
    d_scb = d * (float)(int)__ldg(&blk->scales[sc_b_idx]);
    const uint8_t* ql_p = blk->ql + ql_base;
    const uint8_t* qh_p = blk->qh + qh_base;
    uint32_t ql[4], qh[4];
    if constexpr (ALIGN_MODE == 1) {
        const uint32_t* ql32 = reinterpret_cast<const uint32_t*>(ql_p);
        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(qh_p);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            ql[k] = __ldg(ql32 + k);
            qh[k] = __ldg(qh32 + k);
        }
    } else {
        const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(ql_p);
        const uint32_t* ql32 = reinterpret_cast<const uint32_t*>(ql_p + 2);
        uint32_t a0 = __ldg(ql16);
        uint32_t m0 = __ldg(ql32 + 0);
        uint32_t m1 = __ldg(ql32 + 1);
        uint32_t m2 = __ldg(ql32 + 2);
        uint32_t a4 = __ldg(ql16 + 7);
        ql[0] = a0 | (m0 << 16);
        ql[1] = (m0 >> 16) | (m1 << 16);
        ql[2] = (m1 >> 16) | (m2 << 16);
        ql[3] = (m2 >> 16) | (a4 << 16);

        const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(qh_p);
        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(qh_p + 2);
        uint32_t b0 = __ldg(qh16);
        uint32_t n0 = __ldg(qh32 + 0);
        uint32_t n1 = __ldg(qh32 + 1);
        uint32_t n2 = __ldg(qh32 + 2);
        uint32_t b4 = __ldg(qh16 + 7);
        qh[0] = b0 | (n0 << 16);
        qh[1] = (n0 >> 16) | (n1 << 16);
        qh[2] = (n1 >> 16) | (n2 << 16);
        qh[3] = (n2 >> 16) | (b4 << 16);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t qa_u80 = ((ql[k] & 0x0F0F0F0Fu) | 0x80808080u) | ((qh[k] << sh_a) & 0x30303030u);
        uint32_t qb_u80 = (((ql[k] >> 4) & 0x0F0F0F0Fu) | 0x80808080u) | ((qh[k] >> sh_b) & 0x30303030u);
        qa[k] = (int)((qa_u80 - 0x20202020u) ^ 0x80808080u);
        qb[k] = (int)((qb_u80 - 0x20202020u) ^ 0x80808080u);
    }
}

__device__ __forceinline__ uint32_t d_smem_ld_u32_2b(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
}

// Fused HC Up-Projection (Q6_K, hc=4, hc_lr=256) + Sigmoid Gate Collapse + Q8_1 Quantize (M=1..4 optimal!)
// 1 CTA = 32 output cols (1 exact DevQ8_1 block), 8 warps (256 threads), 8 lanes/col (4 cols/warp).
// Even warps take even cols, odd warps take odd cols -> 100% divergence-free 4B/2B alignment!
template <int BM>
__global__ void __launch_bounds__(256)
hc_up_gate_collapse_q6k_8lpc_kernel(
    const BlockQ6_K* __restrict__ W,
    const DevQ8_1* __restrict__ X,
    const float* __restrict__ d_xn,
    float* __restrict__ d_mixed,
    DevQ8_1* __restrict__ q8_mixed,
    int M, int n_embd) {
    const int c0   = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7
    const int lane = tid & 31;

    const int c_in_w  = lane >> 3;       // 0..3
    const int lid     = lane & 7;        // 0..7
    const int half    = lid >> 2;
    const int pair    = (lid >> 1) & 1;
    const int is      = lid & 1;
    const int ql_base = half * 64 + pair * 32 + is * 16;
    const int qh_base = half * 32 + is * 16;
    const uint32_t sh_a = (pair == 0) ? 4u : 2u;
    const uint32_t sh_b = (pair == 0) ? 0u : 2u;
    const int sb_a     = half * 4 + pair;
    const int sb_b     = sb_a + 2;
    const int sc_a_idx = half * 8 + pair * 2 + is;
    const int sc_b_idx = sc_a_idx + 4;

    const int cl = (wid >> 1) * 8 + c_in_w * 2 + (wid & 1);

    __shared__ int   s_xqs[BM][8][8];
    __shared__ float s_xd[BM][8];
    __shared__ float s_gate[4][BM][32];

    const int n_x_words = M * 64;
    for (int idx = tid; idx < n_x_words; idx += 256) {
        int m_i = idx >> 6, b_i = (idx >> 3) & 7, w_i = idx & 7;
        const DevQ8_1* xb = X + m_i * 8 + b_i;
        s_xqs[m_i][b_i][w_i] = __ldg(reinterpret_cast<const int*>(xb->qs + w_i * 4));
        if (w_i == 0) s_xd[m_i][b_i] = __ldg(&xb->d);
    }
    __syncthreads();

    const int k0 = is * 4;
    auto run_h = [&]<int AM>() {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const BlockQ6_K* blk = W + (size_t)h * n_embd + c0 + cl;
            int qa[4], qb[4];
            float d_sca, d_scb;
            d_load_q6_k_4x<AM>(blk, ql_base, qh_base, sh_a, sh_b, sc_a_idx, sc_b_idx, qa, qb, d_sca, d_scb);

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (BM <= 5 || t < M) {
                    int dpa = __dp4a(qa[0], s_xqs[t][sb_a][k0 + 0], 0);
                    dpa     = __dp4a(qa[1], s_xqs[t][sb_a][k0 + 1], dpa);
                    dpa     = __dp4a(qa[2], s_xqs[t][sb_a][k0 + 2], dpa);
                    dpa     = __dp4a(qa[3], s_xqs[t][sb_a][k0 + 3], dpa);
                    int dpb = __dp4a(qb[0], s_xqs[t][sb_b][k0 + 0], 0);
                    dpb     = __dp4a(qb[1], s_xqs[t][sb_b][k0 + 1], dpb);
                    dpb     = __dp4a(qb[2], s_xqs[t][sb_b][k0 + 2], dpb);
                    dpb     = __dp4a(qb[3], s_xqs[t][sb_b][k0 + 3], dpb);
                    float v = fmaf(d_sca * s_xd[t][sb_a], (float)dpa,
                                   (d_scb * s_xd[t][sb_b]) * (float)dpb);
                    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
                    if (lid == 0) s_gate[h][t][cl] = v;
                }
            }
        }
    };
    // Warp-uniform & loop-invariant across h=0..3 since (n_embd & 31)==0 -> (h*n_embd*210) % 4 == 0!
    if ((((uintptr_t)(W + c0 + cl)) & 3u) == 0u) run_h.template operator()<1>();
    else                                         run_h.template operator()<2>();

    __syncthreads();

    if (wid < M) {
        const int t   = wid;
        const int col = c0 + lane;
        float sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float xn_v = __ldg(d_xn + ((size_t)(t * 4 + h) * n_embd + col));
            sum = fmaf(xn_v, d_sigmoid(s_gate[h][t][lane]), sum);
        }
        float yv = sum * 0.25f;
        d_mixed[(size_t)t * n_embd + col] = yv;
        if (q8_mixed) d_store_q8_1_warp(yv, q8_mixed + (size_t)t * (n_embd >> 5) + (c0 >> 5), lane);
    }
}

// Zero-Shuffle Coalesced uint4->SMEM Fused HC Up + Gate Collapse + Q8_1 (M=5..8 optimal, 16B-aligned W!)
// 1 CTA = 32 output cols, 8 warps split K=256 into 8x 32-elem chunks, lane = col -> ZERO __shfl!
template <int BM>
__global__ void __launch_bounds__(256)
hc_up_gate_collapse_q6k_zoshfl_kernel(
    const BlockQ6_K* __restrict__ W,
    const DevQ8_1* __restrict__ X,
    const float* __restrict__ d_xn,
    float* __restrict__ d_mixed,
    DevQ8_1* __restrict__ q8_mixed,
    int M, int n_embd) {
    const int c0   = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31 = column index

    const int qtr  = wid >> 1;
    const int is   = wid & 1;
    const int half = qtr >> 1;
    const int pair = qtr & 1;
    const int ql_base = half * 64 + pair * 32 + is * 16;
    const int qh_base = half * 32 + is * 16;
    const uint32_t sh_a = (pair == 0) ? 4u : 2u;
    const uint32_t sh_b = (pair == 0) ? 0u : 2u;
    const int sb_a     = half * 4 + pair;
    const int sb_b     = sb_a + 2;
    const int sc_a_idx = half * 8 + pair * 2 + is;
    const int sc_b_idx = sc_a_idx + 4;

    __shared__ alignas(16) uint8_t s_w[6720]; // 32 * 210 B = 420 uint4
    __shared__ int   s_xqs[BM][8][8];
    __shared__ float s_xd[BM][8];
    __shared__ float s_part[8][BM][32];

    const int n_x_words = M * 64;
    for (int idx = tid; idx < n_x_words; idx += 256) {
        int m_i = idx >> 6, b_i = (idx >> 3) & 7, w_i = idx & 7;
        const DevQ8_1* xb = X + m_i * 8 + b_i;
        s_xqs[m_i][b_i][w_i] = __ldg(reinterpret_cast<const int*>(xb->qs + w_i * 4));
        if (w_i == 0) s_xd[m_i][b_i] = __ldg(&xb->d);
    }

    float mix_reg = 0.0f;
    const int k0 = is * 4;

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint4* w_src = reinterpret_cast<const uint4*>(W + (size_t)h * n_embd + c0);
        uint4* w_dst = reinterpret_cast<uint4*>(s_w);
        w_dst[tid] = __ldg(w_src + tid);
        if (tid + 256 < 420) w_dst[tid + 256] = __ldg(w_src + tid + 256);
        __syncthreads();

        const BlockQ6_K* blk = reinterpret_cast<const BlockQ6_K*>(s_w + lane * 210);
        float d = d_fp16_to_f32(blk->d);
        float d_sca = d * (float)(int)blk->scales[sc_a_idx];
        float d_scb = d * (float)(int)blk->scales[sc_b_idx];

        int qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3;
        auto unpack1 = [&](int k, int& qao, int& qbo) {
            uint32_t ql4 = d_smem_ld_u32_2b(blk->ql + ql_base + k * 4);
            uint32_t qh4 = d_smem_ld_u32_2b(blk->qh + qh_base + k * 4);
            uint32_t qa_u80 = ((ql4 & 0x0F0F0F0Fu) | 0x80808080u) | ((qh4 << sh_a) & 0x30303030u);
            uint32_t qb_u80 = (((ql4 >> 4) & 0x0F0F0F0Fu) | 0x80808080u) | ((qh4 >> sh_b) & 0x30303030u);
            qao = (int)((qa_u80 - 0x20202020u) ^ 0x80808080u);
            qbo = (int)((qb_u80 - 0x20202020u) ^ 0x80808080u);
        };
        unpack1(0, qa0, qb0);
        unpack1(1, qa1, qb1);
        unpack1(2, qa2, qb2);
        unpack1(3, qa3, qb3);

        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < M) {
                int dpa = __dp4a(qa0, s_xqs[t][sb_a][k0 + 0], 0);
                dpa     = __dp4a(qa1, s_xqs[t][sb_a][k0 + 1], dpa);
                dpa     = __dp4a(qa2, s_xqs[t][sb_a][k0 + 2], dpa);
                dpa     = __dp4a(qa3, s_xqs[t][sb_a][k0 + 3], dpa);
                int dpb = __dp4a(qb0, s_xqs[t][sb_b][k0 + 0], 0);
                dpb     = __dp4a(qb1, s_xqs[t][sb_b][k0 + 1], dpb);
                dpb     = __dp4a(qb2, s_xqs[t][sb_b][k0 + 2], dpb);
                dpb     = __dp4a(qb3, s_xqs[t][sb_b][k0 + 3], dpb);
                s_part[wid][t][lane] = fmaf(d_sca * s_xd[t][sb_a], (float)dpa,
                                            (d_scb * s_xd[t][sb_b]) * (float)dpb);
            }
        }
        __syncthreads();

        if (wid < M) {
            const int t = wid;
            float g = ((s_part[0][t][lane] + s_part[1][t][lane]) + (s_part[2][t][lane] + s_part[3][t][lane])) +
                      ((s_part[4][t][lane] + s_part[5][t][lane]) + (s_part[6][t][lane] + s_part[7][t][lane]));
            float xn_v = __ldg(d_xn + ((size_t)(t * 4 + h) * n_embd + c0 + lane));
            mix_reg = fmaf(xn_v, d_sigmoid(g), mix_reg);
        }
        if (h < 3) __syncthreads();
    }

    if (wid < M) {
        const int t = wid;
        float yv = mix_reg * 0.25f;
        d_mixed[(size_t)t * n_embd + c0 + lane] = yv;
        if (q8_mixed) d_store_q8_1_warp(yv, q8_mixed + (size_t)t * (n_embd >> 5) + (c0 >> 5), lane);
    }
}

// ============================================================================
// Layer-1 PLE Kernels
// ============================================================================

__global__ void ple_gate_and_norm_kernel(
    const float* __restrict__ res_hc,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    float* __restrict__ gated_out,
    float* __restrict__ norm_gated_out,
    int M, int hc, int n_embd, float eps) {
    int stream_id = blockIdx.x;
    int m = stream_id / hc;
    int c = stream_id % hc;
    const float* h_s = res_hc + (size_t)stream_id * n_embd;
    const float* k_s = key    + (size_t)stream_id * n_embd;
    const float* v_s = value  + (size_t)m * n_embd;
    const float* nk  = norm_key   + (size_t)c * n_embd;
    const float* nq  = norm_query + (size_t)c * n_embd;
    const float* nc  = norm_conv  + (size_t)c * n_embd;

    __shared__ float sk[8], sq[8], sdot[8], sv[8];
    float kss = 0.0f, qss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float kv = k_s[i], qv = h_s[i];
        kss += kv * kv;
        qss += qv * qv;
    }
    kss = warp_sum(kss); qss = warp_sum(qss);
    if ((threadIdx.x & 31) == 0) { sk[threadIdx.x >> 5] = kss; sq[threadIdx.x >> 5] = qss; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) { tk += sk[w]; tq += sq[w]; }
        sk[0] = rsqrtf(tk / (float)n_embd + eps);
        sq[0] = rsqrtf(tq / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_k = sk[0], inv_q = sq[0];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        dot += (k_s[i] * inv_k * nk[i]) * (h_s[i] * inv_q * nq[i]);
    }
    dot = warp_sum(dot);
    if ((threadIdx.x & 31) == 0) sdot[threadIdx.x >> 5] = dot;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += sdot[w];
        float s = tot * rsqrtf((float)n_embd);
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        sdot[0] = d_sigmoid(sgn * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    }
    __syncthreads();
    float gate = sdot[0];

    float* g_dst = gated_out + (size_t)stream_id * n_embd;
    float gss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float gv = v_s[i] * gate;
        g_dst[i] = gv;
        gss += gv * gv;
    }
    gss = warp_sum(gss);
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = gss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tg = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tg += sv[w];
        sv[0] = rsqrtf(tg / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_g = sv[0];
    float* ng_dst = norm_gated_out + (size_t)stream_id * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        ng_dst[i] = g_dst[i] * inv_g * nc[i];
    }
}

template <bool IS_BF16>
__global__ void ple_dilated_conv_add_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ gated,
    const float* __restrict__ norm_gated,
    const uint16_t* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ ckpt_base, size_t ckpt_stride, int max_ckpts,
    int M, int hc_dim, int kern, int dil) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    int hist = (kern - 1) * dil;

    float w[4];
    for (int k = 0; k < kern; ++k) {
        uint16_t raw = conv_w[(size_t)ch * kern + k];
        w[k] = IS_BF16 ? d_bf16_to_f32(raw) : d_fp16_to_f32(raw);
    }

    float ring[16];
    for (int h = 0; h < hist; ++h) ring[h] = conv_state[(size_t)h * hc_dim + ch];

    for (int m = 0; m < M; ++m) {
        float cur_x = norm_gated[(size_t)m * hc_dim + ch];
        float sum = 0.0f;
        for (int k = 0; k < kern - 1; ++k) sum += w[k] * ring[hist - (kern - 1 - k) * dil];
        sum += w[kern - 1] * cur_x;
        res_hc[(size_t)m * hc_dim + ch] += gated[(size_t)m * hc_dim + ch] + d_silu(sum);
        for (int h = 0; h < hist - 1; ++h) ring[h] = ring[h + 1];
        ring[hist - 1] = cur_x;
        if (ckpt_base != nullptr && m < max_ckpts && m + 1 < M) {
            float* dst = ckpt_base + (size_t)m * ckpt_stride;
            for (int h = 0; h < hist; ++h) dst[(size_t)h * hc_dim + ch] = ring[h];
        }
    }
    for (int h = 0; h < hist; ++h) conv_state[(size_t)h * hc_dim + ch] = ring[h];
}

// ============================================================================
// Gated DeltaNet SSM Kernels (30 layers)
// ============================================================================

__global__ void deltanet_conv_silu_kernel(
    const float* __restrict__ qkvz, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ v_out,
    float* __restrict__ ckpt_base, size_t ckpt_stride, int max_ckpts,
    int M, int key_dim, int val_dim, int conv_dim, int kern) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    int hist = kern - 1;
    int stride_qkvz = conv_dim + val_dim;

    float w[4];
    for (int k = 0; k < kern; ++k) w[k] = conv_w[(size_t)ch * kern + k];
    float ring[4];
    for (int h = 0; h < hist; ++h) ring[h] = conv_state[(size_t)h * conv_dim + ch];

    for (int m = 0; m < M; ++m) {
        float x = qkvz[(size_t)m * stride_qkvz + ch];
        float s = 0.0f;
        for (int k = 0; k < hist; ++k) s += w[k] * ring[k];
        s += w[hist] * x;
        float y = d_silu(s);
        if (ch < key_dim) q_out[(size_t)m * key_dim + ch] = y;
        else if (ch < 2 * key_dim) k_out[(size_t)m * key_dim + (ch - key_dim)] = y;
        else v_out[(size_t)m * val_dim + (ch - 2 * key_dim)] = y;
        for (int h = 0; h < hist - 1; ++h) ring[h] = ring[h + 1];
        ring[hist - 1] = x;
        if (ckpt_base != nullptr && m < max_ckpts && m + 1 < M) {
            float* dst = ckpt_base + (size_t)m * ckpt_stride;
            for (int h = 0; h < hist; ++h) dst[(size_t)h * conv_dim + ch] = ring[h];
        }
    }
    for (int h = 0; h < hist; ++h) conv_state[(size_t)h * conv_dim + ch] = ring[h];
}

__global__ void deltanet_l2_norm_and_gb_kernel(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ ba, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    float* __restrict__ g_out, float* __restrict__ beta_out,
    int M, int H_k, int H_v, int S, float eps) {
    int wid = blockIdx.x;
    int m   = wid / H_k;
    int hk  = wid % H_k;
    int lane = threadIdx.x & 31;

    float* qh = q + ((size_t)m * H_k + hk) * S;
    float* kh = k + ((size_t)m * H_k + hk) * S;

    float qss = 0.0f, kss = 0.0f;
    for (int i = lane; i < S; i += 32) {
        float qv = qh[i], kv = kh[i];
        qss += qv * qv; kss += kv * kv;
    }
    float inv_q = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum(qss) + eps), 0);
    float inv_k = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum(kss) + eps), 0);
    for (int i = lane; i < S; i += 32) { qh[i] *= inv_q; kh[i] *= inv_k; }

    if (hk == 0 && lane < H_v) {
        float b_raw = ba[(size_t)m * (2 * H_v) + lane];
        float a_raw = ba[(size_t)m * (2 * H_v) + H_v + lane];
        beta_out[(size_t)m * H_v + lane] = d_sigmoid(b_raw);
        g_out[(size_t)m * H_v + lane]    = d_softplus(a_raw + ssm_dt[lane]) * ssm_a[lane];
    }
}

__global__ void deltanet_recurrence_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    uint16_t* __restrict__ state, float* __restrict__ out,
    uint16_t* __restrict__ ckpt_base, size_t ckpt_stride, int max_ckpts,
    int M, int H_k, int H_v, int S) {
    int col   = blockIdx.x * 4 + (threadIdx.x >> 5);
    int h_idx = blockIdx.y;
    if (col >= S || h_idx >= H_v) return;
    int lane = threadIdx.x & 31;
    int hk   = h_idx % H_k;
    float scale = rsqrtf((float)S);

    size_t col_off = ((size_t)h_idx * S + col) * S;
    uint16_t* s_col = state + col_off;
    float s_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s_reg[r] = d_bf16_to_f32(s_col[r * 32 + lane]);

    for (int m = 0; m < M; ++m) {
        const float* qt = q + ((size_t)m * H_k + hk) * S;
        const float* kt = k + ((size_t)m * H_k + hk) * S;
        float v_col    = v[((size_t)m * H_v + h_idx) * S + col];
        float g_val    = expf(g[(size_t)m * H_v + h_idx]);
        float beta_val = beta[(size_t)m * H_v + h_idx];

        float k_reg[4], q_reg[4];
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = r * 32 + lane;
            k_reg[r] = kt[i];
            q_reg[r] = qt[i];
            kv_part += s_reg[r] * k_reg[r];
        }
        float kv_col = __shfl_sync(0xFFFFFFFFu, warp_sum(kv_part), 0);
        float delta  = (v_col - g_val * kv_col) * beta_val;

        float attn_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_reg[r] = g_val * s_reg[r] + k_reg[r] * delta;
            attn_part += s_reg[r] * q_reg[r];
        }
        float attn_col = warp_sum(attn_part);
        if (lane == 0) out[((size_t)m * H_v + h_idx) * S + col] = attn_col * scale;
        if (ckpt_base != nullptr && m < max_ckpts && m + 1 < M) {
            uint16_t* c_col = ckpt_base + (size_t)m * ckpt_stride + col_off;
            #pragma unroll
            for (int r = 0; r < 4; ++r) c_col[r * 32 + lane] = d_f32_to_bf16(s_reg[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) s_col[r * 32 + lane] = d_f32_to_bf16(s_reg[r]);
}

__global__ void deltanet_gated_norm_kernel(
    float* __restrict__ out, const float* __restrict__ qkvz, const float* __restrict__ ssm_norm,
    DevQ8_1* __restrict__ q8_out, int M, int H_v, int S, int conv_dim, float eps) {
    int wid   = blockIdx.x;
    int m     = wid / H_v;
    int h_idx = wid % H_v;
    int lane  = threadIdx.x & 31;

    float* y = out + ((size_t)m * H_v + h_idx) * S;
    const float* z = qkvz + (size_t)m * (conv_dim + H_v * S) + conv_dim + (size_t)h_idx * S;

    float ss = 0.0f;
    for (int i = lane; i < S; i += 32) { float v = y[i]; ss += v * v; }
    float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum(ss) / (float)S + eps), 0);
    int nb = S >> 5;
    DevQ8_1* q8_h = q8_out ? (q8_out + (size_t)wid * nb) : nullptr;
    for (int r = 0; r < nb; ++r) {
        int i = r * 32 + lane;
        float yv = y[i] * inv * ssm_norm[i] * d_sigmoid(z[i]);
        y[i] = yv;
        if (q8_h) d_store_q8_1_warp(yv, q8_h + r, lane);
    }
}

// Stage 3.2: Fused Blackwell DeltaNet Conv1D + SiLU + L2-Norm(Q,K) + g/beta (M<=16, S=128, kern=4)
// When commit_conv_out != nullptr (deferred commit verify), skips writing conv_state and records exact FP32 inputs.
__global__ void __launch_bounds__(128)
deltanet_conv_l2norm_gb_kernel(
    const float* __restrict__ qkvz, const float* __restrict__ ba,
    const float* __restrict__ conv_w, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    float* __restrict__ conv_state,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    float* __restrict__ g_out, float* __restrict__ beta_out,
    float* __restrict__ ckpt_base, size_t ckpt_stride, int max_ckpts,
    int M, int H_k, int H_v, float eps,
    float* __restrict__ commit_conv_out = nullptr) {
    const int bid  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int key_dim  = H_k * 128;
    const int val_dim  = H_v * 128;
    const int conv_dim = 2 * key_dim + val_dim;
    const int stride_qkvz = conv_dim + val_dim;

    q4e_pdl_wait();

    if (bid < H_k) {
        if (wid < 2) {
            const int ch_base = (wid == 0 ? 0 : key_dim) + bid * 128;
            float* dst_base   = (wid == 0) ? q_out : k_out;
            float w[4][4];
            float ring[4][3];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int ch = ch_base + c * 32 + lane;
                const float4 w4 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t)ch * 4));
                w[c][0] = w4.x; w[c][1] = w4.y; w[c][2] = w4.z; w[c][3] = w4.w;
                ring[c][0] = conv_state[(size_t)0 * conv_dim + ch];
                ring[c][1] = conv_state[(size_t)1 * conv_dim + ch];
                ring[c][2] = conv_state[(size_t)2 * conv_dim + ch];
            }
            for (int m = 0; m < M; ++m) {
                float y[4];
                float ss = 0.0f;
                const float* qrow = qkvz + (size_t)m * stride_qkvz;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int ch = ch_base + c * 32 + lane;
                    const float x = qrow[ch];
                    if (commit_conv_out != nullptr) {
                        commit_conv_out[(size_t)m * conv_dim + ch] = x;
                    }
                    const float s = w[c][0] * ring[c][0] + w[c][1] * ring[c][1] + w[c][2] * ring[c][2] + w[c][3] * x;
                    y[c] = d_silu(s);
                    ss = fmaf(y[c], y[c], ss);
                    ring[c][0] = ring[c][1];
                    ring[c][1] = ring[c][2];
                    ring[c][2] = x;
                    if (ckpt_base != nullptr && m < max_ckpts && m + 1 < M) {
                        float* cdst = ckpt_base + (size_t)m * ckpt_stride;
                        cdst[(size_t)0 * conv_dim + ch] = ring[c][0];
                        cdst[(size_t)1 * conv_dim + ch] = ring[c][1];
                        cdst[(size_t)2 * conv_dim + ch] = ring[c][2];
                    }
                }
                const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum(ss) + eps), 0);
                float* drow = dst_base + ((size_t)m * H_k + bid) * 128;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    drow[c * 32 + lane] = y[c] * inv;
                }
            }
            if (commit_conv_out == nullptr) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int ch = ch_base + c * 32 + lane;
                    conv_state[(size_t)0 * conv_dim + ch] = ring[c][0];
                    conv_state[(size_t)1 * conv_dim + ch] = ring[c][1];
                    conv_state[(size_t)2 * conv_dim + ch] = ring[c][2];
                }
            }
        } else if (wid == 2 && bid == 0 && lane < H_v) {
            const float dt_b = __ldg(ssm_dt + lane);
            const float a_w  = __ldg(ssm_a + lane);
            for (int m = 0; m < M; ++m) {
                const float b_raw = ba[(size_t)m * (2 * H_v) + lane];
                const float a_raw = ba[(size_t)m * (2 * H_v) + H_v + lane];
                beta_out[(size_t)m * H_v + lane] = d_sigmoid(b_raw);
                g_out[(size_t)m * H_v + lane]    = d_softplus(a_raw + dt_b) * a_w;
            }
        }
    } else {
        const int hv = bid - H_k;
        const int ch = 2 * key_dim + hv * 128 + tid;
        const float4 w4 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t)ch * 4));
        float r0 = conv_state[(size_t)0 * conv_dim + ch];
        float r1 = conv_state[(size_t)1 * conv_dim + ch];
        float r2 = conv_state[(size_t)2 * conv_dim + ch];
        for (int m = 0; m < M; ++m) {
            const float x = qkvz[(size_t)m * stride_qkvz + ch];
            if (commit_conv_out != nullptr) {
                commit_conv_out[(size_t)m * conv_dim + ch] = x;
            }
            const float s = w4.x * r0 + w4.y * r1 + w4.z * r2 + w4.w * x;
            v_out[((size_t)m * H_v + hv) * 128 + tid] = d_silu(s);
            r0 = r1; r1 = r2; r2 = x;
            if (ckpt_base != nullptr && m < max_ckpts && m + 1 < M) {
                float* cdst = ckpt_base + (size_t)m * ckpt_stride;
                cdst[(size_t)0 * conv_dim + ch] = r0;
                cdst[(size_t)1 * conv_dim + ch] = r1;
                cdst[(size_t)2 * conv_dim + ch] = r2;
            }
        }
        if (commit_conv_out == nullptr) {
            conv_state[(size_t)0 * conv_dim + ch] = r0;
            conv_state[(size_t)1 * conv_dim + ch] = r1;
            conv_state[(size_t)2 * conv_dim + ch] = r2;
        }
    }
    __syncthreads();
    q4e_pdl_launch_dependents();
}

// Stage 3.2: Fused 1-CTA/Head Vectorized uint2 BF16 Recurrence + Gated RMSNorm + Q8_1 Quantize (S=128, M<=16)
// Keeps state in packed uint2 BF16 registers (16 regs/thread -> <=64 regs/thread -> 2 CTAs/SM -> 1 single wave for 32 heads on 26 SMs!)
// When read_only_state == true (deferred commit verify), skips ALL state & checkpoint VRAM writes (~139 MB saved/step!).
__global__ void __launch_bounds__(512, 2)
deltanet_rec_gated_norm_q8_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    const float* __restrict__ qkvz, const float* __restrict__ ssm_norm,
    uint16_t* __restrict__ state, float* __restrict__ out, DevQ8_1* __restrict__ q8_out,
    uint16_t* __restrict__ ckpt_base, size_t ckpt_stride, int max_ckpts,
    int M, int H_k, int H_v, int conv_dim, float eps,
    bool read_only_state = false) {
    const int h_idx = (int)blockIdx.x;
    if (h_idx >= H_v) return;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;  // 0..15 (8 cols/warp)
    const int lane = tid & 31;  // 0..31 (4 contiguous elems [lane*4..lane*4+3])
    const int hk   = h_idx % H_k;
    const float scale = rsqrtf(128.0f);

    __shared__ float sm_y[128];
    __shared__ float sm_ss[4];

    q4e_pdl_wait();

    // Load 8 columns x 4 contiguous BF16s via coherent 64-bit uint2 loads (16 regs total!)
    uint2 s_bf16[8];
    const size_t head_off = (size_t)h_idx * 128 * 128;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int col = wid * 8 + c;
        const uint2* sp = reinterpret_cast<const uint2*>(state + head_off + (size_t)col * 128);
        s_bf16[c] = sp[lane];
    }

    for (int m = 0; m < M; ++m) {
        const float4 q4 = reinterpret_cast<const float4*>(q + ((size_t)m * H_k + hk) * 128)[lane];
        const float4 k4 = reinterpret_cast<const float4*>(k + ((size_t)m * H_k + hk) * 128)[lane];
        const float g_val    = expf(g[(size_t)m * H_v + h_idx]);
        const float beta_val = beta[(size_t)m * H_v + h_idx];
        const float* v_head  = v + ((size_t)m * H_v + h_idx) * 128;
        const bool do_ckpt   = (ckpt_base != nullptr && m < max_ckpts && m + 1 < M);

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int col = wid * 8 + c;
            __nv_bfloat162 b01, b23;
            memcpy(&b01, &s_bf16[c].x, 4);
            memcpy(&b23, &s_bf16[c].y, 4);
            const float2 f01 = __bfloat1622float2(b01);
            const float2 f23 = __bfloat1622float2(b23);

            const float v_col = v_head[col];
            const float kv_p  = fmaf(f01.x, k4.x, fmaf(f01.y, k4.y, fmaf(f23.x, k4.z, f23.y * k4.w)));
            const float kv_c  = __shfl_sync(0xFFFFFFFFu, warp_sum(kv_p), 0);
            const float delta = (v_col - g_val * kv_c) * beta_val;

            const float s0 = fmaf(g_val, f01.x, k4.x * delta);
            const float s1 = fmaf(g_val, f01.y, k4.y * delta);
            const float s2 = fmaf(g_val, f23.x, k4.z * delta);
            const float s3 = fmaf(g_val, f23.y, k4.w * delta);

            const float ap = fmaf(s0, q4.x, fmaf(s1, q4.y, fmaf(s2, q4.z, s3 * q4.w)));
            const float ac = warp_sum(ap);
            if (lane == 0) sm_y[col] = ac * scale;

            const __nv_bfloat162 n01 = __float22bfloat162_rn(make_float2(s0, s1));
            const __nv_bfloat162 n23 = __float22bfloat162_rn(make_float2(s2, s3));
            uint2 pk;
            memcpy(&pk.x, &n01, 4);
            memcpy(&pk.y, &n23, 4);
            s_bf16[c] = pk;

            if (do_ckpt) {
                uint2* cp = reinterpret_cast<uint2*>(ckpt_base + (size_t)m * ckpt_stride + head_off + (size_t)col * 128);
                cp[lane] = pk;
            }
        }
        __syncthreads();

        // Warps 0..3 compute gated RMSNorm + write FP32 out + write Q8_SLOT_ATTN_OUT directly from sm_y!
        if (wid < 4) {
            const int i = wid * 32 + lane;
            const float y0 = sm_y[i];
            const float ws = warp_sum(y0 * y0);
            if (lane == 0) sm_ss[wid] = ws;
        }
        __syncthreads();
        if (wid < 4) {
            const int i = wid * 32 + lane;
            const float tot_ss = (sm_ss[0] + sm_ss[1]) + (sm_ss[2] + sm_ss[3]);
            const float inv = rsqrtf(tot_ss * (1.0f / 128.0f) + eps);
            const float zv  = qkvz[(size_t)m * (conv_dim + H_v * 128) + conv_dim + (size_t)h_idx * 128 + i];
            const float yv  = sm_y[i] * inv * __ldg(ssm_norm + i) * d_sigmoid(zv);
            out[((size_t)m * H_v + h_idx) * 128 + i] = yv;
            if (q8_out) {
                d_store_q8_1_warp(yv, q8_out + ((size_t)m * H_v + h_idx) * 4 + wid, lane);
            }
        }
        if (m + 1 < M) __syncthreads();
    }

    if (!read_only_state) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int col = wid * 8 + c;
            uint2* sp = reinterpret_cast<uint2*>(state + head_off + (size_t)col * 128);
            sp[lane] = s_bf16[c];
        }
    }
    __syncthreads();
    q4e_pdl_launch_dependents();
}

// Gun 2: Single-Launch All-Layer Deferred Conv Commit (~0.01 ms, 100% bit-exact for n_commit in 1..MAX_DEC_M)
__global__ void __launch_bounds__(256)
conv_commit_all_layers_kernel(
    float* __restrict__ conv_pool, const float* __restrict__ commit_conv,
    int n_recr, int n_commit, int max_m, int conv_dim) {
    const int ri = (int)blockIdx.y;
    const int ch = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (ri >= n_recr || ch >= conv_dim) return;
    float* cs = conv_pool + (size_t)ri * 3 * conv_dim;
    const float* src = commit_conv + (size_t)ri * max_m * conv_dim;
    float r0, r1, r2;
    if (n_commit >= 3) {
        r0 = src[(size_t)(n_commit - 3) * conv_dim + ch];
        r1 = src[(size_t)(n_commit - 2) * conv_dim + ch];
        r2 = src[(size_t)(n_commit - 1) * conv_dim + ch];
    } else if (n_commit == 2) {
        r0 = cs[(size_t)2 * conv_dim + ch];
        r1 = src[(size_t)0 * conv_dim + ch];
        r2 = src[(size_t)1 * conv_dim + ch];
    } else {
        r0 = cs[(size_t)1 * conv_dim + ch];
        r1 = cs[(size_t)2 * conv_dim + ch];
        r2 = src[(size_t)0 * conv_dim + ch];
    }
    cs[(size_t)0 * conv_dim + ch] = r0;
    cs[(size_t)1 * conv_dim + ch] = r1;
    cs[(size_t)2 * conv_dim + ch] = r2;
}

// Gun 2: Single-Launch All-Layer Deferred DeltaNet State Commit (~0.19 ms, bit-exact BF16 recurrence, 0 replays!)
__global__ void __launch_bounds__(512, 2)
deltanet_commit_all_layers_kernel(
    uint16_t* __restrict__ ssm_pool,
    const float* __restrict__ commit_k, const float* __restrict__ commit_v,
    const float* __restrict__ commit_g, const float* __restrict__ commit_beta,
    int n_recr, int n_commit, int max_m, int H_k, int H_v) {
    const int h_idx = (int)blockIdx.x;
    const int ri    = (int)blockIdx.y;
    if (h_idx >= H_v || ri >= n_recr) return;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int hk   = h_idx % H_k;

    const size_t ssm_one_elems = (size_t)H_v * 128 * 128;
    uint16_t* state = ssm_pool + (size_t)ri * ssm_one_elems;
    const float* k_l    = commit_k    + (size_t)ri * max_m * H_k * 128;
    const float* v_l    = commit_v    + (size_t)ri * max_m * H_v * 128;
    const float* g_l    = commit_g    + (size_t)ri * max_m * H_v;
    const float* beta_l = commit_beta + (size_t)ri * max_m * H_v;

    uint2 s_bf16[8];
    const size_t head_off = (size_t)h_idx * 128 * 128;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int col = wid * 8 + c;
        const uint2* sp = reinterpret_cast<const uint2*>(state + head_off + (size_t)col * 128);
        s_bf16[c] = sp[lane];
    }

    for (int m = 0; m < n_commit; ++m) {
        const float4 k4 = reinterpret_cast<const float4*>(k_l + ((size_t)m * H_k + hk) * 128)[lane];
        const float g_val    = expf(g_l[(size_t)m * H_v + h_idx]);
        const float beta_val = beta_l[(size_t)m * H_v + h_idx];
        const float* v_head  = v_l + ((size_t)m * H_v + h_idx) * 128;

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int col = wid * 8 + c;
            __nv_bfloat162 b01, b23;
            memcpy(&b01, &s_bf16[c].x, 4);
            memcpy(&b23, &s_bf16[c].y, 4);
            const float2 f01 = __bfloat1622float2(b01);
            const float2 f23 = __bfloat1622float2(b23);

            const float v_col = v_head[col];
            const float kv_p  = fmaf(f01.x, k4.x, fmaf(f01.y, k4.y, fmaf(f23.x, k4.z, f23.y * k4.w)));
            const float kv_c  = __shfl_sync(0xFFFFFFFFu, warp_sum(kv_p), 0);
            const float delta = (v_col - g_val * kv_c) * beta_val;

            const float s0 = fmaf(g_val, f01.x, k4.x * delta);
            const float s1 = fmaf(g_val, f01.y, k4.y * delta);
            const float s2 = fmaf(g_val, f23.x, k4.z * delta);
            const float s3 = fmaf(g_val, f23.y, k4.w * delta);

            const __nv_bfloat162 n01 = __float22bfloat162_rn(make_float2(s0, s1));
            const __nv_bfloat162 n23 = __float22bfloat162_rn(make_float2(s2, s3));
            uint2 pk;
            memcpy(&pk.x, &n01, 4);
            memcpy(&pk.y, &n23, 4);
            s_bf16[c] = pk;
        }
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int col = wid * 8 + c;
        uint2* sp = reinterpret_cast<uint2*>(state + head_off + (size_t)col * 128);
        sp[lane] = s_bf16[c];
    }
}

// ============================================================================
// Full Attention + QSA Lightning Indexer Kernels
// ============================================================================

__device__ __forceinline__ void apply_imrope_warp(float* vec, int pos, int rope_dim, float freq_base, int lane) {
    int half = rope_dim >> 1;
    if (lane < half) {
        float theta = (float)pos * powf(freq_base, -2.0f * (float)lane / (float)rope_dim);
        float c = cosf(theta), s = sinf(theta);
        float x0 = vec[lane], x1 = vec[lane + half];
        vec[lane]        = x0 * c - x1 * s;
        vec[lane + half] = x0 * s + x1 * c;
    }
}

__device__ __forceinline__ void quantize_q8_0_block_32(const float* src32, BlockQ8_0* dst, int lane) {
    float v = src32[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) dst->d = d_f32_to_fp16(d);
    dst->qs[lane] = (int8_t)__float2int_rn(v * id);
}

__device__ __forceinline__ void quantize_q4_0_block_32(const float* src32, BlockQ4_0* dst, int lane) {
    float v = src32[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 7.0f;
    float id = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    int q = max(1, min(15, __float2int_rn(v * id) + 8));
    int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
    if (lane == 0) dst->d = d_f32_to_fp16(d);
    if (lane < 16) dst->qs[lane] = (uint8_t)((q & 0x0F) | ((q_hi & 0x0F) << 4));
}

__global__ void qsa_q_norm_rope_kernel(
    const float* __restrict__ q_full, const float* __restrict__ q_norm_w,
    float* __restrict__ q_out, float* __restrict__ gate_out,
    int start_pos, const int32_t* __restrict__ d_pos_ptr,
    int M, int n_head, int head_dim, int rope_dim, float freq_base, float eps) {
    int sp  = d_pos_ptr ? *d_pos_ptr : start_pos;
    int wid = blockIdx.x;
    int m   = wid / n_head;
    int h   = wid % n_head;
    int lane = threadIdx.x & 31;

    const float* q_src = q_full + ((size_t)m * n_head + h) * (2 * head_dim);
    const float* g_src = q_src + head_dim;
    float* q_dst = q_out    + ((size_t)m * n_head + h) * head_dim;
    float* g_dst = gate_out + ((size_t)m * n_head + h) * head_dim;

    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float qv = q_src[i];
        ss += qv * qv;
        g_dst[i] = g_src[i];
    }
    float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum(ss) / (float)head_dim + eps), 0);
    for (int i = lane; i < head_dim; i += 32) q_dst[i] = q_src[i] * inv * q_norm_w[i];
    __syncwarp();
    apply_imrope_warp(q_dst, sp + m, rope_dim, freq_base, lane);
}

__device__ __forceinline__ const void* kv_chunk_base(const void* base, int local_pos, size_t kv_chunk_stride, int& out_pos) {
    if (kv_chunk_stride == 0) {
        out_pos = local_pos;
        return base;
    }
    out_pos = local_pos & 4095;
    return static_cast<const uint8_t*>(base) + (size_t)(local_pos >> 12) * kv_chunk_stride;
}

__device__ __forceinline__ void* kv_chunk_base_mut(void* base, int local_pos, size_t kv_chunk_stride, int& out_pos) {
    if (kv_chunk_stride == 0) {
        out_pos = local_pos;
        return base;
    }
    out_pos = local_pos & 4095;
    return static_cast<uint8_t*>(base) + (size_t)(local_pos >> 12) * kv_chunk_stride;
}

__global__ void qsa_kv_norm_rope_store_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in, const float* __restrict__ k_norm_w,
    void* __restrict__ k_cache, void* __restrict__ v_cache,
    void* __restrict__ k_spill, void* __restrict__ v_spill, int vram_kv_cap, int kv_quant,
    size_t kv_chunk_stride,
    int start_pos, const int32_t* __restrict__ d_pos_ptr,
    int M, int n_head_kv, int head_dim, int rope_dim, float freq_base, float eps) {
    int sp  = d_pos_ptr ? *d_pos_ptr : start_pos;
    int wid = blockIdx.x;
    int m   = wid / n_head_kv;
    int h   = wid % n_head_kv;
    int lane = threadIdx.x & 31;
    int pos = sp + m;

    const float* ks = k_in + ((size_t)m * n_head_kv + h) * head_dim;
    const float* vs = v_in + ((size_t)m * n_head_kv + h) * head_dim;

    __shared__ float k_tmp[256];
    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) { float kv = ks[i]; ss += kv * kv; }
    float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum(ss) / (float)head_dim + eps), 0);
    for (int i = lane; i < head_dim; i += 32) k_tmp[i] = ks[i] * inv * k_norm_w[i];
    __syncwarp();
    apply_imrope_warp(k_tmp, pos, rope_dim, freq_base, lane);
    __syncwarp();

    bool spilled = (vram_kv_cap > 0) && (pos >= vram_kv_cap) && (k_spill != nullptr);
    int local_pos = spilled ? (pos - vram_kv_cap) : pos;
    void* kc = spilled ? k_spill : kv_chunk_base_mut(k_cache, local_pos, kv_chunk_stride, local_pos);
    int v_pos = 0;
    void* vc = spilled ? v_spill : kv_chunk_base_mut(v_cache, spilled ? local_pos : pos, kv_chunk_stride, v_pos);
    size_t slot = (size_t)local_pos * n_head_kv + h;

    if (kv_quant == 0) {
        uint16_t* kd = static_cast<uint16_t*>(kc) + slot * head_dim;
        uint16_t* vd = static_cast<uint16_t*>(vc) + slot * head_dim;
        for (int i = lane; i < head_dim; i += 32) {
            kd[i] = d_f32_to_fp16(k_tmp[i]);
            vd[i] = d_f32_to_fp16(vs[i]);
        }
    } else if (kv_quant == 1) {
        int nb = head_dim >> 5;
        BlockQ8_0* kd = static_cast<BlockQ8_0*>(kc) + slot * nb;
        BlockQ8_0* vd = static_cast<BlockQ8_0*>(vc) + slot * nb;
        for (int b = 0; b < nb; ++b) {
            quantize_q8_0_block_32(k_tmp + b * 32, kd + b, lane);
            quantize_q8_0_block_32(vs + b * 32, vd + b, lane);
        }
    } else {
        int nb = head_dim >> 5;
        BlockQ4_0* kd = static_cast<BlockQ4_0*>(kc) + slot * nb;
        BlockQ4_0* vd = static_cast<BlockQ4_0*>(vc) + slot * nb;
        for (int b = 0; b < nb; ++b) {
            quantize_q4_0_block_32(k_tmp + b * 32, kd + b, lane);
            quantize_q4_0_block_32(vs + b * 32, vd + b, lane);
        }
    }
}

constexpr int RAW_K_RING_MASK = 4095; // 4096-token ring buffer (safe for M=2048 chunks, saves 1.32 GB VRAM at 256K!)

__global__ void qsa_indexer_store_raw_kernel(
    const float* __restrict__ idx_k_raw, float* __restrict__ raw_k_cache,
    int start_pos, const int32_t* __restrict__ d_pos_ptr, int M, int idx_dim) {
    int sp = d_pos_ptr ? *d_pos_ptr : start_pos;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * idx_dim) return;
    int m = i / idx_dim, d = i % idx_dim;
    raw_k_cache[(size_t)((sp + m) & RAW_K_RING_MASK) * idx_dim + d] = idx_k_raw[i];
}

__global__ void qsa_indexer_pool_blocks_kernel(
    const float* __restrict__ raw_k_cache, const float* __restrict__ idx_k_norm,
    uint16_t* __restrict__ pooled_k_cache,
    int first_pool, int n_new_pools, const int32_t* __restrict__ d_pos_ptr,
    int M_arg, int kpool, int idx_dim, int rope_dim, float freq_base, float eps) {
    int p;
    if (d_pos_ptr != nullptr) {
        int sp = *d_pos_ptr;
        int prev_p  = sp / kpool;
        int total_p = (sp + M_arg) / kpool;
        p = prev_p + blockIdx.x;
        if (p >= total_p) return;
    } else {
        if (blockIdx.x >= n_new_pools) return;
        p = first_pool + blockIdx.x;
    }
    int lane = threadIdx.x & 31;
    int pos0 = p * kpool;

    __shared__ float k_avg[128];
    float ss = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) {
        float sum = 0.0f;
        for (int j = 0; j < kpool; ++j) sum += raw_k_cache[(size_t)((pos0 + j) & RAW_K_RING_MASK) * idx_dim + d];
        float v = sum / (float)kpool;
        k_avg[d] = v;
        ss += v * v;
    }
    float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum(ss) / (float)idx_dim + eps), 0);
    for (int d = lane; d < idx_dim; d += 32) k_avg[d] = k_avg[d] * inv * idx_k_norm[d];
    __syncwarp();
    apply_imrope_warp(k_avg, pos0, rope_dim, freq_base, lane);
    __syncwarp();
    uint16_t* dst = pooled_k_cache + (size_t)p * idx_dim;
    for (int d = lane; d < idx_dim; d += 32) dst[d] = d_f32_to_fp16(k_avg[d]);
}

__global__ void qsa_indexer_q_norm_rope_kernel(
    float* __restrict__ idx_q, const float* __restrict__ idx_q_norm,
    int start_pos, const int32_t* __restrict__ d_pos_ptr,
    int M, int n_idx_h, int idx_dim, int kpool, int top_k, int rope_dim, float freq_base, float eps) {
    int sp = d_pos_ptr ? *d_pos_ptr : start_pos;
    if (d_pos_ptr != nullptr) {
        int total_pools = (sp + M) / kpool;
        if (total_pools <= top_k / kpool) return;
    }
    int wid = blockIdx.x;
    int m = wid / n_idx_h, h = wid % n_idx_h;
    int lane = threadIdx.x & 31;

    float* qh = idx_q + ((size_t)m * n_idx_h + h) * idx_dim;
    float ss = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) { float v = qh[d]; ss += v * v; }
    float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum(ss) / (float)idx_dim + eps), 0);
    for (int d = lane; d < idx_dim; d += 32) qh[d] = qh[d] * inv * idx_q_norm[d];
    __syncwarp();
    apply_imrope_warp(qh, sp + m, rope_dim, freq_base, lane);
}

__global__ void qsa_indexer_score_kernel(
    const float* __restrict__ idx_q, const uint16_t* __restrict__ pooled_k,
    float* __restrict__ scores, int start_pos, const int32_t* __restrict__ d_pos_ptr,
    int M, int total_pools_arg, int n_idx_h, int idx_dim, int kpool, int top_k) {
    int sp = d_pos_ptr ? *d_pos_ptr : start_pos;
    int total_pools = d_pos_ptr ? ((sp + M) / kpool) : total_pools_arg;
    if (d_pos_ptr != nullptr && total_pools <= top_k / kpool) return;

    int m = blockIdx.y;
    int lane = threadIdx.x & 31;
    int wid_in_blk = threadIdx.x >> 5;
    int warps_per_blk = blockDim.x >> 5;
    int stride = gridDim.x * warps_per_blk;
    int cur_pos = sp + m;
    float scale = rsqrtf((float)idx_dim);

    for (int p = blockIdx.x * warps_per_blk + wid_in_blk; p < total_pools; p += stride) {
        if ((p + 1) * kpool - 1 > cur_pos) {
            if (lane == 0) scores[(size_t)m * total_pools + p] = -FLT_MAX;
            continue;
        }
        const uint16_t* pk = pooled_k + (size_t)p * idx_dim;
        float k0, k1, k2, k3;
        if (idx_dim == 128) {
            uint2 kv = __ldg(reinterpret_cast<const uint2*>(pk) + lane);
            k0 = d_fp16_to_f32((uint16_t)(kv.x & 0xFFFFu));
            k1 = d_fp16_to_f32((uint16_t)(kv.x >> 16));
            k2 = d_fp16_to_f32((uint16_t)(kv.y & 0xFFFFu));
            k3 = d_fp16_to_f32((uint16_t)(kv.y >> 16));
        } else {
            k0 = d_fp16_to_f32(__ldg(pk + lane));
            k1 = d_fp16_to_f32(__ldg(pk + 32 + lane));
            k2 = d_fp16_to_f32(__ldg(pk + 64 + lane));
            k3 = d_fp16_to_f32(__ldg(pk + 96 + lane));
        }
        float total_score = 0.0f;
        for (int h = 0; h < n_idx_h; ++h) {
            const float* qh = idx_q + ((size_t)m * n_idx_h + h) * idx_dim;
            float dot = 0.0f;
            if (idx_dim == 128) {
                float4 qv = __ldg(reinterpret_cast<const float4*>(qh) + lane);
                dot = qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
            } else {
                dot = qh[lane] * k0 + qh[32 + lane] * k1 + qh[64 + lane] * k2 + qh[96 + lane] * k3;
            }
            dot = warp_sum(dot);
            if (lane == 0) total_score += fmaxf(dot, 0.0f) * scale;
        }
        if (lane == 0) scores[(size_t)m * total_pools + p] = total_score;
    }
}

__global__ void qsa_indexer_topk_select_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ sel_pos, int32_t* __restrict__ sel_cnt,
    int start_pos, const int32_t* __restrict__ d_pos_ptr,
    int M, int total_pools_arg, int kpool, int top_k, int max_sel) {
    int sp = d_pos_ptr ? *d_pos_ptr : start_pos;
    int total_pools = d_pos_ptr ? ((sp + M) / kpool) : total_pools_arg;
    int m = blockIdx.x;
    if (m >= M) return;
    int cur_pos = sp + m;
    int n_vis_pools = (cur_pos + 1) / kpool;
    int n_top_pools = top_k / kpool;
    int32_t* dst = sel_pos + (size_t)m * max_sel;

    if (n_vis_pools <= n_top_pools) {
        for (int p = threadIdx.x; p <= cur_pos; p += blockDim.x) dst[p] = p;
        if (threadIdx.x == 0) sel_cnt[m] = cur_pos + 1;
        return;
    }

    __shared__ float top_vals[512];
    __shared__ int   top_ids[512];
    const float* sc = scores + (size_t)m * total_pools;

    // Parallel 256-bin histogram top-K selection for ALL n_vis_pools > n_top_pools (~12-18 us vs 220 us 1-thread heap!)
    if (n_vis_pools > n_top_pools) {
        __shared__ float smin[8], smax[8];
        __shared__ uint32_t hist[256];
        __shared__ int out_cnt;
        __shared__ int cut_bin;

        float lmin = FLT_MAX, lmax = -FLT_MAX;
        for (int p = threadIdx.x; p < n_vis_pools; p += blockDim.x) {
            float v = sc[p];
            lmin = fminf(lmin, v);
            lmax = fmaxf(lmax, v);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lmin = fminf(lmin, __shfl_down_sync(0xFFFFFFFFu, lmin, off));
            lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
        }
        if ((threadIdx.x & 31) == 0) { smin[threadIdx.x >> 5] = lmin; smax[threadIdx.x >> 5] = lmax; }
        hist[threadIdx.x] = 0;
        __syncthreads();
        if (threadIdx.x == 0) {
            float gmn = FLT_MAX, gmx = -FLT_MAX;
            for (int w = 0; w < 8; ++w) { gmn = fminf(gmn, smin[w]); gmx = fmaxf(gmx, smax[w]); }
            smin[0] = gmn;
            smax[0] = (gmx > gmn + 1e-9f) ? (255.0f / (gmx - gmn)) : 0.0f;
            out_cnt = 0;
        }
        __syncthreads();
        float gmn = smin[0], inv_rng = smax[0];
        for (int p = threadIdx.x; p < n_vis_pools; p += blockDim.x) {
            int b = min(255, max(0, (int)((sc[p] - gmn) * inv_rng)));
            atomicAdd(&hist[b], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int cum = 0, cb = 0;
            for (int b = 255; b >= 0; --b) {
                cum += (int)hist[b];
                if (cum >= n_top_pools) { cb = b; break; }
            }
            cut_bin = cb;
        }
        __syncthreads();
        int cb = cut_bin;
        // Pass 1: emit all pools strictly above cut_bin (guaranteed <= n_top_pools)
        for (int p = threadIdx.x; p < n_vis_pools; p += blockDim.x) {
            int b = min(255, max(0, (int)((sc[p] - gmn) * inv_rng)));
            if (b > cb) {
                int slot = atomicAdd(&out_cnt, 1);
                if (slot < n_top_pools) top_ids[slot] = p;
            }
        }
        __syncthreads();
        // Pass 2: fill remaining slots from cut_bin
        for (int p = threadIdx.x; p < n_vis_pools; p += blockDim.x) {
            int b = min(255, max(0, (int)((sc[p] - gmn) * inv_rng)));
            if (b == cb) {
                int slot = atomicAdd(&out_cnt, 1);
                if (slot < n_top_pools) top_ids[slot] = p;
            }
        }
        __syncthreads();
    } else {
        for (int i = threadIdx.x; i < n_top_pools; i += blockDim.x) {
            top_vals[i] = sc[i];
            top_ids[i]  = i;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            auto sift_down = [&](int i) {
                while (true) {
                    int l = 2 * i + 1, r = 2 * i + 2, sm = i;
                    if (l < n_top_pools && top_vals[l] < top_vals[sm]) sm = l;
                    if (r < n_top_pools && top_vals[r] < top_vals[sm]) sm = r;
                    if (sm == i) break;
                    float tv = top_vals[i]; top_vals[i] = top_vals[sm]; top_vals[sm] = tv;
                    int ti = top_ids[i];    top_ids[i]  = top_ids[sm];  top_ids[sm]  = ti;
                    i = sm;
                }
            };
            for (int i = n_top_pools / 2 - 1; i >= 0; --i) sift_down(i);
            for (int p = n_top_pools; p < n_vis_pools; ++p) {
                float v = sc[p];
                if (v > top_vals[0]) { top_vals[0] = v; top_ids[0] = p; sift_down(0); }
            }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < n_top_pools; i += blockDim.x) {
        int base = top_ids[i] * kpool;
        for (int j = 0; j < kpool; ++j) dst[i * kpool + j] = base + j;
    }
    if (threadIdx.x == 0) {
        int out_n = n_top_pools * kpool;
        for (int p = n_vis_pools * kpool; p <= cur_pos; ++p) dst[out_n++] = p;
        sel_cnt[m] = out_n;
    }
}

// GQA-Grouped Split-K FlashDecoding: 1 CTA = 1 KV head x 1 Split-K partition x ALL 8 GQA query heads!
// Shares ONE coalesced K/V load into __shared__ across all 8 query heads (8x less KV BW + 16x split-K!)
__global__ void qsa_flash_decode_split_kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ k_spill, const void* __restrict__ v_spill,
    int vram_kv_cap, int kv_quant, size_t kv_chunk_stride,
    const int32_t* __restrict__ sel_pos, const int32_t* __restrict__ sel_cnt, int max_sel,
    float* __restrict__ out_direct, DevQ8_1* __restrict__ q8_out_direct,
    float* __restrict__ fd_m, float* __restrict__ fd_l, float* __restrict__ fd_o,
    int start_pos, const int32_t* __restrict__ d_pos_ptr,
    int M, int n_head, int n_head_kv, int head_dim, int n_splits) {
    int sp  = d_pos_ptr ? *d_pos_ptr : start_pos;
    int split = blockIdx.x;
    int hkv   = blockIdx.y;
    int m     = blockIdx.z;
    int G     = n_head / n_head_kv; // 8 for Qwen4-35B-A3B
    int tid   = threadIdx.x;
    int g     = tid >> 5;           // 0..G-1 (which GQA query head)
    int lane  = tid & 31;
    int h     = hkv * G + g;

    float q_reg[8];
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (g < G) {
        const float* qh = q + ((size_t)m * n_head + h) * head_dim;
        #pragma unroll
        for (int r = 0; r < 8; ++r) q_reg[r] = qh[r * 32 + lane];
    }

    int n_attend = sel_pos ? sel_cnt[m] : (sp + m + 1);
    const int32_t* pos_list = sel_pos ? (sel_pos + (size_t)m * max_sel) : nullptr;

    int chunk = (n_attend + n_splits - 1) / n_splits;
    int i_beg = split * chunk;
    int i_end = min(n_attend, i_beg + chunk);

    float kq_scale = rsqrtf((float)head_dim);
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    int nb_q8 = head_dim >> 5;

    __shared__ float sm_k[4][256];
    __shared__ float sm_v[4][256];

    for (int idx = i_beg; idx < i_end; idx += 4) {
        int nt = min(4, i_end - idx);
        // Cooperative coalesced 256-thread load of up to 4 KV tokens into __shared__ (4x fewer barriers + 4x MLP!)
        if (tid < head_dim) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < nt) {
                    int pos = pos_list ? pos_list[idx + t] : (idx + t);
                    bool spilled = (vram_kv_cap > 0) && (pos >= vram_kv_cap) && (k_spill != nullptr);
                    int local_pos = spilled ? (pos - vram_kv_cap) : pos;
                    int v_pos = 0;
                    const void* kc = spilled ? k_spill : kv_chunk_base(k_cache, local_pos, kv_chunk_stride, local_pos);
                    const void* vc = spilled ? v_spill : kv_chunk_base(v_cache, pos, kv_chunk_stride, v_pos);
                    size_t slot = (size_t)local_pos * n_head_kv + hkv;
                    if (kv_quant == 0) {
                        const uint16_t* kp = static_cast<const uint16_t*>(kc) + slot * head_dim;
                        const uint16_t* vp = static_cast<const uint16_t*>(vc) + slot * head_dim;
                        sm_k[t][tid] = d_fp16_to_f32(__ldg(kp + tid));
                        sm_v[t][tid] = d_fp16_to_f32(__ldg(vp + tid));
                    } else if (kv_quant == 1) {
                        const BlockQ8_0* kp = static_cast<const BlockQ8_0*>(kc) + slot * nb_q8;
                        const BlockQ8_0* vp = static_cast<const BlockQ8_0*>(vc) + slot * nb_q8;
                        int blk = tid >> 5;
                        int bl  = tid & 31;
                        sm_k[t][tid] = d_fp16_to_f32(__ldg(&kp[blk].d)) * (float)__ldg(&kp[blk].qs[bl]);
                        sm_v[t][tid] = d_fp16_to_f32(__ldg(&vp[blk].d)) * (float)__ldg(&vp[blk].qs[bl]);
                    } else {
                        const BlockQ4_0* kp = static_cast<const BlockQ4_0*>(kc) + slot * nb_q8;
                        const BlockQ4_0* vp = static_cast<const BlockQ4_0*>(vc) + slot * nb_q8;
                        int blk = tid >> 5;
                        int bl  = tid & 31;
                        uint8_t kb = __ldg(&kp[blk].qs[bl & 15]);
                        uint8_t vb = __ldg(&vp[blk].qs[bl & 15]);
                        int kq = (bl < 16) ? (kb & 0x0F) : (kb >> 4);
                        int vq = (bl < 16) ? (vb & 0x0F) : (vb >> 4);
                        sm_k[t][tid] = d_fp16_to_f32(__ldg(&kp[blk].d)) * (float)(kq - 8);
                        sm_v[t][tid] = d_fp16_to_f32(__ldg(&vp[blk].d)) * (float)(vq - 8);
                    }
                }
            }
        }
        __syncthreads();

        if (g < G) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < nt) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) dot += q_reg[r] * sm_k[t][r * 32 + lane];
                    float score   = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * kq_scale;
                    float new_max = fmaxf(m_max, score);
                    float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
                    float p_val   = expf(score - new_max);
                    l_sum = l_sum * alpha + p_val;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) o_reg[r] = o_reg[r] * alpha + p_val * sm_v[t][r * 32 + lane];
                    m_max = new_max;
                }
            }
        }
        __syncthreads();
    }

    if (g >= G) return;

    if (n_splits == 1) {
        const float* gh = gate + ((size_t)m * n_head + h) * head_dim;
        float* oh       = out_direct + ((size_t)m * n_head + h) * head_dim;
        DevQ8_1* q8_h   = q8_out_direct ? (q8_out_direct + ((size_t)m * n_head + h) * nb_q8) : nullptr;
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int i = r * 32 + lane;
            float yv = (o_reg[r] * inv_l) * d_sigmoid(gh[i]);
            oh[i] = yv;
            if (q8_h) d_store_q8_1_warp(yv, q8_h + r, lane);
        }
    } else {
        size_t hdr_idx = ((size_t)m * n_head + h) * n_splits + split;
        if (lane == 0) {
            fd_m[hdr_idx] = m_max;
            fd_l[hdr_idx] = l_sum;
        }
        float* od = fd_o + hdr_idx * head_dim;
        #pragma unroll
        for (int r = 0; r < 8; ++r) od[r * 32 + lane] = o_reg[r];
    }
}

__global__ void qsa_flash_decode_reduce_kernel(
    const float* __restrict__ fd_m, const float* __restrict__ fd_l, const float* __restrict__ fd_o,
    const float* __restrict__ gate, float* __restrict__ out, DevQ8_1* __restrict__ q8_out,
    int M, int n_head, int head_dim, int n_splits) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int lane = threadIdx.x & 31;
    size_t base = ((size_t)m * n_head + h) * n_splits;

    float m_glob = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) {
        if (fd_l[base + s] > 0.0f) m_glob = fmaxf(m_glob, fd_m[base + s]);
    }

    float l_glob = 0.0f;
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < n_splits; ++s) {
        float ls = fd_l[base + s];
        if (ls > 0.0f) {
            float w = expf(fd_m[base + s] - m_glob);
            l_glob += ls * w;
            const float* os = fd_o + (base + s) * head_dim;
            #pragma unroll
            for (int r = 0; r < 8; ++r) o_reg[r] += os[r * 32 + lane] * w;
        }
    }

    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    const float* gh = gate + ((size_t)m * n_head + h) * head_dim;
    float* oh       = out  + ((size_t)m * n_head + h) * head_dim;
    int nb_q8       = head_dim >> 5;
    DevQ8_1* q8_h   = q8_out ? (q8_out + ((size_t)m * n_head + h) * nb_q8) : nullptr;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int i = r * 32 + lane;
        float yv = (o_reg[r] * inv_l) * d_sigmoid(gh[i]);
        oh[i] = yv;
        if (q8_h) d_store_q8_1_warp(yv, q8_h + r, lane);
    }
}

// ============================================================================
// MoE Router & Elementwise Helpers
// ============================================================================

__global__ void moe_router_topk_kernel(const float* __restrict__ logits,
                                       int32_t* __restrict__ top_ids,
                                       float* __restrict__ top_weights,
                                       int M, int n_exp, int top_k) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float probs[256];
    __shared__ float smax[8], ssum[8];

    float v = (tid < n_exp) ? logits[(size_t)m * n_exp + tid] : -FLT_MAX;
    float mx = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    if ((tid & 31) == 0) smax[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float gmx = -FLT_MAX;
        for (int w = 0; w < 8; ++w) gmx = fmaxf(gmx, smax[w]);
        smax[0] = gmx;
    }
    __syncthreads();

    float e = (tid < n_exp) ? expf(v - smax[0]) : 0.0f;
    float es = warp_sum(e);
    if ((tid & 31) == 0) ssum[tid >> 5] = es;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ssum[w];
        ssum[0] = 1.0f / tot;
    }
    __syncthreads();
    if (tid < n_exp) probs[tid] = e * ssum[0];
    __syncthreads();

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_i = 0;
            float best_p = -1.0f;
            for (int i = 0; i < n_exp; ++i) {
                if (probs[i] > best_p) { best_p = probs[i]; best_i = i; }
            }
            top_ids[m * top_k + k] = best_i;
            top_weights[m * top_k + k] = best_p;
            wsum += best_p;
            probs[best_i] = -2.0f;
        }
        float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < top_k; ++k) top_weights[m * top_k + k] *= inv;
    }
}

__global__ void silu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_silu(g[i]) * u[i];
}

__global__ void shexp_gate_add_kernel(float* __restrict__ dst, const float* __restrict__ moe_out,
                                      const float* __restrict__ shexp_out,
                                      const float* __restrict__ shexp_gate_logit,
                                      int M, int n_embd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * n_embd) return;
    int m = idx / n_embd;
    dst[idx] = moe_out[idx] + d_sigmoid(shexp_gate_logit[m]) * shexp_out[idx];
}

__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void add_fp16_inplace_kernel(float* __restrict__ dst, const uint16_t* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += d_fp16_to_f32(src[i]);
}

__global__ void add_cvec_kernel(float* __restrict__ res_hc, const float* __restrict__ cvec,
                                float scale, int M, int hc, int n_embd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * hc * n_embd) return;
    res_hc[idx] += scale * cvec[idx % n_embd];
}

__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                float* __restrict__ y, int M, int N, float eps) {
    int m = blockIdx.x;
    const float* xm = x + (size_t)m * N;
    float* ym       = y + (size_t)m * N;
    __shared__ float smem[8];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) { float v = xm[i]; ss += v * v; }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (blockDim.x >> 5); ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float)N + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) ym[i] = xm[i] * inv * w[i];
}

__global__ void mtp_concat_eh_kernel(const float* __restrict__ e_norm, const float* __restrict__ h_norm,
                                     float* __restrict__ eh_in, int M, int hc, int n_embd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * hc * (2 * n_embd);
    if (idx >= total) return;
    int col = idx % (2 * n_embd);
    int tmp = idx / (2 * n_embd);
    int c   = tmp % hc;
    int m   = tmp / hc;
    eh_in[idx] = (col < n_embd) ? e_norm[m * n_embd + col]
                                : h_norm[(m * hc + c) * n_embd + (col - n_embd)];
}

// ============================================================================
// M3/M4 BM=8 Tiled Multi-Token Linear & SOA MoE Prefill/MTP Kernels!
// Reads every weight block ONCE from GDDR7 for up to 8 tokens in registers -> 6-8x faster Prefill & MTP!
// ============================================================================

template <bool ACCUM, int BM, int WARPS_PER_ROW = 1>
__global__ void linear_f32_tile_kernel(const float* __restrict__ W, const float* __restrict__ X,
                                       float* __restrict__ Y, int M, int N, int K, float scale) {
    int warp_id = threadIdx.x >> 5;
    int row = (WARPS_PER_ROW == 1) ? (blockIdx.x * WARPS_PER_BLK + warp_id) : blockIdx.x;
    int m0  = blockIdx.y * BM;
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    int n_m = min(BM, M - m0);
    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    int i_start = (WARPS_PER_ROW == 1) ? lane : (warp_id * 32 + lane);
    int i_step  = WARPS_PER_ROW * 32;

    if ((K & 3) == 0) {
        int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
        for (int i = i_start; i < k4; i += i_step) {
            float4 wv = __ldg(w4 + i);
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < n_m) {
                    float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)(m0 + t) * K) + i);
                    acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
    } else {
        const float* wr = W + (size_t)row * K;
        for (int i = i_start; i < K; i += i_step) {
            float wv = __ldg(wr + i);
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < n_m) acc[t] += wv * __ldg(X + (size_t)(m0 + t) * K + i);
            }
        }
    }
    if constexpr (WARPS_PER_ROW == 1) {
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (t < n_m) {
                float s = warp_sum(acc[t]);
                if (lane == 0) {
                    if constexpr (ACCUM) Y[(size_t)(m0 + t) * N + row] += scale * s;
                    else Y[(size_t)(m0 + t) * N + row] = s;
                }
            }
        }
    } else {
        __shared__ float sm[WARPS_PER_ROW][BM];
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (t < n_m) {
                float s = warp_sum(acc[t]);
                if (lane == 0) sm[warp_id][t] = s;
            }
        }
        __syncthreads();
        if (warp_id == 0 && lane < BM && lane < n_m) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) tot += sm[w][lane];
            if constexpr (ACCUM) Y[(size_t)(m0 + lane) * N + row] += scale * tot;
            else Y[(size_t)(m0 + lane) * N + row] = tot;
        }
    }
}

template <bool ACCUM, bool IS_BF16, int BM, int WARPS_PER_ROW = 1>
__global__ void linear_f16_bf16_tile_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                            float* __restrict__ Y, int M, int N, int K, float scale) {
    int warp_id = threadIdx.x >> 5;
    int row = (WARPS_PER_ROW == 1) ? (blockIdx.x * WARPS_PER_BLK + warp_id) : blockIdx.x;
    int m0  = blockIdx.y * BM;
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    int n_m = (BM <= 5) ? BM : min(BM, M - m0);
    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    int i_start = (WARPS_PER_ROW == 1) ? lane : (warp_id * 32 + lane);
    int i_step  = WARPS_PER_ROW * 32;

    if ((K & 3) == 0) {
        int k4 = K >> 2;
        const uint2* w4 = reinterpret_cast<const uint2*>(W + (size_t)row * K);
        for (int i = i_start; i < k4; i += i_step) {
            uint2 wv = __ldg(w4 + i);
            float w0, w1, w2, w3;
            if constexpr (IS_BF16) {
                w0 = d_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu));
                w1 = d_bf16_to_f32((uint16_t)(wv.x >> 16));
                w2 = d_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu));
                w3 = d_bf16_to_f32((uint16_t)(wv.y >> 16));
            } else {
                w0 = d_fp16_to_f32((uint16_t)(wv.x & 0xFFFFu));
                w1 = d_fp16_to_f32((uint16_t)(wv.x >> 16));
                w2 = d_fp16_to_f32((uint16_t)(wv.y & 0xFFFFu));
                w3 = d_fp16_to_f32((uint16_t)(wv.y >> 16));
            }
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (BM <= 5 || t < n_m) {
                    float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)(m0 + t) * K) + i);
                    acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
                }
            }
        }
    } else {
        const uint16_t* wr = W + (size_t)row * K;
        for (int i = i_start; i < K; i += i_step) {
            uint16_t h = __ldg(wr + i);
            float w = IS_BF16 ? d_bf16_to_f32(h) : d_fp16_to_f32(h);
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (BM <= 5 || t < n_m) acc[t] += w * __ldg(X + (size_t)(m0 + t) * K + i);
            }
        }
    }
    if constexpr (WARPS_PER_ROW == 1) {
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                float s = warp_sum(acc[t]);
                if (lane == 0) {
                    if constexpr (ACCUM) Y[(size_t)(m0 + t) * N + row] += scale * s;
                    else Y[(size_t)(m0 + t) * N + row] = s;
                }
            }
        }
    } else {
        __shared__ float sm[WARPS_PER_ROW][BM];
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                float s = warp_sum(acc[t]);
                if (lane == 0) sm[warp_id][t] = s;
            }
        }
        __syncthreads();
        if (warp_id == 0 && lane < BM && (BM <= 5 || lane < n_m)) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) tot += sm[w][lane];
            if constexpr (ACCUM) Y[(size_t)(m0 + lane) * N + row] += scale * tot;
            else Y[(size_t)(m0 + lane) * N + row] = tot;
        }
    }
}

// ZERO-SHUFFLE Q8_0 Tiled DP4A GEMM (supports WARPS_PER_ROW=1 or 4, exact BM=2,3,4,8!)
// Eliminates ALL inner-loop __shfl_down_sync MIO stalls -> 4-8x faster at M=2..4!
template <bool ACCUM, int BM, int WARPS_PER_ROW>
__global__ void linear_q8_0_dp4a_tile_kernel(const BlockQ8_0* __restrict__ W, const DevQ8_1* __restrict__ X,
                                             float* __restrict__ Y, int M, int N, int K, float scale) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = (WARPS_PER_ROW == 1) ? (blockIdx.x * WARPS_PER_BLK + warp_id) : blockIdx.x;
    int m0      = blockIdx.y * BM;
    if (row >= N) return;
    int n_m = (BM <= 5) ? BM : min(BM, M - m0);
    int nb  = K >> 5;
    const BlockQ8_0* w_row = W + (size_t)row * nb;
    int blk_in_warp = lane >> 3;
    int word_in_blk = lane & 7;
    int b_start = (WARPS_PER_ROW == 1) ? blk_in_warp : (warp_id * 4 + blk_in_warp);
    int b_step  = WARPS_PER_ROW * 4;

    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    for (int b = b_start; b < nb; b += b_step) {
        const BlockQ8_0* wb = w_row + b;
        const uint16_t* wp16 = reinterpret_cast<const uint16_t*>(wb->qs + word_in_blk * 4);
        int w4 = (int)((uint32_t)__ldg(wp16) | ((uint32_t)__ldg(wp16 + 1) << 16));
        float wd = d_fp16_to_f32(__ldg(&wb->d));

        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                const DevQ8_1* xb = X + (size_t)(m0 + t) * nb + b;
                int x4 = *reinterpret_cast<const int*>(xb->qs + word_in_blk * 4);
                acc[t] += (wd * xb->d) * (float)__dp4a(w4, x4, 0);
            }
        }
    }
    if constexpr (WARPS_PER_ROW == 1) {
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                float s = warp_sum(acc[t]);
                if (lane == 0) {
                    if constexpr (ACCUM) Y[(size_t)(m0 + t) * N + row] += scale * s;
                    else Y[(size_t)(m0 + t) * N + row] = s;
                }
            }
        }
    } else {
        __shared__ float sm[WARPS_PER_ROW][BM];
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                float s = warp_sum(acc[t]);
                if (lane == 0) sm[warp_id][t] = s;
            }
        }
        __syncthreads();
        if (warp_id == 0 && lane < BM && (BM <= 5 || lane < n_m)) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) tot += sm[w][lane];
            if constexpr (ACCUM) Y[(size_t)(m0 + lane) * N + row] += scale * tot;
            else Y[(size_t)(m0 + lane) * N + row] = tot;
        }
    }
}

template <bool ACCUM, int BM>
__global__ void linear_q4_k_dp4a_tile_kernel(const BlockQ4_K* __restrict__ W, const DevQ8_1* __restrict__ X,
                                             float* __restrict__ Y, int M, int N, int K, float scale) {
    int row  = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    int m0   = blockIdx.y * BM;
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    int n_m  = (BM <= 5) ? BM : min(BM, M - m0);
    int nb   = K >> 8;
    const BlockQ4_K* w_row = W + (size_t)row * nb;
    int sb_group = lane >> 3;
    int sub_lane = lane & 7;

    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockQ4_K* blk = w_row + b;
        uint32_t d_dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
        uint32_t s0   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 0));
        uint32_t s1   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 4));
        uint32_t s2   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 8));
        uint32_t q4b  = __ldg(reinterpret_cast<const uint32_t*>(blk->qs + sb_group * 32 + sub_lane * 4));
        int qlo = (int)(q4b & 0x0F0F0F0Fu);
        int qhi = (int)((q4b >> 4) & 0x0F0F0F0Fu);

        uint8_t sc1, mn1, sc2, mn2;
        d_get_scale_min_k4_u32(sb_group * 2 + 0, s0, s1, s2, sc1, mn1);
        d_get_scale_min_k4_u32(sb_group * 2 + 1, s0, s1, s2, sc2, mn2);
        float d    = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu));
        float dmin = d_fp16_to_f32((uint16_t)(d_dm >> 16));
        float d_sc1 = d * (float)sc1, d_sc2 = d * (float)sc2;
        float m_mn1 = dmin * (float)mn1, m_mn2 = dmin * (float)mn2;

        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                const DevQ8_1* xlo_b = X + (size_t)(m0 + t) * (nb * 8) + b * 8 + sb_group * 2;
                const DevQ8_1* xhi_b = xlo_b + 1;
                int dlo = __dp4a(qlo, *reinterpret_cast<const int*>(xlo_b->qs + sub_lane * 4), 0);
                int dhi = __dp4a(qhi, *reinterpret_cast<const int*>(xhi_b->qs + sub_lane * 4), 0);
                acc[t] += (d_sc1 * xlo_b->d) * (float)dlo + (d_sc2 * xhi_b->d) * (float)dhi;
                if (sub_lane == 0) acc[t] -= m_mn1 * xlo_b->s + m_mn2 * xhi_b->s;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (BM <= 5 || t < n_m) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                if constexpr (ACCUM) Y[(size_t)(m0 + t) * N + row] += scale * s;
                else Y[(size_t)(m0 + t) * N + row] = s;
            }
        }
    }
}

// High-BW 8-Lane/Block Chain-4 2-Rows-Per-Warp Q5_K Tiled Kernel (93-97% GDDR7 BW on wqkv_z 12288x2048!)
// 16B uint4 weight loads + hoisted int2/float2 X shared across Row 0 & Row 1 + 4x chained dp4a per I2F, 0 spills!
template <bool ACCUM, int BM>
__global__ void __launch_bounds__(128)
linear_q5_k_dp4a_tile_kernel(const BlockQ5_K* __restrict__ W, const DevQ8_1* __restrict__ X,
                             float* __restrict__ Y, int M, int N, int K, float scale) {
    const int row0 = (blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5)) * 2;
    const int m0   = blockIdx.y * BM;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);
    const int lane  = threadIdx.x & 31;
    const int n_m   = (BM <= 5) ? BM : min(BM, M - m0);
    const int nb    = K >> 8;

    const BlockQ5_K* w_row0 = W + (size_t)row0 * nb;
    const BlockQ5_K* w_row1 = has1 ? (w_row0 + nb) : w_row0;

    // 32 lanes = 4 super-blocks in parallel x 8 lanes/block (4 sb_groups x 2 halves of 16 elems!)
    const int l_in_b   = lane & 7;    // 0..7
    const int sb_group = l_in_b >> 1; // 0..3
    const int half16   = l_in_b & 1;  // 0 or 1
    const int shift1   = sb_group * 2;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const size_t x_row_stride = (size_t)nb * 8;
    const DevQ8_1* x_base = X + (size_t)m0 * x_row_stride + sb_group * 2;

    #pragma unroll 1
    for (int b = (lane >> 3); b < nb; b += 4) {
        int qlo0[4], qhi0[4], qlo1[4], qhi1[4];
        float d_sc1_0, d_sc2_0, m_mn1_0, m_mn2_0;
        float d_sc1_1, d_sc2_1, m_mn1_1, m_mn2_1;
        d_load_q5_k_4x(w_row0 + b, sb_group, half16, shift1, qlo0, qhi0, d_sc1_0, d_sc2_0, m_mn1_0, m_mn2_0);
        d_load_q5_k_4x(w_row1 + b, sb_group, half16, shift1, qlo1, qhi1, d_sc1_1, d_sc2_1, m_mn1_1, m_mn2_1);

        const DevQ8_1* x_b = x_base + (size_t)b * 8;
        const int xq_off = half16 * 16;
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                const DevQ8_1* xlo = x_b + (size_t)t * x_row_stride;
                {
                    const int2* xlo2 = reinterpret_cast<const int2*>(xlo->qs + xq_off);
                    int2 xl0 = __ldg(xlo2 + 0), xl1 = __ldg(xlo2 + 1);
                    float2 ds_lo = __ldg(reinterpret_cast<const float2*>(&xlo->d));
                    int dlo0 = __dp4a(qlo0[0], xl0.x, 0);
                    dlo0     = __dp4a(qlo0[1], xl0.y, dlo0);
                    dlo0     = __dp4a(qlo0[2], xl1.x, dlo0);
                    dlo0     = __dp4a(qlo0[3], xl1.y, dlo0);
                    acc0[t] = fmaf(d_sc1_0 * ds_lo.x, (float)dlo0, acc0[t]);

                    int dlo1 = __dp4a(qlo1[0], xl0.x, 0);
                    dlo1     = __dp4a(qlo1[1], xl0.y, dlo1);
                    dlo1     = __dp4a(qlo1[2], xl1.x, dlo1);
                    dlo1     = __dp4a(qlo1[3], xl1.y, dlo1);
                    acc1[t] = fmaf(d_sc1_1 * ds_lo.x, (float)dlo1, acc1[t]);
                    if (half16 == 0) {
                        acc0[t] = fmaf(-m_mn1_0, ds_lo.y, acc0[t]);
                        acc1[t] = fmaf(-m_mn1_1, ds_lo.y, acc1[t]);
                    }
                }
                {
                    const DevQ8_1* xhi = xlo + 1;
                    const int2* xhi2 = reinterpret_cast<const int2*>(xhi->qs + xq_off);
                    int2 xh0 = __ldg(xhi2 + 0), xh1 = __ldg(xhi2 + 1);
                    float2 ds_hi = __ldg(reinterpret_cast<const float2*>(&xhi->d));
                    int dhi0 = __dp4a(qhi0[0], xh0.x, 0);
                    dhi0     = __dp4a(qhi0[1], xh0.y, dhi0);
                    dhi0     = __dp4a(qhi0[2], xh1.x, dhi0);
                    dhi0     = __dp4a(qhi0[3], xh1.y, dhi0);
                    acc0[t] = fmaf(d_sc2_0 * ds_hi.x, (float)dhi0, acc0[t]);

                    int dhi1 = __dp4a(qhi1[0], xh0.x, 0);
                    dhi1     = __dp4a(qhi1[1], xh0.y, dhi1);
                    dhi1     = __dp4a(qhi1[2], xh1.x, dhi1);
                    dhi1     = __dp4a(qhi1[3], xh1.y, dhi1);
                    acc1[t] = fmaf(d_sc2_1 * ds_hi.x, (float)dhi1, acc1[t]);
                    if (half16 == 0) {
                        acc0[t] = fmaf(-m_mn2_0, ds_hi.y, acc0[t]);
                        acc1[t] = fmaf(-m_mn2_1, ds_hi.y, acc1[t]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (BM <= 5 || t < n_m) {
            float s0 = warp_sum(acc0[t]);
            float s1 = warp_sum(acc1[t]);
            if (lane == 0) {
                const int r_out = (blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5)) * 2;
                const int m_out = blockIdx.y * BM + t;
                const size_t y_off = (size_t)m_out * N + r_out;
                if constexpr (ACCUM) {
                    Y[y_off] += scale * s0;
                    if (r_out + 1 < N) Y[y_off + 1] += scale * s1;
                } else {
                    Y[y_off] = s0;
                    if (r_out + 1 < N) Y[y_off + 1] = s1;
                }
            }
        }
    }
}

// Split-K Chain-4 Q5_K Tiled Kernel (WARPS_PER_ROW=4, 2 rows/CTA -> saturates all 26 SMs on skinny large-K Q5_K!)
template <bool ACCUM, int BM>
__global__ void __launch_bounds__(128)
linear_q5_k_dp4a_splitk_tile_kernel(const BlockQ5_K* __restrict__ W, const DevQ8_1* __restrict__ X,
                                    float* __restrict__ Y, int M, int N, int K, float scale) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = blockIdx.x * 2;
    const int m0      = blockIdx.y * BM;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);
    const int n_m   = (BM <= 5) ? BM : min(BM, M - m0);
    const int nb    = K >> 8;

    const BlockQ5_K* w_row0 = W + (size_t)row0 * nb;
    const BlockQ5_K* w_row1 = has1 ? (w_row0 + nb) : w_row0;

    const int blk_in_w = lane >> 3;
    const int l_in_b   = lane & 7;
    const int sb_group = l_in_b >> 1;
    const int half16   = l_in_b & 1;
    const int shift1   = sb_group * 2;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const size_t x_row_stride = (size_t)nb * 8;
    const DevQ8_1* x_base = X + (size_t)m0 * x_row_stride + sb_group * 2;

    #pragma unroll 1
    for (int b = warp_id * 4 + blk_in_w; b < nb; b += 16) {
        int qlo0[4], qhi0[4], qlo1[4], qhi1[4];
        float d_sc1_0, d_sc2_0, m_mn1_0, m_mn2_0;
        float d_sc1_1, d_sc2_1, m_mn1_1, m_mn2_1;
        d_load_q5_k_4x(w_row0 + b, sb_group, half16, shift1, qlo0, qhi0, d_sc1_0, d_sc2_0, m_mn1_0, m_mn2_0);
        d_load_q5_k_4x(w_row1 + b, sb_group, half16, shift1, qlo1, qhi1, d_sc1_1, d_sc2_1, m_mn1_1, m_mn2_1);

        const DevQ8_1* x_b = x_base + (size_t)b * 8;
        const int xq_off = half16 * 16;
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                const DevQ8_1* xlo = x_b + (size_t)t * x_row_stride;
                {
                    const int2* xlo2 = reinterpret_cast<const int2*>(xlo->qs + xq_off);
                    int2 xl0 = __ldg(xlo2 + 0), xl1 = __ldg(xlo2 + 1);
                    float2 ds_lo = __ldg(reinterpret_cast<const float2*>(&xlo->d));
                    int dlo0 = __dp4a(qlo0[0], xl0.x, 0);
                    dlo0     = __dp4a(qlo0[1], xl0.y, dlo0);
                    dlo0     = __dp4a(qlo0[2], xl1.x, dlo0);
                    dlo0     = __dp4a(qlo0[3], xl1.y, dlo0);
                    acc0[t] = fmaf(d_sc1_0 * ds_lo.x, (float)dlo0, acc0[t]);

                    int dlo1 = __dp4a(qlo1[0], xl0.x, 0);
                    dlo1     = __dp4a(qlo1[1], xl0.y, dlo1);
                    dlo1     = __dp4a(qlo1[2], xl1.x, dlo1);
                    dlo1     = __dp4a(qlo1[3], xl1.y, dlo1);
                    acc1[t] = fmaf(d_sc1_1 * ds_lo.x, (float)dlo1, acc1[t]);
                    if (half16 == 0) {
                        acc0[t] = fmaf(-m_mn1_0, ds_lo.y, acc0[t]);
                        acc1[t] = fmaf(-m_mn1_1, ds_lo.y, acc1[t]);
                    }
                }
                {
                    const DevQ8_1* xhi = xlo + 1;
                    const int2* xhi2 = reinterpret_cast<const int2*>(xhi->qs + xq_off);
                    int2 xh0 = __ldg(xhi2 + 0), xh1 = __ldg(xhi2 + 1);
                    float2 ds_hi = __ldg(reinterpret_cast<const float2*>(&xhi->d));
                    int dhi0 = __dp4a(qhi0[0], xh0.x, 0);
                    dhi0     = __dp4a(qhi0[1], xh0.y, dhi0);
                    dhi0     = __dp4a(qhi0[2], xh1.x, dhi0);
                    dhi0     = __dp4a(qhi0[3], xh1.y, dhi0);
                    acc0[t] = fmaf(d_sc2_0 * ds_hi.x, (float)dhi0, acc0[t]);

                    int dhi1 = __dp4a(qhi1[0], xh0.x, 0);
                    dhi1     = __dp4a(qhi1[1], xh0.y, dhi1);
                    dhi1     = __dp4a(qhi1[2], xh1.x, dhi1);
                    dhi1     = __dp4a(qhi1[3], xh1.y, dhi1);
                    acc1[t] = fmaf(d_sc2_1 * ds_hi.x, (float)dhi1, acc1[t]);
                    if (half16 == 0) {
                        acc0[t] = fmaf(-m_mn2_0, ds_hi.y, acc0[t]);
                        acc1[t] = fmaf(-m_mn2_1, ds_hi.y, acc1[t]);
                    }
                }
            }
        }
    }

    __shared__ float s0[4][BM], s1[4][BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (BM <= 5 || t < n_m) {
            float v0 = warp_sum(acc0[t]);
            float v1 = warp_sum(acc1[t]);
            if (lane == 0) { s0[warp_id][t] = v0; s1[warp_id][t] = v1; }
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane < BM && (BM <= 5 || lane < n_m)) {
        float tot0 = (s0[0][lane] + s0[1][lane]) + (s0[2][lane] + s0[3][lane]);
        float tot1 = (s1[0][lane] + s1[1][lane]) + (s1[2][lane] + s1[3][lane]);
        if constexpr (ACCUM) {
            Y[(size_t)(m0 + lane) * N + row0] += scale * tot0;
            if (has1) Y[(size_t)(m0 + lane) * N + row0 + 1] += scale * tot1;
        } else {
            Y[(size_t)(m0 + lane) * N + row0] = tot0;
            if (has1) Y[(size_t)(m0 + lane) * N + row0 + 1] = tot1;
        }
    }
}

// 4B-aligned 32-lane hoisted-X Q5_K Tiled Kernel (fallback for nb < 4 or non-16B-aligned W!)
template <bool ACCUM, int BM>
__global__ void __launch_bounds__(128)
linear_q5_k_dp4a_smallk_tile_kernel(const BlockQ5_K* __restrict__ W, const DevQ8_1* __restrict__ X,
                                    float* __restrict__ Y, int M, int N, int K, float scale) {
    const int row0 = (blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5)) * 2;
    const int m0   = blockIdx.y * BM;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);
    const int lane  = threadIdx.x & 31;
    const int n_m   = (BM <= 5) ? BM : min(BM, M - m0);
    const int nb    = K >> 8;

    const BlockQ5_K* w_row0 = W + (size_t)row0 * nb;
    const BlockQ5_K* w_row1 = has1 ? (w_row0 + nb) : w_row0;
    const int sb_group = lane >> 3;
    const int sub_lane = lane & 7;
    const int shift1   = sb_group * 2;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const size_t x_row_stride = (size_t)nb * 8;
    const DevQ8_1* x_base = X + (size_t)m0 * x_row_stride + sb_group * 2;

    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        int qlo0, qhi0, qlo1, qhi1;
        float d_sc1_0, d_sc2_0, m_mn1_0, m_mn2_0;
        float d_sc1_1, d_sc2_1, m_mn1_1, m_mn2_1;
        d_load_q5_k_lane(w_row0 + b, sb_group, sub_lane, lane, shift1, qlo0, qhi0, d_sc1_0, d_sc2_0, m_mn1_0, m_mn2_0);
        d_load_q5_k_lane(w_row1 + b, sb_group, sub_lane, lane, shift1, qlo1, qhi1, d_sc1_1, d_sc2_1, m_mn1_1, m_mn2_1);

        const DevQ8_1* x_b = x_base + (size_t)b * 8;
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                const DevQ8_1* xlo = x_b + (size_t)t * x_row_stride;
                const DevQ8_1* xhi = xlo + 1;
                int xlo4 = __ldg(reinterpret_cast<const int*>(xlo->qs + sub_lane * 4));
                int xhi4 = __ldg(reinterpret_cast<const int*>(xhi->qs + sub_lane * 4));
                float2 ds_lo = __ldg(reinterpret_cast<const float2*>(&xlo->d));
                float2 ds_hi = __ldg(reinterpret_cast<const float2*>(&xhi->d));

                acc0[t] = fmaf(d_sc1_0 * ds_lo.x, (float)__dp4a(qlo0, xlo4, 0), acc0[t]);
                acc0[t] = fmaf(d_sc2_0 * ds_hi.x, (float)__dp4a(qhi0, xhi4, 0), acc0[t]);
                acc1[t] = fmaf(d_sc1_1 * ds_lo.x, (float)__dp4a(qlo1, xlo4, 0), acc1[t]);
                acc1[t] = fmaf(d_sc2_1 * ds_hi.x, (float)__dp4a(qhi1, xhi4, 0), acc1[t]);
                if (sub_lane == 0) {
                    acc0[t] = fmaf(-m_mn1_0, ds_lo.y, fmaf(-m_mn2_0, ds_hi.y, acc0[t]));
                    acc1[t] = fmaf(-m_mn1_1, ds_lo.y, fmaf(-m_mn2_1, ds_hi.y, acc1[t]));
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (BM <= 5 || t < n_m) {
            float s0 = warp_sum(acc0[t]);
            float s1 = warp_sum(acc1[t]);
            if (lane == 0) {
                if constexpr (ACCUM) {
                    Y[(size_t)(m0 + t) * N + row0] += scale * s0;
                    if (has1) Y[(size_t)(m0 + t) * N + row0 + 1] += scale * s1;
                } else {
                    Y[(size_t)(m0 + t) * N + row0] = s0;
                    if (has1) Y[(size_t)(m0 + t) * N + row0 + 1] = s1;
                }
            }
        }
    }
}

// Blackwell sm_120a Native Zero-LUT NVFP4 W4A16 2-Row Tiled Kernel (N > 512, BM=1..8, 0 SMEM, 0 barriers!)
template <bool ACCUM, int BM>
__global__ void __launch_bounds__(128)
linear_nvfp4_2row_tile_kernel(const BlockNVFP4* __restrict__ W, const float* __restrict__ X,
                              float* __restrict__ Y, int M, int N, int K, float scale) {
    int row0 = (blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5)) * 2;
    int m0   = blockIdx.y * BM;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int lane = threadIdx.x & 31;
    int n_m  = (BM <= 5) ? BM : min(BM, M - m0);
    int nb   = K >> 8;
    const BlockNVFP4* w_row0 = W + (size_t)row0 * nb;
    const BlockNVFP4* w_row1 = has1 ? (w_row0 + nb) : w_row0;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int b = 0; b < nb; ++b) {
        {
            float sc0, w0, w1, w2, w3, w4, w5, w6, w7;
            d_unpack_nvfp4_lane8(w_row0 + b, lane, sc0, w0, w1, w2, w3, w4, w5, w6, w7);
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (BM <= 5 || t < n_m) {
                    const float4* xp = reinterpret_cast<const float4*>(X + (size_t)(m0 + t) * K + b * 256 + lane * 8);
                    float4 xv0 = __ldg(xp + 0);
                    float4 xv1 = __ldg(xp + 1);
                    float dot = (w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w) +
                                (w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w);
                    acc0[t] += sc0 * dot;
                }
            }
        }
        if (has1) {
            float sc1, w0, w1, w2, w3, w4, w5, w6, w7;
            d_unpack_nvfp4_lane8(w_row1 + b, lane, sc1, w0, w1, w2, w3, w4, w5, w6, w7);
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (BM <= 5 || t < n_m) {
                    const float4* xp = reinterpret_cast<const float4*>(X + (size_t)(m0 + t) * K + b * 256 + lane * 8);
                    float4 xv0 = __ldg(xp + 0);
                    float4 xv1 = __ldg(xp + 1);
                    float dot = (w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w) +
                                (w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w);
                    acc1[t] += sc1 * dot;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (BM <= 5 || t < n_m) {
            float s0 = warp_sum(acc0[t]);
            float s1 = warp_sum(acc1[t]);
            if (lane == 0) {
                if constexpr (ACCUM) {
                    Y[(size_t)(m0 + t) * N + row0] += scale * s0;
                    if (has1) Y[(size_t)(m0 + t) * N + row0 + 1] += scale * s1;
                } else {
                    Y[(size_t)(m0 + t) * N + row0] = s0;
                    if (has1) Y[(size_t)(m0 + t) * N + row0 + 1] = s1;
                }
            }
        }
    }
}

// Blackwell sm_120a Native NVFP4 W4A16 Split-K Tiled Kernel (WARPS_PER_ROW=4 saturates all 26 SMs on skinny N<=512, K>=1024!)
template <bool ACCUM, int BM, int WARPS_PER_ROW = 4>
__global__ void __launch_bounds__(128)
linear_nvfp4_splitk_tile_kernel(const BlockNVFP4* __restrict__ W, const float* __restrict__ X,
                                float* __restrict__ Y, int M, int N, int K, float scale) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = (WARPS_PER_ROW == 1) ? (blockIdx.x * WARPS_PER_BLK + warp_id) : blockIdx.x;
    int m0      = blockIdx.y * BM;
    if (row >= N) return;
    int n_m = (BM <= 5) ? BM : min(BM, M - m0);
    int nb  = K >> 8;
    const BlockNVFP4* w_row = W + (size_t)row * nb;

    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    int b_start = (WARPS_PER_ROW == 1) ? 0 : warp_id;
    int b_step  = WARPS_PER_ROW;
    for (int b = b_start; b < nb; b += b_step) {
        float sc, w0, w1, w2, w3, w4, w5, w6, w7;
        d_unpack_nvfp4_lane8(w_row + b, lane, sc, w0, w1, w2, w3, w4, w5, w6, w7);
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                const float4* xp = reinterpret_cast<const float4*>(X + (size_t)(m0 + t) * K + b * 256 + lane * 8);
                float4 xv0 = __ldg(xp + 0);
                float4 xv1 = __ldg(xp + 1);
                float dot = (w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w) +
                            (w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w);
                acc[t] += sc * dot;
            }
        }
    }

    if constexpr (WARPS_PER_ROW == 1) {
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                float s = warp_sum(acc[t]);
                if (lane == 0) {
                    if constexpr (ACCUM) Y[(size_t)(m0 + t) * N + row] += scale * s;
                    else Y[(size_t)(m0 + t) * N + row] = s;
                }
            }
        }
    } else {
        __shared__ float sm[WARPS_PER_ROW][BM];
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                float s = warp_sum(acc[t]);
                if (lane == 0) sm[warp_id][t] = s;
            }
        }
        __syncthreads();
        if (warp_id == 0 && lane < BM && (BM <= 5 || lane < n_m)) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) tot += sm[w][lane];
            if constexpr (ACCUM) Y[(size_t)(m0 + lane) * N + row] += scale * tot;
            else Y[(size_t)(m0 + lane) * N + row] = tot;
        }
    }
}

// Compile-time / runtime safe 4B/2B-aligned Q6_K lane loader (sizeof(BlockQ6_K)=210 == 2 mod 4!).
// ALIGN_MODE: 0 = runtime 4B/2B check, 1 = guaranteed 4B-aligned, 2 = 2B-aligned (2 mod 4).
template <int ALIGN_MODE>
__device__ __forceinline__ void d_load_q6_k_lane(
    const BlockQ6_K* __restrict__ blk,
    int ql_off, int qh_off,
    uint32_t sh_a, uint32_t sh_b,
    int sc_a_idx, int sc_b_idx,
    int& qa, int& qb, float& d_sca, float& d_scb) {
    float d = d_fp16_to_f32(__ldg(&blk->d));
    const uint8_t* ql_p = blk->ql + ql_off;
    const uint8_t* qh_p = blk->qh + qh_off;
    uint32_t ql4, qh4;
    if constexpr (ALIGN_MODE == 1) {
        ql4 = __ldg(reinterpret_cast<const uint32_t*>(ql_p));
        qh4 = __ldg(reinterpret_cast<const uint32_t*>(qh_p));
    } else if constexpr (ALIGN_MODE == 2) {
        const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(ql_p);
        const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(qh_p);
        ql4 = (uint32_t)__ldg(ql16) | ((uint32_t)__ldg(ql16 + 1) << 16);
        qh4 = (uint32_t)__ldg(qh16) | ((uint32_t)__ldg(qh16 + 1) << 16);
    } else {
        if (((uintptr_t)blk & 3u) == 0u) {
            ql4 = __ldg(reinterpret_cast<const uint32_t*>(ql_p));
            qh4 = __ldg(reinterpret_cast<const uint32_t*>(qh_p));
        } else {
            const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(ql_p);
            const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(qh_p);
            ql4 = (uint32_t)__ldg(ql16) | ((uint32_t)__ldg(ql16 + 1) << 16);
            qh4 = (uint32_t)__ldg(qh16) | ((uint32_t)__ldg(qh16 + 1) << 16);
        }
    }
    d_sca = d * (float)(int)__ldg(&blk->scales[sc_a_idx]);
    d_scb = d * (float)(int)__ldg(&blk->scales[sc_b_idx]);
    uint32_t qa_u80 = ((ql4 & 0x0F0F0F0Fu) | 0x80808080u) | ((qh4 << sh_a) & 0x30303030u);
    uint32_t qb_u80 = (((ql4 >> 4) & 0x0F0F0F0Fu) | 0x80808080u) | ((qh4 >> sh_b) & 0x30303030u);
    qa = (int)((qa_u80 - 0x20202020u) ^ 0x80808080u);
    qb = (int)((qb_u80 - 0x20202020u) ^ 0x80808080u);
}

// Zero-SMEM / Zero-Barrier 2-Rows-Per-Warp Q6_K Tiled Kernel (BM=1..5,8; hoists X ONCE across Row 0 & Row 1!)
template <bool ACCUM, int BM>
__global__ void __launch_bounds__(128)
linear_q6_k_dp4a_2row_tile_kernel(const BlockQ6_K* __restrict__ W, const DevQ8_1* __restrict__ X,
                                  float* __restrict__ Y, int M, int N, int K, float scale) {
    int row0 = (blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5)) * 2;
    int m0   = blockIdx.y * BM;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int lane = threadIdx.x & 31;
    int n_m  = (BM <= 5) ? BM : min(BM, M - m0);
    int nb   = K >> 8;
    const BlockQ6_K* w_row0 = W + (size_t)row0 * nb;
    const BlockQ6_K* w_row1 = has1 ? (w_row0 + nb) : w_row0;

    int half = lane >> 4;
    int pair = (lane >> 3) & 1;
    int w4i  = lane & 7;
    int is   = w4i >> 2;
    uint32_t sh_a = (pair == 0) ? 4u : 2u;
    uint32_t sh_b = (pair == 0) ? 0u : 2u;
    int ql_off   = lane * 4;
    int qh_off   = half * 32 + w4i * 4;
    int sb_a     = half * 4 + pair;
    int sc_a_idx = half * 8 + is + pair * 2;
    int sc_b_idx = sc_a_idx + 4;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const size_t x_row_stride = (size_t)nb * 8;
    const DevQ8_1* x_base = X + (size_t)m0 * x_row_stride + sb_a;

    for (int b = 0; b < nb; ++b) {
        int qa0, qb0, qa1, qb1;
        float d_sca0, d_scb0, d_sca1, d_scb1;
        d_load_q6_k_lane<0>(w_row0 + b, ql_off, qh_off, sh_a, sh_b, sc_a_idx, sc_b_idx, qa0, qb0, d_sca0, d_scb0);
        d_load_q6_k_lane<0>(w_row1 + b, ql_off, qh_off, sh_a, sh_b, sc_a_idx, sc_b_idx, qa1, qb1, d_sca1, d_scb1);

        const DevQ8_1* xa_b = x_base + (size_t)b * 8;
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                const DevQ8_1* xa = xa_b + (size_t)t * x_row_stride;
                const DevQ8_1* xb = xa + 2;
                int xa4 = __ldg(reinterpret_cast<const int*>(xa->qs + w4i * 4));
                int xb4 = __ldg(reinterpret_cast<const int*>(xb->qs + w4i * 4));
                float d_xa = __ldg(&xa->d);
                float d_xb = __ldg(&xb->d);
                acc0[t] = fmaf(d_sca0 * d_xa, (float)__dp4a(qa0, xa4, 0), acc0[t]);
                acc0[t] = fmaf(d_scb0 * d_xb, (float)__dp4a(qb0, xb4, 0), acc0[t]);
                acc1[t] = fmaf(d_sca1 * d_xa, (float)__dp4a(qa1, xa4, 0), acc1[t]);
                acc1[t] = fmaf(d_scb1 * d_xb, (float)__dp4a(qb1, xb4, 0), acc1[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (BM <= 5 || t < n_m) {
            float s0 = warp_sum(acc0[t]);
            float s1 = warp_sum(acc1[t]);
            if (lane == 0) {
                if constexpr (ACCUM) {
                    Y[(size_t)(m0 + t) * N + row0] += scale * s0;
                    if (has1) Y[(size_t)(m0 + t) * N + row0 + 1] += scale * s1;
                } else {
                    Y[(size_t)(m0 + t) * N + row0] = s0;
                    if (has1) Y[(size_t)(m0 + t) * N + row0 + 1] = s1;
                }
            }
        }
    }
}

// Split-K Q6_K DP4A Tiled Kernel (WARPS_PER_ROW=4, 128 threads, ROWS_PER_WARP=1 or 2; BM=1..5,8).
// With WARPS_PER_ROW=4 (stride 4*210=840 == 0 mod 4), 4B/2B block alignment is loop-invariant -> zero branch in hot loop!
// ROWS_PER_WARP=2 (grid((N+1)/2, gy)) halves X loads & barriers while saturating all 26 SMs on N=256..2048!
template <bool ACCUM, int BM, int WARPS_PER_ROW = 4, int ROWS_PER_WARP = 2>
__global__ void __launch_bounds__(128)
linear_q6_k_dp4a_splitk_tile_kernel(const BlockQ6_K* __restrict__ W, const DevQ8_1* __restrict__ X,
                                    float* __restrict__ Y, int M, int N, int K, float scale) {
    static_assert(WARPS_PER_ROW == 4 && (ROWS_PER_WARP == 1 || ROWS_PER_WARP == 2));
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row0    = blockIdx.x * ROWS_PER_WARP;
    int m0      = blockIdx.y * BM;
    if (row0 >= N) return;
    bool has1 = (ROWS_PER_WARP == 2) && (row0 + 1 < N);
    int n_m   = (BM <= 5) ? BM : min(BM, M - m0);
    int nb    = K >> 8;

    const BlockQ6_K* w_row0 = W + (size_t)row0 * nb;
    const BlockQ6_K* w_row1 = has1 ? (w_row0 + nb) : w_row0;

    int half = lane >> 4;
    int pair = (lane >> 3) & 1;
    int w4i  = lane & 7;
    int is   = w4i >> 2;
    uint32_t sh_a = (pair == 0) ? 4u : 2u;
    uint32_t sh_b = (pair == 0) ? 0u : 2u;
    int ql_off   = lane * 4;
    int qh_off   = half * 32 + w4i * 4;
    int sb_a     = half * 4 + pair;
    int sc_a_idx = half * 8 + is + pair * 2;
    int sc_b_idx = sc_a_idx + 4;

    const size_t x_row_stride = (size_t)nb * 8;
    const DevQ8_1* x_base = X + (size_t)m0 * x_row_stride + sb_a;

    if constexpr (ROWS_PER_WARP == 1) {
        float acc0[BM];
        #pragma unroll
        for (int t = 0; t < BM; ++t) acc0[t] = 0.0f;

        auto run_loop = [&]<int AMODE>() {
            #pragma unroll 1
            for (int b = warp_id; b < nb; b += WARPS_PER_ROW) {
                int qa0, qb0;
                float d_sca0, d_scb0;
                d_load_q6_k_lane<AMODE>(w_row0 + b, ql_off, qh_off, sh_a, sh_b, sc_a_idx, sc_b_idx, qa0, qb0, d_sca0, d_scb0);
                const DevQ8_1* xa_b = x_base + (size_t)b * 8;
                #pragma unroll
                for (int t = 0; t < BM; ++t) {
                    if (BM <= 5 || t < n_m) {
                        const DevQ8_1* xa = xa_b + (size_t)t * x_row_stride;
                        const DevQ8_1* xb = xa + 2;
                        int xa4 = __ldg(reinterpret_cast<const int*>(xa->qs + w4i * 4));
                        int xb4 = __ldg(reinterpret_cast<const int*>(xb->qs + w4i * 4));
                        acc0[t] = fmaf(d_sca0 * __ldg(&xa->d), (float)__dp4a(qa0, xa4, 0), acc0[t]);
                        acc0[t] = fmaf(d_scb0 * __ldg(&xb->d), (float)__dp4a(qb0, xb4, 0), acc0[t]);
                    }
                }
            }
        };

        if ((((uintptr_t)(w_row0 + warp_id)) & 3u) == 0u) run_loop.template operator()<1>();
        else                                              run_loop.template operator()<2>();

        __shared__ float s0[WARPS_PER_ROW][BM];
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                float v0 = warp_sum(acc0[t]);
                if (lane == 0) s0[warp_id][t] = v0;
            }
        }
        __syncthreads();
        if (warp_id == 0 && lane < BM && (BM <= 5 || lane < n_m)) {
            float tot0 = s0[0][lane] + s0[1][lane] + s0[2][lane] + s0[3][lane];
            if constexpr (ACCUM) Y[(size_t)(m0 + lane) * N + row0] += scale * tot0;
            else                 Y[(size_t)(m0 + lane) * N + row0]  = tot0;
        }
    } else {
        float acc0[BM], acc1[BM];
        #pragma unroll
        for (int t = 0; t < BM; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

        auto run_loop = [&]<int AMODE>() {
            #pragma unroll 1
            for (int b = warp_id; b < nb; b += WARPS_PER_ROW) {
                int qa0, qb0, qa1, qb1;
                float d_sca0, d_scb0, d_sca1, d_scb1;
                d_load_q6_k_lane<AMODE>(w_row0 + b, ql_off, qh_off, sh_a, sh_b, sc_a_idx, sc_b_idx, qa0, qb0, d_sca0, d_scb0);
                d_load_q6_k_lane<AMODE>(w_row1 + b, ql_off, qh_off, sh_a, sh_b, sc_a_idx, sc_b_idx, qa1, qb1, d_sca1, d_scb1);
                const DevQ8_1* xa_b = x_base + (size_t)b * 8;
                #pragma unroll
                for (int t = 0; t < BM; ++t) {
                    if (BM <= 5 || t < n_m) {
                        const DevQ8_1* xa = xa_b + (size_t)t * x_row_stride;
                        const DevQ8_1* xb = xa + 2;
                        int xa4 = __ldg(reinterpret_cast<const int*>(xa->qs + w4i * 4));
                        int xb4 = __ldg(reinterpret_cast<const int*>(xb->qs + w4i * 4));
                        float d_xa = __ldg(&xa->d);
                        float d_xb = __ldg(&xb->d);
                        acc0[t] = fmaf(d_sca0 * d_xa, (float)__dp4a(qa0, xa4, 0), acc0[t]);
                        acc0[t] = fmaf(d_scb0 * d_xb, (float)__dp4a(qb0, xb4, 0), acc0[t]);
                        acc1[t] = fmaf(d_sca1 * d_xa, (float)__dp4a(qa1, xa4, 0), acc1[t]);
                        acc1[t] = fmaf(d_scb1 * d_xb, (float)__dp4a(qb1, xb4, 0), acc1[t]);
                    }
                }
            }
        };

        uintptr_t a0 = (uintptr_t)(w_row0 + warp_id) & 3u;
        uintptr_t a1 = (uintptr_t)(w_row1 + warp_id) & 3u;
        if (a0 == 0u && a1 == 0u)      run_loop.template operator()<1>();
        else if (a0 != 0u && a1 != 0u) run_loop.template operator()<2>();
        else                           run_loop.template operator()<0>();

        __shared__ float s0[WARPS_PER_ROW][BM], s1[WARPS_PER_ROW][BM];
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                float v0 = warp_sum(acc0[t]);
                float v1 = warp_sum(acc1[t]);
                if (lane == 0) { s0[warp_id][t] = v0; s1[warp_id][t] = v1; }
            }
        }
        __syncthreads();
        if (warp_id == 0 && lane < BM && (BM <= 5 || lane < n_m)) {
            float tot0 = s0[0][lane] + s0[1][lane] + s0[2][lane] + s0[3][lane];
            float tot1 = s1[0][lane] + s1[1][lane] + s1[2][lane] + s1[3][lane];
            if constexpr (ACCUM) {
                Y[(size_t)(m0 + lane) * N + row0] += scale * tot0;
                if (has1) Y[(size_t)(m0 + lane) * N + row0 + 1] += scale * tot1;
            } else {
                Y[(size_t)(m0 + lane) * N + row0] = tot0;
                if (has1) Y[(size_t)(m0 + lane) * N + row0 + 1] = tot1;
            }
        }
    }
}

template <bool ACCUM, int BM>
__global__ void linear_q6_k_dp4a_tile_kernel(const BlockQ6_K* __restrict__ W, const DevQ8_1* __restrict__ X,
                                             float* __restrict__ Y, int M, int N, int K, float scale) {
    int row  = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    int m0   = blockIdx.y * BM;
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    int n_m  = (BM <= 5) ? BM : min(BM, M - m0);
    int nb   = K >> 8;
    const BlockQ6_K* w_row = W + (size_t)row * nb;

    int half = lane >> 4;
    int pair = (lane >> 3) & 1;
    int w4i  = lane & 7;
    int is   = w4i >> 2;
    uint32_t sh_lo = (pair == 0) ? 0 : 2;
    uint32_t sh_hi = (pair == 0) ? 4 : 6;
    int sb_a = half * 4 + pair, sb_b = sb_a + 2;
    int sc_a_idx = half * 8 + is + pair * 2, sc_b_idx = sc_a_idx + 4;

    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockQ6_K* blk = w_row + b;
        float d = d_fp16_to_f32(__ldg(&blk->d));
        const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(blk->ql + half * 64 + pair * 32 + w4i * 4);
        const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(blk->qh + half * 32 + w4i * 4);
        uint32_t ql4 = (uint32_t)__ldg(ql16) | ((uint32_t)__ldg(ql16 + 1) << 16);
        uint32_t qh4 = (uint32_t)__ldg(qh16) | ((uint32_t)__ldg(qh16 + 1) << 16);
        uint32_t q_a_u = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh_lo) & 0x03030303u) << 4);
        uint32_t q_b_u = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh_hi) & 0x03030303u) << 4);
        int q_a = (int)(((q_a_u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        int q_b = (int)(((q_b_u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        float d_sca = d * (float)(int)__ldg(&blk->scales[sc_a_idx]);
        float d_scb = d * (float)(int)__ldg(&blk->scales[sc_b_idx]);

        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (BM <= 5 || t < n_m) {
                const DevQ8_1* xa = X + (size_t)(m0 + t) * (nb * 8) + b * 8 + sb_a;
                const DevQ8_1* xb = X + (size_t)(m0 + t) * (nb * 8) + b * 8 + sb_b;
                int dpa = __dp4a(q_a, __ldg(reinterpret_cast<const int*>(xa->qs + w4i * 4)), 0);
                int dpb = __dp4a(q_b, __ldg(reinterpret_cast<const int*>(xb->qs + w4i * 4)), 0);
                acc[t] += (d_sca * __ldg(&xa->d)) * (float)dpa + (d_scb * __ldg(&xb->d)) * (float)dpb;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (BM <= 5 || t < n_m) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                if constexpr (ACCUM) Y[(size_t)(m0 + t) * N + row] += scale * s;
                else Y[(size_t)(m0 + t) * N + row] = s;
            }
        }
    }
}

// BM=8 Tiled Multi-Token SOA Expert Gate+Up+SwiGLU (reads expert blob ONCE per 8 hitting tokens!)
__global__ void quantize_q8_1_gather_kernel(
    const float* __restrict__ X_all, const int32_t* __restrict__ tok_ids,
    DevQ8_1* __restrict__ dst, int n_hit, int blocks_per_row) {
    int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= n_hit * blocks_per_row) return;
    int hi  = b / blocks_per_row;
    int br  = b % blocks_per_row;
    int tok = tok_ids[hi];
    int lane = threadIdx.x & 31;
    float v = X_all[((size_t)tok * blocks_per_row + br) * 32 + lane];
    d_store_q8_1_warp(v, dst + b, lane);
}

template <int BM>
__global__ void expert_batch_gate_up_swiglu_soa_kernel(
    const uint8_t* __restrict__ blob, ExpertLayerLayout L,
    const DevQ8_1* __restrict__ X_q8_all, const int32_t* __restrict__ tok_ids,
    int n_hit, float* __restrict__ inter_all, int n_ff, int n_embd) {
    int r  = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    int h0 = blockIdx.y * BM;
    if (r >= n_ff) return;
    int lane = threadIdx.x & 31;
    int n_m  = min(BM, n_hit - h0);

    int toks[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) toks[t] = (t < n_m) ? (tok_ids ? tok_ids[h0 + t] : (h0 + t)) : 0;

    int nb = n_embd >> 8;
    int x_stride = n_embd >> 5;
    size_t qs_row = (size_t)nb * 128;
    size_t meta_sz = (L.gu_dtype == DType::IQ4_XS) ? sizeof(MetaIQ4_XS) :
                     (L.gu_dtype == DType::Q4_K)   ? sizeof(MetaQ4_K) : sizeof(MetaQ5_K);
    size_t meta_row = (size_t)nb * meta_sz;

    const uint8_t* g_qs = blob + L.gu_qs_off + (size_t)(2 * r) * qs_row;
    const uint8_t* g_m  = blob + L.gu_meta_off + (size_t)(2 * r) * meta_row;
    const uint8_t* u_qs = g_qs + qs_row;
    const uint8_t* u_m  = g_m  + meta_row;

    float ag[BM], au[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    if (L.gu_dtype == DType::IQ4_XS) {
        int ib = lane >> 2, sub = lane & 3;
        const MetaIQ4_XS* gm = reinterpret_cast<const MetaIQ4_XS*>(g_m);
        const MetaIQ4_XS* um = reinterpret_cast<const MetaIQ4_XS*>(u_m);
        for (int b = 0; b < nb; ++b) {
            // Decode Gate & Up weights ONCE into registers!
            const uint32_t* gm32 = reinterpret_cast<const uint32_t*>(gm + b);
            uint32_t gd_sh = __ldg(gm32), gsl = __ldg(gm32 + 1);
            float g_dl = d_fp16_to_f32((uint16_t)(gd_sh & 0xFFFFu)) *
                         (float)((int)(((gsl >> (4 * ib)) & 0x0Fu) | ((((gd_sh >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
            uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + ib * 16 + sub * 4));
            int gwlo = d_iq4nl_pack4(gq, 0), gwhi = d_iq4nl_pack4(gq >> 4, 0);

            const uint32_t* um32 = reinterpret_cast<const uint32_t*>(um + b);
            uint32_t ud_sh = __ldg(um32), usl = __ldg(um32 + 1);
            float u_dl = d_fp16_to_f32((uint16_t)(ud_sh & 0xFFFFu)) *
                         (float)((int)(((usl >> (4 * ib)) & 0x0Fu) | ((((ud_sh >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
            uint32_t uq = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + ib * 16 + sub * 4));
            int uwlo = d_iq4nl_pack4(uq, 0), uwhi = d_iq4nl_pack4(uq >> 4, 0);

            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < n_m) {
                    const DevQ8_1* xb = X_q8_all + (size_t)toks[t] * x_stride + b * 8 + ib;
                    int xlo4 = *reinterpret_cast<const int*>(xb->qs + sub * 4);
                    int xhi4 = *reinterpret_cast<const int*>(xb->qs + 16 + sub * 4);
                    float xd = xb->d;
                    ag[t] += (g_dl * xd) * (float)(__dp4a(gwlo, xlo4, 0) + __dp4a(gwhi, xhi4, 0));
                    au[t] += (u_dl * xd) * (float)(__dp4a(uwlo, xlo4, 0) + __dp4a(uwhi, xhi4, 0));
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (t < n_m) {
                float gv = warp_sum(ag[t]), uv = warp_sum(au[t]);
                if (lane == 0) inter_all[(size_t)(h0 + t) * n_ff + r] = d_silu(gv) * uv;
            }
        }
    } else if (L.gu_dtype == DType::Q4_K) {
        int sb_group = lane >> 3, sub_lane = lane & 7;
        const MetaQ4_K* gm = reinterpret_cast<const MetaQ4_K*>(g_m);
        const MetaQ4_K* um = reinterpret_cast<const MetaQ4_K*>(u_m);
        for (int b = 0; b < nb; ++b) {
            const uint32_t* gm32 = reinterpret_cast<const uint32_t*>(gm + b);
            uint32_t gd = __ldg(gm32), gs0 = __ldg(gm32+1), gs1 = __ldg(gm32+2), gs2 = __ldg(gm32+3);
            uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + sb_group * 32 + sub_lane * 4));
            int gqlo = (int)(gq & 0x0F0F0F0Fu), gqhi = (int)((gq >> 4) & 0x0F0F0F0Fu);

            const uint32_t* um32 = reinterpret_cast<const uint32_t*>(um + b);
            uint32_t ud = __ldg(um32), us0 = __ldg(um32+1), us1 = __ldg(um32+2), us2 = __ldg(um32+3);
            uint32_t uq = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + sb_group * 32 + sub_lane * 4));
            int uqlo = (int)(uq & 0x0F0F0F0Fu), uqhi = (int)((uq >> 4) & 0x0F0F0F0Fu);

            uint8_t gsc1, gmn1, gsc2, gmn2, usc1, umn1, usc2, umn2;
            d_get_scale_min_k4_u32(sb_group*2+0, gs0, gs1, gs2, gsc1, gmn1);
            d_get_scale_min_k4_u32(sb_group*2+1, gs0, gs1, gs2, gsc2, gmn2);
            float gdf = d_fp16_to_f32((uint16_t)(gd & 0xFFFFu)), gdmf = d_fp16_to_f32((uint16_t)(gd >> 16));
            float gd1 = gdf * gsc1, gd2 = gdf * gsc2, gm1 = gdmf * gmn1, gm2 = gdmf * gmn2;
            d_get_scale_min_k4_u32(sb_group*2+0, us0, us1, us2, usc1, umn1);
            d_get_scale_min_k4_u32(sb_group*2+1, us0, us1, us2, usc2, umn2);
            float udf = d_fp16_to_f32((uint16_t)(ud & 0xFFFFu)), udmf = d_fp16_to_f32((uint16_t)(ud >> 16));
            float ud1 = udf * usc1, ud2 = udf * usc2, um1 = udmf * umn1, um2 = udmf * umn2;
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < n_m) {
                    const DevQ8_1* xlo = X_q8_all + (size_t)toks[t] * x_stride + b * 8 + sb_group * 2;
                    const DevQ8_1* xhi = xlo + 1;
                    int xlo4 = *reinterpret_cast<const int*>(xlo->qs + sub_lane * 4);
                    int xhi4 = *reinterpret_cast<const int*>(xhi->qs + sub_lane * 4);
                    ag[t] += (gd1 * xlo->d) * (float)__dp4a(gqlo, xlo4, 0) + (gd2 * xhi->d) * (float)__dp4a(gqhi, xhi4, 0);
                    au[t] += (ud1 * xlo->d) * (float)__dp4a(uqlo, xlo4, 0) + (ud2 * xhi->d) * (float)__dp4a(uqhi, xhi4, 0);
                    if (sub_lane == 0) {
                        ag[t] -= gm1 * xlo->s + gm2 * xhi->s;
                        au[t] -= um1 * xlo->s + um2 * xhi->s;
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (t < n_m) {
                float gv = warp_sum(ag[t]), uv = warp_sum(au[t]);
                if (lane == 0) inter_all[(size_t)(h0 + t) * n_ff + r] = d_silu(gv) * uv;
            }
        }
    } else {
        for (int t = 0; t < n_m; ++t) {
            const DevQ8_1* x_row = X_q8_all + (size_t)toks[t] * x_stride;
            float gv = soa_dot_q5_k_dp4a(g_qs, reinterpret_cast<const MetaQ5_K*>(g_m), x_row, n_embd, lane);
            float uv = soa_dot_q5_k_dp4a(u_qs, reinterpret_cast<const MetaQ5_K*>(u_m), x_row, n_embd, lane);
            if (lane == 0) inter_all[(size_t)(h0 + t) * n_ff + r] = d_silu(gv) * uv;
        }
    }
}

// BM=8 Tiled Multi-Token SOA Expert Down-Accum (reads down weights ONCE per 8 hitting tokens!)
template <int BM>
__global__ void expert_batch_down_accum_soa_kernel(
    const uint8_t* __restrict__ blob, ExpertLayerLayout L,
    const DevQ8_1* __restrict__ inter_q8_all,
    const int32_t* __restrict__ tok_ids, const float* __restrict__ weights,
    int n_hit, float* __restrict__ Y_accum_all, int n_embd, int n_ff) {
    int r  = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    int h0 = blockIdx.y * BM;
    if (r >= n_embd) return;
    int lane = threadIdx.x & 31;
    int n_m  = min(BM, n_hit - h0);

    int nb = n_ff >> 8;
    int iq_stride = n_ff >> 5;
    size_t qs_row = (size_t)nb * 128;
    size_t meta_sz = (L.d_dtype == DType::IQ4_XS) ? sizeof(MetaIQ4_XS) :
                     (L.d_dtype == DType::Q4_K)   ? sizeof(MetaQ4_K) : sizeof(MetaQ5_K);
    size_t meta_row = (size_t)nb * meta_sz;

    const uint8_t* qs = blob + L.d_qs_off + (size_t)r * qs_row;
    const uint8_t* mt = blob + L.d_meta_off + (size_t)r * meta_row;

    float acc[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    if (L.d_dtype == DType::Q4_K) {
        int sb_group = lane >> 3, sub_lane = lane & 7;
        const MetaQ4_K* dm = reinterpret_cast<const MetaQ4_K*>(mt);
        for (int b = 0; b < nb; ++b) {
            const uint32_t* m32 = reinterpret_cast<const uint32_t*>(dm + b);
            uint32_t d_dm = __ldg(m32), s0 = __ldg(m32+1), s1 = __ldg(m32+2), s2 = __ldg(m32+3);
            uint32_t q4b = __ldg(reinterpret_cast<const uint32_t*>(qs + b * 128 + sb_group * 32 + sub_lane * 4));
            int qlo = (int)(q4b & 0x0F0F0F0Fu), qhi = (int)((q4b >> 4) & 0x0F0F0F0Fu);
            uint8_t sc1, mn1, sc2, mn2;
            d_get_scale_min_k4_u32(sb_group*2+0, s0, s1, s2, sc1, mn1);
            d_get_scale_min_k4_u32(sb_group*2+1, s0, s1, s2, sc2, mn2);
            float d = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu)), dmin = d_fp16_to_f32((uint16_t)(d_dm >> 16));
            float d1 = d * sc1, d2 = d * sc2, m1 = dmin * mn1, m2 = dmin * mn2;
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < n_m) {
                    const DevQ8_1* xlo = inter_q8_all + (size_t)(h0 + t) * iq_stride + b * 8 + sb_group * 2;
                    const DevQ8_1* xhi = xlo + 1;
                    acc[t] += (d1 * xlo->d) * (float)__dp4a(qlo, *reinterpret_cast<const int*>(xlo->qs + sub_lane * 4), 0)
                            + (d2 * xhi->d) * (float)__dp4a(qhi, *reinterpret_cast<const int*>(xhi->qs + sub_lane * 4), 0);
                    if (sub_lane == 0) acc[t] -= m1 * xlo->s + m2 * xhi->s;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (t < n_m) {
                float s = warp_sum(acc[t]);
                if (lane == 0) Y_accum_all[(size_t)tok_ids[h0 + t] * n_embd + r] += weights[h0 + t] * s;
            }
        }
    } else if (L.d_dtype == DType::IQ4_XS) {
        int ib = lane >> 2, sub = lane & 3;
        const MetaIQ4_XS* dm = reinterpret_cast<const MetaIQ4_XS*>(mt);
        for (int b = 0; b < nb; ++b) {
            const uint32_t* m32 = reinterpret_cast<const uint32_t*>(dm + b);
            uint32_t d_sh = __ldg(m32), sl = __ldg(m32 + 1);
            float dl = d_fp16_to_f32((uint16_t)(d_sh & 0xFFFFu)) *
                       (float)((int)(((sl >> (4 * ib)) & 0x0Fu) | ((((d_sh >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
            uint32_t q4b = __ldg(reinterpret_cast<const uint32_t*>(qs + b * 128 + ib * 16 + sub * 4));
            int wlo = d_iq4nl_pack4(q4b, 0), whi = d_iq4nl_pack4(q4b >> 4, 0);
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < n_m) {
                    const DevQ8_1* xb = inter_q8_all + (size_t)(h0 + t) * iq_stride + b * 8 + ib;
                    int xlo4 = *reinterpret_cast<const int*>(xb->qs + sub * 4);
                    int xhi4 = *reinterpret_cast<const int*>(xb->qs + 16 + sub * 4);
                    acc[t] += (dl * xb->d) * (float)(__dp4a(wlo, xlo4, 0) + __dp4a(whi, xhi4, 0));
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (t < n_m) {
                float s = warp_sum(acc[t]);
                if (lane == 0) Y_accum_all[(size_t)tok_ids[h0 + t] * n_embd + r] += weights[h0 + t] * s;
            }
        }
    } else {
        for (int t = 0; t < n_m; ++t) {
            const DevQ8_1* iq = inter_q8_all + (size_t)(h0 + t) * iq_stride;
            float s = soa_dot_q5_k_dp4a(qs, reinterpret_cast<const MetaQ5_K*>(mt), iq, n_ff, lane);
            if (lane == 0) Y_accum_all[(size_t)tok_ids[h0 + t] * n_embd + r] += weights[h0 + t] * s;
        }
    }
}

// ============================================================================
// Blackwell sm_120 FP16 Tensor Core Quantized GEMM (M >= 16, K % 32 == 0)
//   Tile: BM=64 x BN=64 x BK=32, 4 warps (2x2), mma.sync.m16n8k16.f32.f16
//   Dequants Q8_0/Q5_K/Q6_K/Q4_K/IQ4_XS/F16/BF16/F32 on-the-fly into SMEM FP16!
//   Slashes 40-layer Dense Prefill from ~1,230 ms -> ~100 ms (>12x faster)!
// ============================================================================

__device__ __forceinline__ uint32_t d_pack_h2(float a, float b) {
    __half2 h2 = __float22half2_rn(make_float2(
        fminf(fmaxf(a, -65504.0f), 65504.0f),
        fminf(fmaxf(b, -65504.0f), 65504.0f)));
    uint32_t u;
    memcpy(&u, &h2, 4);
    return u;
}

__device__ __forceinline__ uint32_t d_pack_h2_fast(float a, float b) {
    __half2 h2 = __float22half2_rn(make_float2(a, b));
    uint32_t u;
    memcpy(&u, &h2, 4);
    return u;
}

__device__ __forceinline__ void d_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

// Blackwell sm_120a Native Full-Rate INT8 Tensor Core MMA (133.9 TOPS = 4.0x GeForce FP16-F32-accum!)
__device__ __forceinline__ void d_mma_m16n8k32_s32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void d_mma_m16n8k16_s32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1,
    uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5}, "
        "{%6}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

template <DType WDT>
__device__ __forceinline__ void d_unpack_w32_s8(
    const void* __restrict__ W, int row, int k0, int half_idx, int K,
    uint32_t* dst4, float& out_d, float& out_m) {
    if constexpr (WDT == DType::Q8_0) {
        const BlockQ8_0* blk = reinterpret_cast<const BlockQ8_0*>(W) + (size_t)row * (K >> 5) + (k0 >> 5);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk->qs + half_idx * 16);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            dst4[u] = (uint32_t)__ldg(qp + 2 * u) | ((uint32_t)__ldg(qp + 2 * u + 1) << 16);
        }
        if (half_idx == 0) { out_d = d_fp16_to_f32(__ldg(&blk->d)); out_m = 0.0f; }
    } else if constexpr (WDT == DType::IQ4_XS) {
        int sb = k0 >> 8;
        int ib = (k0 >> 5) & 7;
        const BlockIQ4_XS* blk = reinterpret_cast<const BlockIQ4_XS*>(W) + (size_t)row * (K >> 8) + sb;
        const uint32_t* q4p = reinterpret_cast<const uint32_t*>(blk->qs + ib * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t q4 = __ldg(q4p + w);
            dst4[w] = (uint32_t)d_iq4nl_pack4(half_idx ? (q4 >> 4) : q4, 0);
        }
        if (half_idx == 0) {
            float d = d_fp16_to_f32(__ldg(&blk->d));
            int ls = ((__ldg(&blk->scales_l[ib >> 1]) >> (4 * (ib & 1))) & 0x0F) |
                     (((__ldg(&blk->scales_h) >> (2 * ib)) & 3) << 4);
            out_d = d * (float)(ls - 32);
            out_m = 0.0f;
        }
    } else if constexpr (WDT == DType::Q4_K) {
        int sb = k0 >> 8;
        int sub = (k0 >> 5) & 7;
        int sb_grp = sub >> 1;
        int is_hi = sub & 1;
        const BlockQ4_K* blk = reinterpret_cast<const BlockQ4_K*>(W) + (size_t)row * (K >> 8) + sb;
        const uint32_t* ql4p = reinterpret_cast<const uint32_t*>(blk->qs + sb_grp * 32 + half_idx * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t ql = __ldg(ql4p + w);
            uint32_t nib4 = is_hi ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
            dst4[w] = ((nib4 | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
        }
        if (half_idx == 0) {
            uint32_t d_dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
            uint32_t s0   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 0));
            uint32_t s1   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 4));
            uint32_t s2   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 8));
            uint8_t sc, mn;
            d_get_scale_min_k4_u32(sub, s0, s1, s2, sc, mn);
            float ds = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu)) * (float)sc;
            float dm = -d_fp16_to_f32((uint16_t)(d_dm >> 16)) * (float)mn;
            out_d = ds;
            out_m = dm + 8.0f * ds;
        }
    } else if constexpr (WDT == DType::Q5_K) {
        int sb = k0 >> 8;
        int sub = (k0 >> 5) & 7;
        int sb_grp = sub >> 1;
        int is_hi = sub & 1;
        const BlockQ5_K* blk = reinterpret_cast<const BlockQ5_K*>(W) + (size_t)row * (K >> 8) + sb;
        const uint32_t* ql4p = reinterpret_cast<const uint32_t*>(blk->qs + sb_grp * 32 + half_idx * 16);
        const uint32_t* qh4p = reinterpret_cast<const uint32_t*>(blk->qh + half_idx * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t ql = __ldg(ql4p + w);
            uint32_t qh = __ldg(qh4p + w);
            uint32_t nib4 = is_hi ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
            uint32_t hb4  = ((qh >> sub) & 0x01010101u) << 4;
            uint32_t q5   = nib4 | hb4;
            dst4[w] = ((q5 | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        if (half_idx == 0) {
            uint32_t d_dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
            uint32_t s0   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 0));
            uint32_t s1   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 4));
            uint32_t s2   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 8));
            uint8_t sc, mn;
            d_get_scale_min_k4_u32(sub, s0, s1, s2, sc, mn);
            float ds = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu)) * (float)sc;
            float dm = -d_fp16_to_f32((uint16_t)(d_dm >> 16)) * (float)mn;
            out_d = ds;
            out_m = dm + 16.0f * ds;
        }
    } else if constexpr (WDT == DType::Q6_K) {
        int sb = k0 >> 8;
        int sub = (k0 >> 5) & 7;
        int half = sub >> 2;
        int q_sub = sub & 3;
        const BlockQ6_K* blk = reinterpret_cast<const BlockQ6_K*>(W) + (size_t)row * (K >> 8) + sb;
        out_d = d_fp16_to_f32(__ldg(&blk->d)) * (float)__ldg(&blk->scales[half * 8 + q_sub * 2 + half_idx]);
        out_m = 0.0f;
        const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(blk->ql + half * 64 + ((q_sub & 1) ? 32 : 0) + half_idx * 16);
        const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(blk->qh + half * 32 + half_idx * 16);
        bool hi_nib = (q_sub >= 2);
        int qh_sh = q_sub * 2;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t ql_u = (uint32_t)__ldg(ql16 + 2 * w) | ((uint32_t)__ldg(ql16 + 2 * w + 1) << 16);
            uint32_t qh_u = (uint32_t)__ldg(qh16 + 2 * w) | ((uint32_t)__ldg(qh16 + 2 * w + 1) << 16);
            uint32_t lo4  = hi_nib ? ((ql_u >> 4) & 0x0F0F0F0Fu) : (ql_u & 0x0F0F0F0Fu);
            uint32_t hi2  = ((qh_u >> qh_sh) & 0x03030303u) << 4;
            uint32_t q6   = lo4 | hi2;
            dst4[w]       = ((q6 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
    }
}

template <DType DT>
__device__ __forceinline__ void d_unpack_soa_w32_s8(
    const uint8_t* __restrict__ qs_base, const uint8_t* __restrict__ meta_base,
    int row, int k0, int half_idx, int K,
    uint32_t* dst4, float& out_d, float& out_m) {
    int nb = K >> 8;
    int sb = k0 >> 8;
    size_t qs_row = (size_t)nb * 128;
    if constexpr (DT == DType::IQ4_XS) {
        int ib = (k0 >> 5) & 7;
        const uint32_t* q4p = reinterpret_cast<const uint32_t*>(qs_base + (size_t)row * qs_row + (size_t)sb * 128 + ib * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t q4 = __ldg(q4p + w);
            dst4[w] = (uint32_t)d_iq4nl_pack4(half_idx ? (q4 >> 4) : q4, 0);
        }
        if (half_idx == 0) {
            const MetaIQ4_XS* mp = reinterpret_cast<const MetaIQ4_XS*>(meta_base + (size_t)row * (size_t)nb * sizeof(MetaIQ4_XS)) + sb;
            const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mp);
            uint32_t d_sh = __ldg(m32), sl = __ldg(m32 + 1);
            out_d = d_fp16_to_f32((uint16_t)(d_sh & 0xFFFFu)) *
                    (float)((int)(((sl >> (4 * ib)) & 0x0Fu) | ((((d_sh >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
            out_m = 0.0f;
        }
    } else if constexpr (DT == DType::Q4_K) {
        int sub = (k0 >> 5) & 7;
        int sb_grp = sub >> 1;
        int is_hi = sub & 1;
        const uint32_t* ql4p = reinterpret_cast<const uint32_t*>(qs_base + (size_t)row * qs_row + (size_t)sb * 128 + sb_grp * 32 + half_idx * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t ql = __ldg(ql4p + w);
            uint32_t nib4 = is_hi ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
            dst4[w] = ((nib4 | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
        }
        if (half_idx == 0) {
            const MetaQ4_K* mp = reinterpret_cast<const MetaQ4_K*>(meta_base + (size_t)row * (size_t)nb * sizeof(MetaQ4_K)) + sb;
            const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mp);
            uint32_t d_dm = __ldg(m32), s0 = __ldg(m32 + 1), s1 = __ldg(m32 + 2), s2 = __ldg(m32 + 3);
            uint8_t sc, mn;
            d_get_scale_min_k4_u32(sub, s0, s1, s2, sc, mn);
            float ds = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu)) * (float)sc;
            float dm = -d_fp16_to_f32((uint16_t)(d_dm >> 16)) * (float)mn;
            out_d = ds;
            out_m = dm + 8.0f * ds;
        }
    } else if constexpr (DT == DType::Q5_K) {
        int sub = (k0 >> 5) & 7;
        int sb_grp = sub >> 1;
        int is_hi = sub & 1;
        const MetaQ5_K* mp = reinterpret_cast<const MetaQ5_K*>(meta_base + (size_t)row * (size_t)nb * sizeof(MetaQ5_K)) + sb;
        const uint32_t* ql4p = reinterpret_cast<const uint32_t*>(qs_base + (size_t)row * qs_row + (size_t)sb * 128 + sb_grp * 32 + half_idx * 16);
        const uint32_t* qh4p = reinterpret_cast<const uint32_t*>(mp->qh + half_idx * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t ql = __ldg(ql4p + w);
            uint32_t qh = __ldg(qh4p + w);
            uint32_t nib4 = is_hi ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
            uint32_t hb4  = ((qh >> sub) & 0x01010101u) << 4;
            uint32_t q5   = nib4 | hb4;
            dst4[w] = ((q5 | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        if (half_idx == 0) {
            const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mp);
            uint32_t d_dm = __ldg(m32), s0 = __ldg(m32 + 1), s1 = __ldg(m32 + 2), s2 = __ldg(m32 + 3);
            uint8_t sc, mn;
            d_get_scale_min_k4_u32(sub, s0, s1, s2, sc, mn);
            float ds = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu)) * (float)sc;
            float dm = -d_fp16_to_f32((uint16_t)(d_dm >> 16)) * (float)mn;
            out_d = ds;
            out_m = dm + 16.0f * ds;
        }
    }
}

// Blackwell sm_120a Full-Rate 133.9 TOPS INT8 Tensor Core Dense GEMM (BK=64 coalesced 4T/row + 3 CTAs/SM!)
template <DType WDT, bool ACCUM, int BM_TILE = 64>
__global__ __launch_bounds__(BM_TILE == 128 ? 256 : 128, 2)
void linear_tc_int8_gemm_kernel(
    const void* __restrict__ W, const DevQ8_1* __restrict__ X_q8,
    float* __restrict__ Y, int M, int N, int K, float scale) {
    constexpr bool HAS_MIN  = (WDT == DType::Q4_K || WDT == DType::Q5_K);
    constexpr bool IS_Q6K   = (WDT == DType::Q6_K);
    constexpr int  THREADS  = (BM_TILE == 128) ? 256 : 128;
    constexpr int  ROW_STEP = THREADS >> 2; // 64 (BM=128) or 32 (BM=64): 4 threads per row -> 64B coalesced loads!
    int n0 = blockIdx.x * 64;
    int m0 = blockIdx.y * BM_TILE;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;
    int groupID = lane >> 2;
    int tid4    = lane & 3;

    __shared__ uint32_t smA_q[BM_TILE][20];
    __shared__ float    smA_d[BM_TILE][2];
    __shared__ float    smA_s[HAS_MIN ? BM_TILE : 1][2];
    __shared__ uint32_t smB_q[64][20];
    __shared__ float    smB_d[64][IS_Q6K ? 4 : 2];
    __shared__ float    smB_m[HAS_MIN ? 64 : 1][2];

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[im][in][r] = 0.0f;

    const int l_row = tid >> 2;          // 0..63 (256T) or 0..31 (128T)
    const int ks_ld = (tid >> 1) & 1;    // 0..1 (block 0 or block 1 of BK=64)
    const int hi_ld = tid & 1;           // 0..1 (lo 16B or hi 16B of block)
    const int nb32  = K >> 5;

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int k_cur = k0 + (ks_ld << 5);
        const int b32   = k_cur >> 5;
        const bool k_ok = (k_cur < K);

        #pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            int ar = rp * ROW_STEP + l_row;
            uint32_t* a_dst = &smA_q[ar][ks_ld * 8 + hi_ld * 4];
            if (k_ok && (m0 + ar < M)) {
                const DevQ8_1* xb = X_q8 + (size_t)(m0 + ar) * nb32 + b32;
                const uint2* qp = reinterpret_cast<const uint2*>(xb->qs + hi_ld * 16);
                uint2 v0 = __ldg(qp + 0);
                uint2 v1 = __ldg(qp + 1);
                a_dst[0] = v0.x; a_dst[1] = v0.y; a_dst[2] = v1.x; a_dst[3] = v1.y;
                if (hi_ld == 0) {
                    smA_d[ar][ks_ld] = __ldg(&xb->d);
                    if constexpr (HAS_MIN) smA_s[ar][ks_ld] = __ldg(&xb->s);
                }
            } else {
                a_dst[0] = 0u; a_dst[1] = 0u; a_dst[2] = 0u; a_dst[3] = 0u;
                if (hi_ld == 0) {
                    smA_d[ar][ks_ld] = 0.0f;
                    if constexpr (HAS_MIN) smA_s[ar][ks_ld] = 0.0f;
                }
            }
        }

        constexpr int B_PASSES = 64 / ROW_STEP;
        #pragma unroll
        for (int bp = 0; bp < B_PASSES; ++bp) {
            int br = bp * ROW_STEP + l_row;
            uint32_t* b_dst = &smB_q[br][ks_ld * 8 + hi_ld * 4];
            if (k_ok && (n0 + br < N)) {
                float wd = 0.0f, wm_v = 0.0f;
                d_unpack_w32_s8<WDT>(W, n0 + br, k_cur, hi_ld, K, b_dst, wd, wm_v);
                if constexpr (IS_Q6K) {
                    smB_d[br][ks_ld * 2 + hi_ld] = wd;
                } else if (hi_ld == 0) {
                    smB_d[br][ks_ld] = wd;
                    if constexpr (HAS_MIN) smB_m[br][ks_ld] = wm_v;
                }
            } else {
                b_dst[0] = 0u; b_dst[1] = 0u; b_dst[2] = 0u; b_dst[3] = 0u;
                if constexpr (IS_Q6K) {
                    smB_d[br][ks_ld * 2 + hi_ld] = 0.0f;
                } else if (hi_ld == 0) {
                    smB_d[br][ks_ld] = 0.0f;
                    if constexpr (HAS_MIN) smB_m[br][ks_ld] = 0.0f;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int col_off = ks * 8 + tid4;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            float xd0[2], xd1[2], xs0[2], xs1[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int mr = wm * 32 + im * 16 + groupID;
                a0[im] = smA_q[mr    ][col_off];
                a1[im] = smA_q[mr + 8][col_off];
                a2[im] = smA_q[mr    ][col_off + 4];
                a3[im] = smA_q[mr + 8][col_off + 4];
                xd0[im] = smA_d[mr][ks];
                xd1[im] = smA_d[mr + 8][ks];
                if constexpr (HAS_MIN) {
                    xs0[im] = smA_s[mr][ks];
                    xs1[im] = smA_s[mr + 8][ks];
                }
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int nr = wn * 32 + in * 8 + groupID;
                uint32_t b0 = smB_q[nr][col_off];
                uint32_t b1 = smB_q[nr][col_off + 4];
                int nc0 = wn * 32 + in * 8 + tid4 * 2;
                if constexpr (IS_Q6K) {
                    float wd0_lo = smB_d[nc0][ks * 2 + 0], wd1_lo = smB_d[nc0 + 1][ks * 2 + 0];
                    float wd0_hi = smB_d[nc0][ks * 2 + 1], wd1_hi = smB_d[nc0 + 1][ks * 2 + 1];
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        d_mma_m16n8k16_s32_s8(s0, s1, s2, s3, a0[im], a1[im], b0);
                        acc[im][in][0] += (xd0[im] * wd0_lo) * (float)s0;
                        acc[im][in][1] += (xd0[im] * wd1_lo) * (float)s1;
                        acc[im][in][2] += (xd1[im] * wd0_lo) * (float)s2;
                        acc[im][in][3] += (xd1[im] * wd1_lo) * (float)s3;
                        int h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                        d_mma_m16n8k16_s32_s8(h0, h1, h2, h3, a2[im], a3[im], b1);
                        acc[im][in][0] += (xd0[im] * wd0_hi) * (float)h0;
                        acc[im][in][1] += (xd0[im] * wd1_hi) * (float)h1;
                        acc[im][in][2] += (xd1[im] * wd0_hi) * (float)h2;
                        acc[im][in][3] += (xd1[im] * wd1_hi) * (float)h3;
                    }
                } else {
                    float wd0 = smB_d[nc0][ks], wd1 = smB_d[nc0 + 1][ks];
                    float wm0 = 0.0f, wm1 = 0.0f;
                    if constexpr (HAS_MIN) { wm0 = smB_m[nc0][ks]; wm1 = smB_m[nc0 + 1][ks]; }
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        d_mma_m16n8k32_s32_s8(s0, s1, s2, s3, a0[im], a1[im], a2[im], a3[im], b0, b1);
                        acc[im][in][0] += (xd0[im] * wd0) * (float)s0;
                        acc[im][in][1] += (xd0[im] * wd1) * (float)s1;
                        acc[im][in][2] += (xd1[im] * wd0) * (float)s2;
                        acc[im][in][3] += (xd1[im] * wd1) * (float)s3;
                        if constexpr (HAS_MIN) {
                            acc[im][in][0] += xs0[im] * wm0;
                            acc[im][in][1] += xs0[im] * wm1;
                            acc[im][in][2] += xs1[im] * wm0;
                            acc[im][in][3] += xs1[im] * wm1;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = m0 + wm * 32 + im * 16 + groupID;
        int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = n0 + wn * 32 + in * 8 + tid4 * 2;
            int c1 = c0 + 1;
            if (r0 < M) {
                if (c0 < N) {
                    if constexpr (ACCUM) Y[(size_t)r0 * N + c0] += scale * acc[im][in][0];
                    else Y[(size_t)r0 * N + c0] = acc[im][in][0];
                }
                if (c1 < N) {
                    if constexpr (ACCUM) Y[(size_t)r0 * N + c1] += scale * acc[im][in][1];
                    else Y[(size_t)r0 * N + c1] = acc[im][in][1];
                }
            }
            if (r1 < M) {
                if (c0 < N) {
                    if constexpr (ACCUM) Y[(size_t)r1 * N + c0] += scale * acc[im][in][2];
                    else Y[(size_t)r1 * N + c0] = acc[im][in][2];
                }
                if (c1 < N) {
                    if constexpr (ACCUM) Y[(size_t)r1 * N + c1] += scale * acc[im][in][3];
                    else Y[(size_t)r1 * N + c1] = acc[im][in][3];
                }
            }
        }
    }
}

template <DType WDT>
__device__ __forceinline__ void d_dequant_tile16_to_h2(
    const void* __restrict__ W, int row, int k0, int half_idx, int K, uint32_t* dst8) {
    if constexpr (WDT == DType::Q8_0) {
        const BlockQ8_0* blk = reinterpret_cast<const BlockQ8_0*>(W) + (size_t)row * (K >> 5) + (k0 >> 5);
        float d = d_fp16_to_f32(__ldg(&blk->d));
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk->qs + half_idx * 16);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            uint16_t p = __ldg(qp + u);
            dst8[u] = d_pack_h2_fast(d * (float)(int8_t)(p & 0xFFu), d * (float)(int8_t)(p >> 8));
        }
    } else if constexpr (WDT == DType::Q5_K) {
        int sb = k0 >> 8;
        int sub = (k0 >> 5) & 7;
        int sb_grp = sub >> 1;
        int is_hi = sub & 1;
        const BlockQ5_K* blk = reinterpret_cast<const BlockQ5_K*>(W) + (size_t)row * (K >> 8) + sb;
        uint32_t d_dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
        uint32_t s0   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 0));
        uint32_t s1   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 4));
        uint32_t s2   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 8));
        uint8_t sc, mn;
        d_get_scale_min_k4_u32(sub, s0, s1, s2, sc, mn);
        float ds = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu)) * (float)sc;
        float dm = -d_fp16_to_f32((uint16_t)(d_dm >> 16)) * (float)mn;
        const uint32_t* ql4p = reinterpret_cast<const uint32_t*>(blk->qs + sb_grp * 32 + half_idx * 16);
        const uint32_t* qh4p = reinterpret_cast<const uint32_t*>(blk->qh + half_idx * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t ql = __ldg(ql4p + w);
            uint32_t qh = __ldg(qh4p + w);
            float fv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qb = (ql >> (j * 8)) & 0xFFu;
                uint32_t q4 = is_hi ? (qb >> 4) : (qb & 0x0Fu);
                uint32_t hb = (((qh >> (j * 8)) >> sub) & 1u) << 4;
                fv[j] = ds * (float)(q4 | hb) + dm;
            }
            dst8[2 * w + 0] = d_pack_h2_fast(fv[0], fv[1]);
            dst8[2 * w + 1] = d_pack_h2_fast(fv[2], fv[3]);
        }
    } else if constexpr (WDT == DType::Q4_K) {
        int sb = k0 >> 8;
        int sub = (k0 >> 5) & 7;
        int sb_grp = sub >> 1;
        int is_hi = sub & 1;
        const BlockQ4_K* blk = reinterpret_cast<const BlockQ4_K*>(W) + (size_t)row * (K >> 8) + sb;
        uint32_t d_dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
        uint32_t s0   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 0));
        uint32_t s1   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 4));
        uint32_t s2   = __ldg(reinterpret_cast<const uint32_t*>(blk->scales + 8));
        uint8_t sc, mn;
        d_get_scale_min_k4_u32(sub, s0, s1, s2, sc, mn);
        float ds = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu)) * (float)sc;
        float dm = -d_fp16_to_f32((uint16_t)(d_dm >> 16)) * (float)mn;
        const uint32_t* ql4p = reinterpret_cast<const uint32_t*>(blk->qs + sb_grp * 32 + half_idx * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t ql = __ldg(ql4p + w);
            float fv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qb = (ql >> (j * 8)) & 0xFFu;
                uint32_t q4 = is_hi ? (qb >> 4) : (qb & 0x0Fu);
                fv[j] = ds * (float)q4 + dm;
            }
            dst8[2 * w + 0] = d_pack_h2_fast(fv[0], fv[1]);
            dst8[2 * w + 1] = d_pack_h2_fast(fv[2], fv[3]);
        }
    } else if constexpr (WDT == DType::Q6_K) {
        int sb = k0 >> 8;
        int sub = (k0 >> 5) & 7;
        int half = sub >> 2;
        int q_sub = sub & 3;
        const BlockQ6_K* blk = reinterpret_cast<const BlockQ6_K*>(W) + (size_t)row * (K >> 8) + sb;
        float ds = d_fp16_to_f32(__ldg(&blk->d)) * (float)__ldg(&blk->scales[half * 8 + q_sub * 2 + half_idx]);
        const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(blk->ql + half * 64 + ((q_sub & 1) ? 32 : 0) + half_idx * 16);
        const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(blk->qh + half * 32 + half_idx * 16);
        bool hi_nib = (q_sub >= 2);
        int qh_sh = q_sub * 2;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            uint16_t ql2 = __ldg(ql16 + u);
            uint16_t qh2 = __ldg(qh16 + u);
            int q0 = (hi_nib ? ((ql2 & 0xFFu) >> 4) : (ql2 & 0x0Fu)) | ((((qh2 & 0xFFu) >> qh_sh) & 3u) << 4);
            int q1 = (hi_nib ? ((ql2 >> 12) & 0x0Fu) : ((ql2 >> 8) & 0x0Fu)) | (((((qh2 >> 8) & 0xFFu) >> qh_sh) & 3u) << 4);
            dst8[u] = d_pack_h2_fast(ds * (float)(q0 - 32), ds * (float)(q1 - 32));
        }
    } else if constexpr (WDT == DType::IQ4_XS) {
        int sb = k0 >> 8;
        int ib = (k0 >> 5) & 7;
        const BlockIQ4_XS* blk = reinterpret_cast<const BlockIQ4_XS*>(W) + (size_t)row * (K >> 8) + sb;
        float d = d_fp16_to_f32(__ldg(&blk->d));
        int ls = ((__ldg(&blk->scales_l[ib >> 1]) >> (4 * (ib & 1))) & 0x0F) |
                 (((__ldg(&blk->scales_h) >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint32_t* q4p = reinterpret_cast<const uint32_t*>(blk->qs + ib * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t q4 = __ldg(q4p + w);
            uint32_t p4 = (uint32_t)d_iq4nl_pack4(half_idx ? (q4 >> 4) : q4, 0);
            float v0 = dl * (float)(int8_t)(p4 & 0xFFu);
            float v1 = dl * (float)(int8_t)((p4 >> 8) & 0xFFu);
            float v2 = dl * (float)(int8_t)((p4 >> 16) & 0xFFu);
            float v3 = dl * (float)(int8_t)((p4 >> 24) & 0xFFu);
            dst8[2 * w + 0] = d_pack_h2_fast(v0, v1);
            dst8[2 * w + 1] = d_pack_h2_fast(v2, v3);
        }
    } else if constexpr (WDT == DType::F32) {
        const float4* wp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(W) + (size_t)row * K + k0 + half_idx * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float4 v = __ldg(wp + w);
            dst8[2 * w + 0] = d_pack_h2(v.x, v.y);
            dst8[2 * w + 1] = d_pack_h2(v.z, v.w);
        }
    } else if constexpr (WDT == DType::F16) {
        const uint4* wp = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(W) + (size_t)row * K + k0 + half_idx * 16);
        uint4 v0 = __ldg(wp + 0);
        uint4 v1 = __ldg(wp + 1);
        dst8[0] = v0.x; dst8[1] = v0.y; dst8[2] = v0.z; dst8[3] = v0.w;
        dst8[4] = v1.x; dst8[5] = v1.y; dst8[6] = v1.z; dst8[7] = v1.w;
    } else if constexpr (WDT == DType::BF16) {
        const uint2* wp = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(W) + (size_t)row * K + k0 + half_idx * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint2 v = __ldg(wp + w);
            dst8[2 * w + 0] = d_pack_h2(d_bf16_to_f32((uint16_t)(v.x & 0xFFFFu)), d_bf16_to_f32((uint16_t)(v.x >> 16)));
            dst8[2 * w + 1] = d_pack_h2(d_bf16_to_f32((uint16_t)(v.y & 0xFFFFu)), d_bf16_to_f32((uint16_t)(v.y >> 16)));
        }
    } else if constexpr (WDT == DType::NVFP4) {
        int sb = k0 >> 8;
        int g  = ((k0 >> 4) & 15) + half_idx; // 16 weights = 1 sub-block = 8 bytes
        const BlockNVFP4* blk = reinterpret_cast<const BlockNVFP4*>(W) + (size_t)row * (K >> 8) + sb;
        uint16_t s8 = (uint16_t)__ldg(&blk->scales[g]);
        uint32_t sh2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sh2) : "h"(s8));
        float ds = __ldg(&blk->d) * __low2float(*reinterpret_cast<const __half2*>(&sh2));
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk->qs + g * 8);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t p8 = __ldg(qp + u);
            uint32_t h01, h23, h45, h67;
            asm("{ .reg .b8 b0, b1, b2, b3;\n\t"
                "  mov.b32 {b0, b1, b2, b3}, %4;\n\t"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
                "  cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
                "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
                : "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67) : "r"(p8));
            float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
            float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
            float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&h45));
            float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&h67));
            dst8[4 * u + 0] = d_pack_h2_fast(ds * f01.x, ds * f01.y);
            dst8[4 * u + 1] = d_pack_h2_fast(ds * f23.x, ds * f23.y);
            dst8[4 * u + 2] = d_pack_h2_fast(ds * f45.x, ds * f45.y);
            dst8[4 * u + 3] = d_pack_h2_fast(ds * f67.x, ds * f67.y);
        }
    }
}

template <DType WDT, bool ACCUM, int BM_TILE = 64>
__global__ void linear_tc_fp16_gemm_kernel(
    const void* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int M, int N, int K, float scale) {
    int n0 = blockIdx.x * 64;
    int m0 = blockIdx.y * BM_TILE;
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3 (BM=64) or 0..7 (BM=128)
    int lane = tid & 31;  // 0..31
    int wm = wid >> 1;    // 0..1 or 0..3
    int wn = wid & 1;     // 0..1
    int groupID = lane >> 2; // 0..7
    int tid4    = lane & 3;  // 0..3

    __shared__ uint32_t smA[BM_TILE][20]; // BM_TILE rows x 32 halves (16 uint32 + 4 pad)
    __shared__ uint32_t smB[64][20];      // 64 rows x 32 halves (16 uint32 + 4 pad)

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[im][in][r] = 0.0f;

    int row_local = tid >> 1; // 0..BM_TILE-1
    int half_idx  = tid & 1;  // 0..1 (16 elems each!)
    int xm = m0 + row_local;
    int wn_row = n0 + row_local;

    for (int k0 = 0; k0 < K; k0 += 32) {
        // 1. Cooperative load of X[m0..m0+BM_TILE-1, k0..k0+31] -> smA FP16
        uint32_t* a_dst = &smA[row_local][half_idx * 8];
        if (xm < M) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)xm * K + k0 + half_idx * 16);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float4 v = __ldg(xp + w);
                a_dst[2 * w + 0] = d_pack_h2(v.x, v.y);
                a_dst[2 * w + 1] = d_pack_h2(v.z, v.w);
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) a_dst[u] = 0u;
        }

        // 2. Cooperative on-the-fly dequant of W[n0..n0+63, k0..k0+31] -> smB FP16 (2x weight reuse at BM=128!)
        if (row_local < 64) {
            uint32_t* b_dst = &smB[row_local][half_idx * 8];
            if (wn_row < N) {
                d_dequant_tile16_to_h2<WDT>(W, wn_row, k0, half_idx, K, b_dst);
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) b_dst[u] = 0u;
            }
        }

        __syncthreads();

        // 3. Tensor Core MMA: 2 K-substeps x (2 M-tiles x 4 N-tiles) of m16n8k16!
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc = ks * 8 + tid4;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int mr = wm * 32 + im * 16 + groupID;
                a0[im] = smA[mr    ][kc];
                a1[im] = smA[mr + 8][kc];
                a2[im] = smA[mr    ][kc + 4];
                a3[im] = smA[mr + 8][kc + 4];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int nr = wn * 32 + in * 8 + groupID;
                uint32_t b0 = smB[nr][kc];
                uint32_t b1 = smB[nr][kc + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    d_mma_m16n8k16_f32_f16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a0[im], a1[im], a2[im], a3[im], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // 4. Write [64x64] FP32 output tile
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = m0 + wm * 32 + im * 16 + groupID;
        int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = n0 + wn * 32 + in * 8 + tid4 * 2;
            int c1 = c0 + 1;
            if (r0 < M) {
                if (c0 < N) {
                    if constexpr (ACCUM) Y[(size_t)r0 * N + c0] += scale * acc[im][in][0];
                    else Y[(size_t)r0 * N + c0] = acc[im][in][0];
                }
                if (c1 < N) {
                    if constexpr (ACCUM) Y[(size_t)r0 * N + c1] += scale * acc[im][in][1];
                    else Y[(size_t)r0 * N + c1] = acc[im][in][1];
                }
            }
            if (r1 < M) {
                if (c0 < N) {
                    if constexpr (ACCUM) Y[(size_t)r1 * N + c0] += scale * acc[im][in][2];
                    else Y[(size_t)r1 * N + c0] = acc[im][in][2];
                }
                if (c1 < N) {
                    if constexpr (ACCUM) Y[(size_t)r1 * N + c1] += scale * acc[im][in][3];
                    else Y[(size_t)r1 * N + c1] = acc[im][in][3];
                }
            }
        }
    }
}

// ============================================================================
// Blackwell sm_120 FP16 Tensor Core SOA MoE Batch Kernels (n_hit >= 16!)
//   BM=32 x BN=64 x BK=32, mma.sync.m16n8k16!
//   Because SOA interleaves [Gate_r, Up_r] as rows (2r, 2r+1), mma's (c0, c1)
//   register pair lands DIRECTLY on (Gate_r, Up_r) -> zero-shuffle fused SwiGLU!
// ============================================================================

template <DType DT>
__device__ __forceinline__ void d_dequant_soa_tile16_to_h2(
    const uint8_t* __restrict__ qs_base, const uint8_t* __restrict__ meta_base,
    int row, int k0, int half_idx, int K, uint32_t* dst8) {
    int nb = K >> 8;
    int sb = k0 >> 8;
    size_t qs_row = (size_t)nb * 128;
    if constexpr (DT == DType::IQ4_XS) {
        int ib = (k0 >> 5) & 7;
        const MetaIQ4_XS* mp = reinterpret_cast<const MetaIQ4_XS*>(meta_base + (size_t)row * (size_t)nb * sizeof(MetaIQ4_XS)) + sb;
        const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mp);
        uint32_t d_sh = __ldg(m32), sl = __ldg(m32 + 1);
        float dl = d_fp16_to_f32((uint16_t)(d_sh & 0xFFFFu)) *
                   (float)((int)(((sl >> (4 * ib)) & 0x0Fu) | ((((d_sh >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
        const uint32_t* q4p = reinterpret_cast<const uint32_t*>(qs_base + (size_t)row * qs_row + (size_t)sb * 128 + ib * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t q4 = __ldg(q4p + w);
            uint32_t p4 = (uint32_t)d_iq4nl_pack4(half_idx ? (q4 >> 4) : q4, 0);
            float v0 = dl * (float)(int8_t)(p4 & 0xFFu);
            float v1 = dl * (float)(int8_t)((p4 >> 8) & 0xFFu);
            float v2 = dl * (float)(int8_t)((p4 >> 16) & 0xFFu);
            float v3 = dl * (float)(int8_t)((p4 >> 24) & 0xFFu);
            dst8[2 * w + 0] = d_pack_h2_fast(v0, v1);
            dst8[2 * w + 1] = d_pack_h2_fast(v2, v3);
        }
    } else if constexpr (DT == DType::Q4_K) {
        int sub = (k0 >> 5) & 7;
        int sb_grp = sub >> 1;
        int is_hi = sub & 1;
        const MetaQ4_K* mp = reinterpret_cast<const MetaQ4_K*>(meta_base + (size_t)row * (size_t)nb * sizeof(MetaQ4_K)) + sb;
        const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mp);
        uint32_t d_dm = __ldg(m32), s0 = __ldg(m32 + 1), s1 = __ldg(m32 + 2), s2 = __ldg(m32 + 3);
        uint8_t sc, mn;
        d_get_scale_min_k4_u32(sub, s0, s1, s2, sc, mn);
        float ds = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu)) * (float)sc;
        float dm = -d_fp16_to_f32((uint16_t)(d_dm >> 16)) * (float)mn;
        const uint32_t* ql4p = reinterpret_cast<const uint32_t*>(qs_base + (size_t)row * qs_row + (size_t)sb * 128 + sb_grp * 32 + half_idx * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t ql = __ldg(ql4p + w);
            float fv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qb = (ql >> (j * 8)) & 0xFFu;
                uint32_t q4 = is_hi ? (qb >> 4) : (qb & 0x0Fu);
                fv[j] = ds * (float)q4 + dm;
            }
            dst8[2 * w + 0] = d_pack_h2_fast(fv[0], fv[1]);
            dst8[2 * w + 1] = d_pack_h2_fast(fv[2], fv[3]);
        }
    } else if constexpr (DT == DType::Q5_K) {
        int sub = (k0 >> 5) & 7;
        int sb_grp = sub >> 1;
        int is_hi = sub & 1;
        const MetaQ5_K* mp = reinterpret_cast<const MetaQ5_K*>(meta_base + (size_t)row * (size_t)nb * sizeof(MetaQ5_K)) + sb;
        const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mp);
        uint32_t d_dm = __ldg(m32), s0 = __ldg(m32 + 1), s1 = __ldg(m32 + 2), s2 = __ldg(m32 + 3);
        uint8_t sc, mn;
        d_get_scale_min_k4_u32(sub, s0, s1, s2, sc, mn);
        float ds = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu)) * (float)sc;
        float dm = -d_fp16_to_f32((uint16_t)(d_dm >> 16)) * (float)mn;
        const uint32_t* ql4p = reinterpret_cast<const uint32_t*>(qs_base + (size_t)row * qs_row + (size_t)sb * 128 + sb_grp * 32 + half_idx * 16);
        const uint32_t* qh4p = reinterpret_cast<const uint32_t*>(mp->qh + half_idx * 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t ql = __ldg(ql4p + w);
            uint32_t qh = __ldg(qh4p + w);
            float fv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qb = (ql >> (j * 8)) & 0xFFu;
                uint32_t q4 = is_hi ? (qb >> 4) : (qb & 0x0Fu);
                uint32_t hb = (((qh >> (j * 8)) >> sub) & 1u) << 4;
                fv[j] = ds * (float)(q4 | hb) + dm;
            }
            dst8[2 * w + 0] = d_pack_h2_fast(fv[0], fv[1]);
            dst8[2 * w + 1] = d_pack_h2_fast(fv[2], fv[3]);
        }
    }
}

template <DType GU_DT, int BM_T = 32>
__global__ void expert_batch_tc_gate_up_swiglu_soa_kernel(
    const uint8_t* __restrict__ blob, ExpertLayerLayout L,
    const float* __restrict__ X_all, const int32_t* __restrict__ tok_ids,
    int n_hit, float* __restrict__ inter_all, int n_ff, int n_embd) {
    constexpr int N_IM = (BM_T == 128) ? 2 : 1;
    int n0 = blockIdx.x * 64;   // 64 interleaved rows = 32 (Gate, Up) pairs!
    int h0 = blockIdx.y * BM_T; // 32 / 64 / 128 hitting tokens!
    int tid = threadIdx.x;
    int wid = tid >> 5;         // 0..3 (BM=32) or 0..7 (BM=64/128)
    int lane = tid & 31;
    int wm = wid >> 1;          // 0..1 or 0..3
    int wn = wid & 1;           // 0..1
    int groupID = lane >> 2;
    int tid4    = lane & 3;

    __shared__ int32_t  sm_tok[BM_T];
    __shared__ uint32_t smA[BM_T][20];
    __shared__ uint32_t smB[64][20];

    if (tid < BM_T) {
        sm_tok[tid] = (h0 + tid < n_hit) ? tok_ids[h0 + tid] : -1;
    }
    __syncthreads();

    float acc[N_IM][4][4];
    #pragma unroll
    for (int im = 0; im < N_IM; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[im][in][r] = 0.0f;

    const uint8_t* qs_base   = blob + L.gu_qs_off;
    const uint8_t* meta_base = blob + L.gu_meta_off;
    int total_gu_rows = n_ff * 2;

    int b_row = tid >> 1;
    int b_hi  = tid & 1;

    for (int k0 = 0; k0 < n_embd; k0 += 32) {
        if constexpr (BM_T == 128) {
            int a_row = tid >> 1; // 0..127
            int a_hi  = tid & 1;  // 0..1 -> 16 floats each
            int tok = sm_tok[a_row];
            uint32_t* a_dst = &smA[a_row][a_hi * 8];
            if (tok >= 0) {
                const float4* xp = reinterpret_cast<const float4*>(X_all + (size_t)tok * n_embd + k0 + a_hi * 16);
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float4 v = __ldg(xp + w);
                    a_dst[2 * w + 0] = d_pack_h2(v.x, v.y);
                    a_dst[2 * w + 1] = d_pack_h2(v.z, v.w);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) a_dst[u] = 0u;
            }
        } else {
            int a_row = tid >> 2; // 0..31 or 0..63
            int a_q   = tid & 3;  // 0..3 -> 8 floats each
            int tok = sm_tok[a_row];
            uint32_t* a_dst = &smA[a_row][a_q * 4];
            if (tok >= 0) {
                const float4* xp = reinterpret_cast<const float4*>(X_all + (size_t)tok * n_embd + k0 + a_q * 8);
                float4 v0 = __ldg(xp + 0);
                float4 v1 = __ldg(xp + 1);
                a_dst[0] = d_pack_h2(v0.x, v0.y);
                a_dst[1] = d_pack_h2(v0.z, v0.w);
                a_dst[2] = d_pack_h2(v1.x, v1.y);
                a_dst[3] = d_pack_h2(v1.z, v1.w);
            } else {
                a_dst[0] = 0u; a_dst[1] = 0u; a_dst[2] = 0u; a_dst[3] = 0u;
            }
        }

        if (b_row < 64) {
            uint32_t* b_dst = &smB[b_row][b_hi * 8];
            if (n0 + b_row < total_gu_rows) {
                d_dequant_soa_tile16_to_h2<GU_DT>(qs_base, meta_base, n0 + b_row, k0, b_hi, n_embd, b_dst);
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) b_dst[u] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc = ks * 8 + tid4;
            uint32_t a0[N_IM], a1[N_IM], a2[N_IM], a3[N_IM];
            #pragma unroll
            for (int im = 0; im < N_IM; ++im) {
                int mr = wm * (16 * N_IM) + im * 16 + groupID;
                a0[im] = smA[mr    ][kc];
                a1[im] = smA[mr + 8][kc];
                a2[im] = smA[mr    ][kc + 4];
                a3[im] = smA[mr + 8][kc + 4];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int nr = wn * 32 + in * 8 + groupID;
                uint32_t b0 = smB[nr][kc];
                uint32_t b1 = smB[nr][kc + 4];
                #pragma unroll
                for (int im = 0; im < N_IM; ++im) {
                    d_mma_m16n8k16_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                                           a0[im], a1[im], a2[im], a3[im], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // Fused SwiGLU directly from (c0=Gate, c1=Up) register pairs!
    #pragma unroll
    for (int im = 0; im < N_IM; ++im) {
        int r0 = h0 + wm * (16 * N_IM) + im * 16 + groupID;
        int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int r_out = (n0 + wn * 32 + in * 8) / 2 + tid4;
            if (r_out < n_ff) {
                if (r0 < n_hit) inter_all[(size_t)r0 * n_ff + r_out] = d_silu(acc[im][in][0]) * acc[im][in][1];
                if (r1 < n_hit) inter_all[(size_t)r1 * n_ff + r_out] = d_silu(acc[im][in][2]) * acc[im][in][3];
            }
        }
    }
}

template <DType D_DT, int BM_T = 32>
__global__ void expert_batch_tc_down_accum_soa_kernel(
    const uint8_t* __restrict__ blob, ExpertLayerLayout L,
    const float* __restrict__ inter_all,
    const int32_t* __restrict__ tok_ids, const float* __restrict__ weights,
    int n_hit, float* __restrict__ Y_accum_all, int n_embd, int n_ff) {
    constexpr int N_IM = (BM_T == 128) ? 2 : 1;
    int n0 = blockIdx.x * 64;   // 64 output channels of n_embd
    int h0 = blockIdx.y * BM_T; // 32 / 64 / 128 hitting tokens
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;
    int groupID = lane >> 2;
    int tid4    = lane & 3;

    __shared__ uint32_t smA[BM_T][20];
    __shared__ uint32_t smB[64][20];

    float acc[N_IM][4][4];
    #pragma unroll
    for (int im = 0; im < N_IM; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[im][in][r] = 0.0f;

    const uint8_t* qs_base   = blob + L.d_qs_off;
    const uint8_t* meta_base = blob + L.d_meta_off;

    int b_row = tid >> 1;
    int b_hi  = tid & 1;

    for (int k0 = 0; k0 < n_ff; k0 += 32) {
        if constexpr (BM_T == 128) {
            int a_row = tid >> 1;
            int a_hi  = tid & 1;
            uint32_t* a_dst = &smA[a_row][a_hi * 8];
            if (h0 + a_row < n_hit) {
                const float4* xp = reinterpret_cast<const float4*>(inter_all + (size_t)(h0 + a_row) * n_ff + k0 + a_hi * 16);
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float4 v = __ldg(xp + w);
                    a_dst[2 * w + 0] = d_pack_h2(v.x, v.y);
                    a_dst[2 * w + 1] = d_pack_h2(v.z, v.w);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) a_dst[u] = 0u;
            }
        } else {
            int a_row = tid >> 2;
            int a_q   = tid & 3;
            uint32_t* a_dst = &smA[a_row][a_q * 4];
            if (h0 + a_row < n_hit) {
                const float4* xp = reinterpret_cast<const float4*>(inter_all + (size_t)(h0 + a_row) * n_ff + k0 + a_q * 8);
                float4 v0 = __ldg(xp + 0);
                float4 v1 = __ldg(xp + 1);
                a_dst[0] = d_pack_h2(v0.x, v0.y);
                a_dst[1] = d_pack_h2(v0.z, v0.w);
                a_dst[2] = d_pack_h2(v1.x, v1.y);
                a_dst[3] = d_pack_h2(v1.z, v1.w);
            } else {
                a_dst[0] = 0u; a_dst[1] = 0u; a_dst[2] = 0u; a_dst[3] = 0u;
            }
        }

        if (b_row < 64) {
            uint32_t* b_dst = &smB[b_row][b_hi * 8];
            if (n0 + b_row < n_embd) {
                d_dequant_soa_tile16_to_h2<D_DT>(qs_base, meta_base, n0 + b_row, k0, b_hi, n_ff, b_dst);
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) b_dst[u] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc = ks * 8 + tid4;
            uint32_t a0[N_IM], a1[N_IM], a2[N_IM], a3[N_IM];
            #pragma unroll
            for (int im = 0; im < N_IM; ++im) {
                int mr = wm * (16 * N_IM) + im * 16 + groupID;
                a0[im] = smA[mr    ][kc];
                a1[im] = smA[mr + 8][kc];
                a2[im] = smA[mr    ][kc + 4];
                a3[im] = smA[mr + 8][kc + 4];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int nr = wn * 32 + in * 8 + groupID;
                uint32_t b0 = smB[nr][kc];
                uint32_t b1 = smB[nr][kc + 4];
                #pragma unroll
                for (int im = 0; im < N_IM; ++im) {
                    d_mma_m16n8k16_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                                           a0[im], a1[im], a2[im], a3[im], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < N_IM; ++im) {
        int r0 = h0 + wm * (16 * N_IM) + im * 16 + groupID;
        int r1 = r0 + 8;
        int t0 = (r0 < n_hit) ? tok_ids[r0] : -1;
        int t1 = (r1 < n_hit) ? tok_ids[r1] : -1;
        float w0 = (r0 < n_hit) ? weights[r0] : 0.0f;
        float w1 = (r1 < n_hit) ? weights[r1] : 0.0f;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = n0 + wn * 32 + in * 8 + tid4 * 2;
            int c1 = c0 + 1;
            if (t0 >= 0) {
                if (c0 < n_embd) Y_accum_all[(size_t)t0 * n_embd + c0] += w0 * acc[im][in][0];
                if (c1 < n_embd) Y_accum_all[(size_t)t0 * n_embd + c1] += w0 * acc[im][in][1];
            }
            if (t1 >= 0) {
                if (c0 < n_embd) Y_accum_all[(size_t)t1 * n_embd + c0] += w1 * acc[im][in][2];
                if (c1 < n_embd) Y_accum_all[(size_t)t1 * n_embd + c1] += w1 * acc[im][in][3];
            }
        }
    }
}

// Blackwell sm_120a Full-Rate 133.9 TOPS INT8 Tensor Core Grouped-GEMM SOA MoE Kernels (BK=64 coalesced 4T/row + 4 CTAs/SM!)
template <DType GU_DT>
__global__ __launch_bounds__(256)
void expert_grouped_tc_int8_gate_up_swiglu_soa_kernel(
    const GroupedMoeTile* __restrict__ tiles, int n_tiles, ExpertLayerLayout L,
    const DevQ8_1* __restrict__ X_q8_all, float* __restrict__ inter_all, int n_ff, int n_embd) {
    constexpr bool HAS_MIN = (GU_DT == DType::Q4_K || GU_DT == DType::Q5_K);
    int tile_idx = blockIdx.y;
    if (tile_idx >= n_tiles) return;
    GroupedMoeTile tile = tiles[tile_idx];
    int n0 = blockIdx.x * 64;
    int h0 = tile.h0;
    int n_hit = tile.n_hit;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;
    int groupID = lane >> 2;
    int tid4    = lane & 3;

    __shared__ int32_t  sm_tok[64];
    __shared__ uint32_t smA_q[64][20];
    __shared__ float    smA_d[64][2];
    __shared__ float    smA_s[HAS_MIN ? 64 : 1][2];
    __shared__ uint32_t smB_q[64][20];
    __shared__ float    smB_d[64][2];
    __shared__ float    smB_m[HAS_MIN ? 64 : 1][2];

    if (tid < 64) {
        sm_tok[tid] = (h0 + tid < n_hit) ? tile.tok_ids[h0 + tid] : -1;
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int in = 0; in < 4; ++in)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[in][r] = 0.0f;

    const uint8_t* qs_base   = tile.blob + L.gu_qs_off;
    const uint8_t* meta_base = tile.blob + L.gu_meta_off;
    int total_gu_rows = n_ff * 2;
    int nb32 = n_embd >> 5;
    const int sub_tid = tid & 127;
    const int r_base  = sub_tid >> 2;       // 0..31 (4 threads per row -> 64B coalesced loads!)
    const int ks_ld   = (sub_tid >> 1) & 1; // 0..1
    const int hi_ld   = sub_tid & 1;        // 0..1

    for (int k0 = 0; k0 < n_embd; k0 += 64) {
        const int k_cur = k0 + (ks_ld << 5);
        const int b32   = k_cur >> 5;
        if (tid < 128) {
            #pragma unroll
            for (int rp = 0; rp < 2; ++rp) {
                int a_row = rp * 32 + r_base;
                int tok   = sm_tok[a_row];
                uint32_t* a_dst = &smA_q[a_row][ks_ld * 8 + hi_ld * 4];
                if (tok >= 0) {
                    const DevQ8_1* xb = X_q8_all + (size_t)tok * nb32 + b32;
                    const uint2* qp = reinterpret_cast<const uint2*>(xb->qs + hi_ld * 16);
                    uint2 v0 = __ldg(qp + 0);
                    uint2 v1 = __ldg(qp + 1);
                    a_dst[0] = v0.x; a_dst[1] = v0.y; a_dst[2] = v1.x; a_dst[3] = v1.y;
                    if (hi_ld == 0) {
                        smA_d[a_row][ks_ld] = __ldg(&xb->d);
                        if constexpr (HAS_MIN) smA_s[a_row][ks_ld] = __ldg(&xb->s);
                    }
                } else {
                    a_dst[0] = 0u; a_dst[1] = 0u; a_dst[2] = 0u; a_dst[3] = 0u;
                    if (hi_ld == 0) {
                        smA_d[a_row][ks_ld] = 0.0f;
                        if constexpr (HAS_MIN) smA_s[a_row][ks_ld] = 0.0f;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int rp = 0; rp < 2; ++rp) {
                int b_row = rp * 32 + r_base;
                uint32_t* b_dst = &smB_q[b_row][ks_ld * 8 + hi_ld * 4];
                if (n0 + b_row < total_gu_rows) {
                    float wd = 0.0f, wm_v = 0.0f;
                    d_unpack_soa_w32_s8<GU_DT>(qs_base, meta_base, n0 + b_row, k_cur, hi_ld, n_embd, b_dst, wd, wm_v);
                    if (hi_ld == 0) {
                        smB_d[b_row][ks_ld] = wd;
                        if constexpr (HAS_MIN) smB_m[b_row][ks_ld] = wm_v;
                    }
                } else {
                    b_dst[0] = 0u; b_dst[1] = 0u; b_dst[2] = 0u; b_dst[3] = 0u;
                    if (hi_ld == 0) {
                        smB_d[b_row][ks_ld] = 0.0f;
                        if constexpr (HAS_MIN) smB_m[b_row][ks_ld] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        int mr = wm * 16 + groupID;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int col_off = ks * 8 + tid4;
            uint32_t a0 = smA_q[mr    ][col_off];
            uint32_t a1 = smA_q[mr + 8][col_off];
            uint32_t a2 = smA_q[mr    ][col_off + 4];
            uint32_t a3 = smA_q[mr + 8][col_off + 4];
            float xd0 = smA_d[mr][ks], xd1 = smA_d[mr + 8][ks];
            float xs0 = 0.0f, xs1 = 0.0f;
            if constexpr (HAS_MIN) { xs0 = smA_s[mr][ks]; xs1 = smA_s[mr + 8][ks]; }

            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int nr = wn * 32 + in * 8 + groupID;
                uint32_t b0 = smB_q[nr][col_off];
                uint32_t b1 = smB_q[nr][col_off + 4];
                int nc0 = wn * 32 + in * 8 + tid4 * 2;
                float wd0 = smB_d[nc0][ks], wd1 = smB_d[nc0 + 1][ks];
                int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                d_mma_m16n8k32_s32_s8(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
                acc[in][0] += (xd0 * wd0) * (float)s0;
                acc[in][1] += (xd0 * wd1) * (float)s1;
                acc[in][2] += (xd1 * wd0) * (float)s2;
                acc[in][3] += (xd1 * wd1) * (float)s3;
                if constexpr (HAS_MIN) {
                    float wm0 = smB_m[nc0][ks], wm1 = smB_m[nc0 + 1][ks];
                    acc[in][0] += xs0 * wm0;
                    acc[in][1] += xs0 * wm1;
                    acc[in][2] += xs1 * wm0;
                    acc[in][3] += xs1 * wm1;
                }
            }
        }
        __syncthreads();
    }

    int r0 = h0 + wm * 16 + groupID;
    int r1 = r0 + 8;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        int r_out = (n0 + wn * 32 + in * 8) / 2 + tid4;
        if (r_out < n_ff) {
            if (r0 < n_hit) inter_all[(size_t)(tile.inter_off + r0) * n_ff + r_out] = d_silu(acc[in][0]) * acc[in][1];
            if (r1 < n_hit) inter_all[(size_t)(tile.inter_off + r1) * n_ff + r_out] = d_silu(acc[in][2]) * acc[in][3];
        }
    }
}

template <DType D_DT>
__global__ __launch_bounds__(256)
void expert_grouped_tc_int8_down_accum_soa_kernel(
    const GroupedMoeTile* __restrict__ tiles, int n_tiles, ExpertLayerLayout L,
    const DevQ8_1* __restrict__ inter_q8_all, float* __restrict__ Y_accum_all, int n_embd, int n_ff) {
    constexpr bool HAS_MIN = (D_DT == DType::Q4_K || D_DT == DType::Q5_K);
    int tile_idx = blockIdx.y;
    if (tile_idx >= n_tiles) return;
    GroupedMoeTile tile = tiles[tile_idx];
    int n0 = blockIdx.x * 64;
    int h0 = tile.h0;
    int n_hit = tile.n_hit;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;
    int groupID = lane >> 2;
    int tid4    = lane & 3;

    __shared__ uint32_t smA_q[64][20];
    __shared__ float    smA_d[64][2];
    __shared__ float    smA_s[HAS_MIN ? 64 : 1][2];
    __shared__ uint32_t smB_q[64][20];
    __shared__ float    smB_d[64][2];
    __shared__ float    smB_m[HAS_MIN ? 64 : 1][2];

    float acc[4][4];
    #pragma unroll
    for (int in = 0; in < 4; ++in)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[in][r] = 0.0f;

    const uint8_t* qs_base   = tile.blob + L.d_qs_off;
    const uint8_t* meta_base = tile.blob + L.d_meta_off;
    int nb32 = n_ff >> 5;
    const int sub_tid = tid & 127;
    const int r_base  = sub_tid >> 2;       // 0..31 (4 threads per row -> 64B coalesced loads!)
    const int ks_ld   = (sub_tid >> 1) & 1; // 0..1
    const int hi_ld   = sub_tid & 1;        // 0..1

    for (int k0 = 0; k0 < n_ff; k0 += 64) {
        const int k_cur = k0 + (ks_ld << 5);
        const int b32   = k_cur >> 5;
        if (tid < 128) {
            #pragma unroll
            for (int rp = 0; rp < 2; ++rp) {
                int a_row = rp * 32 + r_base;
                uint32_t* a_dst = &smA_q[a_row][ks_ld * 8 + hi_ld * 4];
                if (h0 + a_row < n_hit) {
                    const DevQ8_1* xb = inter_q8_all + (size_t)(tile.inter_off + h0 + a_row) * nb32 + b32;
                    const uint2* qp = reinterpret_cast<const uint2*>(xb->qs + hi_ld * 16);
                    uint2 v0 = __ldg(qp + 0);
                    uint2 v1 = __ldg(qp + 1);
                    a_dst[0] = v0.x; a_dst[1] = v0.y; a_dst[2] = v1.x; a_dst[3] = v1.y;
                    if (hi_ld == 0) {
                        smA_d[a_row][ks_ld] = __ldg(&xb->d);
                        if constexpr (HAS_MIN) smA_s[a_row][ks_ld] = __ldg(&xb->s);
                    }
                } else {
                    a_dst[0] = 0u; a_dst[1] = 0u; a_dst[2] = 0u; a_dst[3] = 0u;
                    if (hi_ld == 0) {
                        smA_d[a_row][ks_ld] = 0.0f;
                        if constexpr (HAS_MIN) smA_s[a_row][ks_ld] = 0.0f;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int rp = 0; rp < 2; ++rp) {
                int b_row = rp * 32 + r_base;
                uint32_t* b_dst = &smB_q[b_row][ks_ld * 8 + hi_ld * 4];
                if (n0 + b_row < n_embd) {
                    float wd = 0.0f, wm_v = 0.0f;
                    d_unpack_soa_w32_s8<D_DT>(qs_base, meta_base, n0 + b_row, k_cur, hi_ld, n_ff, b_dst, wd, wm_v);
                    if (hi_ld == 0) {
                        smB_d[b_row][ks_ld] = wd;
                        if constexpr (HAS_MIN) smB_m[b_row][ks_ld] = wm_v;
                    }
                } else {
                    b_dst[0] = 0u; b_dst[1] = 0u; b_dst[2] = 0u; b_dst[3] = 0u;
                    if (hi_ld == 0) {
                        smB_d[b_row][ks_ld] = 0.0f;
                        if constexpr (HAS_MIN) smB_m[b_row][ks_ld] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        int mr = wm * 16 + groupID;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int col_off = ks * 8 + tid4;
            uint32_t a0 = smA_q[mr    ][col_off];
            uint32_t a1 = smA_q[mr + 8][col_off];
            uint32_t a2 = smA_q[mr    ][col_off + 4];
            uint32_t a3 = smA_q[mr + 8][col_off + 4];
            float xd0 = smA_d[mr][ks], xd1 = smA_d[mr + 8][ks];
            float xs0 = 0.0f, xs1 = 0.0f;
            if constexpr (HAS_MIN) { xs0 = smA_s[mr][ks]; xs1 = smA_s[mr + 8][ks]; }

            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int nr = wn * 32 + in * 8 + groupID;
                uint32_t b0 = smB_q[nr][col_off];
                uint32_t b1 = smB_q[nr][col_off + 4];
                int nc0 = wn * 32 + in * 8 + tid4 * 2;
                float wd0 = smB_d[nc0][ks], wd1 = smB_d[nc0 + 1][ks];
                int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                d_mma_m16n8k32_s32_s8(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
                acc[in][0] += (xd0 * wd0) * (float)s0;
                acc[in][1] += (xd0 * wd1) * (float)s1;
                acc[in][2] += (xd1 * wd0) * (float)s2;
                acc[in][3] += (xd1 * wd1) * (float)s3;
                if constexpr (HAS_MIN) {
                    float wm0 = smB_m[nc0][ks], wm1 = smB_m[nc0 + 1][ks];
                    acc[in][0] += xs0 * wm0;
                    acc[in][1] += xs0 * wm1;
                    acc[in][2] += xs1 * wm0;
                    acc[in][3] += xs1 * wm1;
                }
            }
        }
        __syncthreads();
    }

    int r0 = h0 + wm * 16 + groupID;
    int r1 = r0 + 8;
    int t0 = (r0 < n_hit) ? tile.tok_ids[r0] : -1;
    int t1 = (r1 < n_hit) ? tile.tok_ids[r1] : -1;
    float w0 = (r0 < n_hit) ? tile.weights[r0] : 0.0f;
    float w1 = (r1 < n_hit) ? tile.weights[r1] : 0.0f;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        int c0 = n0 + wn * 32 + in * 8 + tid4 * 2;
        int c1 = c0 + 1;
        if (t0 >= 0) {
            if (c0 < n_embd) atomicAdd(&Y_accum_all[(size_t)t0 * n_embd + c0], w0 * acc[in][0]);
            if (c1 < n_embd) atomicAdd(&Y_accum_all[(size_t)t0 * n_embd + c1], w0 * acc[in][1]);
        }
        if (t1 >= 0) {
            if (c0 < n_embd) atomicAdd(&Y_accum_all[(size_t)t1 * n_embd + c0], w1 * acc[in][2]);
            if (c1 < n_embd) atomicAdd(&Y_accum_all[(size_t)t1 * n_embd + c1], w1 * acc[in][3]);
        }
    }
}

// ============================================================================
// Grouped-GEMM Multi-Expert TC SOA Kernels (BM=64, 256T, 10.2 KB SMEM -> 4 CTAs/SM!)
// Processes ALL active VRAM-resident hot experts in 2 launches -> 0 wave-tail waste!
// ============================================================================
template <DType GU_DT>
__global__ void expert_grouped_tc_gate_up_swiglu_soa_kernel(
    const GroupedMoeTile* __restrict__ tiles, int n_tiles, ExpertLayerLayout L,
    const float* __restrict__ X_all, float* __restrict__ inter_all, int n_ff, int n_embd) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= n_tiles) return;
    GroupedMoeTile tile = tiles[tile_idx];
    int n0 = blockIdx.x * 64;
    int h0 = tile.h0;
    int n_hit = tile.n_hit;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;
    int groupID = lane >> 2;
    int tid4    = lane & 3;

    __shared__ int32_t  sm_tok[64];
    __shared__ uint32_t smA[64][20];
    __shared__ uint32_t smB[64][20];

    if (tid < 64) {
        sm_tok[tid] = (h0 + tid < n_hit) ? tile.tok_ids[h0 + tid] : -1;
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int in = 0; in < 4; ++in)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[in][r] = 0.0f;

    const uint8_t* qs_base   = tile.blob + L.gu_qs_off;
    const uint8_t* meta_base = tile.blob + L.gu_meta_off;
    int total_gu_rows = n_ff * 2;

    int a_row = tid >> 2; // 0..63
    int a_q   = tid & 3;  // 0..3 -> 8 floats
    int b_row = tid >> 1;
    int b_hi  = tid & 1;

    for (int k0 = 0; k0 < n_embd; k0 += 32) {
        int tok = sm_tok[a_row];
        uint32_t* a_dst = &smA[a_row][a_q * 4];
        if (tok >= 0) {
            const float4* xp = reinterpret_cast<const float4*>(X_all + (size_t)tok * n_embd + k0 + a_q * 8);
            float4 v0 = __ldg(xp + 0);
            float4 v1 = __ldg(xp + 1);
            a_dst[0] = d_pack_h2(v0.x, v0.y);
            a_dst[1] = d_pack_h2(v0.z, v0.w);
            a_dst[2] = d_pack_h2(v1.x, v1.y);
            a_dst[3] = d_pack_h2(v1.z, v1.w);
        } else {
            a_dst[0] = 0u; a_dst[1] = 0u; a_dst[2] = 0u; a_dst[3] = 0u;
        }

        if (b_row < 64) {
            uint32_t* b_dst = &smB[b_row][b_hi * 8];
            if (n0 + b_row < total_gu_rows) {
                d_dequant_soa_tile16_to_h2<GU_DT>(qs_base, meta_base, n0 + b_row, k0, b_hi, n_embd, b_dst);
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) b_dst[u] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc = ks * 8 + tid4;
            int mr = wm * 16 + groupID;
            uint32_t a0 = smA[mr    ][kc];
            uint32_t a1 = smA[mr + 8][kc];
            uint32_t a2 = smA[mr    ][kc + 4];
            uint32_t a3 = smA[mr + 8][kc + 4];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int nr = wn * 32 + in * 8 + groupID;
                uint32_t b0 = smB[nr][kc];
                uint32_t b1 = smB[nr][kc + 4];
                d_mma_m16n8k16_f32_f16(acc[in][0], acc[in][1], acc[in][2], acc[in][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    int r0 = h0 + wm * 16 + groupID;
    int r1 = r0 + 8;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        int r_out = (n0 + wn * 32 + in * 8) / 2 + tid4;
        if (r_out < n_ff) {
            if (r0 < n_hit) inter_all[(size_t)(tile.inter_off + r0) * n_ff + r_out] = d_silu(acc[in][0]) * acc[in][1];
            if (r1 < n_hit) inter_all[(size_t)(tile.inter_off + r1) * n_ff + r_out] = d_silu(acc[in][2]) * acc[in][3];
        }
    }
}

template <DType D_DT>
__global__ void expert_grouped_tc_down_accum_soa_kernel(
    const GroupedMoeTile* __restrict__ tiles, int n_tiles, ExpertLayerLayout L,
    const float* __restrict__ inter_all, float* __restrict__ Y_accum_all, int n_embd, int n_ff) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= n_tiles) return;
    GroupedMoeTile tile = tiles[tile_idx];
    int n0 = blockIdx.x * 64;
    int h0 = tile.h0;
    int n_hit = tile.n_hit;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;
    int groupID = lane >> 2;
    int tid4    = lane & 3;

    __shared__ uint32_t smA[64][20];
    __shared__ uint32_t smB[64][20];

    float acc[4][4];
    #pragma unroll
    for (int in = 0; in < 4; ++in)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[in][r] = 0.0f;

    const uint8_t* qs_base   = tile.blob + L.d_qs_off;
    const uint8_t* meta_base = tile.blob + L.d_meta_off;

    int a_row = tid >> 2;
    int a_q   = tid & 3;
    int b_row = tid >> 1;
    int b_hi  = tid & 1;

    for (int k0 = 0; k0 < n_ff; k0 += 32) {
        uint32_t* a_dst = &smA[a_row][a_q * 4];
        if (h0 + a_row < n_hit) {
            const float4* xp = reinterpret_cast<const float4*>(
                inter_all + (size_t)(tile.inter_off + h0 + a_row) * n_ff + k0 + a_q * 8);
            float4 v0 = __ldg(xp + 0);
            float4 v1 = __ldg(xp + 1);
            a_dst[0] = d_pack_h2(v0.x, v0.y);
            a_dst[1] = d_pack_h2(v0.z, v0.w);
            a_dst[2] = d_pack_h2(v1.x, v1.y);
            a_dst[3] = d_pack_h2(v1.z, v1.w);
        } else {
            a_dst[0] = 0u; a_dst[1] = 0u; a_dst[2] = 0u; a_dst[3] = 0u;
        }

        if (b_row < 64) {
            uint32_t* b_dst = &smB[b_row][b_hi * 8];
            if (n0 + b_row < n_embd) {
                d_dequant_soa_tile16_to_h2<D_DT>(qs_base, meta_base, n0 + b_row, k0, b_hi, n_ff, b_dst);
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) b_dst[u] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc = ks * 8 + tid4;
            int mr = wm * 16 + groupID;
            uint32_t a0 = smA[mr    ][kc];
            uint32_t a1 = smA[mr + 8][kc];
            uint32_t a2 = smA[mr    ][kc + 4];
            uint32_t a3 = smA[mr + 8][kc + 4];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int nr = wn * 32 + in * 8 + groupID;
                uint32_t b0 = smB[nr][kc];
                uint32_t b1 = smB[nr][kc + 4];
                d_mma_m16n8k16_f32_f16(acc[in][0], acc[in][1], acc[in][2], acc[in][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    int r0 = h0 + wm * 16 + groupID;
    int r1 = r0 + 8;
    int t0 = (r0 < n_hit) ? tile.tok_ids[r0] : -1;
    int t1 = (r1 < n_hit) ? tile.tok_ids[r1] : -1;
    float w0 = (r0 < n_hit) ? tile.weights[r0] : 0.0f;
    float w1 = (r1 < n_hit) ? tile.weights[r1] : 0.0f;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        int c0 = n0 + wn * 32 + in * 8 + tid4 * 2;
        int c1 = c0 + 1;
        if (t0 >= 0) {
            if (c0 < n_embd) atomicAdd(&Y_accum_all[(size_t)t0 * n_embd + c0], w0 * acc[in][0]);
            if (c1 < n_embd) atomicAdd(&Y_accum_all[(size_t)t0 * n_embd + c1], w0 * acc[in][1]);
        }
        if (t1 >= 0) {
            if (c0 < n_embd) atomicAdd(&Y_accum_all[(size_t)t1 * n_embd + c0], w1 * acc[in][2]);
            if (c1 < n_embd) atomicAdd(&Y_accum_all[(size_t)t1 * n_embd + c1], w1 * acc[in][3]);
        }
    }
}

// ============================================================================
// Tensor Core QSA Lightning Indexer Scorer (BM=64 x BN=64 x K=128, 4 heads fused!)
// Replaces scalar FP32 scorer (~19 ms/L at 12K -> ~0.35 ms/L, 55x faster!)
// ============================================================================
__global__ void qsa_indexer_score_tc_kernel(
    const float* __restrict__ idx_q,        // [M_sub, 4, 128] FP32
    const uint16_t* __restrict__ pooled_k,  // [total_pools, 128] FP16
    float* __restrict__ scores,             // [M_sub, total_pools] FP32
    int start_pos, int M_sub, int total_pools, int kpool) {
    int p0  = blockIdx.x * 64;
    int m0  = blockIdx.y * 64;
    int tid = threadIdx.x; // 0..127 (4 warps)
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;     // 0..1 (32 queries/warp)
    int wn = wid & 1;      // 0..1 (32 pools/warp)
    int groupID = lane >> 2;
    int tid4    = lane & 3;

    __shared__ uint32_t smK[64][68]; // [64 pools, 128 halves] loaded ONCE and reused across 64Q x 4H!
    __shared__ uint32_t smQ[64][20]; // [64 queries, 32 halves] per k0-step

    // 1. Cooperative 128-bit load of pooled_k[p0..p0+63, 0..127] -> smK[64][64]
    for (int idx = tid; idx < 64 * 8; idx += 128) {
        int pr = idx >> 3; // 0..63
        int pc = idx & 7;  // 0..7 (8 uint4 = 64 uint32 = 128 halves)
        uint32_t* dst = &smK[pr][pc * 8];
        if (p0 + pr < total_pools) {
            const uint4* kp = reinterpret_cast<const uint4*>(pooled_k + (size_t)(p0 + pr) * 128 + pc * 16);
            uint4 v0 = __ldg(kp + 0);
            uint4 v1 = __ldg(kp + 1);
            dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
            dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) dst[u] = 0u;
        }
    }

    float tot[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int r = 0; r < 4; ++r) tot[im][in][r] = 0.0f;

    const float scale = rsqrtf(128.0f);
    int q_row = tid >> 1; // 0..63
    int q_hi  = tid & 1;  // 0..1 -> 16 floats

    for (int h = 0; h < 4; ++h) {
        float acc[2][4][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 4; ++in)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[im][in][r] = 0.0f;

        for (int k0 = 0; k0 < 128; k0 += 32) {
            uint32_t* q_dst = &smQ[q_row][q_hi * 8];
            if (m0 + q_row < M_sub) {
                const float4* qp = reinterpret_cast<const float4*>(
                    idx_q + ((size_t)(m0 + q_row) * 4 + h) * 128 + k0 + q_hi * 16);
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float4 v = __ldg(qp + w);
                    q_dst[2 * w + 0] = d_pack_h2_fast(v.x, v.y);
                    q_dst[2 * w + 1] = d_pack_h2_fast(v.z, v.w);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) q_dst[u] = 0u;
            }
            __syncthreads();

            int k_base = k0 >> 1; // 0, 16, 32, 48 in uint32_t
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int qc = ks * 8 + tid4;
                int kc = k_base + qc;
                uint32_t a0[2], a1[2], a2[2], a3[2];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    int mr = wm * 32 + im * 16 + groupID;
                    a0[im] = smQ[mr    ][qc];
                    a1[im] = smQ[mr + 8][qc];
                    a2[im] = smQ[mr    ][qc + 4];
                    a3[im] = smQ[mr + 8][qc + 4];
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int nr = wn * 32 + in * 8 + groupID;
                    uint32_t b0 = smK[nr][kc];
                    uint32_t b1 = smK[nr][kc + 4];
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        d_mma_m16n8k16_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                                               a0[im], a1[im], a2[im], a3[im], b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 4; ++in)
                #pragma unroll
                for (int r = 0; r < 4; ++r) tot[im][in][r] += fmaxf(acc[im][in][r], 0.0f) * scale;
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = m0 + wm * 32 + im * 16 + groupID;
        int r1 = r0 + 8;
        int pos0 = start_pos + r0;
        int pos1 = start_pos + r1;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = p0 + wn * 32 + in * 8 + tid4 * 2;
            int c1 = c0 + 1;
            int p0_end = (c0 + 1) * kpool - 1;
            int p1_end = (c1 + 1) * kpool - 1;
            if (r0 < M_sub) {
                if (c0 < total_pools) scores[(size_t)r0 * total_pools + c0] = (p0_end > pos0) ? -FLT_MAX : tot[im][in][0];
                if (c1 < total_pools) scores[(size_t)r0 * total_pools + c1] = (p1_end > pos0) ? -FLT_MAX : tot[im][in][1];
            }
            if (r1 < M_sub) {
                if (c0 < total_pools) scores[(size_t)r1 * total_pools + c0] = (p0_end > pos1) ? -FLT_MAX : tot[im][in][2];
                if (c1 < total_pools) scores[(size_t)r1 * total_pools + c1] = (p1_end > pos1) ? -FLT_MAX : tot[im][in][3];
            }
        }
    }
}

// One-shot bulk KV dequantization (Q4_0/Q8_0 -> head-major contiguous FP16 [hkv, tok, head_dim])!
// Keeps each KV head's 6-12 MB contiguous and 100% locked inside RTX 5060's 32 MB L2 cache!
__global__ void dequant_kv_to_fp16_kernel(
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ k_spill, const void* __restrict__ v_spill,
    int vram_kv_cap, int kv_quant, size_t kv_chunk_stride, int n_tok, int kv_fp16_cap, int n_head_kv, int head_dim,
    uint16_t* __restrict__ k_fp16, uint16_t* __restrict__ v_fp16) {
    int nb = head_dim >> 5; // 8 blocks of 32 per head
    int total_blks = n_tok * n_head_kv * nb;
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blks) return;
    int blk  = b % nb;
    int slot_global = b / nb;
    int hkv  = slot_global % n_head_kv;
    int pos  = slot_global / n_head_kv;

    bool spilled = (vram_kv_cap > 0) && (pos >= vram_kv_cap) && (k_spill != nullptr);
    int local_pos = spilled ? (pos - vram_kv_cap) : pos;
    int v_pos = 0;
    const void* kc = spilled ? k_spill : kv_chunk_base(k_cache, local_pos, kv_chunk_stride, local_pos);
    const void* vc = spilled ? v_spill : kv_chunk_base(v_cache, pos, kv_chunk_stride, v_pos);
    size_t slot = (size_t)local_pos * n_head_kv + hkv;

    size_t dst_slot = (size_t)hkv * kv_fp16_cap + (size_t)pos;
    uint32_t* kd = reinterpret_cast<uint32_t*>(k_fp16 + dst_slot * head_dim + blk * 32);
    uint32_t* vd = reinterpret_cast<uint32_t*>(v_fp16 + dst_slot * head_dim + blk * 32);

    if (kv_quant == 2) {
        const BlockQ4_0* kp = static_cast<const BlockQ4_0*>(kc) + slot * nb + blk;
        const BlockQ4_0* vp = static_cast<const BlockQ4_0*>(vc) + slot * nb + blk;
        float dk = d_fp16_to_f32(__ldg(&kp->d));
        float dv = d_fp16_to_f32(__ldg(&vp->d));
        const uint16_t* kq = reinterpret_cast<const uint16_t*>(kp->qs);
        const uint16_t* vq = reinterpret_cast<const uint16_t*>(vp->qs);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            uint16_t pk = __ldg(kq + u);
            uint8_t k0 = (uint8_t)(pk & 0xFFu), k1 = (uint8_t)(pk >> 8);
            kd[u    ] = d_pack_h2_fast(dk * (float)((int)(k0 & 0x0F) - 8), dk * (float)((int)(k1 & 0x0F) - 8));
            kd[u + 8] = d_pack_h2_fast(dk * (float)((int)(k0 >> 4)   - 8), dk * (float)((int)(k1 >> 4)   - 8));
            uint16_t pv = __ldg(vq + u);
            uint8_t v0 = (uint8_t)(pv & 0xFFu), v1 = (uint8_t)(pv >> 8);
            vd[u    ] = d_pack_h2_fast(dv * (float)((int)(v0 & 0x0F) - 8), dv * (float)((int)(v1 & 0x0F) - 8));
            vd[u + 8] = d_pack_h2_fast(dv * (float)((int)(v0 >> 4)   - 8), dv * (float)((int)(v1 >> 4)   - 8));
        }
    } else if (kv_quant == 1) {
        const BlockQ8_0* kp = static_cast<const BlockQ8_0*>(kc) + slot * nb + blk;
        const BlockQ8_0* vp = static_cast<const BlockQ8_0*>(vc) + slot * nb + blk;
        float dk = d_fp16_to_f32(__ldg(&kp->d));
        float dv = d_fp16_to_f32(__ldg(&vp->d));
        const uint16_t* kq = reinterpret_cast<const uint16_t*>(kp->qs);
        const uint16_t* vq = reinterpret_cast<const uint16_t*>(vp->qs);
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            uint16_t pk = __ldg(kq + u);
            kd[u] = d_pack_h2_fast(dk * (float)(int8_t)(pk & 0xFFu), dk * (float)(int8_t)(pk >> 8));
            uint16_t pv = __ldg(vq + u);
            vd[u] = d_pack_h2_fast(dv * (float)(int8_t)(pv & 0xFFu), dv * (float)(int8_t)(pv >> 8));
        }
    }
}

// ============================================================================
// TURBO #1 v2: High-Occupancy L2-Resident FP16 Tensor Core QSA Sparse FlashAttention
//   1 CTA = (m, hkv) with grid=(M, n_head_kv), 128T (4 warps), BN=32 KV tile -> 24.4 KB SMEM (4 CTAs/SM!)
//   Head-major [hkv, tok, 256] FP16 KV stays 100% locked inside RTX 5060's 32 MB L2 cache!
// ============================================================================
__global__ void qsa_flash_prefill_tc_kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ k_spill, const void* __restrict__ v_spill,
    int vram_kv_cap, int kv_quant, bool kv_head_major, size_t kv_chunk_stride,
    const int32_t* __restrict__ sel_pos, const int32_t* __restrict__ sel_cnt, int max_sel,
    float* __restrict__ out,
    int start_pos, int M, int n_head, int n_head_kv, int head_dim) {
    const int m   = blockIdx.x;
    const int hkv = blockIdx.y;
    if (m >= M) return;

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;   // 0..3
    const int lane    = tid & 31;
    const int groupID = lane >> 2;  // 0..7
    const int tid4    = lane & 3;   // 0..3

    __shared__ uint32_t sm_q[8][132];   // [8, 256] FP16 packed (4.2 KB)
    __shared__ uint32_t sm_kv[32][132]; // [32, 256] FP16 packed for K AND V (16.9 KB -> ldmatrix.x4.trans!)
    __shared__ float    sm_s[2][8][32]; // [2 k-halves, 8 heads, 32 kv] (2.0 KB)
    __shared__ uint32_t sm_p[8][20];    // [8, 32] FP16 packed (0.64 KB)
    __shared__ float    sm_m[8];
    __shared__ float    sm_l[8];
    __shared__ float    sm_alpha[8];

    // Load Q[m, hkv*8..hkv*8+7, 0..255] -> sm_q FP16
    for (int idx = tid; idx < 8 * 128; idx += 128) {
        int g = idx >> 7;
        int j = idx & 127;
        const float* qp = q + ((size_t)m * n_head + hkv * 8 + g) * 256 + j * 2;
        sm_q[g][j] = d_pack_h2_fast(__ldg(qp), __ldg(qp + 1));
    }
    if (tid < 8) {
        sm_m[tid] = -FLT_MAX;
        sm_l[tid] = 0.0f;
        sm_alpha[tid] = 0.0f;
    }
    __syncthreads();

    const int n_attend = sel_pos ? sel_cnt[m] : (start_pos + m + 1);
    const int32_t* pos_list = sel_pos ? (sel_pos + (size_t)m * max_sel) : nullptr;
    const float kq_scale = rsqrtf(256.0f);

    float o_acc[4][4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        o_acc[it][0] = 0.0f; o_acc[it][1] = 0.0f;
        o_acc[it][2] = 0.0f; o_acc[it][3] = 0.0f;
    }

    const int w_row = wid >> 1; // 0..1 -> rows 0..15 or 16..31
    const int w_k   = wid & 1;  // 0..1 -> k halves 0..63 or 64..127 (in u32)
    const int r0    = w_row * 16;
    const int k_beg = w_k * 64;
    const int ga    = tid4 * 2;
    const int gb    = ga + 1;

    for (int t_beg = 0; t_beg < n_attend; t_beg += 32) {
        int nt = min(32, n_attend - t_beg);

        // 1. Cooperative load of K[t_beg..t_beg+nt-1] -> sm_kv[32][128] FP16 (only 2 iters/thread!)
        for (int b = tid; b < 256; b += 128) {
            int t   = b >> 3;
            int blk = b & 7;
            uint32_t* dst = &sm_kv[t][blk * 16];
            if (t < nt) {
                int pos = pos_list ? pos_list[t_beg + t] : (t_beg + t);
                bool spilled = (!kv_head_major) && (vram_kv_cap > 0) && (pos >= vram_kv_cap) && (k_spill != nullptr);
                int lpos = spilled ? (pos - vram_kv_cap) : pos;
                const void* kc = spilled ? k_spill : (kv_head_major ? k_cache : kv_chunk_base(k_cache, lpos, kv_chunk_stride, lpos));
                size_t slot = kv_head_major ? ((size_t)hkv * vram_kv_cap + (size_t)pos)
                                            : ((size_t)lpos * n_head_kv + hkv);
                if (kv_quant == 2) {
                    const BlockQ4_0* kp = static_cast<const BlockQ4_0*>(kc) + slot * 8 + blk;
                    float d = d_fp16_to_f32(__ldg(&kp->d));
                    const uint16_t* qp = reinterpret_cast<const uint16_t*>(kp->qs);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        uint16_t p = __ldg(qp + u);
                        uint8_t b0 = (uint8_t)(p & 0xFFu), b1 = (uint8_t)(p >> 8);
                        dst[u    ] = d_pack_h2_fast(d * (float)((int)(b0 & 0x0F) - 8), d * (float)((int)(b1 & 0x0F) - 8));
                        dst[u + 8] = d_pack_h2_fast(d * (float)((int)(b0 >> 4)   - 8), d * (float)((int)(b1 >> 4)   - 8));
                    }
                } else if (kv_quant == 1) {
                    const BlockQ8_0* kp = static_cast<const BlockQ8_0*>(kc) + slot * 8 + blk;
                    float d = d_fp16_to_f32(__ldg(&kp->d));
                    const uint16_t* qp = reinterpret_cast<const uint16_t*>(kp->qs);
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        uint16_t p = __ldg(qp + u);
                        dst[u] = d_pack_h2_fast(d * (float)(int8_t)(p & 0xFFu), d * (float)(int8_t)(p >> 8));
                    }
                } else {
                    const uint4* kp = reinterpret_cast<const uint4*>(
                        static_cast<const uint16_t*>(kc) + slot * 256 + blk * 32);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint4 v4 = __ldg(kp + u);
                        dst[4 * u + 0] = v4.x; dst[4 * u + 1] = v4.y;
                        dst[4 * u + 2] = v4.z; dst[4 * u + 3] = v4.w;
                    }
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 16; ++u) dst[u] = 0u;
            }
        }
        __syncthreads();

        // 2. S^T[32, 8] = K[32, 256] @ Q^T[256, 8] (split-K across 4 warps -> 100% warp utilization!)
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        #pragma unroll
        for (int k0 = k_beg; k0 < k_beg + 64; k0 += 8) {
            uint32_t a0 = sm_kv[r0 + groupID    ][k0 + tid4];
            uint32_t a1 = sm_kv[r0 + groupID + 8][k0 + tid4];
            uint32_t a2 = sm_kv[r0 + groupID    ][k0 + tid4 + 4];
            uint32_t a3 = sm_kv[r0 + groupID + 8][k0 + tid4 + 4];
            uint32_t b0 = sm_q[groupID][k0 + tid4];
            uint32_t b1 = sm_q[groupID][k0 + tid4 + 4];
            d_mma_m16n8k16_f32_f16(sc0, sc1, sc2, sc3, a0, a1, a2, a3, b0, b1);
        }
        int ta = r0 + groupID, tb = ta + 8;
        sm_s[w_k][ga][ta] = sc0;
        sm_s[w_k][gb][ta] = sc1;
        sm_s[w_k][ga][tb] = sc2;
        sm_s[w_k][gb][tb] = sc3;
        __syncthreads();

        // 3. Online Softmax over 32 KV tokens (1 lane per KV token -> half expf + zero bank conflicts!)
        #pragma unroll
        for (int hg = 0; hg < 2; ++hg) {
            int g = wid * 2 + hg;
            float s = (lane < nt) ? ((sm_s[0][g][lane] + sm_s[1][g][lane]) * kq_scale) : -FLT_MAX;
            float mx = s;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            float m_old = sm_m[g];
            float m_new = fmaxf(m_old, mx);
            float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
            float p = (lane < nt && m_new > -FLT_MAX * 0.5f) ? expf(s - m_new) : 0.0f;
            float l_tile = warp_sum(p);
            float p_hi = __shfl_down_sync(0xFFFFFFFFu, p, 1);
            if ((lane & 1) == 0) sm_p[g][lane >> 1] = d_pack_h2_fast(p, p_hi);
            if (lane == 0) {
                sm_m[g]     = m_new;
                sm_l[g]     = sm_l[g] * alpha + l_tile;
                sm_alpha[g] = alpha;
            }
        }
        __syncthreads();

        // 4. Non-transposed 128-bit V load -> sm_kv[32][128] FP16 (hardware ldmatrix.x4.trans handles transpose!)
        for (int b = tid; b < 256; b += 128) {
            int t   = b >> 3;
            int blk = b & 7;
            uint32_t* dst = &sm_kv[t][blk * 16];
            if (t < nt) {
                int pos = pos_list ? pos_list[t_beg + t] : (t_beg + t);
                bool spilled = (!kv_head_major) && (vram_kv_cap > 0) && (pos >= vram_kv_cap) && (v_spill != nullptr);
                int lpos = spilled ? (pos - vram_kv_cap) : pos;
                const void* vc = spilled ? v_spill : (kv_head_major ? v_cache : kv_chunk_base(v_cache, lpos, kv_chunk_stride, lpos));
                size_t slot = kv_head_major ? ((size_t)hkv * vram_kv_cap + (size_t)pos)
                                            : ((size_t)lpos * n_head_kv + hkv);
                if (kv_quant == 2) {
                    const BlockQ4_0* vp = static_cast<const BlockQ4_0*>(vc) + slot * 8 + blk;
                    float d = d_fp16_to_f32(__ldg(&vp->d));
                    const uint16_t* qp = reinterpret_cast<const uint16_t*>(vp->qs);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        uint16_t p = __ldg(qp + u);
                        uint8_t b0 = (uint8_t)(p & 0xFFu), b1 = (uint8_t)(p >> 8);
                        dst[u    ] = d_pack_h2_fast(d * (float)((int)(b0 & 0x0F) - 8), d * (float)((int)(b1 & 0x0F) - 8));
                        dst[u + 8] = d_pack_h2_fast(d * (float)((int)(b0 >> 4)   - 8), d * (float)((int)(b1 >> 4)   - 8));
                    }
                } else if (kv_quant == 1) {
                    const BlockQ8_0* vp = static_cast<const BlockQ8_0*>(vc) + slot * 8 + blk;
                    float d = d_fp16_to_f32(__ldg(&vp->d));
                    const uint16_t* qp = reinterpret_cast<const uint16_t*>(vp->qs);
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        uint16_t p = __ldg(qp + u);
                        dst[u] = d_pack_h2_fast(d * (float)(int8_t)(p & 0xFFu), d * (float)(int8_t)(p >> 8));
                    }
                } else {
                    const uint4* vp = reinterpret_cast<const uint4*>(
                        static_cast<const uint16_t*>(vc) + slot * 256 + blk * 32);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint4 v4 = __ldg(vp + u);
                        dst[4 * u + 0] = v4.x; dst[4 * u + 1] = v4.y;
                        dst[4 * u + 2] = v4.z; dst[4 * u + 3] = v4.w;
                    }
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 16; ++u) dst[u] = 0u;
            }
        }
        __syncthreads();

        // 5. Rescale o_acc + accumulate O^T[256, 8] += V^T[256, 32] @ P^T[32, 8] via hardware ldmatrix.x4.trans!
        float al0 = sm_alpha[ga], al1 = sm_alpha[gb];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            o_acc[it][0] *= al0; o_acc[it][2] *= al0;
            o_acc[it][1] *= al1; o_acc[it][3] *= al1;
        }
        int d_base = wid * 64;
        #pragma unroll
        for (int k0 = 0; k0 < 16; k0 += 8) {
            uint32_t b0 = sm_p[groupID][k0 + tid4];
            uint32_t b1 = sm_p[groupID][k0 + tid4 + 4];
            int t_ld = (k0 << 1) + ((lane & 16) >> 1) + (lane & 7);
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int c_ld = ((d_base + it * 16) >> 1) + ((lane & 8) >> 1);
                uint32_t smem_addr = __cvta_generic_to_shared(&sm_kv[t_ld][c_ld]);
                uint32_t a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(smem_addr)
                );
                d_mma_m16n8k16_f32_f16(
                    o_acc[it][0], o_acc[it][1], o_acc[it][2], o_acc[it][3],
                    a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // 6. Normalize by l_sum, apply sigmoid(gate), write out[m, hkv*8+g, d]
    float inv_la = (sm_l[ga] > 0.0f) ? (1.0f / sm_l[ga]) : 0.0f;
    float inv_lb = (sm_l[gb] > 0.0f) ? (1.0f / sm_l[gb]) : 0.0f;
    int ha = hkv * 8 + ga, hb = hkv * 8 + gb;
    const float* gate_a = gate + ((size_t)m * n_head + ha) * 256;
    const float* gate_b = gate + ((size_t)m * n_head + hb) * 256;
    float* out_a = out + ((size_t)m * n_head + ha) * 256;
    float* out_b = out + ((size_t)m * n_head + hb) * 256;
    int d_base = wid * 64;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int d0 = d_base + it * 16 + groupID;
        int d1 = d0 + 8;
        out_a[d0] = (o_acc[it][0] * inv_la) * d_sigmoid(gate_a[d0]);
        out_b[d0] = (o_acc[it][1] * inv_lb) * d_sigmoid(gate_b[d0]);
        out_a[d1] = (o_acc[it][2] * inv_la) * d_sigmoid(gate_a[d1]);
        out_b[d1] = (o_acc[it][3] * inv_lb) * d_sigmoid(gate_b[d1]);
    }
}

// ============================================================================
// STEP 5: Multi-Query Union-Pool FlashAttention-2 Prefill (BM_Q=4 queries x 8 GQA heads = 32 rows/CTA!)
//   Unifies 4x KV reuse for Dense Causal (pos < 2048) AND ~3x KV reuse for Sparse QSA (pos < 65536)!
//   256T (8 warps), 42.9 KB SMEM (2 CTAs/SM), zero split-K SMEM barrier, hardware MUFU.EX2 + 2x ldmatrix V reuse!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void qsa_flash_prefill_mq_tc_kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ k_spill, const void* __restrict__ v_spill,
    int vram_kv_cap, int kv_quant, bool kv_head_major, size_t kv_chunk_stride,
    const int32_t* __restrict__ sel_pos, const int32_t* __restrict__ sel_cnt, int max_sel,
    float* __restrict__ out,
    int start_pos, int M, int n_head, int n_head_kv) {
    const int m0  = blockIdx.x * 4;
    const int hkv = blockIdx.y;
    if (m0 >= M) return;
    const int n_q     = min(4, M - m0);
    const int max_pos = start_pos + m0 + n_q - 1;

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;   // 0..7
    const int lane    = tid & 31;
    const int groupID = lane >> 2;  // 0..7
    const int tid4    = lane & 3;   // 0..3

    __shared__ uint32_t sm_q[32][132];   // [4 queries x 8 heads, 256] FP16 packed (16.9 KB)
    __shared__ uint32_t sm_kv[32][132];  // [32 KV, 256] FP16 packed + aliased pool_bits / sm_s32 (16.9 KB)
    __shared__ uint32_t sm_p[32][20];    // [32 query rows, 32 KV] FP16 packed (2.56 KB)
    __shared__ uint16_t sm_upool[2064];  // Compacted sorted union of 4-token pools (4.13 KB)
    __shared__ uint8_t  sm_umask[2064];  // Per-pool 4-bit query membership mask (2.06 KB)
    __shared__ float    sm_m[32];
    __shared__ float    sm_l[32];
    __shared__ float    sm_alpha[32];
    __shared__ int      sm_wscan[8];
    __shared__ int      sm_n_union;

    // 1. Cooperative load Q[m0..m0+n_q-1, hkv*8..hkv*8+7, 0..255] -> sm_q[32][128] FP16
    for (int idx = tid; idx < 32 * 128; idx += 256) {
        int qr    = idx >> 7;
        int j     = idx & 127;
        int q_loc = qr >> 3;
        int g     = qr & 7;
        if (q_loc < n_q) {
            const float* qp = q + ((size_t)(m0 + q_loc) * n_head + hkv * 8 + g) * 256 + j * 2;
            sm_q[qr][j] = d_pack_h2_fast(__ldg(qp), __ldg(qp + 1));
        } else {
            sm_q[qr][j] = 0u;
        }
    }
    if (tid < 32) {
        sm_m[tid]     = -FLT_MAX;
        sm_l[tid]     = 0.0f;
        sm_alpha[tid] = 0.0f;
    }

    const bool is_dense = (sel_pos == nullptr) || (((max_pos + 1) >> 2) <= 512);
    int n_union_pools = (max_pos >> 2) + 1;

    if (!is_dense) {
        uint32_t* pool_bits = &sm_kv[0][0]; // 2048 u32 = 8 KB -> covers 16,384 pools (65,536 ctx)!
        const int n_words = (n_union_pools + 7) >> 3;
        for (int w = tid; w < n_words; w += 256) pool_bits[w] = 0u;
        if (tid == 0) sm_n_union = 0;
        __syncthreads();

        for (int ql = 0; ql < n_q; ++ql) {
            int cnt = sel_cnt[m0 + ql];
            const int32_t* sp_q = sel_pos + (size_t)(m0 + ql) * max_sel;
            for (int i = tid * 4; i < cnt; i += 256 * 4) {
                int p = sp_q[i] >> 2;
                atomicOr(&pool_bits[p >> 3], 1u << (((p & 7) << 2) + ql));
            }
            // Guarantee tail causal pool (cur_pos >> 2) is marked even if cnt wasn't multiple of 4
            if (tid == 0 && cnt > 0) {
                int p_last = sp_q[cnt - 1] >> 2;
                atomicOr(&pool_bits[p_last >> 3], 1u << (((p_last & 7) << 2) + ql));
            }
        }
        __syncthreads();

        // Parallel 256-thread sorted compaction of non-zero 4-bit pool nibbles -> sm_upool / sm_umask!
        for (int wb = 0; wb < n_words; wb += 256) {
            uint32_t word = (wb + tid < n_words) ? pool_bits[wb + tid] : 0u;
            uint32_t nz   = (word | (word >> 1) | (word >> 2) | (word >> 3)) & 0x11111111u;
            int my_cnt    = __popc(nz);
            int psum      = my_cnt;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, psum, d);
                if (lane >= d) psum += up;
            }
            if (lane == 31) sm_wscan[wid] = psum;
            __syncthreads();
            int base_cur = sm_n_union;
            if (wid == 0) {
                int ws = (lane < 8) ? sm_wscan[lane] : 0;
                #pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    int up = __shfl_up_sync(0xFFFFFFFFu, ws, d);
                    if (lane >= d) ws += up;
                }
                if (lane < 8) sm_wscan[lane] = base_cur + ws - sm_wscan[lane];
                if (lane == 7) sm_n_union = base_cur + ws;
            }
            __syncthreads();
            int out_idx = sm_wscan[wid] + (psum - my_cnt);
            while (nz != 0u) {
                int bit = __ffs(nz) - 1;
                sm_upool[out_idx] = (uint16_t)(((wb + tid) << 3) + (bit >> 2));
                sm_umask[out_idx] = (uint8_t)((word >> bit) & 0xFu);
                ++out_idx;
                nz &= (nz - 1u);
            }
            __syncthreads();
        }
        n_union_pools = sm_n_union;
    } else {
        __syncthreads();
    }

    float o_acc[2][4][4];
    #pragma unroll
    for (int qg = 0; qg < 2; ++qg)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            o_acc[qg][it][0] = 0.0f; o_acc[qg][it][1] = 0.0f;
            o_acc[qg][it][2] = 0.0f; o_acc[qg][it][3] = 0.0f;
        }

    const int wm = wid >> 2; // 0..1 -> query rows 0..15 or 16..31
    const int wn = wid & 3;  // 0..3 -> KV cols 0..7, 8..15, 16..23, 24..31 (Score) OR head_dim 0..63..255 (Value)
    const int ga = tid4 * 2;
    const int gb = ga + 1;
    const float kq_scale_log2e = rsqrtf(256.0f) * 1.4426950408889634f;

    const int ld_t   = tid >> 3; // 0..31 (1 single KV load iteration per thread!)
    const int ld_blk = tid & 7;  // 0..7  (32 elements per thread)

    for (int p_beg = 0; p_beg < n_union_pools; p_beg += 8) {
        const int np = min(8, n_union_pools - p_beg);

        // 2. Cooperative 256-thread K load (8 pools x 4 tokens = 32 KV vectors -> sm_kv[32][128] FP16!)
        {
            int p_idx  = ld_t >> 2;
            int kv_pos = (p_idx < np) ? (((is_dense ? (p_beg + p_idx) : (int)sm_upool[p_beg + p_idx]) << 2) + (ld_t & 3)) : (max_pos + 1);
            uint32_t* dst = &sm_kv[ld_t][ld_blk * 16];
            if (kv_pos <= max_pos) {
                bool spilled = (!kv_head_major) && (vram_kv_cap > 0) && (kv_pos >= vram_kv_cap) && (k_spill != nullptr);
                int lpos = spilled ? (kv_pos - vram_kv_cap) : kv_pos;
                const void* kc = spilled ? k_spill : (kv_head_major ? k_cache : kv_chunk_base(k_cache, lpos, kv_chunk_stride, lpos));
                size_t slot = kv_head_major ? ((size_t)hkv * vram_kv_cap + (size_t)kv_pos)
                                            : ((size_t)lpos * n_head_kv + hkv);
                if (kv_quant == 0) {
                    const uint4* kp = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(kc) + slot * 256 + ld_blk * 32);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint4 v4 = __ldg(kp + u);
                        dst[4 * u + 0] = v4.x; dst[4 * u + 1] = v4.y; dst[4 * u + 2] = v4.z; dst[4 * u + 3] = v4.w;
                    }
                } else if (kv_quant == 2) {
                    const BlockQ4_0* kp = static_cast<const BlockQ4_0*>(kc) + slot * 8 + ld_blk;
                    float d = d_fp16_to_f32(__ldg(&kp->d));
                    const uint16_t* qp = reinterpret_cast<const uint16_t*>(kp->qs);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        uint16_t p = __ldg(qp + u);
                        uint8_t b0 = (uint8_t)(p & 0xFFu), b1 = (uint8_t)(p >> 8);
                        dst[u    ] = d_pack_h2_fast(d * (float)((int)(b0 & 0x0F) - 8), d * (float)((int)(b1 & 0x0F) - 8));
                        dst[u + 8] = d_pack_h2_fast(d * (float)((int)(b0 >> 4)   - 8), d * (float)((int)(b1 >> 4)   - 8));
                    }
                } else {
                    const BlockQ8_0* kp = static_cast<const BlockQ8_0*>(kc) + slot * 8 + ld_blk;
                    float d = d_fp16_to_f32(__ldg(&kp->d));
                    const uint16_t* qp = reinterpret_cast<const uint16_t*>(kp->qs);
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        uint16_t p = __ldg(qp + u);
                        dst[u] = d_pack_h2_fast(d * (float)(int8_t)(p & 0xFFu), d * (float)(int8_t)(p >> 8));
                    }
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 16; ++u) dst[u] = 0u;
            }
        }
        __syncthreads();

        // 3. Full-K Score GEMM S[32, 32] = Q[32, 256] @ K^T[256, 32] (ZERO split-K SMEM barrier!)
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        #pragma unroll 4
        for (int k0 = 0; k0 < 128; k0 += 8) {
            uint32_t a0 = sm_q[wm * 16 + groupID    ][k0 + tid4];
            uint32_t a1 = sm_q[wm * 16 + groupID + 8][k0 + tid4];
            uint32_t a2 = sm_q[wm * 16 + groupID    ][k0 + tid4 + 4];
            uint32_t a3 = sm_q[wm * 16 + groupID + 8][k0 + tid4 + 4];
            uint32_t b0 = sm_kv[wn * 8 + groupID][k0 + tid4];
            uint32_t b1 = sm_kv[wn * 8 + groupID][k0 + tid4 + 4];
            d_mma_m16n8k16_f32_f16(sc0, sc1, sc2, sc3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();

        float (*sm_s32)[33] = reinterpret_cast<float (*)[33]>(&sm_kv[0][0]);
        {
            int qr0 = wm * 16 + groupID;
            int qr1 = qr0 + 8;
            int kc0 = wn * 8 + tid4 * 2;
            sm_s32[qr0][kc0] = sc0; sm_s32[qr0][kc0 + 1] = sc1;
            sm_s32[qr1][kc0] = sc2; sm_s32[qr1][kc0 + 1] = sc3;
        }
        __syncthreads();

        // 4. Online Softmax via hardware MUFU.EX2 (8 warps x 4 query rows = 32 query rows, lane = 0..31 KV col!)
        {
            int p_idx_l   = lane >> 2;
            int pool_l    = (p_idx_l < np) ? (is_dense ? (p_beg + p_idx_l) : (int)sm_upool[p_beg + p_idx_l]) : -1;
            int kv_pos_l  = (pool_l >= 0) ? ((pool_l << 2) + (lane & 3)) : 0x7FFFFFFF;
            uint8_t qm_l  = (p_idx_l < np) ? (is_dense ? 0x0Fu : sm_umask[p_beg + p_idx_l]) : 0u;

            #pragma unroll 2
            for (int rq = 0; rq < 4; ++rq) {
                int qr    = wid * 4 + rq;
                int q_loc = qr >> 3;
                int q_pos = start_pos + m0 + q_loc;
                bool ok   = (q_loc < n_q) && (kv_pos_l <= q_pos) && ((qm_l & (1u << q_loc)) != 0u);
                float s   = ok ? (sm_s32[qr][lane] * kq_scale_log2e) : -FLT_MAX;
                float mx  = s;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                float m_old = sm_m[qr];
                float m_new = fmaxf(m_old, mx);
                float alpha = (m_old == -FLT_MAX) ? 0.0f : ((m_old == m_new) ? 1.0f : exp2f(m_old - m_new));
                float p     = (ok && m_new > -FLT_MAX * 0.5f) ? exp2f(s - m_new) : 0.0f;
                float l_tl  = warp_sum(p);
                float p_hi  = __shfl_down_sync(0xFFFFFFFFu, p, 1);
                if ((lane & 1) == 0) sm_p[qr][lane >> 1] = d_pack_h2_fast(p, p_hi);
                if (lane == 0) {
                    sm_m[qr]     = m_new;
                    sm_l[qr]     = sm_l[qr] * alpha + l_tl;
                    sm_alpha[qr] = alpha;
                }
            }
        }
        __syncthreads();

        // 5. Cooperative 256-thread V load -> sm_kv[32][128] FP16
        {
            int p_idx  = ld_t >> 2;
            int kv_pos = (p_idx < np) ? (((is_dense ? (p_beg + p_idx) : (int)sm_upool[p_beg + p_idx]) << 2) + (ld_t & 3)) : (max_pos + 1);
            uint32_t* dst = &sm_kv[ld_t][ld_blk * 16];
            if (kv_pos <= max_pos) {
                bool spilled = (!kv_head_major) && (vram_kv_cap > 0) && (kv_pos >= vram_kv_cap) && (v_spill != nullptr);
                int lpos = spilled ? (kv_pos - vram_kv_cap) : kv_pos;
                const void* vc = spilled ? v_spill : (kv_head_major ? v_cache : kv_chunk_base(v_cache, lpos, kv_chunk_stride, lpos));
                size_t slot = kv_head_major ? ((size_t)hkv * vram_kv_cap + (size_t)kv_pos)
                                            : ((size_t)lpos * n_head_kv + hkv);
                if (kv_quant == 0) {
                    const uint4* vp = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(vc) + slot * 256 + ld_blk * 32);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint4 v4 = __ldg(vp + u);
                        dst[4 * u + 0] = v4.x; dst[4 * u + 1] = v4.y; dst[4 * u + 2] = v4.z; dst[4 * u + 3] = v4.w;
                    }
                } else if (kv_quant == 2) {
                    const BlockQ4_0* vp = static_cast<const BlockQ4_0*>(vc) + slot * 8 + ld_blk;
                    float d = d_fp16_to_f32(__ldg(&vp->d));
                    const uint16_t* qp = reinterpret_cast<const uint16_t*>(vp->qs);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        uint16_t p = __ldg(qp + u);
                        uint8_t b0 = (uint8_t)(p & 0xFFu), b1 = (uint8_t)(p >> 8);
                        dst[u    ] = d_pack_h2_fast(d * (float)((int)(b0 & 0x0F) - 8), d * (float)((int)(b1 & 0x0F) - 8));
                        dst[u + 8] = d_pack_h2_fast(d * (float)((int)(b0 >> 4)   - 8), d * (float)((int)(b1 >> 4)   - 8));
                    }
                } else {
                    const BlockQ8_0* vp = static_cast<const BlockQ8_0*>(vc) + slot * 8 + ld_blk;
                    float d = d_fp16_to_f32(__ldg(&vp->d));
                    const uint16_t* qp = reinterpret_cast<const uint16_t*>(vp->qs);
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        uint16_t p = __ldg(qp + u);
                        dst[u] = d_pack_h2_fast(d * (float)(int8_t)(p & 0xFFu), d * (float)(int8_t)(p >> 8));
                    }
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 16; ++u) dst[u] = 0u;
            }
        }
        __syncthreads();

        // 6. Rescale o_acc + accumulate O^T[256, 32] += V^T[256, 32] @ P^T[32, 32] with 2x register reuse per ldmatrix!
        #pragma unroll
        for (int qg = 0; qg < 2; ++qg) {
            int qr_base = (wm * 2 + qg) * 8;
            float al0 = sm_alpha[qr_base + ga], al1 = sm_alpha[qr_base + gb];
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                o_acc[qg][it][0] *= al0; o_acc[qg][it][2] *= al0;
                o_acc[qg][it][1] *= al1; o_acc[qg][it][3] *= al1;
            }
        }

        const int d_base = wn * 64;
        #pragma unroll
        for (int k0 = 0; k0 < 16; k0 += 8) {
            uint32_t b0_0 = sm_p[wm * 16 + groupID    ][k0 + tid4];
            uint32_t b1_0 = sm_p[wm * 16 + groupID    ][k0 + tid4 + 4];
            uint32_t b0_1 = sm_p[wm * 16 + groupID + 8][k0 + tid4];
            uint32_t b1_1 = sm_p[wm * 16 + groupID + 8][k0 + tid4 + 4];
            int t_ld = (k0 << 1) + ((lane & 16) >> 1) + (lane & 7);
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int c_ld = ((d_base + it * 16) >> 1) + ((lane & 8) >> 1);
                uint32_t smem_addr = __cvta_generic_to_shared(&sm_kv[t_ld][c_ld]);
                uint32_t a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(smem_addr)
                );
                d_mma_m16n8k16_f32_f16(
                    o_acc[0][it][0], o_acc[0][it][1], o_acc[0][it][2], o_acc[0][it][3],
                    a0, a1, a2, a3, b0_0, b1_0);
                d_mma_m16n8k16_f32_f16(
                    o_acc[1][it][0], o_acc[1][it][1], o_acc[1][it][2], o_acc[1][it][3],
                    a0, a1, a2, a3, b0_1, b1_1);
            }
        }
        __syncthreads();
    }

    // 7. Normalize by sm_l, apply sigmoid(gate), write out[m0+q_loc, hkv*8+g, d]
    const int d_base = wn * 64;
    const int ha = hkv * 8 + ga, hb = hkv * 8 + gb;
    #pragma unroll
    for (int qg = 0; qg < 2; ++qg) {
        int q_loc = wm * 2 + qg;
        if (q_loc < n_q) {
            int qr_base = q_loc * 8;
            float inv_la = (sm_l[qr_base + ga] > 0.0f) ? (1.0f / sm_l[qr_base + ga]) : 0.0f;
            float inv_lb = (sm_l[qr_base + gb] > 0.0f) ? (1.0f / sm_l[qr_base + gb]) : 0.0f;
            const float* gate_a = gate + ((size_t)(m0 + q_loc) * n_head + ha) * 256;
            const float* gate_b = gate + ((size_t)(m0 + q_loc) * n_head + hb) * 256;
            float* out_a = out + ((size_t)(m0 + q_loc) * n_head + ha) * 256;
            float* out_b = out + ((size_t)(m0 + q_loc) * n_head + hb) * 256;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int d0 = d_base + it * 16 + groupID;
                int d1 = d0 + 8;
                out_a[d0] = (o_acc[qg][it][0] * inv_la) * d_sigmoid(gate_a[d0]);
                out_b[d0] = (o_acc[qg][it][1] * inv_lb) * d_sigmoid(gate_b[d0]);
                out_a[d1] = (o_acc[qg][it][2] * inv_la) * d_sigmoid(gate_a[d1]);
                out_b[d1] = (o_acc[qg][it][3] * inv_lb) * d_sigmoid(gate_b[d1]);
            }
        }
    }
}

// ============================================================================
// TURBO #2: Single-Kernel Zero-Memory Chunkwise WY-Representation Gated DeltaNet
//   C = 32, D = 128, V_HALF = 64, 8 warps (256 threads), grid = (2, H_v)
//   Keeps exact FP32 state S[128, 64] in 32 regs/thread across all chunks!
//   Replaces 2,048 sequential token steps with 64 Tensor Core chunk steps (~12x faster)!
// ============================================================================
__global__ void deltanet_chunkwise_tc_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    uint16_t* __restrict__ state, float* __restrict__ out,
    int n_chunks, int H_k, int H_v) {
    const int half     = blockIdx.x; // 0 -> val cols 0..63, 1 -> val cols 64..127
    const int h_idx    = blockIdx.y;
    const int hk       = h_idx % H_k;
    const int col_base = half * 64;

    const int tid     = threadIdx.x; // 0..255
    const int wid     = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int groupID = lane >> 2;   // 0..7
    const int tid4    = lane & 3;    // 0..3

    // Warp tile layout for S[128, 64]: 4 warps in key (32 each) x 2 warps in val (32 each)
    const int wm = wid >> 1; // 0..3
    const int wn = wid & 1;  // 0..1

    // Shared memory (46.25 KB < 48 KB static limit! Reused cleanly across disjoint stages)
    __shared__ float sm_gam[32];
    __shared__ float sm_beta[32];
    __shared__ uint16_t sm_K[32][128];   // [32, 128] FP16 (8.0 KB)
    __shared__ uint16_t sm_WQ[32][128];  // [32, 128] FP16: W then Q (8.0 KB)
    __shared__ uint16_t sm_A[32][32];    // [32, 32] FP16: T^{-1} then causal A (2.0 KB)
    __shared__ uint16_t sm_Ut_h[64][36]; // [64, 32+4] FP16: U^T (4.5 KB, +4 pad avoids 8-way bank conflicts!)
    __shared__ union {
        struct {
            float L[32][32];             // [32, 32] FP32 (4.0 KB)
            float Tinv[32][32];          // [32, 32] FP32 (4.0 KB)
        } tri;
        float Ut[32][64];                // [32, 64] FP32: U_tilde (8.0 KB, after T^{-1} copied to sm_A!)
    } sm_aux;
    __shared__ union {
        uint16_t ST[64][128];            // [64, 128] FP16: S_half^T (16.0 KB)
        struct {
            uint16_t KT[128][36];        // [128, 32+4] FP16: (beta*e^g*K)^T or (K_scaled)^T (9.0 KB, bank-padded!)
            uint16_t VT[64][36];         // [64, 32+4] FP16: (beta*V)^T (4.5 KB, bank-padded!)
        } tr;
    } sm_big;

    // 1. Load persistent FP32 state S_half[128, 64] into 32 registers per thread!
    //    Global layout: state[(h_idx * 128 + col) * 128 + i]
    float s_reg[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        int ia = wm * 32 + im * 16 + groupID;
        int ib = ia + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int ca = col_base + wn * 32 + in * 8 + tid4 * 2;
            int cb = ca + 1;
            const uint16_t* pa = state + ((size_t)h_idx * 128 + ca) * 128;
            const uint16_t* pb = state + ((size_t)h_idx * 128 + cb) * 128;
            s_reg[im][in][0] = d_bf16_to_f32(pa[ia]);
            s_reg[im][in][1] = d_bf16_to_f32(pb[ia]);
            s_reg[im][in][2] = d_bf16_to_f32(pa[ib]);
            s_reg[im][in][3] = d_bf16_to_f32(pb[ib]);
        }
    }

    const float q_scale = rsqrtf(128.0f);

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int m0 = ch * 32;

        // 2. Parallel 32-lane warp load + 5-step warp inclusive scan of g -> sm_gam[0..31], sm_beta[0..31]!
        if (tid < 32) {
            float gv = __ldg(g    + (size_t)(m0 + tid) * H_v + h_idx);
            float bv = __ldg(beta + (size_t)(m0 + tid) * H_v + h_idx);
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float prev = __shfl_up_sync(0xFFFFFFFFu, gv, off);
                if (tid >= off) gv += prev;
            }
            sm_gam[tid]  = gv;
            sm_beta[tid] = bv;
        }
        // Cooperative load K[m0..m0+31, 0..127] -> sm_K[32][128] FP16
        for (int idx = tid; idx < 32 * 64; idx += 256) {
            int t = idx >> 6;
            int j = idx & 63;
            const float* kp = k + ((size_t)(m0 + t) * H_k + hk) * 128 + j * 2;
            uint32_t u = d_pack_h2(__ldg(kp), __ldg(kp + 1));
            reinterpret_cast<uint32_t*>(sm_K[t])[j] = u;
        }
        __syncthreads();

        // 3. Compute strictly lower-triangular L[t, s] = beta[t] * exp(gam[t] - gam[s]) * (k_t . k_s)
        //    8 warps cover 32x32 as 2 M-tiles (wm_t=wid>>2) x 4 N-tiles (wn_t=wid&3) -> 1 MMA tile/warp!
        {
            int wm_t = wid >> 2;
            int wn_t = wid & 3;
            int r0 = wm_t * 16;
            int c0 = wn_t * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 8) {
                const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(sm_K[r0 + groupID]);
                const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(sm_K[r0 + groupID + 8]);
                const uint32_t* br  = reinterpret_cast<const uint32_t*>(sm_K[c0 + groupID]);
                d_mma_m16n8k16_f32_f16(d0, d1, d2, d3,
                    ar0[k0 + tid4], ar1[k0 + tid4], ar0[k0 + tid4 + 4], ar1[k0 + tid4 + 4],
                    br[k0 + tid4], br[k0 + tid4 + 4]);
            }
            int ra = r0 + groupID, rb = ra + 8;
            int ca = c0 + tid4 * 2, cb = ca + 1;
            sm_aux.tri.L[ra][ca] = (ra > ca) ? (sm_beta[ra] * expf(sm_gam[ra] - sm_gam[ca]) * d0) : 0.0f;
            sm_aux.tri.L[ra][cb] = (ra > cb) ? (sm_beta[ra] * expf(sm_gam[ra] - sm_gam[cb]) * d1) : 0.0f;
            sm_aux.tri.L[rb][ca] = (rb > ca) ? (sm_beta[rb] * expf(sm_gam[rb] - sm_gam[ca]) * d2) : 0.0f;
            sm_aux.tri.L[rb][cb] = (rb > cb) ? (sm_beta[rb] * expf(sm_gam[rb] - sm_gam[cb]) * d3) : 0.0f;
        }
        // Simultaneously pack (beta*exp(gam)*K)^T -> sm_big.tr.KT[128][32] AND (beta*V)^T -> sm_big.tr.VT[64][32]!
        for (int idx = tid; idx < 32 * 128; idx += 256) {
            int t = idx >> 7;
            int i = idx & 127;
            float sc = sm_beta[t] * expf(sm_gam[t]);
            float kv = __half2float(*reinterpret_cast<const __half*>(&sm_K[t][i]));
            __half h = __float2half_rn(sc * kv);
            uint16_t u; memcpy(&u, &h, 2);
            sm_big.tr.KT[i][t] = u;
        }
        for (int idx = tid; idx < 32 * 64; idx += 256) {
            int t = idx >> 6;
            int c = idx & 63;
            float vv = __ldg(v + ((size_t)(m0 + t) * H_v + h_idx) * 128 + col_base + c);
            __half h = __float2half_rn(sm_beta[t] * vv);
            uint16_t u; memcpy(&u, &h, 2);
            sm_big.tr.VT[c][t] = u;
        }
        __syncthreads();

        // 4. Invert unit lower-triangular (I + L) -> T^{-1} (32 parallel threads, 1 column each, zero sync!)
        if (tid < 32) {
            int c = tid;
            for (int r = 0; r < c; ++r) {
                sm_aux.tri.Tinv[r][c] = 0.0f;
                sm_A[r][c] = 0u;
            }
            sm_aux.tri.Tinv[c][c] = 1.0f;
            __half h1 = __float2half_rn(1.0f);
            uint16_t u1; memcpy(&u1, &h1, 2);
            sm_A[c][c] = u1;
            for (int r = c + 1; r < 32; ++r) {
                float sum = 0.0f;
                for (int j = c; j < r; ++j) {
                    sum += sm_aux.tri.L[r][j] * sm_aux.tri.Tinv[j][c];
                }
                float val = -sum;
                sm_aux.tri.Tinv[r][c] = val;
                __half hv = __float2half_rn(val);
                uint16_t uv; memcpy(&uv, &hv, 2);
                sm_A[r][c] = uv;
            }
        }
        __syncthreads();

        // 5. Compute W[32, 128] = T^{-1}[32, 32] @ (beta*e^g*K)[32, 128] -> sm_WQ[32][128] FP16
        //    8 warps: 2 M-tiles (wm_t=wid>>2) x 4 N-blocks of 32 cols (wn_t=wid&3 -> 4 tiles/warp!)
        {
            int wm_t = wid >> 2;
            int wn_t = wid & 3;
            int r0 = wm_t * 16;
            const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(sm_A[r0 + groupID]);
            const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(sm_A[r0 + groupID + 8]);
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int c0 = wn_t * 32 + in * 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const uint32_t* br = reinterpret_cast<const uint32_t*>(sm_big.tr.KT[c0 + groupID]);
                    d_mma_m16n8k16_f32_f16(d0, d1, d2, d3,
                        ar0[k0 + tid4], ar1[k0 + tid4], ar0[k0 + tid4 + 4], ar1[k0 + tid4 + 4],
                        br[k0 + tid4], br[k0 + tid4 + 4]);
                }
                int ra = r0 + groupID, rb = ra + 8;
                int cp = (c0 >> 1) + tid4;
                reinterpret_cast<uint32_t*>(sm_WQ[ra])[cp] = d_pack_h2(d0, d1);
                reinterpret_cast<uint32_t*>(sm_WQ[rb])[cp] = d_pack_h2(d2, d3);
            }
        }
        // 6. Compute U_tilde[32, 64] = T^{-1}[32, 32] @ (beta*V)[32, 64] -> sm_Ut[32][64] FP32
        //    8 warps: 2 M-tiles x 4 N-blocks of 16 cols (2 tiles/warp!)
        {
            int wm_t = wid >> 2;
            int wn_t = wid & 3;
            int r0 = wm_t * 16;
            const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(sm_A[r0 + groupID]);
            const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(sm_A[r0 + groupID + 8]);
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                int c0 = wn_t * 16 + in * 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const uint32_t* br = reinterpret_cast<const uint32_t*>(sm_big.tr.VT[c0 + groupID]);
                    d_mma_m16n8k16_f32_f16(d0, d1, d2, d3,
                        ar0[k0 + tid4], ar1[k0 + tid4], ar0[k0 + tid4 + 4], ar1[k0 + tid4 + 4],
                        br[k0 + tid4], br[k0 + tid4 + 4]);
                }
                int ra = r0 + groupID, rb = ra + 8;
                int ca = c0 + tid4 * 2;
                sm_aux.Ut[ra][ca] = d0; sm_aux.Ut[ra][ca + 1] = d1;
                sm_aux.Ut[rb][ca] = d2; sm_aux.Ut[rb][ca + 1] = d3;
            }
        }
        __syncthreads();

        // 7. Store FP32 state s_reg -> sm_big.ST[64][128] FP16 for Tensor Core W@S and Q@S!
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            int ia = wm * 32 + im * 16 + groupID;
            int ib = ia + 8;
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int ca = wn * 32 + in * 8 + tid4 * 2;
                int cb = ca + 1;
                __half h0 = __float2half_rn(s_reg[im][in][0]);
                __half h1 = __float2half_rn(s_reg[im][in][1]);
                __half h2 = __float2half_rn(s_reg[im][in][2]);
                __half h3 = __float2half_rn(s_reg[im][in][3]);
                uint16_t u0, u1, u2, u3;
                memcpy(&u0, &h0, 2); memcpy(&u1, &h1, 2); memcpy(&u2, &h2, 2); memcpy(&u3, &h3, 2);
                sm_big.ST[ca][ia] = u0; sm_big.ST[cb][ia] = u1;
                sm_big.ST[ca][ib] = u2; sm_big.ST[cb][ib] = u3;
            }
        }
        __syncthreads();

        // 8. Compute U[32, 64] = U_tilde[32, 64] - W[32, 128] @ S[128, 64] -> store U^T into sm_aux.Ut_h[64][32] FP16!
        {
            int wm_t = wid >> 2;
            int wn_t = wid & 3;
            int r0 = wm_t * 16;
            const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(sm_WQ[r0 + groupID]);
            const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(sm_WQ[r0 + groupID + 8]);
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                int c0 = wn_t * 16 + in * 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int k0 = 0; k0 < 64; k0 += 8) {
                    const uint32_t* br = reinterpret_cast<const uint32_t*>(sm_big.ST[c0 + groupID]);
                    d_mma_m16n8k16_f32_f16(d0, d1, d2, d3,
                        ar0[k0 + tid4], ar1[k0 + tid4], ar0[k0 + tid4 + 4], ar1[k0 + tid4 + 4],
                        br[k0 + tid4], br[k0 + tid4 + 4]);
                }
                int ra = r0 + groupID, rb = ra + 8;
                int ca = c0 + tid4 * 2, cb = ca + 1;
                __half h0 = __float2half_rn(sm_aux.Ut[ra][ca] - d0);
                __half h1 = __float2half_rn(sm_aux.Ut[ra][cb] - d1);
                __half h2 = __float2half_rn(sm_aux.Ut[rb][ca] - d2);
                __half h3 = __float2half_rn(sm_aux.Ut[rb][cb] - d3);
                uint16_t u0, u1, u2, u3;
                memcpy(&u0, &h0, 2); memcpy(&u1, &h1, 2); memcpy(&u2, &h2, 2); memcpy(&u3, &h3, 2);
                sm_Ut_h[ca][ra] = u0; sm_Ut_h[cb][ra] = u1;
                sm_Ut_h[ca][rb] = u2; sm_Ut_h[cb][rb] = u3;
            }
        }
        __syncthreads();

        // 9. Load Q[m0..m0+31, 0..127] -> sm_WQ[32][128] FP16 (reusing dead W buffer!)
        for (int idx = tid; idx < 32 * 64; idx += 256) {
            int t = idx >> 6;
            int j = idx & 63;
            const float* qp = q + ((size_t)(m0 + t) * H_k + hk) * 128 + j * 2;
            reinterpret_cast<uint32_t*>(sm_WQ[t])[j] = d_pack_h2(__ldg(qp), __ldg(qp + 1));
        }
        __syncthreads();

        // 10. Compute causal A[t, s] = (t >= s) ? exp(gam[t] - gam[s]) * (q_t . k_s) : 0 -> sm_A[32][32] FP16!
        {
            int wm_t = wid >> 2;
            int wn_t = wid & 3;
            int r0 = wm_t * 16;
            int c0 = wn_t * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 8) {
                const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(sm_WQ[r0 + groupID]);
                const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(sm_WQ[r0 + groupID + 8]);
                const uint32_t* br  = reinterpret_cast<const uint32_t*>(sm_K[c0 + groupID]);
                d_mma_m16n8k16_f32_f16(d0, d1, d2, d3,
                    ar0[k0 + tid4], ar1[k0 + tid4], ar0[k0 + tid4 + 4], ar1[k0 + tid4 + 4],
                    br[k0 + tid4], br[k0 + tid4 + 4]);
            }
            int ra = r0 + groupID, rb = ra + 8;
            int ca = c0 + tid4 * 2, cb = ca + 1;
            float a0 = (ra >= ca) ? (expf(sm_gam[ra] - sm_gam[ca]) * d0) : 0.0f;
            float a1 = (ra >= cb) ? (expf(sm_gam[ra] - sm_gam[cb]) * d1) : 0.0f;
            float a2 = (rb >= ca) ? (expf(sm_gam[rb] - sm_gam[ca]) * d2) : 0.0f;
            float a3 = (rb >= cb) ? (expf(sm_gam[rb] - sm_gam[cb]) * d3) : 0.0f;
            int cp = (c0 >> 1) + tid4;
            reinterpret_cast<uint32_t*>(sm_A[ra])[cp] = d_pack_h2(a0, a1);
            reinterpret_cast<uint32_t*>(sm_A[rb])[cp] = d_pack_h2(a2, a3);
        }
        __syncthreads();

        // 11. Compute O[32, 64] = (exp(gam) * (Q @ S) + A @ U) * q_scale -> write global out!
        {
            int wm_t = wid >> 2;
            int wn_t = wid & 3;
            int r0 = wm_t * 16;
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(sm_WQ[r0 + groupID]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(sm_WQ[r0 + groupID + 8]);
            const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(sm_A[r0 + groupID]);
            const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(sm_A[r0 + groupID + 8]);
            int ra = r0 + groupID, rb = ra + 8;
            float ea = expf(sm_gam[ra]), eb = expf(sm_gam[rb]);
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                int c0 = wn_t * 16 + in * 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int k0 = 0; k0 < 64; k0 += 8) {
                    const uint32_t* sr = reinterpret_cast<const uint32_t*>(sm_big.ST[c0 + groupID]);
                    d_mma_m16n8k16_f32_f16(d0, d1, d2, d3,
                        qr0[k0 + tid4], qr1[k0 + tid4], qr0[k0 + tid4 + 4], qr1[k0 + tid4 + 4],
                        sr[k0 + tid4], sr[k0 + tid4 + 4]);
                }
                d0 *= ea; d1 *= ea; d2 *= eb; d3 *= eb;
                #pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const uint32_t* ur = reinterpret_cast<const uint32_t*>(sm_Ut_h[c0 + groupID]);
                    d_mma_m16n8k16_f32_f16(d0, d1, d2, d3,
                        ar0[k0 + tid4], ar1[k0 + tid4], ar0[k0 + tid4 + 4], ar1[k0 + tid4 + 4],
                        ur[k0 + tid4], ur[k0 + tid4 + 4]);
                }
                int ca = col_base + c0 + tid4 * 2;
                out[((size_t)(m0 + ra) * H_v + h_idx) * 128 + ca    ] = d0 * q_scale;
                out[((size_t)(m0 + ra) * H_v + h_idx) * 128 + ca + 1] = d1 * q_scale;
                out[((size_t)(m0 + rb) * H_v + h_idx) * 128 + ca    ] = d2 * q_scale;
                out[((size_t)(m0 + rb) * H_v + h_idx) * 128 + ca + 1] = d3 * q_scale;
            }
        }
        __syncthreads();

        // 12. Update FP32 state S_half <- exp(gam[31]) * S_half + K_scaled^T[128, 32] @ U[32, 64]
        //     Pack K_scaled^T -> sm_big.tr.KT[128][32] FP16 (sm_big.ST is now dead; sm_aux.Ut_h has U^T!)
        float g_end = sm_gam[31];
        for (int idx = tid; idx < 32 * 128; idx += 256) {
            int t = idx >> 7;
            int i = idx & 127;
            float sc = expf(g_end - sm_gam[t]);
            float kv = __half2float(*reinterpret_cast<const __half*>(&sm_K[t][i]));
            __half h = __float2half_rn(sc * kv);
            uint16_t u; memcpy(&u, &h, 2);
            sm_big.tr.KT[i][t] = u;
        }
        __syncthreads();

        float decay_end = expf(g_end);
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                s_reg[im][in][0] *= decay_end;
                s_reg[im][in][1] *= decay_end;
                s_reg[im][in][2] *= decay_end;
                s_reg[im][in][3] *= decay_end;
            }
        }
        #pragma unroll
        for (int k0 = 0; k0 < 16; k0 += 8) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int ir = wm * 32 + im * 16 + groupID;
                const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(sm_big.tr.KT[ir]);
                const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(sm_big.tr.KT[ir + 8]);
                a0[im] = kr0[k0 + tid4];     a1[im] = kr1[k0 + tid4];
                a2[im] = kr0[k0 + tid4 + 4]; a3[im] = kr1[k0 + tid4 + 4];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int cr = wn * 32 + in * 8 + groupID;
                const uint32_t* ur = reinterpret_cast<const uint32_t*>(sm_Ut_h[cr]);
                uint32_t b0 = ur[k0 + tid4], b1 = ur[k0 + tid4 + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    d_mma_m16n8k16_f32_f16(
                        s_reg[im][in][0], s_reg[im][in][1], s_reg[im][in][2], s_reg[im][in][3],
                        a0[im], a1[im], a2[im], a3[im], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // 13. Store updated FP32 state back to global memory
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        int ia = wm * 32 + im * 16 + groupID;
        int ib = ia + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int ca = col_base + wn * 32 + in * 8 + tid4 * 2;
            int cb = ca + 1;
            uint16_t* pa = state + ((size_t)h_idx * 128 + ca) * 128;
            uint16_t* pb = state + ((size_t)h_idx * 128 + cb) * 128;
            pa[ia] = d_f32_to_bf16(s_reg[im][in][0]);
            pb[ia] = d_f32_to_bf16(s_reg[im][in][1]);
            pa[ib] = d_f32_to_bf16(s_reg[im][in][2]);
            pb[ib] = d_f32_to_bf16(s_reg[im][in][3]);
        }
    }
}

template <bool ACCUM>
void dispatch_linear(const void* W, DType dt, const float* X, float* Y,
                     int M, int N, int K, float scale, cudaStream_t s,
                     const DevQ8_1* pre_xq = nullptr) {
    // Blackwell sm_120a Full-Rate 133.9 TOPS INT8 Tensor Core GEMM (4.0x GeForce FP16!) + FP16 TC for NVFP4/F16/BF16/F32!
    if (M >= 16 && N >= 32 && (K & 31) == 0) {
        auto quant_x = [&]() -> const DevQ8_1* {
            if (pre_xq) return pre_xq;
            int n_q8_blks = M * (K >> 5);
            DevQ8_1* tmp_xq = get_q8_1_buf((size_t)n_q8_blks);
            quantize_q8_1_kernel<<<(n_q8_blks + 3) / 4, 128, 0, s>>>(X, tmp_xq, n_q8_blks);
            return tmp_xq;
        };
        auto launch_tc = [&]<int BM_T>() -> bool {
            dim3 tc_grid((N + 63) / 64, (M + BM_T - 1) / BM_T);
            int threads = (BM_T == 128) ? 256 : 128;
            switch (dt) {
                case DType::Q8_0: {
                    const DevQ8_1* xq = quant_x();
                    linear_tc_int8_gemm_kernel<DType::Q8_0, ACCUM, BM_T><<<tc_grid, threads, 0, s>>>(W, xq, Y, M, N, K, scale);
                    return true;
                }
                case DType::Q5_K:
                    if ((K & 255) == 0) {
                        const DevQ8_1* xq = quant_x();
                        linear_tc_int8_gemm_kernel<DType::Q5_K, ACCUM, BM_T><<<tc_grid, threads, 0, s>>>(W, xq, Y, M, N, K, scale);
                        return true;
                    }
                    return false;
                case DType::Q4_K:
                    if ((K & 255) == 0) {
                        const DevQ8_1* xq = quant_x();
                        linear_tc_int8_gemm_kernel<DType::Q4_K, ACCUM, BM_T><<<tc_grid, threads, 0, s>>>(W, xq, Y, M, N, K, scale);
                        return true;
                    }
                    return false;
                case DType::IQ4_XS:
                    if ((K & 255) == 0) {
                        const DevQ8_1* xq = quant_x();
                        linear_tc_int8_gemm_kernel<DType::IQ4_XS, ACCUM, BM_T><<<tc_grid, threads, 0, s>>>(W, xq, Y, M, N, K, scale);
                        return true;
                    }
                    return false;
                case DType::Q6_K:
                    if ((K & 255) == 0) {
                        const DevQ8_1* xq = quant_x();
                        linear_tc_int8_gemm_kernel<DType::Q6_K, ACCUM, BM_T><<<tc_grid, threads, 0, s>>>(W, xq, Y, M, N, K, scale);
                        return true;
                    }
                    return false;
                case DType::NVFP4:
                    if ((K & 255) == 0) {
                        linear_tc_fp16_gemm_kernel<DType::NVFP4, ACCUM, BM_T><<<tc_grid, threads, 0, s>>>(W, X, Y, M, N, K, scale);
                        return true;
                    }
                    return false;
                case DType::F32:
                    linear_tc_fp16_gemm_kernel<DType::F32, ACCUM, BM_T><<<tc_grid, threads, 0, s>>>(W, X, Y, M, N, K, scale);
                    return true;
                case DType::F16:
                    linear_tc_fp16_gemm_kernel<DType::F16, ACCUM, BM_T><<<tc_grid, threads, 0, s>>>(W, X, Y, M, N, K, scale);
                    return true;
                case DType::BF16:
                    linear_tc_fp16_gemm_kernel<DType::BF16, ACCUM, BM_T><<<tc_grid, threads, 0, s>>>(W, X, Y, M, N, K, scale);
                    return true;
                default:
                    return false;
            }
        };
        if (M >= 128 ? launch_tc.template operator()<128>() : launch_tc.template operator()<64>()) return;
    }

    int threads = WARPS_PER_BLK * 32;
    if (dt == DType::F32 || dt == DType::F16 || dt == DType::BF16 || dt == DType::NVFP4) {
        auto launch_w16 = [&]<int TBM>() {
            int gy = (M + TBM - 1) / TBM;
            dim3 grid((N + WARPS_PER_BLK - 1) / WARPS_PER_BLK, gy);
            dim3 g4(N, gy);
            const bool split_k = (N <= 512 && K >= 1024);
            if (dt == DType::NVFP4) {
                if (M >= 2 && M <= 15 && gpu_dec_tc_nvfp4_dispatch<ACCUM>(W, X, Y, M, N, K, scale, s)) {
                    return;
                }
                if (split_k) {
                    linear_nvfp4_splitk_tile_kernel<ACCUM, TBM, 4><<<g4, threads, 0, s>>>((const BlockNVFP4*)W, X, Y, M, N, K, scale);
                } else {
                    dim3 g2((N + WARPS_PER_BLK * 2 - 1) / (WARPS_PER_BLK * 2), gy);
                    linear_nvfp4_2row_tile_kernel<ACCUM, TBM><<<g2, threads, 0, s>>>((const BlockNVFP4*)W, X, Y, M, N, K, scale);
                }
            } else if (dt == DType::F32) {
                if (split_k) linear_f32_tile_kernel<ACCUM, TBM, 4><<<g4, threads, 0, s>>>((const float*)W, X, Y, M, N, K, scale);
                else         linear_f32_tile_kernel<ACCUM, TBM, 1><<<grid, threads, 0, s>>>((const float*)W, X, Y, M, N, K, scale);
            } else if (dt == DType::F16) {
                if (split_k) linear_f16_bf16_tile_kernel<ACCUM, false, TBM, 4><<<g4, threads, 0, s>>>((const uint16_t*)W, X, Y, M, N, K, scale);
                else         linear_f16_bf16_tile_kernel<ACCUM, false, TBM, 1><<<grid, threads, 0, s>>>((const uint16_t*)W, X, Y, M, N, K, scale);
            } else {
                if (split_k) linear_f16_bf16_tile_kernel<ACCUM, true, TBM, 4><<<g4, threads, 0, s>>>((const uint16_t*)W, X, Y, M, N, K, scale);
                else         linear_f16_bf16_tile_kernel<ACCUM, true, TBM, 1><<<grid, threads, 0, s>>>((const uint16_t*)W, X, Y, M, N, K, scale);
            }
        };
        if      (M == 1) launch_w16.template operator()<1>();
        else if (M == 2) launch_w16.template operator()<2>();
        else if (M == 3) launch_w16.template operator()<3>();
        else if (M == 4) launch_w16.template operator()<4>();
        else if (M == 5) launch_w16.template operator()<5>();
        else             launch_w16.template operator()<8>();
        return;
    }

    // Reuse producer-quantized DevQ8_1 slot if provided -> ZERO quantize_q8_1 launch!
    const DevQ8_1* xq = pre_xq;
    if (!xq) {
        int n_q8_blks = M * (K >> 5);
        DevQ8_1* tmp_xq = get_q8_1_buf((size_t)n_q8_blks);
        quantize_q8_1_kernel<<<(n_q8_blks + 3) / 4, 128, 0, s>>>(X, tmp_xq, n_q8_blks);
        xq = tmp_xq;
    }

    // Stage 3.3: Blackwell INT8 Tensor Core decode linear (M = 2..15, N >= 512) for Q6_K / Q5_K / Q8_0!
    if (M >= 2 && M <= 15 && gpu_dec_tc_linear_dispatch<ACCUM>(W, dt, xq, Y, M, N, K, scale, s)) {
        return;
    }

    // Optimized Q6_K DP4A dispatch for BOTH M == 1 and M >= 2:
    //   - Split-K WARPS_PER_ROW=4 when nb>=4 && ((N<=1024 && K>=1024) || (N<=2048 && K>=4096)):
    //     covers hc_*_down_inject (260x8192), attn_k/v (512x2048), ple_key/val (256x2048), ssm_out/attn_output (2048x4096).
    //     Uses 2-row/CTA for N>128 (halves X loads & barriers while saturating 26 SMs) and 1-row/CTA for N<=128.
    //   - 2-row 1-warp (hoisted X, 0 SMEM/barrier) for wide-N / small-K shapes (attn_q 8192x2048, ffn_down_shexp 2048x512, hc_up 8192x256).
    if (dt == DType::Q6_K) {
        auto launch_q6k = [&]<int TBM>() {
            int gy = (M + TBM - 1) / TBM;
            int nb = K >> 8;
            const bool use_splitk = (nb >= 4 && ((N <= 1024 && K >= 1024) || (N <= 2048 && K >= 4096)));
            if (use_splitk) {
                if (N <= 128) {
                    dim3 g4(N, gy);
                    linear_q6_k_dp4a_splitk_tile_kernel<ACCUM, TBM, 4, 1><<<g4, threads, 0, s>>>((const BlockQ6_K*)W, xq, Y, M, N, K, scale);
                } else {
                    dim3 g4_2r((N + 1) / 2, gy);
                    linear_q6_k_dp4a_splitk_tile_kernel<ACCUM, TBM, 4, 2><<<g4_2r, threads, 0, s>>>((const BlockQ6_K*)W, xq, Y, M, N, K, scale);
                }
            } else {
                dim3 g2((N + WARPS_PER_BLK * 2 - 1) / (WARPS_PER_BLK * 2), gy);
                linear_q6_k_dp4a_2row_tile_kernel<ACCUM, TBM><<<g2, threads, 0, s>>>((const BlockQ6_K*)W, xq, Y, M, N, K, scale);
            }
        };
        if      (M == 1) launch_q6k.template operator()<1>();
        else if (M == 2) launch_q6k.template operator()<2>();
        else if (M == 3) launch_q6k.template operator()<3>();
        else if (M == 4) launch_q6k.template operator()<4>();
        else if (M == 5) launch_q6k.template operator()<5>();
        else             launch_q6k.template operator()<8>();
        return;
    }

    // Optimized Q5_K DP4A dispatch for BOTH M == 1 and M >= 2:
    //   - Chain-4 2-row 16B-aligned kernel hits 93-97% GDDR7 BW on wqkv_z (12288x2048, M=1..5)!
    //   - Split-K WARPS_PER_ROW=4 for skinny large-K Q5_K (nb >= 16, e.g. 260x8192, 2048x4096).
    //   - 4B-aligned 32-lane hoisted-X fallback for small K (nb < 4) or non-16B-aligned W.
    if (dt == DType::Q5_K) {
        auto launch_q5k = [&]<int TBM>() {
            int gy = (M + TBM - 1) / TBM;
            int nb = K >> 8;
            const bool aligned16 = (((uintptr_t)W & 15u) == 0u);
            if (aligned16 && nb >= 16 && (N <= 1024 || (N <= 2048 && K >= 4096))) {
                dim3 g4_2r((N + 1) / 2, gy);
                linear_q5_k_dp4a_splitk_tile_kernel<ACCUM, TBM><<<g4_2r, threads, 0, s>>>((const BlockQ5_K*)W, xq, Y, M, N, K, scale);
            } else if (aligned16 && nb >= 4) {
                dim3 g2((N + WARPS_PER_BLK * 2 - 1) / (WARPS_PER_BLK * 2), gy);
                linear_q5_k_dp4a_tile_kernel<ACCUM, TBM><<<g2, threads, 0, s>>>((const BlockQ5_K*)W, xq, Y, M, N, K, scale);
            } else if constexpr (TBM == 1) {
                dim3 g2((N + WARPS_PER_BLK * 2 - 1) / (WARPS_PER_BLK * 2), M);
                linear_q5_k_dp4a_kernel<ACCUM><<<g2, threads, 0, s>>>((const BlockQ5_K*)W, xq, Y, N, K, scale);
            } else {
                dim3 g2((N + WARPS_PER_BLK * 2 - 1) / (WARPS_PER_BLK * 2), gy);
                linear_q5_k_dp4a_smallk_tile_kernel<ACCUM, TBM><<<g2, threads, 0, s>>>((const BlockQ5_K*)W, xq, Y, M, N, K, scale);
            }
        };
        if      (M == 1) launch_q5k.template operator()<1>();
        else if (M == 2) launch_q5k.template operator()<2>();
        else if (M == 3) launch_q5k.template operator()<3>();
        else if (M == 4) launch_q5k.template operator()<4>();
        else if (M == 5) launch_q5k.template operator()<5>();
        else             launch_q5k.template operator()<8>();
        return;
    }

    if (M >= 2) {
        auto launch_tiled = [&]<int TBM>() {
            dim3 tgrid((N + WARPS_PER_BLK - 1) / WARPS_PER_BLK, (M + TBM - 1) / TBM);
            switch (dt) {
                case DType::Q8_0:
                    if ((N <= 128 && K >= 2048) || (N <= 1024 && K >= 4096)) {
                        dim3 g4(N, (M + TBM - 1) / TBM);
                        linear_q8_0_dp4a_tile_kernel<ACCUM, TBM, 4><<<g4, threads, 0, s>>>((const BlockQ8_0*)W, xq, Y, M, N, K, scale);
                    } else {
                        linear_q8_0_dp4a_tile_kernel<ACCUM, TBM, 1><<<tgrid, threads, 0, s>>>((const BlockQ8_0*)W, xq, Y, M, N, K, scale);
                    }
                    return true;
                case DType::Q4_K:
                    linear_q4_k_dp4a_tile_kernel<ACCUM, TBM><<<tgrid, threads, 0, s>>>((const BlockQ4_K*)W, xq, Y, M, N, K, scale);
                    return true;
                default: return false;
            }
        };
        if (M == 2 && launch_tiled.template operator()<2>()) return;
        if (M == 3 && launch_tiled.template operator()<3>()) return;
        if (M == 4 && launch_tiled.template operator()<4>()) return;
        if (M == 5 && launch_tiled.template operator()<5>()) return;
        if (M > 5  && launch_tiled.template operator()<8>()) return;
    }

    switch (dt) {
        case DType::Q8_0:
            // Use 4 warps/row when N <= 128 && K >= 2048 or N <= 1024 && K >= 4096 (avoids 256-CTA launch flood on N=256, K=2048!)
            if ((N <= 128 && K >= 2048) || (N <= 1024 && K >= 4096)) {
                dim3 grid(N, M);
                linear_q8_0_dp4a_kernel<ACCUM, 4><<<grid, threads, 0, s>>>((const BlockQ8_0*)W, xq, Y, N, K, scale);
            } else {
                dim3 grid((N + WARPS_PER_BLK - 1) / WARPS_PER_BLK, M);
                linear_q8_0_dp4a_kernel<ACCUM, 1><<<grid, threads, 0, s>>>((const BlockQ8_0*)W, xq, Y, N, K, scale);
            }
            break;
        case DType::Q4_K: {
            dim3 grid((N + WARPS_PER_BLK - 1) / WARPS_PER_BLK, M);
            linear_q4_k_dp4a_kernel<ACCUM><<<grid, threads, 0, s>>>((const BlockQ4_K*)W, xq, Y, N, K, scale);
            break;
        }
        case DType::IQ4_XS: {
            dim3 grid((N + WARPS_PER_BLK - 1) / WARPS_PER_BLK, M);
            linear_iq4_xs_dp4a_kernel<ACCUM><<<grid, threads, 0, s>>>((const BlockIQ4_XS*)W, xq, Y, N, K, scale);
            break;
        }
        default:
            fprintf(stderr, "gpu_linear: unsupported dtype %u\n", (uint32_t)dt);
            abort();
    }
}

// ============================================================================
// M2-C Fused Zero-Copy Mapped Mailbox + Shared Expert + Multi-Hot-Expert Kernels
// ============================================================================

// Fused Zero-Shuffle Multi-Token Q8_0 Shared Expert: reads W_gate & W_up ONCE for BM=1..4 tokens!
template <int BM>
__global__ void shexp_gate_up_silu_q8_0_kernel(
    const BlockQ8_0* __restrict__ Wg, const BlockQ8_0* __restrict__ Wu,
    const DevQ8_1* __restrict__ X, float* __restrict__ inter_out, int N, int K) {
    constexpr int WARPS_PER_ROW = 4;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x;
    int m0      = blockIdx.y * BM;
    if (row >= N) return;

    int nb = K >> 5;
    const BlockQ8_0* wg_row = Wg + (size_t)row * nb;
    const BlockQ8_0* wu_row = Wu + (size_t)row * nb;

    int blk_in_warp = lane >> 3;
    int word_in_blk = lane & 7;
    float acc_g[BM], acc_u[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    for (int b = warp_id * 4 + blk_in_warp; b < nb; b += WARPS_PER_ROW * 4) {
        const BlockQ8_0* wgb = wg_row + b;
        const uint16_t* gp16 = reinterpret_cast<const uint16_t*>(wgb->qs + word_in_blk * 4);
        int wg4 = (int)((uint32_t)__ldg(gp16) | ((uint32_t)__ldg(gp16 + 1) << 16));
        float wgd = d_fp16_to_f32(__ldg(&wgb->d));

        const BlockQ8_0* wub = wu_row + b;
        const uint16_t* up16 = reinterpret_cast<const uint16_t*>(wub->qs + word_in_blk * 4);
        int wu4 = (int)((uint32_t)__ldg(up16) | ((uint32_t)__ldg(up16 + 1) << 16));
        float wud = d_fp16_to_f32(__ldg(&wub->d));

        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            const DevQ8_1* xb = X + (size_t)(m0 + t) * nb + b;
            int x4 = *reinterpret_cast<const int*>(xb->qs + word_in_blk * 4);
            float xd = xb->d;
            acc_g[t] += (wgd * xd) * (float)__dp4a(wg4, x4, 0);
            acc_u[t] += (wud * xd) * (float)__dp4a(wu4, x4, 0);
        }
    }

    __shared__ float sg[4][BM], su[4][BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        float g = warp_sum(acc_g[t]);
        float u = warp_sum(acc_u[t]);
        if (lane == 0) { sg[warp_id][t] = g; su[warp_id][t] = u; }
    }
    __syncthreads();
    if (warp_id == 0 && lane < BM) {
        float g = sg[0][lane] + sg[1][lane] + sg[2][lane] + sg[3][lane];
        float u = su[0][lane] + su[1][lane] + su[2][lane] + su[3][lane];
        inter_out[(size_t)(m0 + lane) * N + row] = d_silu(g) * u;
    }
}

// Fused Multi-Token NVFP4 W4A16 Shared Expert (WARPS_PER_ROW=4 -> 512 CTAs saturate 26 SMs, reads X ONCE!)
template <int BM>
__global__ void __launch_bounds__(128)
shexp_gate_up_silu_nvfp4_kernel(
    const BlockNVFP4* __restrict__ Wg, const BlockNVFP4* __restrict__ Wu,
    const float* __restrict__ X, float* __restrict__ inter_out, int N, int K) {
    constexpr int WARPS_PER_ROW = 4;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x;
    int m0      = blockIdx.y * BM;
    if (row >= N) return;

    int nb = K >> 8;
    const BlockNVFP4* wg_row = Wg + (size_t)row * nb;
    const BlockNVFP4* wu_row = Wu + (size_t)row * nb;

    float acc_g[BM], acc_u[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    for (int b = warp_id; b < nb; b += WARPS_PER_ROW) {
        float scg, g0, g1, g2, g3, g4, g5, g6, g7;
        d_unpack_nvfp4_lane8(wg_row + b, lane, scg, g0, g1, g2, g3, g4, g5, g6, g7);
        float scu, u0, u1, u2, u3, u4, u5, u6, u7;
        d_unpack_nvfp4_lane8(wu_row + b, lane, scu, u0, u1, u2, u3, u4, u5, u6, u7);

        #pragma unroll
        for (int t = 0; t < BM; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)(m0 + t) * K + b * 256 + lane * 8);
            float4 xv0 = __ldg(xp + 0);
            float4 xv1 = __ldg(xp + 1);
            acc_g[t] += scg * ((g0 * xv0.x + g1 * xv0.y + g2 * xv0.z + g3 * xv0.w) +
                               (g4 * xv1.x + g5 * xv1.y + g6 * xv1.z + g7 * xv1.w));
            acc_u[t] += scu * ((u0 * xv0.x + u1 * xv0.y + u2 * xv0.z + u3 * xv0.w) +
                               (u4 * xv1.x + u5 * xv1.y + u6 * xv1.z + u7 * xv1.w));
        }
    }

    __shared__ float sg[4][BM], su[4][BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        float g = warp_sum(acc_g[t]);
        float u = warp_sum(acc_u[t]);
        if (lane == 0) { sg[warp_id][t] = g; su[warp_id][t] = u; }
    }
    __syncthreads();
    if (warp_id == 0 && lane < BM) {
        float g = sg[0][lane] + sg[1][lane] + sg[2][lane] + sg[3][lane];
        float u = su[0][lane] + su[1][lane] + su[2][lane] + su[3][lane];
        inter_out[(size_t)(m0 + lane) * N + row] = d_silu(g) * u;
    }
}

// Fused Multi-Token Q6_K DP4A Shared Expert (WARPS_PER_ROW=4 -> 512 CTAs saturate 26 SMs; reads X ONCE across Wg & Wu!)
template <int BM>
__global__ void __launch_bounds__(128)
shexp_gate_up_silu_q6_k_kernel(
    const BlockQ6_K* __restrict__ Wg, const BlockQ6_K* __restrict__ Wu,
    const DevQ8_1* __restrict__ X, float* __restrict__ inter_out, int N, int K) {
    constexpr int WARPS_PER_ROW = 4;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x;
    int m0      = blockIdx.y * BM;
    if (row >= N) return;

    int nb = K >> 8;
    const BlockQ6_K* wg_row = Wg + (size_t)row * nb;
    const BlockQ6_K* wu_row = Wu + (size_t)row * nb;

    int half = lane >> 4;
    int pair = (lane >> 3) & 1;
    int w4i  = lane & 7;
    int is   = w4i >> 2;
    uint32_t sh_a = (pair == 0) ? 4u : 2u;
    uint32_t sh_b = (pair == 0) ? 0u : 2u;
    int ql_off   = lane * 4;
    int qh_off   = half * 32 + w4i * 4;
    int sb_a     = half * 4 + pair;
    int sc_a_idx = half * 8 + is + pair * 2;
    int sc_b_idx = sc_a_idx + 4;

    float acc_g[BM], acc_u[BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    const size_t x_row_stride = (size_t)nb * 8;
    const DevQ8_1* x_base = X + (size_t)m0 * x_row_stride + sb_a;

    auto run_loop = [&]<int AMODE>() {
        #pragma unroll 1
        for (int b = warp_id; b < nb; b += WARPS_PER_ROW) {
            int qa_g, qb_g, qa_u, qb_u;
            float d_sca_g, d_scb_g, d_sca_u, d_scb_u;
            d_load_q6_k_lane<AMODE>(wg_row + b, ql_off, qh_off, sh_a, sh_b, sc_a_idx, sc_b_idx, qa_g, qb_g, d_sca_g, d_scb_g);
            d_load_q6_k_lane<AMODE>(wu_row + b, ql_off, qh_off, sh_a, sh_b, sc_a_idx, sc_b_idx, qa_u, qb_u, d_sca_u, d_scb_u);

            const DevQ8_1* xa_b = x_base + (size_t)b * 8;
            #pragma unroll
            for (int t = 0; t < BM; ++t) {
                const DevQ8_1* xa = xa_b + (size_t)t * x_row_stride;
                const DevQ8_1* xb = xa + 2;
                int xa4 = __ldg(reinterpret_cast<const int*>(xa->qs + w4i * 4));
                int xb4 = __ldg(reinterpret_cast<const int*>(xb->qs + w4i * 4));
                float d_xa = __ldg(&xa->d);
                float d_xb = __ldg(&xb->d);
                acc_g[t] = fmaf(d_sca_g * d_xa, (float)__dp4a(qa_g, xa4, 0), acc_g[t]);
                acc_g[t] = fmaf(d_scb_g * d_xb, (float)__dp4a(qb_g, xb4, 0), acc_g[t]);
                acc_u[t] = fmaf(d_sca_u * d_xa, (float)__dp4a(qa_u, xa4, 0), acc_u[t]);
                acc_u[t] = fmaf(d_scb_u * d_xb, (float)__dp4a(qb_u, xb4, 0), acc_u[t]);
            }
        }
    };

    uintptr_t ag = (uintptr_t)(wg_row + warp_id) & 3u;
    uintptr_t au = (uintptr_t)(wu_row + warp_id) & 3u;
    if (ag == 0u && au == 0u)      run_loop.template operator()<1>();
    else if (ag != 0u && au != 0u) run_loop.template operator()<2>();
    else                           run_loop.template operator()<0>();

    __shared__ float sg[4][BM], su[4][BM];
    #pragma unroll
    for (int t = 0; t < BM; ++t) {
        float g = warp_sum(acc_g[t]);
        float u = warp_sum(acc_u[t]);
        if (lane == 0) { sg[warp_id][t] = g; su[warp_id][t] = u; }
    }
    __syncthreads();
    if (warp_id == 0 && lane < BM) {
        float g = sg[0][lane] + sg[1][lane] + sg[2][lane] + sg[3][lane];
        float u = su[0][lane] + su[1][lane] + su[2][lane] + su[3][lane];
        inter_out[(size_t)(m0 + lane) * N + row] = d_silu(g) * u;
    }
}

// Parallel Warp-Per-Token Softmax + Top-K Helper (handles n_exp <= 256 in ~1.5 us for ALL M tokens in parallel!)
__device__ __forceinline__ void warp_softmax_topk8(
    const float* __restrict__ logits_row, int n_exp, int top_k, int lane,
    int32_t* __restrict__ out_ids, float* __restrict__ out_w) {
    float v[8];
    float mx = -FLT_MAX;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = j * 32 + lane;
        float val = (idx < n_exp) ? __ldg(logits_row + idx) : -FLT_MAX;
        v[j] = val;
        mx = fmaxf(mx, val);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = j * 32 + lane;
        float e = (idx < n_exp) ? expf(v[j] - mx) : 0.0f;
        v[j] = e;
        sum += e;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_sum;

    int32_t ids[8];
    float   wts[8];
    float   wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bp = -1.0f;
        int   bi = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (v[j] > bp) { bp = v[j]; bi = j * 32 + lane; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (op > bp || (op == bp && oi < bi)) { bp = op; bi = oi; }
        }
        if ((bi & 31) == lane) {
            int jj = bi >> 5;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j == jj) v[j] = -2.0f;
        }
        if (lane == 0) {
            ids[k] = bi;
            wts[k] = bp;
            wsum += bp;
        }
    }
    if (lane == 0) {
        float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            out_ids[k] = ids[k];
            out_w[k]   = wts[k] * inv;
        }
    }
}

// Fused Router Top-8 + VRAM Residency Dispatch + Zero-Copy Mapped Mailbox Publish
// Warp-per-token parallel Softmax+Top8 + Cache-Aware Cold Expert Pruning + O(1) __shared__ exp_slot deduplication (~6 us at M=5!)
__global__ void moe_router_topk_mailbox_kernel(
    const float* __restrict__ logits, const float* __restrict__ mixed_x,
    const uint8_t* const* __restrict__ d_hot_ptrs_layer,
    GpuHotDispatch* __restrict__ d_disp,
    MoeMailboxSlot* __restrict__ d_mb,
    int layer, int M, int n_exp, int top_k, int n_embd, uint32_t seq_arg,
    const uint32_t* __restrict__ d_base_seq_ptr,
    float cold_skip_min_w) {
    uint32_t seq = d_base_seq_ptr ? (*d_base_seq_ptr + (uint32_t)(layer + 1)) : seq_arg;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    __shared__ int32_t  sm_ids[MAX_DEC_M][8];
    __shared__ float    sm_w[MAX_DEC_M][8];
    __shared__ int8_t   exp_slot[256];
    __shared__ uint32_t sm_cold_mask;

    q4e_pdl_wait();
    exp_slot[tid] = -1;
    if (tid == 0) sm_cold_mask = 0u;

    // 1. ALL 8 warps compute Softmax + Top-8 (+ cache-aware cold expert pruning) FIRST so we know which tokens even miss VRAM!
    for (int m = wid; m < M; m += 8) {
        warp_softmax_topk8(logits + (size_t)m * n_exp, n_exp, top_k, lane, sm_ids[m], sm_w[m]);
        if (cold_skip_min_w > 0.0f) {
            __syncwarp();
            float wk = (lane < top_k) ? sm_w[m][lane] : 0.0f;
            bool prune = false;
            if (lane >= 1 && lane < top_k) {
                int eid = sm_ids[m][lane];
                if (d_hot_ptrs_layer[eid] == nullptr && wk < cold_skip_min_w) {
                    wk = 0.0f;
                    prune = true;
                }
            }
            if (__ballot_sync(0xFFFFFFFFu, prune) != 0u) {
                float kept_sum = wk;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    kept_sum += __shfl_xor_sync(0xFFFFFFFFu, kept_sum, off);
                }
                if (lane < top_k) {
                    float inv_kept = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 1.0f;
                    sm_w[m][lane] = prune ? 0.0f : (wk * inv_kept);
                }
            }
        }
        __syncwarp();
        bool is_cold = false;
        if (lane < top_k) {
            int eid = sm_ids[m][lane];
            if (sm_w[m][lane] > 0.0f && d_hot_ptrs_layer[eid] == nullptr) is_cold = true;
        }
        if (__ballot_sync(0xFFFFFFFFu, is_cold) != 0u && lane == 0) {
            atomicOr(&sm_cold_mask, 1u << m);
        }
    }
    __syncthreads();

    // 2. Stage 3.1 (dm_zero_skip): Copy mixed_x[m] over PCIe ONLY for tokens `m` that actually have an unpruned cold expert!
    const uint32_t cold_mask = sm_cold_mask;
    if (cold_mask != 0u) {
        const int row_f4 = n_embd >> 2;
        for (int m = 0; m < M; ++m) {
            if ((cold_mask & (1u << m)) != 0u) {
                const float4* src4 = reinterpret_cast<const float4*>(mixed_x + (size_t)m * n_embd);
                float4*       dst4 = reinterpret_cast<float4*>(d_mb->mixed_x + (size_t)m * n_embd);
                for (int i = tid; i < row_f4; i += 256) {
                    dst4[i] = src4[i];
                }
            }
        }
    }

    // 3. Publish top_ids/top_w in parallel (coalesced) + O(1) hot deduplication!
    int total_tk = M * top_k;
    if (tid < total_tk) {
        int m = tid / top_k;
        int k = tid - m * top_k;
        d_mb->top_ids[tid] = sm_ids[m][k];
        d_mb->top_w[tid]   = sm_w[m][k];
    }

    if (tid == 0) {
        int n_hot_jobs = 0;
        int has_cold = 0;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < top_k; ++k) {
                int eid = sm_ids[m][k];
                float wn = sm_w[m][k];
                const uint8_t* ptr = d_hot_ptrs_layer[eid];
                if (ptr != nullptr) {
                    int slot = exp_slot[eid];
                    if (slot < 0) {
                        slot = n_hot_jobs++;
                        exp_slot[eid] = (int8_t)slot;
                        d_disp->blobs[slot]        = ptr;
                        d_disp->exp_ids[slot]      = eid;
                        d_disp->n_tok[slot]        = 1;
                        d_disp->token_idx[slot][0] = m;
                        d_disp->weight[slot][0]    = wn;
                    } else {
                        int ti = d_disp->n_tok[slot]++;
                        d_disp->token_idx[slot][ti] = m;
                        d_disp->weight[slot][ti]    = wn;
                    }
                } else if (wn > 0.0f) {
                    has_cold = 1;
                }
            }
        }
        int off = 0;
        for (int j = 0; j < n_hot_jobs; ++j) {
            d_disp->slot_off[j] = off;
            off += d_disp->n_tok[j];
        }
        d_disp->n_jobs      = n_hot_jobs;
        d_disp->total_slots = off;
        d_disp->has_cold    = has_cold;
        d_mb->layer         = layer;
        d_mb->M             = M;
        d_mb->has_cold      = has_cold;
        d_mb->n_hot_jobs    = n_hot_jobs;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&d_mb->gpu_seq), "r"(seq) : "memory");
    }
    __syncthreads();
    q4e_pdl_launch_dependents();
}

// Pure-GPU Router Top-8 -> GpuHotDispatch (100% VRAM path for blk.40 MTP — parallel warp-per-token!)
__global__ void moe_router_dispatch_all_gpu_kernel(
    const float* __restrict__ logits,
    const uint8_t* const* __restrict__ d_exp_ptrs_layer,
    GpuHotDispatch* __restrict__ d_disp,
    int M, int n_exp, int top_k) {
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    __shared__ int32_t sm_ids[MAX_DEC_M][8];
    __shared__ float   sm_w[MAX_DEC_M][8];
    __shared__ int8_t  exp_slot[256];
    exp_slot[tid] = -1;

    for (int m = wid; m < M; m += 8) {
        warp_softmax_topk8(logits + (size_t)m * n_exp, n_exp, top_k, lane, sm_ids[m], sm_w[m]);
    }
    __syncthreads();

    if (tid == 0) {
        int n_hot_jobs = 0;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < top_k; ++k) {
                int eid = sm_ids[m][k];
                float wn = sm_w[m][k];
                int slot = exp_slot[eid];
                if (slot < 0) {
                    slot = n_hot_jobs++;
                    exp_slot[eid] = (int8_t)slot;
                    d_disp->blobs[slot]        = d_exp_ptrs_layer[eid];
                    d_disp->exp_ids[slot]      = eid;
                    d_disp->n_tok[slot]        = 1;
                    d_disp->token_idx[slot][0] = m;
                    d_disp->weight[slot][0]    = wn;
                } else {
                    int ti = d_disp->n_tok[slot]++;
                    d_disp->token_idx[slot][ti] = m;
                    d_disp->weight[slot][ti]    = wn;
                }
            }
        }
        int off = 0;
        for (int j = 0; j < n_hot_jobs; ++j) {
            d_disp->slot_off[j] = off;
            off += d_disp->n_tok[j];
        }
        d_disp->n_jobs      = n_hot_jobs;
        d_disp->total_slots = off;
        d_disp->has_cold    = 0;
    }
}

// Deduplicated Multi-Hot-Expert Gate+Up+SwiGLU: supports nt=1..12 in register-friendly chunks of 4 (0 spills!)
__global__ void expert_multi_gate_up_swiglu_soa_kernel(
    const GpuHotDispatch* __restrict__ d_disp, ExpertLayerLayout L,
    const DevQ8_1* __restrict__ X_q8_all, float* __restrict__ inter_all,
    int n_ff, int n_embd) {
    int job = blockIdx.y;
    if (job >= d_disp->n_jobs) return;
    int r = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    if (r >= n_ff) return;

    int lane = threadIdx.x & 31;
    const uint8_t* blob = d_disp->blobs[job];
    int nt   = d_disp->n_tok[job];
    int soff = d_disp->slot_off[job];

    int nb = n_embd >> 8;
    int x_stride = n_embd >> 5;
    size_t qs_row = (size_t)nb * 128;
    size_t meta_sz = (L.gu_dtype == DType::IQ4_XS) ? sizeof(MetaIQ4_XS) :
                     (L.gu_dtype == DType::Q4_K)   ? sizeof(MetaQ4_K) : sizeof(MetaQ5_K);
    size_t meta_row = (size_t)nb * meta_sz;

    const uint8_t* g_qs = blob + L.gu_qs_off + (size_t)(2 * r) * qs_row;
    const uint8_t* g_m  = blob + L.gu_meta_off + (size_t)(2 * r) * meta_row;
    const uint8_t* u_qs = g_qs + qs_row;
    const uint8_t* u_m  = g_m  + meta_row;

    if (L.gu_dtype == DType::IQ4_XS) {
        int ib = lane >> 2, sub = lane & 3;
        const MetaIQ4_XS* gm = reinterpret_cast<const MetaIQ4_XS*>(g_m);
        const MetaIQ4_XS* um = reinterpret_cast<const MetaIQ4_XS*>(u_m);
        for (int t0 = 0; t0 < nt; t0 += 4) {
            int n_sub = min(4, nt - t0);
            int toks[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) toks[t] = (t < n_sub) ? d_disp->token_idx[job][t0 + t] : 0;
            float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
            #pragma unroll 2
            for (int b = 0; b < nb; ++b) {
                uint2 gmv = __ldg(reinterpret_cast<const uint2*>(gm + b));
                uint32_t gd_sh = gmv.x, gsl = gmv.y;
                float g_dl = d_fp16_to_f32((uint16_t)(gd_sh & 0xFFFFu)) *
                             (float)((int)(((gsl >> (4 * ib)) & 0x0Fu) | ((((gd_sh >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + ib * 16 + sub * 4));
                int gwlo = d_iq4nl_pack4(gq, 0), gwhi = d_iq4nl_pack4(gq >> 4, 0);

                uint2 umv = __ldg(reinterpret_cast<const uint2*>(um + b));
                uint32_t ud_sh = umv.x, usl = umv.y;
                float u_dl = d_fp16_to_f32((uint16_t)(ud_sh & 0xFFFFu)) *
                             (float)((int)(((usl >> (4 * ib)) & 0x0Fu) | ((((ud_sh >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                uint32_t uq = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + ib * 16 + sub * 4));
                int uwlo = d_iq4nl_pack4(uq, 0), uwhi = d_iq4nl_pack4(uq >> 4, 0);

                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_sub) {
                        const DevQ8_1* xb = X_q8_all + (size_t)toks[t] * x_stride + b * 8 + ib;
                        int xlo4 = __ldg(reinterpret_cast<const int*>(xb->qs + sub * 4));
                        int xhi4 = __ldg(reinterpret_cast<const int*>(xb->qs + 16 + sub * 4));
                        float xd = __ldg(&xb->d);
                        ag[t] += (g_dl * xd) * (float)(__dp4a(gwlo, xlo4, 0) + __dp4a(gwhi, xhi4, 0));
                        au[t] += (u_dl * xd) * (float)(__dp4a(uwlo, xlo4, 0) + __dp4a(uwhi, xhi4, 0));
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_sub) {
                    float gv = warp_sum(ag[t]), uv = warp_sum(au[t]);
                    if (lane == 0) inter_all[(size_t)(soff + t0 + t) * n_ff + r] = d_silu(gv) * uv;
                }
            }
        }
    } else if (L.gu_dtype == DType::Q4_K) {
        int sb_group = lane >> 3, sub_lane = lane & 7;
        const MetaQ4_K* gm = reinterpret_cast<const MetaQ4_K*>(g_m);
        const MetaQ4_K* um = reinterpret_cast<const MetaQ4_K*>(u_m);
        for (int t0 = 0; t0 < nt; t0 += 4) {
            int n_sub = min(4, nt - t0);
            int toks[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) toks[t] = (t < n_sub) ? d_disp->token_idx[job][t0 + t] : 0;
            float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
            #pragma unroll 2
            for (int b = 0; b < nb; ++b) {
                uint4 gh = __ldg(reinterpret_cast<const uint4*>(gm + b));
                uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + sb_group * 32 + sub_lane * 4));
                int gqlo = (int)(gq & 0x0F0F0F0Fu), gqhi = (int)((gq >> 4) & 0x0F0F0F0Fu);
                uint8_t gsc1, gmn1, gsc2, gmn2;
                d_get_scale_min_k4_u32(sb_group*2+0, gh.y, gh.z, gh.w, gsc1, gmn1);
                d_get_scale_min_k4_u32(sb_group*2+1, gh.y, gh.z, gh.w, gsc2, gmn2);
                float gdf = d_fp16_to_f32((uint16_t)(gh.x & 0xFFFFu)), gdmf = d_fp16_to_f32((uint16_t)(gh.x >> 16));
                float gd1 = gdf * gsc1, gd2 = gdf * gsc2, gm1 = gdmf * gmn1, gm2 = gdmf * gmn2;

                uint4 uh = __ldg(reinterpret_cast<const uint4*>(um + b));
                uint32_t uq = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + sb_group * 32 + sub_lane * 4));
                int uqlo = (int)(uq & 0x0F0F0F0Fu), uqhi = (int)((uq >> 4) & 0x0F0F0F0Fu);
                uint8_t usc1, umn1, usc2, umn2;
                d_get_scale_min_k4_u32(sb_group*2+0, uh.y, uh.z, uh.w, usc1, umn1);
                d_get_scale_min_k4_u32(sb_group*2+1, uh.y, uh.z, uh.w, usc2, umn2);
                float udf = d_fp16_to_f32((uint16_t)(uh.x & 0xFFFFu)), udmf = d_fp16_to_f32((uint16_t)(uh.x >> 16));
                float ud1 = udf * usc1, ud2 = udf * usc2, um1 = udmf * umn1, um2 = udmf * umn2;

                for (int t = 0; t < n_sub; ++t) {
                    const DevQ8_1* xlo = X_q8_all + (size_t)toks[t] * x_stride + b * 8 + sb_group * 2;
                    const DevQ8_1* xhi = xlo + 1;
                    int xlo4 = *reinterpret_cast<const int*>(xlo->qs + sub_lane * 4);
                    int xhi4 = *reinterpret_cast<const int*>(xhi->qs + sub_lane * 4);
                    ag[t] += (gd1 * xlo->d) * (float)__dp4a(gqlo, xlo4, 0) + (gd2 * xhi->d) * (float)__dp4a(gqhi, xhi4, 0);
                    au[t] += (ud1 * xlo->d) * (float)__dp4a(uqlo, xlo4, 0) + (ud2 * xhi->d) * (float)__dp4a(uqhi, xhi4, 0);
                    if (sub_lane == 0) {
                        ag[t] -= gm1 * xlo->s + gm2 * xhi->s;
                        au[t] -= um1 * xlo->s + um2 * xhi->s;
                    }
                }
            }
            for (int t = 0; t < n_sub; ++t) {
                float gv = warp_sum(ag[t]), uv = warp_sum(au[t]);
                if (lane == 0) inter_all[(size_t)(soff + t0 + t) * n_ff + r] = d_silu(gv) * uv;
            }
        }
    } else {
        // Register-tiled zero-inner-shuffle Q5_K (blk.40 MTP!): reads Q5_K weights ONCE across nt tokens!
        int sb_group = lane >> 3, sub_lane = lane & 7;
        int shift1 = sb_group * 2, shift2 = shift1 + 1;
        const MetaQ5_K* gm = reinterpret_cast<const MetaQ5_K*>(g_m);
        const MetaQ5_K* um = reinterpret_cast<const MetaQ5_K*>(u_m);
        for (int t0 = 0; t0 < nt; t0 += 4) {
            int n_sub = min(4, nt - t0);
            int toks[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) toks[t] = (t < n_sub) ? d_disp->token_idx[job][t0 + t] : 0;
            float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
            #pragma unroll 2
            for (int b = 0; b < nb; ++b) {
                const uint32_t* gm32 = reinterpret_cast<const uint32_t*>(gm + b);
                uint4 gh = __ldg(reinterpret_cast<const uint4*>(gm32));
                uint32_t gqh4 = __ldg(gm32 + 4 + sub_lane);
                uint32_t gql4 = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + sb_group * 32 + sub_lane * 4));
                int gqlo = (int)((gql4 & 0x0F0F0F0Fu) | (((gqh4 >> shift1) & 0x01010101u) << 4));
                int gqhi = (int)(((gql4 >> 4) & 0x0F0F0F0Fu) | (((gqh4 >> shift2) & 0x01010101u) << 4));
                uint8_t gsc1, gmn1, gsc2, gmn2;
                d_get_scale_min_k4_u32(sb_group*2+0, gh.y, gh.z, gh.w, gsc1, gmn1);
                d_get_scale_min_k4_u32(sb_group*2+1, gh.y, gh.z, gh.w, gsc2, gmn2);
                float gdf = d_fp16_to_f32((uint16_t)(gh.x & 0xFFFFu)), gdmf = d_fp16_to_f32((uint16_t)(gh.x >> 16));
                float gd1 = gdf * gsc1, gd2 = gdf * gsc2, gm1 = gdmf * gmn1, gm2 = gdmf * gmn2;

                const uint32_t* um32 = reinterpret_cast<const uint32_t*>(um + b);
                uint4 uh = __ldg(reinterpret_cast<const uint4*>(um32));
                uint32_t uqh4 = __ldg(um32 + 4 + sub_lane);
                uint32_t uql4 = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + sb_group * 32 + sub_lane * 4));
                int uqlo = (int)((uql4 & 0x0F0F0F0Fu) | (((uqh4 >> shift1) & 0x01010101u) << 4));
                int uqhi = (int)(((uql4 >> 4) & 0x0F0F0F0Fu) | (((uqh4 >> shift2) & 0x01010101u) << 4));
                uint8_t usc1, umn1, usc2, umn2;
                d_get_scale_min_k4_u32(sb_group*2+0, uh.y, uh.z, uh.w, usc1, umn1);
                d_get_scale_min_k4_u32(sb_group*2+1, uh.y, uh.z, uh.w, usc2, umn2);
                float udf = d_fp16_to_f32((uint16_t)(uh.x & 0xFFFFu)), udmf = d_fp16_to_f32((uint16_t)(uh.x >> 16));
                float ud1 = udf * usc1, ud2 = udf * usc2, um1 = udmf * umn1, um2 = udmf * umn2;

                for (int t = 0; t < n_sub; ++t) {
                    const DevQ8_1* xlo = X_q8_all + (size_t)toks[t] * x_stride + b * 8 + sb_group * 2;
                    const DevQ8_1* xhi = xlo + 1;
                    int xlo4 = *reinterpret_cast<const int*>(xlo->qs + sub_lane * 4);
                    int xhi4 = *reinterpret_cast<const int*>(xhi->qs + sub_lane * 4);
                    ag[t] += (gd1 * xlo->d) * (float)__dp4a(gqlo, xlo4, 0) + (gd2 * xhi->d) * (float)__dp4a(gqhi, xhi4, 0);
                    au[t] += (ud1 * xlo->d) * (float)__dp4a(uqlo, xlo4, 0) + (ud2 * xhi->d) * (float)__dp4a(uqhi, xhi4, 0);
                    if (sub_lane == 0) {
                        ag[t] -= gm1 * xlo->s + gm2 * xhi->s;
                        au[t] -= um1 * xlo->s + um2 * xhi->s;
                    }
                }
            }
            for (int t = 0; t < n_sub; ++t) {
                float gv = warp_sum(ag[t]), uv = warp_sum(au[t]);
                if (lane == 0) inter_all[(size_t)(soff + t0 + t) * n_ff + r] = d_silu(gv) * uv;
            }
        }
    }
}

// Stage 3.4 + Gun 1C: Fused Multi-Hot-Expert Gate+Up+SwiGLU + Direct Q8_1 Quantize
//   - Zero-bank-conflict SMEM X_q8 staging (nb == 8, n_embd == 2048): loads X_q8 ONCE across all 32 rows/CTA!
//   - Single weight pass for up to 8 hitting tokens (t0 += 8 -> halves GDDR7 reads on hot experts at M=5..12!)
//   - Streamlined n_sub == 1 fast path (zero inner loop / zero branching on the 55% single-token experts!)
__global__ void __launch_bounds__(256)
expert_multi_gate_up_swiglu_q8_soa_kernel(
    const GpuHotDispatch* __restrict__ d_disp, ExpertLayerLayout L,
    const DevQ8_1* __restrict__ X_q8_all, float* __restrict__ inter_all,
    DevQ8_1* __restrict__ inter_q8_all, int n_ff, int n_embd) {
    q4e_pdl_wait();
    const int job = (int)blockIdx.y;
    if (job >= d_disp->n_jobs) return;
    const int blk32  = (int)blockIdx.x;
    const int r_base = blk32 * 32;
    if (r_base >= n_ff) return;

    const int tid  = (int)threadIdx.x; // 0..255 (8 warps)
    const int wid  = tid >> 5;         // 0..7
    const int lane = tid & 31;
    const uint8_t* blob = d_disp->blobs[job];
    const int nt   = d_disp->n_tok[job];
    const int soff = d_disp->slot_off[job];

    const int nb       = n_embd >> 8;
    const int x_stride = n_embd >> 5;
    const int blocks_per_job = n_ff >> 5;
    const size_t qs_row = (size_t)nb * 128;
    const size_t meta_sz = (L.gu_dtype == DType::IQ4_XS) ? sizeof(MetaIQ4_XS) :
                           (L.gu_dtype == DType::Q4_K)   ? sizeof(MetaQ4_K) : sizeof(MetaQ5_K);
    const size_t meta_row = (size_t)nb * meta_sz;

    // Zero-bank-conflict SMEM staging for n_embd == 2048 (64 Q8_1 blocks x up to 8 tokens = 21.5 KB)
    __shared__ int   sm_xlo[8][64][4];
    __shared__ int   sm_xhi[8][64][4];
    __shared__ float sm_xd[8][64];
    __shared__ float sm_xs[8][64];
    __shared__ float sm_inter[8][32];

    const bool use_smem_x = (nb == 8);
    const int chunk_cap = use_smem_x ? 8 : 4;

    for (int t0 = 0; t0 < nt; t0 += chunk_cap) {
        const int n_sub = min(chunk_cap, nt - t0);
        int toks[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) toks[t] = (t < n_sub) ? d_disp->token_idx[job][t0 + t] : 0;

        if (use_smem_x) {
            const int total_words = n_sub * 256; // 64 blocks * 4 subwords per token
            for (int idx = tid; idx < total_words; idx += 256) {
                const int t   = idx >> 8;
                const int b64 = (idx >> 2) & 63;
                const int sub = idx & 3;
                const DevQ8_1* xb = X_q8_all + (size_t)toks[t] * 64 + b64;
                sm_xlo[t][b64][sub] = *reinterpret_cast<const int*>(xb->qs + sub * 4);
                sm_xhi[t][b64][sub] = *reinterpret_cast<const int*>(xb->qs + 16 + sub * 4);
                if (sub == 0) {
                    sm_xd[t][b64] = xb->d;
                    sm_xs[t][b64] = xb->s;
                }
            }
            __syncthreads();
        }

        if (use_smem_x && L.gu_dtype == DType::IQ4_XS) {
            const int ib = lane >> 2, sub = lane & 3;
            for (int pass = 0; pass < 4; ++pass) {
                const int r_loc = pass * 8 + wid;
                const int r = r_base + r_loc;
                const uint8_t* g_qs = blob + L.gu_qs_off   + (size_t)(2 * r) * qs_row;
                const uint8_t* g_m  = blob + L.gu_meta_off + (size_t)(2 * r) * meta_row;
                const uint8_t* u_qs = g_qs + qs_row;
                const uint8_t* u_m  = g_m  + meta_row;
                const MetaIQ4_XS* gm = reinterpret_cast<const MetaIQ4_XS*>(g_m);
                const MetaIQ4_XS* um = reinterpret_cast<const MetaIQ4_XS*>(u_m);

                if (n_sub == 1) {
                    float ag = 0.0f, au = 0.0f;
                    #pragma unroll 2
                    for (int b = 0; b < 8; ++b) {
                        const uint2 gmv = __ldg(reinterpret_cast<const uint2*>(gm + b));
                        const float g_dl = d_fp16_to_f32((uint16_t)(gmv.x & 0xFFFFu)) *
                                           (float)((int)(((gmv.y >> (4 * ib)) & 0x0Fu) | ((((gmv.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                        const uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + ib * 16 + sub * 4));
                        const int gwlo = d_iq4nl_pack4(gq, 0), gwhi = d_iq4nl_pack4(gq >> 4, 0);

                        const uint2 umv = __ldg(reinterpret_cast<const uint2*>(um + b));
                        const float u_dl = d_fp16_to_f32((uint16_t)(umv.x & 0xFFFFu)) *
                                           (float)((int)(((umv.y >> (4 * ib)) & 0x0Fu) | ((((umv.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                        const uint32_t uq = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + ib * 16 + sub * 4));
                        const int uwlo = d_iq4nl_pack4(uq, 0), uwhi = d_iq4nl_pack4(uq >> 4, 0);

                        const int b64 = b * 8 + ib;
                        const int xlo4 = sm_xlo[0][b64][sub];
                        const int xhi4 = sm_xhi[0][b64][sub];
                        const float xd = sm_xd[0][b64];
                        ag += (g_dl * xd) * (float)(__dp4a(gwlo, xlo4, 0) + __dp4a(gwhi, xhi4, 0));
                        au += (u_dl * xd) * (float)(__dp4a(uwlo, xlo4, 0) + __dp4a(uwhi, xhi4, 0));
                    }
                    const float gv = warp_sum(ag), uv = warp_sum(au);
                    if (lane == 0) {
                        const float yv = d_silu(gv) * uv;
                        sm_inter[0][r_loc] = yv;
                        if (inter_all) inter_all[(size_t)(soff + t0) * n_ff + r] = yv;
                    }
                } else if (n_sub <= 4) {
                    float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
                    #pragma unroll 2
                    for (int b = 0; b < 8; ++b) {
                        const uint2 gmv = __ldg(reinterpret_cast<const uint2*>(gm + b));
                        const float g_dl = d_fp16_to_f32((uint16_t)(gmv.x & 0xFFFFu)) *
                                           (float)((int)(((gmv.y >> (4 * ib)) & 0x0Fu) | ((((gmv.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                        const uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + ib * 16 + sub * 4));
                        const int gwlo = d_iq4nl_pack4(gq, 0), gwhi = d_iq4nl_pack4(gq >> 4, 0);

                        const uint2 umv = __ldg(reinterpret_cast<const uint2*>(um + b));
                        const float u_dl = d_fp16_to_f32((uint16_t)(umv.x & 0xFFFFu)) *
                                           (float)((int)(((umv.y >> (4 * ib)) & 0x0Fu) | ((((umv.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                        const uint32_t uq = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + ib * 16 + sub * 4));
                        const int uwlo = d_iq4nl_pack4(uq, 0), uwhi = d_iq4nl_pack4(uq >> 4, 0);

                        const int b64 = b * 8 + ib;
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (t < n_sub) {
                                const int xlo4 = sm_xlo[t][b64][sub];
                                const int xhi4 = sm_xhi[t][b64][sub];
                                const float xd = sm_xd[t][b64];
                                ag[t] += (g_dl * xd) * (float)(__dp4a(gwlo, xlo4, 0) + __dp4a(gwhi, xhi4, 0));
                                au[t] += (u_dl * xd) * (float)(__dp4a(uwlo, xlo4, 0) + __dp4a(uwhi, xhi4, 0));
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n_sub) {
                            const float gv = warp_sum(ag[t]), uv = warp_sum(au[t]);
                            if (lane == 0) {
                                const float yv = d_silu(gv) * uv;
                                sm_inter[t][r_loc] = yv;
                                if (inter_all) inter_all[(size_t)(soff + t0 + t) * n_ff + r] = yv;
                            }
                        }
                    }
                } else {
                    float ag[8] = {}, au[8] = {};
                    #pragma unroll 2
                    for (int b = 0; b < 8; ++b) {
                        const uint2 gmv = __ldg(reinterpret_cast<const uint2*>(gm + b));
                        const float g_dl = d_fp16_to_f32((uint16_t)(gmv.x & 0xFFFFu)) *
                                           (float)((int)(((gmv.y >> (4 * ib)) & 0x0Fu) | ((((gmv.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                        const uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + ib * 16 + sub * 4));
                        const int gwlo = d_iq4nl_pack4(gq, 0), gwhi = d_iq4nl_pack4(gq >> 4, 0);

                        const uint2 umv = __ldg(reinterpret_cast<const uint2*>(um + b));
                        const float u_dl = d_fp16_to_f32((uint16_t)(umv.x & 0xFFFFu)) *
                                           (float)((int)(((umv.y >> (4 * ib)) & 0x0Fu) | ((((umv.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                        const uint32_t uq = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + ib * 16 + sub * 4));
                        const int uwlo = d_iq4nl_pack4(uq, 0), uwhi = d_iq4nl_pack4(uq >> 4, 0);

                        const int b64 = b * 8 + ib;
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            if (t < n_sub) {
                                const int xlo4 = sm_xlo[t][b64][sub];
                                const int xhi4 = sm_xhi[t][b64][sub];
                                const float xd = sm_xd[t][b64];
                                ag[t] += (g_dl * xd) * (float)(__dp4a(gwlo, xlo4, 0) + __dp4a(gwhi, xhi4, 0));
                                au[t] += (u_dl * xd) * (float)(__dp4a(uwlo, xlo4, 0) + __dp4a(uwhi, xhi4, 0));
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < n_sub) {
                            const float gv = warp_sum(ag[t]), uv = warp_sum(au[t]);
                            if (lane == 0) {
                                const float yv = d_silu(gv) * uv;
                                sm_inter[t][r_loc] = yv;
                                if (inter_all) inter_all[(size_t)(soff + t0 + t) * n_ff + r] = yv;
                            }
                        }
                    }
                }
            }
        } else if (use_smem_x && L.gu_dtype == DType::Q4_K) {
            const int sb_group = lane >> 3, sub_lane = lane & 7;
            const int sl_sub = sub_lane & 3;
            const bool sl_hi = (sub_lane >= 4);
            for (int pass = 0; pass < 4; ++pass) {
                const int r_loc = pass * 8 + wid;
                const int r = r_base + r_loc;
                const uint8_t* g_qs = blob + L.gu_qs_off   + (size_t)(2 * r) * qs_row;
                const uint8_t* g_m  = blob + L.gu_meta_off + (size_t)(2 * r) * meta_row;
                const uint8_t* u_qs = g_qs + qs_row;
                const uint8_t* u_m  = g_m  + meta_row;
                const MetaQ4_K* gm = reinterpret_cast<const MetaQ4_K*>(g_m);
                const MetaQ4_K* um = reinterpret_cast<const MetaQ4_K*>(u_m);

                float ag[8] = {}, au[8] = {};
                #pragma unroll 2
                for (int b = 0; b < 8; ++b) {
                    const uint4 gh = __ldg(reinterpret_cast<const uint4*>(gm + b));
                    const uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + sb_group * 32 + sub_lane * 4));
                    const int gqlo = (int)(gq & 0x0F0F0F0Fu), gqhi = (int)((gq >> 4) & 0x0F0F0F0Fu);
                    uint8_t gsc1, gmn1, gsc2, gmn2;
                    d_get_scale_min_k4_u32(sb_group * 2 + 0, gh.y, gh.z, gh.w, gsc1, gmn1);
                    d_get_scale_min_k4_u32(sb_group * 2 + 1, gh.y, gh.z, gh.w, gsc2, gmn2);
                    const float gdf = d_fp16_to_f32((uint16_t)(gh.x & 0xFFFFu)), gdmf = d_fp16_to_f32((uint16_t)(gh.x >> 16));
                    const float gd1 = gdf * gsc1, gd2 = gdf * gsc2, gm1 = gdmf * gmn1, gm2 = gdmf * gmn2;

                    const uint4 uh = __ldg(reinterpret_cast<const uint4*>(um + b));
                    const uint32_t uq = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + sb_group * 32 + sub_lane * 4));
                    const int uqlo = (int)(uq & 0x0F0F0F0Fu), uqhi = (int)((uq >> 4) & 0x0F0F0F0Fu);
                    uint8_t usc1, umn1, usc2, umn2;
                    d_get_scale_min_k4_u32(sb_group * 2 + 0, uh.y, uh.z, uh.w, usc1, umn1);
                    d_get_scale_min_k4_u32(sb_group * 2 + 1, uh.y, uh.z, uh.w, usc2, umn2);
                    const float udf = d_fp16_to_f32((uint16_t)(uh.x & 0xFFFFu)), udmf = d_fp16_to_f32((uint16_t)(uh.x >> 16));
                    const float ud1 = udf * usc1, ud2 = udf * usc2, um1 = udmf * umn1, um2 = udmf * umn2;

                    const int b_lo = b * 8 + sb_group * 2;
                    const int b_hi = b_lo + 1;
                    for (int t = 0; t < n_sub; ++t) {
                        const int xlo4 = sl_hi ? sm_xhi[t][b_lo][sl_sub] : sm_xlo[t][b_lo][sl_sub];
                        const int xhi4 = sl_hi ? sm_xhi[t][b_hi][sl_sub] : sm_xlo[t][b_hi][sl_sub];
                        const float xd_lo = sm_xd[t][b_lo], xd_hi = sm_xd[t][b_hi];
                        ag[t] += (gd1 * xd_lo) * (float)__dp4a(gqlo, xlo4, 0) + (gd2 * xd_hi) * (float)__dp4a(gqhi, xhi4, 0);
                        au[t] += (ud1 * xd_lo) * (float)__dp4a(uqlo, xlo4, 0) + (ud2 * xd_hi) * (float)__dp4a(uqhi, xhi4, 0);
                        if (sub_lane == 0) {
                            ag[t] -= gm1 * sm_xs[t][b_lo] + gm2 * sm_xs[t][b_hi];
                            au[t] -= um1 * sm_xs[t][b_lo] + um2 * sm_xs[t][b_hi];
                        }
                    }
                }
                for (int t = 0; t < n_sub; ++t) {
                    const float gv = warp_sum(ag[t]), uv = warp_sum(au[t]);
                    if (lane == 0) {
                        const float yv = d_silu(gv) * uv;
                        sm_inter[t][r_loc] = yv;
                        if (inter_all) inter_all[(size_t)(soff + t0 + t) * n_ff + r] = yv;
                    }
                }
            }
        } else {
            for (int pass = 0; pass < 4; ++pass) {
                const int r_loc = pass * 8 + wid;
                const int r = r_base + r_loc;
                const uint8_t* g_qs = blob + L.gu_qs_off   + (size_t)(2 * r) * qs_row;
                const uint8_t* g_m  = blob + L.gu_meta_off + (size_t)(2 * r) * meta_row;
                const uint8_t* u_qs = g_qs + qs_row;
                const uint8_t* u_m  = g_m  + meta_row;

                float ag[8] = {}, au[8] = {};
                if (L.gu_dtype == DType::IQ4_XS) {
                    const int ib = lane >> 2, sub = lane & 3;
                    const MetaIQ4_XS* gm = reinterpret_cast<const MetaIQ4_XS*>(g_m);
                    const MetaIQ4_XS* um = reinterpret_cast<const MetaIQ4_XS*>(u_m);
                    for (int b = 0; b < nb; ++b) {
                        const uint2 gmv = __ldg(reinterpret_cast<const uint2*>(gm + b));
                        const float g_dl = d_fp16_to_f32((uint16_t)(gmv.x & 0xFFFFu)) *
                                           (float)((int)(((gmv.y >> (4 * ib)) & 0x0Fu) | ((((gmv.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                        const uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + ib * 16 + sub * 4));
                        const int gwlo = d_iq4nl_pack4(gq, 0), gwhi = d_iq4nl_pack4(gq >> 4, 0);

                        const uint2 umv = __ldg(reinterpret_cast<const uint2*>(um + b));
                        const float u_dl = d_fp16_to_f32((uint16_t)(umv.x & 0xFFFFu)) *
                                           (float)((int)(((umv.y >> (4 * ib)) & 0x0Fu) | ((((umv.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                        const uint32_t uq = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + ib * 16 + sub * 4));
                        const int uwlo = d_iq4nl_pack4(uq, 0), uwhi = d_iq4nl_pack4(uq >> 4, 0);

                        for (int t = 0; t < n_sub; ++t) {
                            const DevQ8_1* xb = X_q8_all + (size_t)toks[t] * x_stride + b * 8 + ib;
                            const int xlo4 = *reinterpret_cast<const int*>(xb->qs + sub * 4);
                            const int xhi4 = *reinterpret_cast<const int*>(xb->qs + 16 + sub * 4);
                            const float xd = xb->d;
                            ag[t] += (g_dl * xd) * (float)(__dp4a(gwlo, xlo4, 0) + __dp4a(gwhi, xhi4, 0));
                            au[t] += (u_dl * xd) * (float)(__dp4a(uwlo, xlo4, 0) + __dp4a(uwhi, xhi4, 0));
                        }
                    }
                } else if (L.gu_dtype == DType::Q4_K) {
                    const int sb_group = lane >> 3, sub_lane = lane & 7;
                    const MetaQ4_K* gm = reinterpret_cast<const MetaQ4_K*>(g_m);
                    const MetaQ4_K* um = reinterpret_cast<const MetaQ4_K*>(u_m);
                    for (int b = 0; b < nb; ++b) {
                        const uint4 gh = __ldg(reinterpret_cast<const uint4*>(gm + b));
                        const uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + sb_group * 32 + sub_lane * 4));
                        const int gqlo = (int)(gq & 0x0F0F0F0Fu), gqhi = (int)((gq >> 4) & 0x0F0F0F0Fu);
                        uint8_t gsc1, gmn1, gsc2, gmn2;
                        d_get_scale_min_k4_u32(sb_group * 2 + 0, gh.y, gh.z, gh.w, gsc1, gmn1);
                        d_get_scale_min_k4_u32(sb_group * 2 + 1, gh.y, gh.z, gh.w, gsc2, gmn2);
                        const float gdf = d_fp16_to_f32((uint16_t)(gh.x & 0xFFFFu)), gdmf = d_fp16_to_f32((uint16_t)(gh.x >> 16));
                        const float gd1 = gdf * gsc1, gd2 = gdf * gsc2, gm1 = gdmf * gmn1, gm2 = gdmf * gmn2;

                        const uint4 uh = __ldg(reinterpret_cast<const uint4*>(um + b));
                        const uint32_t uq = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + sb_group * 32 + sub_lane * 4));
                        const int uqlo = (int)(uq & 0x0F0F0F0Fu), uqhi = (int)((uq >> 4) & 0x0F0F0F0Fu);
                        uint8_t usc1, umn1, usc2, umn2;
                        d_get_scale_min_k4_u32(sb_group * 2 + 0, uh.y, uh.z, uh.w, usc1, umn1);
                        d_get_scale_min_k4_u32(sb_group * 2 + 1, uh.y, uh.z, uh.w, usc2, umn2);
                        const float udf = d_fp16_to_f32((uint16_t)(uh.x & 0xFFFFu)), udmf = d_fp16_to_f32((uint16_t)(uh.x >> 16));
                        const float ud1 = udf * usc1, ud2 = udf * usc2, um1 = udmf * umn1, um2 = udmf * umn2;

                        for (int t = 0; t < n_sub; ++t) {
                            const DevQ8_1* xlo = X_q8_all + (size_t)toks[t] * x_stride + b * 8 + sb_group * 2;
                            const DevQ8_1* xhi = xlo + 1;
                            const int xlo4 = *reinterpret_cast<const int*>(xlo->qs + sub_lane * 4);
                            const int xhi4 = *reinterpret_cast<const int*>(xhi->qs + sub_lane * 4);
                            ag[t] += (gd1 * xlo->d) * (float)__dp4a(gqlo, xlo4, 0) + (gd2 * xhi->d) * (float)__dp4a(gqhi, xhi4, 0);
                            au[t] += (ud1 * xlo->d) * (float)__dp4a(uqlo, xlo4, 0) + (ud2 * xhi->d) * (float)__dp4a(uqhi, xhi4, 0);
                            if (sub_lane == 0) {
                                ag[t] -= gm1 * xlo->s + gm2 * xhi->s;
                                au[t] -= um1 * xlo->s + um2 * xhi->s;
                            }
                        }
                    }
                } else {
                    const int sb_group = lane >> 3, sub_lane = lane & 7;
                    const int shift1 = sb_group * 2, shift2 = shift1 + 1;
                    const MetaQ5_K* gm = reinterpret_cast<const MetaQ5_K*>(g_m);
                    const MetaQ5_K* um = reinterpret_cast<const MetaQ5_K*>(u_m);
                    for (int b = 0; b < nb; ++b) {
                        const uint32_t* gm32 = reinterpret_cast<const uint32_t*>(gm + b);
                        const uint4 gh = __ldg(reinterpret_cast<const uint4*>(gm32));
                        const uint32_t gqh4 = __ldg(gm32 + 4 + sub_lane);
                        const uint32_t gql4 = __ldg(reinterpret_cast<const uint32_t*>(g_qs + b * 128 + sb_group * 32 + sub_lane * 4));
                        const int gqlo = (int)((gql4 & 0x0F0F0F0Fu) | (((gqh4 >> shift1) & 0x01010101u) << 4));
                        const int gqhi = (int)(((gql4 >> 4) & 0x0F0F0F0Fu) | (((gqh4 >> shift2) & 0x01010101u) << 4));
                        uint8_t gsc1, gmn1, gsc2, gmn2;
                        d_get_scale_min_k4_u32(sb_group * 2 + 0, gh.y, gh.z, gh.w, gsc1, gmn1);
                        d_get_scale_min_k4_u32(sb_group * 2 + 1, gh.y, gh.z, gh.w, gsc2, gmn2);
                        const float gdf = d_fp16_to_f32((uint16_t)(gh.x & 0xFFFFu)), gdmf = d_fp16_to_f32((uint16_t)(gh.x >> 16));
                        const float gd1 = gdf * gsc1, gd2 = gdf * gsc2, gm1 = gdmf * gmn1, gm2 = gdmf * gmn2;

                        const uint32_t* um32 = reinterpret_cast<const uint32_t*>(um + b);
                        const uint4 uh = __ldg(reinterpret_cast<const uint4*>(um32));
                        const uint32_t uqh4 = __ldg(um32 + 4 + sub_lane);
                        const uint32_t uql4 = __ldg(reinterpret_cast<const uint32_t*>(u_qs + b * 128 + sb_group * 32 + sub_lane * 4));
                        const int uqlo = (int)((uql4 & 0x0F0F0F0Fu) | (((uqh4 >> shift1) & 0x01010101u) << 4));
                        const int uqhi = (int)(((uql4 >> 4) & 0x0F0F0F0Fu) | (((uqh4 >> shift2) & 0x01010101u) << 4));
                        uint8_t usc1, umn1, usc2, umn2;
                        d_get_scale_min_k4_u32(sb_group * 2 + 0, uh.y, uh.z, uh.w, usc1, umn1);
                        d_get_scale_min_k4_u32(sb_group * 2 + 1, uh.y, uh.z, uh.w, usc2, umn2);
                        const float udf = d_fp16_to_f32((uint16_t)(uh.x & 0xFFFFu)), udmf = d_fp16_to_f32((uint16_t)(uh.x >> 16));
                        const float ud1 = udf * usc1, ud2 = udf * usc2, um1 = udmf * umn1, um2 = udmf * umn2;

                        for (int t = 0; t < n_sub; ++t) {
                            const DevQ8_1* xlo = X_q8_all + (size_t)toks[t] * x_stride + b * 8 + sb_group * 2;
                            const DevQ8_1* xhi = xlo + 1;
                            const int xlo4 = *reinterpret_cast<const int*>(xlo->qs + sub_lane * 4);
                            const int xhi4 = *reinterpret_cast<const int*>(xhi->qs + sub_lane * 4);
                            ag[t] += (gd1 * xlo->d) * (float)__dp4a(gqlo, xlo4, 0) + (gd2 * xhi->d) * (float)__dp4a(gqhi, xhi4, 0);
                            au[t] += (ud1 * xlo->d) * (float)__dp4a(uqlo, xlo4, 0) + (ud2 * xhi->d) * (float)__dp4a(uqhi, xhi4, 0);
                            if (sub_lane == 0) {
                                ag[t] -= gm1 * xlo->s + gm2 * xhi->s;
                                au[t] -= um1 * xlo->s + um2 * xhi->s;
                            }
                        }
                    }
                }
                for (int t = 0; t < n_sub; ++t) {
                    const float gv = warp_sum(ag[t]), uv = warp_sum(au[t]);
                    if (lane == 0) {
                        const float yv = d_silu(gv) * uv;
                        sm_inter[t][r_loc] = yv;
                        if (inter_all) inter_all[(size_t)(soff + t0 + t) * n_ff + r] = yv;
                    }
                }
            }
        }
        __syncthreads();
        if (wid < n_sub) {
            const float v = sm_inter[wid][lane];
            d_store_q8_1_warp(v, inter_q8_all + (size_t)(soff + t0 + wid) * blocks_per_job + blk32, lane);
        }
        __syncthreads();
    }
    q4e_pdl_launch_dependents();
}

__global__ void quantize_q8_1_multi_kernel(
    const GpuHotDispatch* __restrict__ d_disp,
    const float* __restrict__ inter_all, DevQ8_1* __restrict__ dst, int blocks_per_job) {
    int total_blocks = d_disp->total_slots * blocks_per_job;
    int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= total_blocks) return;
    int lane = threadIdx.x & 31;

    float v = inter_all[(size_t)b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d  = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    dst[b].qs[lane] = (int8_t)q;

    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, off);
    if (lane == 0) {
        dst[b].d = d;
        dst[b].s = d * (float)qsum;
    }
}

__device__ __forceinline__ float d_load_lora_early(const void* ptr, DType dt, size_t idx) {
    if (dt == DType::F16)  return d_fp16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    if (dt == DType::BF16) return d_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    return __ldg(reinterpret_cast<const float*>(ptr) + idx);
}

__device__ __forceinline__ float2 d_load_lora2(const void* ptr, DType dt, size_t pair_idx) {
    if (dt == DType::F16) {
        const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(ptr) + pair_idx);
        __half2 h2;
        memcpy(&h2, &u, 4);
        return __half22float2(h2);
    }
    if (dt == DType::BF16) {
        const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(ptr) + pair_idx);
        __nv_bfloat162 b2;
        memcpy(&b2, &u, 4);
        return __bfloat1622float2(b2);
    }
    return __ldg(reinterpret_cast<const float2*>(ptr) + pair_idx);
}

// Gun 1B: Tiny Zero-Barrier Rank-2 MoE LoRA-A Kernel (~2 us!) -> feeds fused LoRA-B inside down_accum (0 atomics!)
__global__ void __launch_bounds__(128)
expert_multi_lora_a_r2_kernel(
    const GpuHotDispatch* __restrict__ d_disp,
    const void* __restrict__ lora_a_all, DType lora_dt, float lora_scale,
    const float* __restrict__ d_inter_all, float* __restrict__ d_lora_h, int n_ff) {
    q4e_pdl_wait();
    const int job = (int)blockIdx.x;
    if (job >= d_disp->n_jobs) return;
    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int eid  = d_disp->exp_ids[job];
    const int nt   = d_disp->n_tok[job];
    const int soff = d_disp->slot_off[job];
    const size_t elem_sz = (lora_dt == DType::F32) ? 4u : 2u;
    const uint8_t* a_e = reinterpret_cast<const uint8_t*>(lora_a_all) + (size_t)eid * 2 * n_ff * elem_sz;

    for (int t = wid; t < nt; t += 4) {
        const float* x = d_inter_all + (size_t)(soff + t) * n_ff;
        float s0 = 0.0f, s1 = 0.0f;
        for (int i = lane; i < n_ff; i += 32) {
            const float xv = x[i];
            s0 = fmaf(d_load_lora_early(a_e, lora_dt, (size_t)i), xv, s0);
            s1 = fmaf(d_load_lora_early(a_e, lora_dt, (size_t)n_ff + i), xv, s1);
        }
        s0 = warp_sum(s0);
        s1 = warp_sum(s1);
        if (lane == 0) {
            const float w = d_disp->weight[job][t] * lora_scale;
            d_lora_h[(size_t)(soff + t) * 2 + 0] = s0 * w;
            d_lora_h[(size_t)(soff + t) * 2 + 1] = s1 * w;
        }
    }
    __syncthreads();
    q4e_pdl_launch_dependents();
}

// 4-Way J-Split + Shared-Memory Dispatch + Dual-Superblock MLP Multi-Hot-Expert Down Projection (M<=12, 0 atomics, fused rank-2 LoRA-B!)
template <int CAP_M, bool ACCUM_OUT = false>
__global__ void expert_multi_down_accum_soa_kernel(
    const GpuHotDispatch* __restrict__ d_disp, ExpertLayerLayout L,
    const DevQ8_1* __restrict__ inter_q8_all, float* __restrict__ Y_out,
    int M, int n_embd, int n_ff,
    const void* __restrict__ lora_b_all = nullptr, DType lora_dt = DType::F16,
    const float* __restrict__ d_lora_h = nullptr) {
    q4e_pdl_wait();
    int n_jobs = d_disp->n_jobs;
    if constexpr (ACCUM_OUT) {
        if (n_jobs <= 0) return;
    }

    int tid       = threadIdx.x; // 0..255 (8 warps = 2 rows x 4 J-splits)
    int wid       = tid >> 5;
    int lane      = tid & 31;
    int row_local = wid >> 2;    // 0 or 1
    int j_split   = wid & 3;     // 0..3
    int r         = blockIdx.x * 2 + row_local;

    __shared__ const uint8_t* sh_blob[MAX_HOT_SLOTS];
    __shared__ int32_t        sh_eid[MAX_HOT_SLOTS];
    __shared__ int32_t        sh_nt[MAX_HOT_SLOTS];
    __shared__ int32_t        sh_soff[MAX_HOT_SLOTS];
    __shared__ int32_t        sh_tok[MAX_HOT_SLOTS][CAP_M];
    __shared__ float          sh_wt[MAX_HOT_SLOTS][CAP_M];
    __shared__ float          sm_red[2][4][CAP_M];

    for (int j = tid; j < n_jobs; j += 256) {
        sh_blob[j] = d_disp->blobs[j];
        sh_eid[j]  = d_disp->exp_ids[j];
        int nt     = d_disp->n_tok[j];
        sh_nt[j]   = nt;
        sh_soff[j] = d_disp->slot_off[j];
        #pragma unroll
        for (int t = 0; t < CAP_M; ++t) {
            sh_tok[j][t] = (t < nt) ? d_disp->token_idx[j][t] : 0;
            sh_wt[j][t]  = (t < nt) ? d_disp->weight[j][t]    : 0.0f;
        }
    }
    __syncthreads();

    int nb = n_ff >> 8;
    int blocks_per_job = n_ff >> 5;
    size_t qs_row = (size_t)nb * 128;
    size_t meta_sz = (L.d_dtype == DType::IQ4_XS) ? sizeof(MetaIQ4_XS) :
                     (L.d_dtype == DType::Q4_K)   ? sizeof(MetaQ4_K) : sizeof(MetaQ5_K);
    size_t meta_row = (size_t)nb * meta_sz;

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f;
    float r6 = 0.0f, r7 = 0.0f, r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
    auto add_acc = [&](int m, float val) __attribute__((always_inline)) {
        if (m == 0) r0 += val;
        else if (m == 1) r1 += val;
        else if (m == 2) r2 += val;
        else if (m == 3) r3 += val;
        else if constexpr (CAP_M <= 5) {
            r4 += val;
        } else if constexpr (CAP_M <= 8) {
            if (m == 4) r4 += val;
            else if (m == 5) r5 += val;
            else if (m == 6) r6 += val;
            else r7 += val;
        } else {
            if (m == 4) r4 += val;
            else if (m == 5) r5 += val;
            else if (m == 6) r6 += val;
            else if (m == 7) r7 += val;
            else if (m == 8) r8 += val;
            else if (m == 9) r9 += val;
            else if (m == 10) r10 += val;
            else r11 += val;
        }
    };

    if (r < n_embd) {
        if (L.d_dtype == DType::Q4_K) {
            int sb_group = lane >> 3, sub_lane = lane & 7;
            if (nb == 2) {
                for (int j = j_split; j < n_jobs; j += 4) {
                    const uint8_t* blob = sh_blob[j];
                    int nt   = sh_nt[j];
                    int soff = sh_soff[j];
                    const uint8_t* qs  = blob + L.d_qs_off + (size_t)r * 256;
                    const MetaQ4_K* dm = reinterpret_cast<const MetaQ4_K*>(blob + L.d_meta_off + (size_t)r * 32);

                    uint4 mv0    = __ldg(reinterpret_cast<const uint4*>(dm));
                    uint4 mv1    = __ldg(reinterpret_cast<const uint4*>(dm + 1));
                    uint32_t qb0 = __ldg(reinterpret_cast<const uint32_t*>(qs + sb_group * 32 + sub_lane * 4));
                    uint32_t qb1 = __ldg(reinterpret_cast<const uint32_t*>(qs + 128 + sb_group * 32 + sub_lane * 4));

                    int qlo0 = (int)(qb0 & 0x0F0F0F0Fu), qhi0 = (int)((qb0 >> 4) & 0x0F0F0F0Fu);
                    uint8_t sc1_0, mn1_0, sc2_0, mn2_0;
                    d_get_scale_min_k4_u32(sb_group*2+0, mv0.y, mv0.z, mv0.w, sc1_0, mn1_0);
                    d_get_scale_min_k4_u32(sb_group*2+1, mv0.y, mv0.z, mv0.w, sc2_0, mn2_0);
                    float d_0 = d_fp16_to_f32((uint16_t)(mv0.x & 0xFFFFu)), dm_0 = d_fp16_to_f32((uint16_t)(mv0.x >> 16));
                    float d1_0 = d_0 * sc1_0, d2_0 = d_0 * sc2_0, m1_0 = dm_0 * mn1_0, m2_0 = dm_0 * mn2_0;

                    int qlo1 = (int)(qb1 & 0x0F0F0F0Fu), qhi1 = (int)((qb1 >> 4) & 0x0F0F0F0Fu);
                    uint8_t sc1_1, mn1_1, sc2_1, mn2_1;
                    d_get_scale_min_k4_u32(sb_group*2+0, mv1.y, mv1.z, mv1.w, sc1_1, mn1_1);
                    d_get_scale_min_k4_u32(sb_group*2+1, mv1.y, mv1.z, mv1.w, sc2_1, mn2_1);
                    float d_1 = d_fp16_to_f32((uint16_t)(mv1.x & 0xFFFFu)), dm_1 = d_fp16_to_f32((uint16_t)(mv1.x >> 16));
                    float d1_1 = d_1 * sc1_1, d2_1 = d_1 * sc2_1, m1_1 = dm_1 * mn1_1, m2_1 = dm_1 * mn2_1;

                    float2 bv = make_float2(0.0f, 0.0f);
                    if (lora_b_all != nullptr && lane == 0) {
                        bv = d_load_lora2(lora_b_all, lora_dt, (size_t)sh_eid[j] * n_embd + r);
                    }

                    for (int t = 0; t < nt; ++t) {
                        int m    = sh_tok[j][t];
                        float wt = sh_wt[j][t];
                        const DevQ8_1* xbase = inter_q8_all + (size_t)(soff + t) * 16 + sb_group * 2;
                        const DevQ8_1* xlo0 = xbase;
                        const DevQ8_1* xhi0 = xbase + 1;
                        const DevQ8_1* xlo1 = xbase + 8;
                        const DevQ8_1* xhi1 = xbase + 9;
                        float part = (d1_0 * xlo0->d) * (float)__dp4a(qlo0, *reinterpret_cast<const int*>(xlo0->qs + sub_lane * 4), 0)
                                   + (d2_0 * xhi0->d) * (float)__dp4a(qhi0, *reinterpret_cast<const int*>(xhi0->qs + sub_lane * 4), 0)
                                   + (d1_1 * xlo1->d) * (float)__dp4a(qlo1, *reinterpret_cast<const int*>(xlo1->qs + sub_lane * 4), 0)
                                   + (d2_1 * xhi1->d) * (float)__dp4a(qhi1, *reinterpret_cast<const int*>(xhi1->qs + sub_lane * 4), 0);
                        if (sub_lane == 0) {
                            part -= (m1_0 * xlo0->s + m2_0 * xhi0->s) + (m1_1 * xlo1->s + m2_1 * xhi1->s);
                        }
                        float val = wt * part;
                        if (lora_b_all != nullptr && lane == 0) {
                            const float2 hv = reinterpret_cast<const float2*>(d_lora_h)[soff + t];
                            val = fmaf(bv.x, hv.x, fmaf(bv.y, hv.y, val));
                        }
                        add_acc(m, val);
                    }
                }
            } else {
                for (int j = j_split; j < n_jobs; j += 4) {
                    const uint8_t* blob = sh_blob[j];
                    int nt   = sh_nt[j];
                    int soff = sh_soff[j];
                    const uint8_t* qs  = blob + L.d_qs_off + (size_t)r * qs_row;
                    const MetaQ4_K* dm = reinterpret_cast<const MetaQ4_K*>(blob + L.d_meta_off + (size_t)r * meta_row);
                    if (lora_b_all != nullptr && lane == 0) {
                        const float2 bv = d_load_lora2(lora_b_all, lora_dt, (size_t)sh_eid[j] * n_embd + r);
                        for (int t = 0; t < nt; ++t) {
                            const float2 hv = reinterpret_cast<const float2*>(d_lora_h)[soff + t];
                            add_acc(sh_tok[j][t], fmaf(bv.x, hv.x, bv.y * hv.y));
                        }
                    }
                    for (int b = 0; b < nb; ++b) {
                        uint4 mv = __ldg(reinterpret_cast<const uint4*>(dm + b));
                        uint32_t q4b = __ldg(reinterpret_cast<const uint32_t*>(qs + b * 128 + sb_group * 32 + sub_lane * 4));
                        int qlo = (int)(q4b & 0x0F0F0F0Fu), qhi = (int)((q4b >> 4) & 0x0F0F0F0Fu);
                        uint8_t sc1, mn1, sc2, mn2;
                        d_get_scale_min_k4_u32(sb_group*2+0, mv.y, mv.z, mv.w, sc1, mn1);
                        d_get_scale_min_k4_u32(sb_group*2+1, mv.y, mv.z, mv.w, sc2, mn2);
                        float d = d_fp16_to_f32((uint16_t)(mv.x & 0xFFFFu)), dmin = d_fp16_to_f32((uint16_t)(mv.x >> 16));
                        float d1 = d * sc1, d2 = d * sc2, m1 = dmin * mn1, m2 = dmin * mn2;
                        for (int t = 0; t < nt; ++t) {
                            int m    = sh_tok[j][t];
                            float wt = sh_wt[j][t];
                            const DevQ8_1* xlo = inter_q8_all + (size_t)(soff + t) * blocks_per_job + b * 8 + sb_group * 2;
                            const DevQ8_1* xhi = xlo + 1;
                            float part = (d1 * xlo->d) * (float)__dp4a(qlo, *reinterpret_cast<const int*>(xlo->qs + sub_lane * 4), 0)
                                       + (d2 * xhi->d) * (float)__dp4a(qhi, *reinterpret_cast<const int*>(xhi->qs + sub_lane * 4), 0);
                            if (sub_lane == 0) part -= m1 * xlo->s + m2 * xhi->s;
                            add_acc(m, wt * part);
                        }
                    }
                }
            }
        } else if (L.d_dtype == DType::IQ4_XS) {
            int ib = lane >> 2, sub = lane & 3;
            if (nb == 2) {
                // Gun 1C: Dual-superblock IQ4_XS fast path for n_ff=512 (issues BOTH b=0 & b=1 loads upfront!)
                for (int j = j_split; j < n_jobs; j += 4) {
                    const uint8_t* blob = sh_blob[j];
                    int nt   = sh_nt[j];
                    int soff = sh_soff[j];
                    const uint8_t* qs    = blob + L.d_qs_off + (size_t)r * 256;
                    const MetaIQ4_XS* dm = reinterpret_cast<const MetaIQ4_XS*>(blob + L.d_meta_off + (size_t)r * 16);

                    const uint2 mv0    = __ldg(reinterpret_cast<const uint2*>(dm));
                    const uint2 mv1    = __ldg(reinterpret_cast<const uint2*>(dm + 1));
                    const uint32_t qb0 = __ldg(reinterpret_cast<const uint32_t*>(qs + ib * 16 + sub * 4));
                    const uint32_t qb1 = __ldg(reinterpret_cast<const uint32_t*>(qs + 128 + ib * 16 + sub * 4));

                    const float dl0 = d_fp16_to_f32((uint16_t)(mv0.x & 0xFFFFu)) *
                                      (float)((int)(((mv0.y >> (4 * ib)) & 0x0Fu) | ((((mv0.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                    const float dl1 = d_fp16_to_f32((uint16_t)(mv1.x & 0xFFFFu)) *
                                      (float)((int)(((mv1.y >> (4 * ib)) & 0x0Fu) | ((((mv1.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                    const int wlo0 = d_iq4nl_pack4(qb0, 0), whi0 = d_iq4nl_pack4(qb0 >> 4, 0);
                    const int wlo1 = d_iq4nl_pack4(qb1, 0), whi1 = d_iq4nl_pack4(qb1 >> 4, 0);

                    float2 bv = make_float2(0.0f, 0.0f);
                    if (lora_b_all != nullptr && lane == 0) {
                        bv = d_load_lora2(lora_b_all, lora_dt, (size_t)sh_eid[j] * n_embd + r);
                    }

                    for (int t = 0; t < nt; ++t) {
                        int m    = sh_tok[j][t];
                        float wt = sh_wt[j][t];
                        const DevQ8_1* xb0 = inter_q8_all + (size_t)(soff + t) * 16 + ib;
                        const DevQ8_1* xb1 = xb0 + 8;
                        const int xlo0 = *reinterpret_cast<const int*>(xb0->qs + sub * 4);
                        const int xhi0 = *reinterpret_cast<const int*>(xb0->qs + 16 + sub * 4);
                        const int xlo1 = *reinterpret_cast<const int*>(xb1->qs + sub * 4);
                        const int xhi1 = *reinterpret_cast<const int*>(xb1->qs + 16 + sub * 4);
                        float part = (dl0 * xb0->d) * (float)(__dp4a(wlo0, xlo0, 0) + __dp4a(whi0, xhi0, 0))
                                   + (dl1 * xb1->d) * (float)(__dp4a(wlo1, xlo1, 0) + __dp4a(whi1, xhi1, 0));
                        float val = wt * part;
                        if (lora_b_all != nullptr && lane == 0) {
                            const float2 hv = reinterpret_cast<const float2*>(d_lora_h)[soff + t];
                            val = fmaf(bv.x, hv.x, fmaf(bv.y, hv.y, val));
                        }
                        add_acc(m, val);
                    }
                }
            } else {
                for (int j = j_split; j < n_jobs; j += 4) {
                    const uint8_t* blob = sh_blob[j];
                    int nt   = sh_nt[j];
                    int soff = sh_soff[j];
                    const uint8_t* qs    = blob + L.d_qs_off + (size_t)r * qs_row;
                    const MetaIQ4_XS* dm = reinterpret_cast<const MetaIQ4_XS*>(blob + L.d_meta_off + (size_t)r * meta_row);
                    if (lora_b_all != nullptr && lane == 0) {
                        const float2 bv = d_load_lora2(lora_b_all, lora_dt, (size_t)sh_eid[j] * n_embd + r);
                        for (int t = 0; t < nt; ++t) {
                            const float2 hv = reinterpret_cast<const float2*>(d_lora_h)[soff + t];
                            add_acc(sh_tok[j][t], fmaf(bv.x, hv.x, bv.y * hv.y));
                        }
                    }
                    for (int b = 0; b < nb; ++b) {
                        uint2 mv = __ldg(reinterpret_cast<const uint2*>(dm + b));
                        float dl = d_fp16_to_f32((uint16_t)(mv.x & 0xFFFFu)) *
                                   (float)((int)(((mv.y >> (4 * ib)) & 0x0Fu) | ((((mv.x >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                        uint32_t q4b = __ldg(reinterpret_cast<const uint32_t*>(qs + b * 128 + ib * 16 + sub * 4));
                        int wlo = d_iq4nl_pack4(q4b, 0), whi = d_iq4nl_pack4(q4b >> 4, 0);
                        for (int t = 0; t < nt; ++t) {
                            int m    = sh_tok[j][t];
                            float wt = sh_wt[j][t];
                            const DevQ8_1* xb = inter_q8_all + (size_t)(soff + t) * blocks_per_job + b * 8 + ib;
                            int xlo4 = *reinterpret_cast<const int*>(xb->qs + sub * 4);
                            int xhi4 = *reinterpret_cast<const int*>(xb->qs + 16 + sub * 4);
                            add_acc(m, (wt * dl * xb->d) * (float)(__dp4a(wlo, xlo4, 0) + __dp4a(whi, xhi4, 0)));
                        }
                    }
                }
            }
        } else {
            int sb_group = lane >> 3, sub_lane = lane & 7;
            int shift1 = sb_group * 2, shift2 = shift1 + 1;
            for (int j = j_split; j < n_jobs; j += 4) {
                const uint8_t* blob = sh_blob[j];
                int nt   = sh_nt[j];
                int soff = sh_soff[j];
                const uint8_t* qs  = blob + L.d_qs_off + (size_t)r * qs_row;
                const MetaQ5_K* mt = reinterpret_cast<const MetaQ5_K*>(blob + L.d_meta_off + (size_t)r * meta_row);
                if (lora_b_all != nullptr && lane == 0) {
                    const float2 bv = d_load_lora2(lora_b_all, lora_dt, (size_t)sh_eid[j] * n_embd + r);
                    for (int t = 0; t < nt; ++t) {
                        const float2 hv = reinterpret_cast<const float2*>(d_lora_h)[soff + t];
                        add_acc(sh_tok[j][t], fmaf(bv.x, hv.x, bv.y * hv.y));
                    }
                }
                for (int b = 0; b < nb; ++b) {
                    const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mt + b);
                    uint4 hdr    = __ldg(reinterpret_cast<const uint4*>(m32));
                    uint32_t qh4 = __ldg(m32 + 4 + sub_lane);
                    uint32_t ql4 = __ldg(reinterpret_cast<const uint32_t*>(qs + b * 128 + sb_group * 32 + sub_lane * 4));
                    int qlo = (int)((ql4 & 0x0F0F0F0Fu) | (((qh4 >> shift1) & 0x01010101u) << 4));
                    int qhi = (int)(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> shift2) & 0x01010101u) << 4));
                    uint8_t sc1, mn1, sc2, mn2;
                    d_get_scale_min_k4_u32(sb_group*2+0, hdr.y, hdr.z, hdr.w, sc1, mn1);
                    d_get_scale_min_k4_u32(sb_group*2+1, hdr.y, hdr.z, hdr.w, sc2, mn2);
                    float d = d_fp16_to_f32((uint16_t)(hdr.x & 0xFFFFu)), dmin = d_fp16_to_f32((uint16_t)(hdr.x >> 16));
                    float d1 = d * sc1, d2 = d * sc2, m1 = dmin * mn1, m2 = dmin * mn2;
                    for (int t = 0; t < nt; ++t) {
                        int m    = sh_tok[j][t];
                        float wt = sh_wt[j][t];
                        const DevQ8_1* xlo = inter_q8_all + (size_t)(soff + t) * blocks_per_job + b * 8 + sb_group * 2;
                        const DevQ8_1* xhi = xlo + 1;
                        float part = (d1 * xlo->d) * (float)__dp4a(qlo, *reinterpret_cast<const int*>(xlo->qs + sub_lane * 4), 0)
                                   + (d2 * xhi->d) * (float)__dp4a(qhi, *reinterpret_cast<const int*>(xhi->qs + sub_lane * 4), 0);
                        if (sub_lane == 0) part -= m1 * xlo->s + m2 * xhi->s;
                        add_acc(m, wt * part);
                    }
                }
            }
        }

        float s0 = warp_sum(r0);
        float s1 = (M > 1) ? warp_sum(r1) : 0.0f;
        float s2 = (M > 2) ? warp_sum(r2) : 0.0f;
        float s3 = (M > 3) ? warp_sum(r3) : 0.0f;
        float s4 = (M > 4) ? warp_sum(r4) : 0.0f;
        float s5 = 0.0f, s6 = 0.0f, s7 = 0.0f, s8 = 0.0f, s9 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        if constexpr (CAP_M > 5) {
            s5 = (M > 5) ? warp_sum(r5) : 0.0f;
            s6 = (M > 6) ? warp_sum(r6) : 0.0f;
            s7 = (M > 7) ? warp_sum(r7) : 0.0f;
        }
        if constexpr (CAP_M > 8) {
            s8  = (M > 8)  ? warp_sum(r8)  : 0.0f;
            s9  = (M > 9)  ? warp_sum(r9)  : 0.0f;
            s10 = (M > 10) ? warp_sum(r10) : 0.0f;
            s11 = (M > 11) ? warp_sum(r11) : 0.0f;
        }
        if (lane == 0) {
            sm_red[row_local][j_split][0] = s0;
            sm_red[row_local][j_split][1] = s1;
            sm_red[row_local][j_split][2] = s2;
            sm_red[row_local][j_split][3] = s3;
            sm_red[row_local][j_split][4] = s4;
            if constexpr (CAP_M > 5) {
                sm_red[row_local][j_split][5] = s5;
                sm_red[row_local][j_split][6] = s6;
                sm_red[row_local][j_split][7] = s7;
            }
            if constexpr (CAP_M > 8) {
                sm_red[row_local][j_split][8]  = s8;
                sm_red[row_local][j_split][9]  = s9;
                sm_red[row_local][j_split][10] = s10;
                sm_red[row_local][j_split][11] = s11;
            }
        }
    }
    __syncthreads();

    if (r < n_embd && j_split == 0 && lane < M) {
        float tot = sm_red[row_local][0][lane] + sm_red[row_local][1][lane] +
                    sm_red[row_local][2][lane] + sm_red[row_local][3][lane];
        if constexpr (ACCUM_OUT) Y_out[(size_t)lane * n_embd + r] += tot;
        else                     Y_out[(size_t)lane * n_embd + r]  = tot;
    }
    __syncthreads();
    q4e_pdl_launch_dependents();
}

__global__ void zero_fp32_kernel(float* __restrict__ dst, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) reinterpret_cast<float4*>(dst)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// Parallel-by-Job Multi-Hot-Expert Down Projection for M >= 2 Verify/MTP:
//   All ~20 active hot experts stream CONCURRENTLY across blockIdx.y (zero 20-step serial pointer chasing, 0 stack frame!)
//   Accumulates into L2-resident Y_out (<= 96 KB) via fast L2 atomicAdd!
__global__ void expert_multi_down_job_soa_kernel(
    const GpuHotDispatch* __restrict__ d_disp, ExpertLayerLayout L,
    const DevQ8_1* __restrict__ inter_q8_all, float* __restrict__ Y_out,
    int n_embd, int n_ff) {
    int job = blockIdx.y;
    if (job >= d_disp->n_jobs) return;
    int r = blockIdx.x * WARPS_PER_BLK + (threadIdx.x >> 5);
    if (r >= n_embd) return;

    int lane = threadIdx.x & 31;
    const uint8_t* blob = d_disp->blobs[job];
    int nt   = d_disp->n_tok[job];
    int soff = d_disp->slot_off[job];

    int nb = n_ff >> 8;
    int blocks_per_job = n_ff >> 5;
    size_t qs_row = (size_t)nb * 128;
    size_t meta_sz = (L.d_dtype == DType::IQ4_XS) ? sizeof(MetaIQ4_XS) :
                     (L.d_dtype == DType::Q4_K)   ? sizeof(MetaQ4_K) : sizeof(MetaQ5_K);
    size_t meta_row = (size_t)nb * meta_sz;

    const uint8_t* qs = blob + L.d_qs_off + (size_t)r * qs_row;
    const uint8_t* m_ptr = blob + L.d_meta_off + (size_t)r * meta_row;

    if (L.d_dtype == DType::Q4_K) {
        int sb_group = lane >> 3, sub_lane = lane & 7;
        const MetaQ4_K* dm = reinterpret_cast<const MetaQ4_K*>(m_ptr);
        for (int t0 = 0; t0 < nt; t0 += 4) {
            int n_sub = min(4, nt - t0);
            float ad[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = 0; b < nb; ++b) {
                const uint32_t* m32 = reinterpret_cast<const uint32_t*>(dm + b);
                uint32_t d_dm = __ldg(m32), s0 = __ldg(m32 + 1), s1 = __ldg(m32 + 2), s2 = __ldg(m32 + 3);
                uint32_t q4b  = __ldg(reinterpret_cast<const uint32_t*>(qs + b * 128 + sb_group * 32 + sub_lane * 4));
                int qlo = (int)(q4b & 0x0F0F0F0Fu), qhi = (int)((q4b >> 4) & 0x0F0F0F0Fu);
                uint8_t sc1, mn1, sc2, mn2;
                d_get_scale_min_k4_u32(sb_group * 2 + 0, s0, s1, s2, sc1, mn1);
                d_get_scale_min_k4_u32(sb_group * 2 + 1, s0, s1, s2, sc2, mn2);
                float d = d_fp16_to_f32((uint16_t)(d_dm & 0xFFFFu)), dmin = d_fp16_to_f32((uint16_t)(d_dm >> 16));
                float d1 = d * sc1, d2 = d * sc2, m1 = dmin * mn1, m2 = dmin * mn2;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_sub) {
                        const DevQ8_1* xlo = inter_q8_all + (size_t)(soff + t0 + t) * blocks_per_job + b * 8 + sb_group * 2;
                        const DevQ8_1* xhi = xlo + 1;
                        float part = (d1 * xlo->d) * (float)__dp4a(qlo, *reinterpret_cast<const int*>(xlo->qs + sub_lane * 4), 0)
                                   + (d2 * xhi->d) * (float)__dp4a(qhi, *reinterpret_cast<const int*>(xhi->qs + sub_lane * 4), 0);
                        if (sub_lane == 0) part -= m1 * xlo->s + m2 * xhi->s;
                        ad[t] += part;
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_sub) {
                    float s = warp_sum(ad[t]);
                    if (lane == 0) {
                        int m = d_disp->token_idx[job][t0 + t];
                        float wt = d_disp->weight[job][t0 + t];
                        atomicAdd(&Y_out[(size_t)m * n_embd + r], wt * s);
                    }
                }
            }
        }
    } else if (L.d_dtype == DType::IQ4_XS) {
        int ib = lane >> 2, sub = lane & 3;
        const MetaIQ4_XS* dm = reinterpret_cast<const MetaIQ4_XS*>(m_ptr);
        for (int t0 = 0; t0 < nt; t0 += 4) {
            int n_sub = min(4, nt - t0);
            float ad[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = 0; b < nb; ++b) {
                const uint32_t* m32 = reinterpret_cast<const uint32_t*>(dm + b);
                uint32_t d_sh = __ldg(m32), sl = __ldg(m32 + 1);
                float dl = d_fp16_to_f32((uint16_t)(d_sh & 0xFFFFu)) *
                           (float)((int)(((sl >> (4 * ib)) & 0x0Fu) | ((((d_sh >> 16) >> (2 * ib)) & 3u) << 4)) - 32);
                uint32_t q4b = __ldg(reinterpret_cast<const uint32_t*>(qs + b * 128 + ib * 16 + sub * 4));
                int wlo = d_iq4nl_pack4(q4b, 0), whi = d_iq4nl_pack4(q4b >> 4, 0);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_sub) {
                        const DevQ8_1* xb = inter_q8_all + (size_t)(soff + t0 + t) * blocks_per_job + b * 8 + ib;
                        int xlo4 = *reinterpret_cast<const int*>(xb->qs + sub * 4);
                        int xhi4 = *reinterpret_cast<const int*>(xb->qs + 16 + sub * 4);
                        ad[t] += (dl * xb->d) * (float)(__dp4a(wlo, xlo4, 0) + __dp4a(whi, xhi4, 0));
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_sub) {
                    float s = warp_sum(ad[t]);
                    if (lane == 0) {
                        int m = d_disp->token_idx[job][t0 + t];
                        float wt = d_disp->weight[job][t0 + t];
                        atomicAdd(&Y_out[(size_t)m * n_embd + r], wt * s);
                    }
                }
            }
        }
    } else {
        const MetaQ5_K* mt = reinterpret_cast<const MetaQ5_K*>(m_ptr);
        for (int t = 0; t < nt; ++t) {
            float v = soa_dot_q5_k_dp4a(qs, mt, inter_q8_all + (size_t)(soff + t) * blocks_per_job, n_ff, lane);
            if (lane == 0) {
                int m = d_disp->token_idx[job][t];
                atomicAdd(&Y_out[(size_t)m * n_embd + r], d_disp->weight[job][t] * v);
            }
        }
    }
}

// 1-Warp Wait-on-CPU-Mailbox (skipped if has_cold==0!) + Multi-CTA float4 Coalesced HC Combine!
__global__ void moe_wait_cpu_only_kernel(
    const GpuHotDispatch* __restrict__ d_disp,
    const MoeMailboxSlot* __restrict__ d_mb,
    int layer, uint32_t seq_arg, const uint32_t* __restrict__ d_base_seq_ptr) {
    if (threadIdx.x != 0 || !d_disp->has_cold) return;
    uint32_t seq = d_base_seq_ptr ? (*d_base_seq_ptr + (uint32_t)(layer + 1)) : seq_arg;
    for (;;) {
        uint32_t v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(&d_mb->cpu_seq) : "memory");
        if ((int32_t)(v - seq) >= 0) break;
        __nanosleep(256);
    }
}

__global__ void moe_hc_combine_multi_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ moe_gpu,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_logit,
    const float* __restrict__ inject,
    const float* __restrict__ cvec,
    float cvec_scale,
    const GpuHotDispatch* __restrict__ d_disp,
    const MoeMailboxSlot* __restrict__ d_mb,
    int M, int hc, int n_embd) {
    int n4 = n_embd >> 2;
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int m  = blockIdx.y;
    if (m >= M || i4 >= n4) return;

    int has_cold = d_disp->has_cold;
    float sh_g = d_sigmoid(__ldg(shexp_logit + m));
    const float4* mg4 = reinterpret_cast<const float4*>(moe_gpu   + (size_t)m * n_embd);
    const float4* sh4 = reinterpret_cast<const float4*>(shexp_out + (size_t)m * n_embd);
    float4 mg = __ldg(mg4 + i4);
    float4 sh = __ldg(sh4 + i4);
    float4 v  = make_float4(mg.x + sh_g * sh.x, mg.y + sh_g * sh.y, mg.z + sh_g * sh.z, mg.w + sh_g * sh.w);

    if (has_cold) {
        const float4* mc4 = reinterpret_cast<const float4*>(d_mb->cpu_out + (size_t)m * n_embd);
        float4 cv;
        asm volatile("ld.relaxed.sys.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(cv.x), "=f"(cv.y), "=f"(cv.z), "=f"(cv.w)
                     : "l"(mc4 + i4));
        v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
    }

    float4 cv_add = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (cvec) {
        float4 c4 = __ldg(reinterpret_cast<const float4*>(cvec) + i4);
        cv_add = make_float4(cvec_scale * c4.x, cvec_scale * c4.y, cvec_scale * c4.z, cvec_scale * c4.w);
    }

    for (int c = 0; c < hc; ++c) {
        float inj = 2.0f * d_sigmoid(__ldg(inject + m * hc + c));
        float4* rp = reinterpret_cast<float4*>(res_hc + ((size_t)m * hc + c) * n_embd) + i4;
        float4 cur = *rp;
        cur.x += inj * v.x + cv_add.x;
        cur.y += inj * v.y + cv_add.y;
        cur.z += inj * v.z + cv_add.z;
        cur.w += inj * v.w + cv_add.w;
        *rp = cur;
    }
}

// Fused Post-MoE HC Combine + Next-Layer Pre-Attn Grouped RMSNorm + Direct Q8_1 Quantization!
// 1 CTA per token (blockDim.x = n_embd/4 <= 512): 128-bit float4 R/W, SINGLE PCIe ld.relaxed.sys.v4.f32
// shared across all hc=4 streams, 0 res_hc reload, 8-thread float4 Q8_1 store!
__global__ void __launch_bounds__(512)
moe_hc_combine_and_norm_v4_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ moe_gpu,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_logit,
    const float* __restrict__ inject,
    const float* __restrict__ cvec,
    float cvec_scale,
    const GpuHotDispatch* __restrict__ d_disp,
    const MoeMailboxSlot* __restrict__ d_mb,
    const float* __restrict__ next_w_norm,
    float* __restrict__ xn_out,
    DevQ8_1* __restrict__ q8_xn,
    int M, int n_embd, float eps) {
    const int m       = blockIdx.x;
    if (m >= M) return;
    const int tid     = threadIdx.x;       // 0 .. n_embd/4 - 1 (exact float4 index)
    const int wid     = tid >> 5;          // 0 .. n_warps - 1
    const int lane    = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int nb      = n_embd >> 5;       // 64 for n_embd=2048
    const int blk_q8  = tid >> 3;          // DevQ8_1 block index
    const int sub8    = tid & 7;           // float4 within 32-elem block

    const int has_cold = d_disp->has_cold;
    const float sh_g   = d_sigmoid(__ldg(shexp_logit + m));
    float inj[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) inj[c] = 2.0f * d_sigmoid(__ldg(inject + m * 4 + c));

    const float4* mg4 = reinterpret_cast<const float4*>(moe_gpu   + (size_t)m * n_embd);
    const float4* sh4 = reinterpret_cast<const float4*>(shexp_out + (size_t)m * n_embd);
    float4 mg = __ldg(mg4 + tid);
    float4 sh = __ldg(sh4 + tid);
    float4 v  = make_float4(fmaf(sh_g, sh.x, mg.x), fmaf(sh_g, sh.y, mg.y),
                            fmaf(sh_g, sh.z, mg.z), fmaf(sh_g, sh.w, mg.w));

    if (has_cold) {
        const float4* mc4 = reinterpret_cast<const float4*>(d_mb->cpu_out + (size_t)m * n_embd);
        float4 cv;
        asm volatile("ld.relaxed.sys.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(cv.x), "=f"(cv.y), "=f"(cv.z), "=f"(cv.w)
                     : "l"(mc4 + tid));
        v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
    }

    float4 cv_add = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (cvec) {
        float4 c4 = __ldg(reinterpret_cast<const float4*>(cvec) + tid);
        cv_add = make_float4(cvec_scale * c4.x, cvec_scale * c4.y, cvec_scale * c4.z, cvec_scale * c4.w);
    }

    float4 val[4];
    float ss[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float4* rp = reinterpret_cast<float4*>(res_hc + ((size_t)m * 4 + c) * n_embd) + tid;
        float4 cur = *rp;
        cur.x = fmaf(inj[c], v.x, cur.x) + cv_add.x;
        cur.y = fmaf(inj[c], v.y, cur.y) + cv_add.y;
        cur.z = fmaf(inj[c], v.z, cur.z) + cv_add.z;
        cur.w = fmaf(inj[c], v.w, cur.w) + cv_add.w;
        *rp = cur;
        val[c] = cur;
        ss[c] = fmaf(cur.x, cur.x, fmaf(cur.y, cur.y, fmaf(cur.z, cur.z, cur.w * cur.w)));
    }

    __shared__ float smem[4][16];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float ws = warp_sum(ss[c]);
        if (lane == 0) smem[c][wid] = ws;
    }
    __syncthreads();
    if (wid < 4) {
        float s = (lane < n_warps) ? smem[wid][lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) smem[wid][0] = rsqrtf(s / (float)n_embd + eps);
    }
    __syncthreads();

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float inv = smem[c][0];
        float4 w4 = __ldg(reinterpret_cast<const float4*>(next_w_norm + (size_t)c * n_embd) + tid);
        float4 yv = make_float4(val[c].x * inv * w4.x, val[c].y * inv * w4.y,
                                val[c].z * inv * w4.z, val[c].w * inv * w4.w);
        size_t stream_id = (size_t)m * 4 + c;
        reinterpret_cast<float4*>(xn_out + stream_id * n_embd)[tid] = yv;
        if (q8_xn) d_store_q8_1_8t_v4(yv, q8_xn + stream_id * nb + blk_q8, sub8);
    }
}

static float*         g_ag_max  = nullptr;
static float*         g_ag_sum  = nullptr;
static int32_t*       g_ag_id   = nullptr;
static TopKLogitPair* g_tk_cand = nullptr;

static void ensure_ag_buffers() {
    if (!g_ag_max) {
        cudaMalloc(&g_ag_max,  MAX_DEC_M * 256 * sizeof(float));
        cudaMalloc(&g_ag_sum,  MAX_DEC_M * 256 * sizeof(float));
        cudaMalloc(&g_ag_id,   MAX_DEC_M * 256 * sizeof(int32_t));
        cudaMalloc(&g_tk_cand, MAX_DEC_M * 64 * K_TOPK_FAST * sizeof(TopKLogitPair));
    }
}

} // namespace

void gpu_prealloc_scratch() {
    (void)get_q8_1_buf(131072);
    (void)get_q8_1_inter_buf(4096);
    (void)get_q8_slot_buf(0, 4096);
    ensure_fd_buffers();
    ensure_ag_buffers();
}

uint64_t gpu_scratch_generation() {
    return g_q8_alloc_gen;
}

const DevQ8_1* gpu_get_q8_slot_or_quantize(const float* X, int q8_slot, int M, int K, cudaStream_t stream) {
    size_t n_blks = (size_t)M * (K >> 5);
    if (M < 16 && q8_slot >= 0 && q8_slot < 4) {
        return get_q8_slot_buf(q8_slot, n_blks);
    }
    DevQ8_1* tmp = get_q8_1_buf(n_blks);
    quantize_q8_1_kernel<<<((int)n_blks + 3) / 4, 128, 0, stream>>>(X, tmp, (int)n_blks);
    return tmp;
}

void gpu_linear(const void* W, DType dt, const float* X, float* Y,
                int M, int N, int K, cudaStream_t stream) {
    dispatch_linear<false>(W, dt, X, Y, M, N, K, 1.0f, stream, nullptr);
}

void gpu_linear_q8(const void* W, DType dt, const float* X_fp32, int q8_slot, float* Y,
                   int M, int N, int K, cudaStream_t stream) {
    size_t n_blks = (size_t)M * (K >> 5);
    const DevQ8_1* pre_xq = (M < 16 && q8_slot >= 0 && q8_slot < 4)
        ? get_q8_slot_buf(q8_slot, n_blks)
        : ((M >= 16) ? get_pf_consumer_slot_buf(q8_slot, n_blks) : nullptr);
    dispatch_linear<false>(W, dt, X_fp32, Y, M, N, K, 1.0f, stream, pre_xq);
}

void gpu_linear_accum(const void* W, DType dt, const float* X, float* Y,
                      int M, int N, int K, float scale, cudaStream_t stream) {
    dispatch_linear<true>(W, dt, X, Y, M, N, K, scale, stream, nullptr);
}

void gpu_expert_gate_up_swiglu_soa(const uint8_t* expert_blob, const ExpertLayerLayout& L,
                                   const float* X, float* inter,
                                   int n_ff, int n_embd, cudaStream_t stream) {
    int n_q8 = n_embd >> 5;
    DevQ8_1* xq = get_q8_1_buf((size_t)n_q8);
    quantize_q8_1_kernel<<<(n_q8 + 3) / 4, 128, 0, stream>>>(X, xq, n_q8);
    int blocks = (n_ff + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    expert_gate_up_swiglu_soa_kernel<<<blocks, WARPS_PER_BLK * 32, 0, stream>>>(
        expert_blob, L, xq, inter, n_ff, n_embd);
}

void gpu_expert_down_accum_soa(const uint8_t* expert_blob, const ExpertLayerLayout& L,
                               const float* inter, float* Y_accum, float router_w,
                               int n_embd, int n_ff, cudaStream_t stream) {
    int n_q8 = n_ff >> 5;
    DevQ8_1* iq = get_q8_1_buf((size_t)n_q8);
    quantize_q8_1_kernel<<<(n_q8 + 3) / 4, 128, 0, stream>>>(inter, iq, n_q8);
    int blocks = (n_embd + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    expert_down_accum_soa_kernel<<<blocks, WARPS_PER_BLK * 32, 0, stream>>>(
        expert_blob, L, iq, Y_accum, router_w, n_embd, n_ff);
}

void gpu_expert_forward_batch_soa(const uint8_t* expert_blob, const ExpertLayerLayout& L,
                                  const float* X_all, const int* token_indices, const float* weights,
                                  int n_hit, float* inter_scratch, float* Y_accum_all,
                                  int n_embd, int n_ff, cudaStream_t stream) {
    for (int i = 0; i < n_hit; ++i) {
        int m = token_indices[i];
        gpu_expert_gate_up_swiglu_soa(expert_blob, L, X_all + (size_t)m * n_embd,
                                      inter_scratch, n_ff, n_embd, stream);
        gpu_expert_down_accum_soa(expert_blob, L, inter_scratch,
                                  Y_accum_all + (size_t)m * n_embd, weights[i], n_embd, n_ff, stream);
    }
}

void gpu_expert_forward_batch_soa_dev(const uint8_t* expert_blob, const ExpertLayerLayout& L,
                                      const float* X_all, int q8_slot,
                                      const int32_t* d_token_indices, const float* d_weights,
                                      int n_hit, float* inter_scratch, float* Y_accum_all,
                                      int n_embd, int n_ff, cudaStream_t stream) {
    if (n_hit <= 0) return;

    // Blackwell sm_120 FP16 Tensor Core MoE Batch Path (BM=128 / 64 / 32 -> 2-4x less weight dequant!)
    if (n_hit >= 16 && X_all != nullptr && (n_embd & 255) == 0 && (n_ff & 255) == 0) {
        auto run_bm = [&]<int BM_T>() {
            int threads = (BM_T == 32) ? 128 : 256;
            dim3 g_gu((2 * n_ff + 63) / 64, (n_hit + BM_T - 1) / BM_T);
            if (L.gu_dtype == DType::IQ4_XS) {
                expert_batch_tc_gate_up_swiglu_soa_kernel<DType::IQ4_XS, BM_T><<<g_gu, threads, 0, stream>>>(
                    expert_blob, L, X_all, d_token_indices, n_hit, inter_scratch, n_ff, n_embd);
            } else if (L.gu_dtype == DType::Q4_K) {
                expert_batch_tc_gate_up_swiglu_soa_kernel<DType::Q4_K, BM_T><<<g_gu, threads, 0, stream>>>(
                    expert_blob, L, X_all, d_token_indices, n_hit, inter_scratch, n_ff, n_embd);
            } else {
                expert_batch_tc_gate_up_swiglu_soa_kernel<DType::Q5_K, BM_T><<<g_gu, threads, 0, stream>>>(
                    expert_blob, L, X_all, d_token_indices, n_hit, inter_scratch, n_ff, n_embd);
            }

            dim3 g_dn((n_embd + 63) / 64, (n_hit + BM_T - 1) / BM_T);
            if (L.d_dtype == DType::Q4_K) {
                expert_batch_tc_down_accum_soa_kernel<DType::Q4_K, BM_T><<<g_dn, threads, 0, stream>>>(
                    expert_blob, L, inter_scratch, d_token_indices, d_weights, n_hit, Y_accum_all, n_embd, n_ff);
            } else if (L.d_dtype == DType::IQ4_XS) {
                expert_batch_tc_down_accum_soa_kernel<DType::IQ4_XS, BM_T><<<g_dn, threads, 0, stream>>>(
                    expert_blob, L, inter_scratch, d_token_indices, d_weights, n_hit, Y_accum_all, n_embd, n_ff);
            } else {
                expert_batch_tc_down_accum_soa_kernel<DType::Q5_K, BM_T><<<g_dn, threads, 0, stream>>>(
                    expert_blob, L, inter_scratch, d_token_indices, d_weights, n_hit, Y_accum_all, n_embd, n_ff);
            }
        };
        if (n_hit >= 96)      run_bm.template operator()<128>();
        else if (n_hit >= 32) run_bm.template operator()<64>();
        else                  run_bm.template operator()<32>();
        return;
    }

    constexpr int BM = 8;
    const DevQ8_1* xq = nullptr;
    const int32_t* gu_tok_ids = d_token_indices;
    if (X_all != nullptr) {
        // Compact gather-quantize ONLY the n_hit (< 16) rows -> < 1.5 us, works for ANY M up to 2048 without Q8_SLOT!
        int blocks_per_row = n_embd >> 5;
        int n_q8 = n_hit * blocks_per_row;
        DevQ8_1* tmp_xq = get_q8_1_buf((size_t)n_q8);
        quantize_q8_1_gather_kernel<<<(n_q8 + 3) / 4, 128, 0, stream>>>(
            X_all, d_token_indices, tmp_xq, n_hit, blocks_per_row);
        xq = tmp_xq;
        gu_tok_ids = nullptr;
    } else if (q8_slot >= 0 && q8_slot < 4) {
        xq = get_q8_slot_buf(q8_slot, 4096);
    }
    dim3 g_gu((n_ff + WARPS_PER_BLK - 1) / WARPS_PER_BLK, (n_hit + BM - 1) / BM);
    expert_batch_gate_up_swiglu_soa_kernel<BM><<<g_gu, WARPS_PER_BLK * 32, 0, stream>>>(
        expert_blob, L, xq, gu_tok_ids, n_hit, inter_scratch, n_ff, n_embd);

    int n_iq = n_hit * (n_ff >> 5);
    DevQ8_1* iq = get_q8_1_inter_buf((size_t)n_iq);
    quantize_q8_1_kernel<<<(n_iq + 3) / 4, 128, 0, stream>>>(inter_scratch, iq, n_iq);

    dim3 g_dn((n_embd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, (n_hit + BM - 1) / BM);
    expert_batch_down_accum_soa_kernel<BM><<<g_dn, WARPS_PER_BLK * 32, 0, stream>>>(
        expert_blob, L, iq, d_token_indices, d_weights, n_hit, Y_accum_all, n_embd, n_ff);
}

void gpu_hc_init(const float* tok_embd, float* res_hc, int M, int n_embd, int hc, cudaStream_t stream) {
    int n = M * hc * n_embd;
    hc_init_kernel<<<(n + 255) / 256, 256, 0, stream>>>(tok_embd, res_hc, M, n_embd, hc);
}

namespace {
__global__ void tok_embd_gather_kernel(
    const void* __restrict__ table, DType dt, const int32_t* __restrict__ tokens,
    float* __restrict__ tok_out, float* __restrict__ res_hc_out,
    int M, int n_vocab, int pad_id, int n_embd, int hc) {
    int m = blockIdx.x;
    if (m >= M) return;
    int32_t tid_tok = tokens[m];
    if (tid_tok < 0 || tid_tok >= n_vocab) tid_tok = pad_id;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    auto write_val = [&](int col, float val) {
        if (tok_out) tok_out[(size_t)m * n_embd + col] = val;
        if (res_hc_out) {
            size_t base = (size_t)m * hc * n_embd + col;
            for (int c = 0; c < hc; ++c) res_hc_out[base + (size_t)c * n_embd] = val;
        }
    };

    if (dt == DType::Q5_K) {
        int nb = n_embd >> 8;
        const BlockQ5_K* row = static_cast<const BlockQ5_K*>(table) + (size_t)tid_tok * nb;
        for (int sb = wid; sb < nb; sb += 8) {
            const BlockQ5_K* b = row + sb;
            float d    = d_fp16_to_f32(b->d);
            float dmin = d_fp16_to_f32(b->dmin);
            uint8_t s_local[12];
            #pragma unroll
            for (int k = 0; k < 12; ++k) s_local[k] = b->scales[k];
            uint32_t s0 = (uint32_t)s_local[0] | ((uint32_t)s_local[1] << 8) | ((uint32_t)s_local[2] << 16) | ((uint32_t)s_local[3] << 24);
            uint32_t s1 = (uint32_t)s_local[4] | ((uint32_t)s_local[5] << 8) | ((uint32_t)s_local[6] << 16) | ((uint32_t)s_local[7] << 24);
            uint32_t s2 = (uint32_t)s_local[8] | ((uint32_t)s_local[9] << 8) | ((uint32_t)s_local[10] << 16) | ((uint32_t)s_local[11] << 24);
            uint8_t qh_b = b->qh[lane];
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                uint8_t sc1, mn1, sc2, mn2;
                d_get_scale_min_k4_u32(grp * 2 + 0, s0, s1, s2, sc1, mn1);
                d_get_scale_min_k4_u32(grp * 2 + 1, s0, s1, s2, sc2, mn2);
                float d1 = d * (float)sc1, m1 = dmin * (float)mn1;
                float d2 = d * (float)sc2, m2 = dmin * (float)mn2;
                uint8_t ql_b = b->qs[grp * 32 + lane];
                int q_lo = (ql_b & 0x0F) | (((qh_b >> (2 * grp))     & 1) << 4);
                int q_hi = (ql_b >> 4)   | (((qh_b >> (2 * grp + 1)) & 1) << 4);
                write_val(sb * 256 + grp * 64 + lane,      d1 * (float)q_lo - m1);
                write_val(sb * 256 + grp * 64 + 32 + lane, d2 * (float)q_hi - m2);
            }
        }
    } else if (dt == DType::Q6_K) {
        int nb = n_embd >> 8;
        const BlockQ6_K* row = static_cast<const BlockQ6_K*>(table) + (size_t)tid_tok * nb;
        for (int sb = wid; sb < nb; sb += 8) {
            const BlockQ6_K* b = row + sb;
            float d = d_fp16_to_f32(b->d);
            int is = lane >> 4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* ql = b->ql + h * 64;
                const uint8_t* qh = b->qh + h * 32;
                const int8_t*  sc = b->scales + h * 8;
                uint8_t ql0 = ql[lane], ql1 = ql[lane + 32], qhb = qh[lane];
                int q1 = (int)((ql0 & 0x0F) | (((qhb >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql1 & 0x0F) | (((qhb >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql0 >> 4)   | (((qhb >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql1 >> 4)   | (((qhb >> 6) & 3) << 4)) - 32;
                int base = sb * 256 + h * 128 + lane;
                write_val(base +  0, d * (float)sc[is + 0] * (float)q1);
                write_val(base + 32, d * (float)sc[is + 2] * (float)q2);
                write_val(base + 64, d * (float)sc[is + 4] * (float)q3);
                write_val(base + 96, d * (float)sc[is + 6] * (float)q4);
            }
        }
    } else if (dt == DType::Q4_K) {
        int nb = n_embd >> 8;
        const BlockQ4_K* row = static_cast<const BlockQ4_K*>(table) + (size_t)tid_tok * nb;
        for (int sb = wid; sb < nb; sb += 8) {
            const BlockQ4_K* b = row + sb;
            float d    = d_fp16_to_f32(b->d);
            float dmin = d_fp16_to_f32(b->dmin);
            uint8_t s_local[12];
            #pragma unroll
            for (int k = 0; k < 12; ++k) s_local[k] = b->scales[k];
            uint32_t s0 = (uint32_t)s_local[0] | ((uint32_t)s_local[1] << 8) | ((uint32_t)s_local[2] << 16) | ((uint32_t)s_local[3] << 24);
            uint32_t s1 = (uint32_t)s_local[4] | ((uint32_t)s_local[5] << 8) | ((uint32_t)s_local[6] << 16) | ((uint32_t)s_local[7] << 24);
            uint32_t s2 = (uint32_t)s_local[8] | ((uint32_t)s_local[9] << 8) | ((uint32_t)s_local[10] << 16) | ((uint32_t)s_local[11] << 24);
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                uint8_t sc1, mn1, sc2, mn2;
                d_get_scale_min_k4_u32(grp * 2 + 0, s0, s1, s2, sc1, mn1);
                d_get_scale_min_k4_u32(grp * 2 + 1, s0, s1, s2, sc2, mn2);
                uint8_t ql_b = b->qs[grp * 32 + lane];
                write_val(sb * 256 + grp * 64 + lane,      d * (float)sc1 * (float)(ql_b & 0x0F) - dmin * (float)mn1);
                write_val(sb * 256 + grp * 64 + 32 + lane, d * (float)sc2 * (float)(ql_b >> 4)   - dmin * (float)mn2);
            }
        }
    } else if (dt == DType::Q8_0) {
        int nb = n_embd >> 5;
        const BlockQ8_0* row = static_cast<const BlockQ8_0*>(table) + (size_t)tid_tok * nb;
        for (int b = wid; b < nb; b += 8) {
            float d = d_fp16_to_f32(row[b].d);
            write_val(b * 32 + lane, d * (float)row[b].qs[lane]);
        }
    } else if (dt == DType::F16) {
        const uint16_t* row = static_cast<const uint16_t*>(table) + (size_t)tid_tok * n_embd;
        for (int col = tid; col < n_embd; col += 256) write_val(col, d_fp16_to_f32(row[col]));
    } else if (dt == DType::BF16) {
        const uint16_t* row = static_cast<const uint16_t*>(table) + (size_t)tid_tok * n_embd;
        for (int col = tid; col < n_embd; col += 256) write_val(col, d_bf16_to_f32(row[col]));
    } else if (dt == DType::F32) {
        const float* row = static_cast<const float*>(table) + (size_t)tid_tok * n_embd;
        for (int col = tid; col < n_embd; col += 256) write_val(col, row[col]);
    }
}
} // namespace

void gpu_tok_embd_gather(
    const void* d_tok_table_mapped, DType dt, const int32_t* d_tokens,
    float* d_tok_out, float* d_res_hc_out,
    int M, int n_vocab, int pad_id, int n_embd, int hc, cudaStream_t stream) {
    if (M <= 0) return;
    tok_embd_gather_kernel<<<M, 256, 0, stream>>>(
        d_tok_table_mapped, dt, d_tokens, d_tok_out, d_res_hc_out, M, n_vocab, pad_id, n_embd, hc);
}

void gpu_hc_grouped_rms_norm(const float* x, const float* w_norm, float* xn,
                             int M, int hc, int n_embd, float eps, cudaStream_t stream) {
    size_t nb = (size_t)M * hc * (n_embd >> 5);
    DevQ8_1* q8 = (M < 16) ? get_q8_slot_buf(Q8_SLOT_XN, nb) : get_pf_producer_slot_buf(Q8_SLOT_XN, nb);
    hc_grouped_rms_norm_kernel<<<M * hc, 256, 0, stream>>>(x, w_norm, xn, q8, M, hc, n_embd, eps);
}

void gpu_hc_combine_and_norm(float* res_hc, const float* block_out, const float* inject,
                             const float* next_w_norm, float* xn_out,
                             int M, int hc, int n_embd, float eps, cudaStream_t stream) {
    size_t nb = (size_t)M * hc * (n_embd >> 5);
    DevQ8_1* q8 = (M < 16) ? get_q8_slot_buf(Q8_SLOT_XN, nb) : get_pf_producer_slot_buf(Q8_SLOT_XN, nb);
    hc_combine_and_norm_kernel<<<M * hc, 256, 0, stream>>>(
        res_hc, block_out, inject, next_w_norm, xn_out, q8, M, hc, n_embd, eps);
}

void gpu_hc_scale_silu_split(const float* lo_inject, float* lo_silu, float* inject,
                             int M, int hc_lr, int hc, cudaStream_t stream) {
    size_t nb = (size_t)M * (hc_lr >> 5);
    DevQ8_1* q8 = (M < 16) ? get_q8_slot_buf(Q8_SLOT_LO, nb) : get_pf_producer_slot_buf(Q8_SLOT_LO, nb);
    hc_scale_silu_split_kernel<<<M, hc_lr, 0, stream>>>(lo_inject, lo_silu, inject, q8, M, hc_lr, hc);
}

void gpu_hc_scale_silu(const float* lo_in, float* lo_silu, int M, int hc_lr, int hc, cudaStream_t stream) {
    size_t nb = (size_t)M * (hc_lr >> 5);
    DevQ8_1* q8 = (M < 16) ? get_q8_slot_buf(Q8_SLOT_LO, nb) : get_pf_producer_slot_buf(Q8_SLOT_LO, nb);
    hc_scale_silu_kernel<<<M, hc_lr, 0, stream>>>(lo_in, lo_silu, q8, M, hc_lr, 1.0f / (float)hc);
}

void gpu_hc_gate_collapse(const float* xn, const float* gate, float* mixed,
                          int M, int hc, int n_embd, cudaStream_t stream) {
    int n = M * n_embd;
    size_t nb = (size_t)(n >> 5);
    DevQ8_1* q8 = (M < 16) ? get_q8_slot_buf(Q8_SLOT_MIXED, nb) : get_pf_producer_slot_buf(Q8_SLOT_MIXED, nb);
    hc_gate_collapse_kernel<<<(n + 255) / 256, 256, 0, stream>>>(xn, gate, mixed, q8, M, hc, n_embd);
}

void gpu_hc_combine(float* res_hc, const float* block_out, const float* inject,
                    int M, int hc, int n_embd, cudaStream_t stream) {
    int n = M * hc * n_embd;
    hc_combine_kernel<<<(n + 255) / 256, 256, 0, stream>>>(res_hc, block_out, inject, M, hc, n_embd);
}

void gpu_hc_scale_silu_split_q8(const float* lo_inject, float* lo_silu, int lo_q8_slot,
                                float* inject, int M, int hc_lr, int hc, cudaStream_t stream) {
    if (M <= 0) return;
    size_t nb = (size_t)M * (hc_lr >> 5);
    DevQ8_1* q8 = nullptr;
    if (lo_q8_slot >= 0 && lo_q8_slot < 4) {
        q8 = (M < 16) ? get_q8_slot_buf(lo_q8_slot, nb) : get_pf_producer_slot_buf(lo_q8_slot, nb);
    }
    if (hc_lr == 256 && M <= 8) {
        if (inject != nullptr) {
            hc_scale_silu_split_q8_single_cta_kernel<true><<<1, 256, 0, stream>>>(
                lo_inject, lo_silu, q8, inject, M, hc);
        } else {
            hc_scale_silu_split_q8_single_cta_kernel<false><<<1, 256, 0, stream>>>(
                lo_inject, lo_silu, q8, nullptr, M, hc);
        }
        return;
    }
    if (inject != nullptr) {
        hc_scale_silu_split_kernel<<<M, hc_lr, 0, stream>>>(lo_inject, lo_silu, inject, q8, M, hc_lr, hc);
    } else {
        hc_scale_silu_kernel<<<M, hc_lr, 0, stream>>>(lo_inject, lo_silu, q8, M, hc_lr, 1.0f / (float)hc);
    }
}

void gpu_hc_up_gate_collapse_q8(const void* w_up, DType up_dt, const float* lo_silu, int lo_q8_slot,
                                const float* d_xn, float* d_mixed_out, int mixed_q8_slot,
                                float* d_gate_tmp, int M, int hc, int n_embd, int hc_lr,
                                cudaStream_t stream) {
    if (M <= 0) return;
    if (up_dt == DType::Q6_K && hc == 4 && hc_lr == 256 && (n_embd & 31) == 0 &&
        M >= 1 && M <= 8 && (((uintptr_t)w_up & 1u) == 0u)) {
        const size_t n_lo_blks = (size_t)M * 8;
        const DevQ8_1* xq = nullptr;
        if (lo_q8_slot >= 0 && lo_q8_slot < 4) {
            xq = get_q8_slot_buf(lo_q8_slot, n_lo_blks);
        } else {
            DevQ8_1* tmp_xq = get_q8_1_buf(n_lo_blks);
            quantize_q8_1_kernel<<<((int)n_lo_blks + 3) / 4, 128, 0, stream>>>(lo_silu, tmp_xq, (int)n_lo_blks);
            xq = tmp_xq;
        }
        DevQ8_1* q8_mixed = (mixed_q8_slot >= 0 && mixed_q8_slot < 4)
            ? get_q8_slot_buf(mixed_q8_slot, (size_t)M * (n_embd >> 5))
            : nullptr;
        const int grid = n_embd >> 5;
        const bool aligned16 = (((uintptr_t)w_up & 15u) == 0u);
        const auto* w6 = static_cast<const BlockQ6_K*>(w_up);
        if (M == 1) {
            hc_up_gate_collapse_q6k_8lpc_kernel<1><<<grid, 256, 0, stream>>>(w6, xq, d_xn, d_mixed_out, q8_mixed, M, n_embd);
        } else if (M == 2) {
            hc_up_gate_collapse_q6k_8lpc_kernel<2><<<grid, 256, 0, stream>>>(w6, xq, d_xn, d_mixed_out, q8_mixed, M, n_embd);
        } else if (M == 3) {
            hc_up_gate_collapse_q6k_8lpc_kernel<3><<<grid, 256, 0, stream>>>(w6, xq, d_xn, d_mixed_out, q8_mixed, M, n_embd);
        } else if (M == 4) {
            hc_up_gate_collapse_q6k_8lpc_kernel<4><<<grid, 256, 0, stream>>>(w6, xq, d_xn, d_mixed_out, q8_mixed, M, n_embd);
        } else if (M == 5) {
            if (aligned16) hc_up_gate_collapse_q6k_zoshfl_kernel<5><<<grid, 256, 0, stream>>>(w6, xq, d_xn, d_mixed_out, q8_mixed, M, n_embd);
            else           hc_up_gate_collapse_q6k_8lpc_kernel<5><<<grid, 256, 0, stream>>>(w6, xq, d_xn, d_mixed_out, q8_mixed, M, n_embd);
        } else {
            if (aligned16) hc_up_gate_collapse_q6k_zoshfl_kernel<8><<<grid, 256, 0, stream>>>(w6, xq, d_xn, d_mixed_out, q8_mixed, M, n_embd);
            else           hc_up_gate_collapse_q6k_8lpc_kernel<8><<<grid, 256, 0, stream>>>(w6, xq, d_xn, d_mixed_out, q8_mixed, M, n_embd);
        }
        return;
    }
    // Fallback for non-Q6_K / prefill (M > 8) / arbitrary dims
    gpu_linear_q8(w_up, up_dt, lo_silu, lo_q8_slot, d_gate_tmp, M, hc * n_embd, hc_lr, stream);
    const int n = M * n_embd;
    const size_t nb = (size_t)(n >> 5);
    DevQ8_1* q8_m = nullptr;
    if (mixed_q8_slot >= 0 && mixed_q8_slot < 4) {
        q8_m = (M < 16) ? get_q8_slot_buf(mixed_q8_slot, nb) : get_pf_producer_slot_buf(mixed_q8_slot, nb);
    }
    hc_gate_collapse_kernel<<<(n + 255) / 256, 256, 0, stream>>>(d_xn, d_gate_tmp, d_mixed_out, q8_m, M, hc, n_embd);
}

void gpu_ple_apply(float* res_hc,
                   const float* key, const float* value,
                   const float* norm_key, const float* norm_query, const float* norm_conv,
                   const void* conv_w, DType conv_w_dt,
                   float* conv_state,
                   float* scratch_norm_gated,
                   int M, int hc, int n_embd, int kern, int dil, float eps,
                   cudaStream_t stream,
                   float* ckpt_base, size_t ckpt_stride_elems, int max_ckpts) {
    int hc_dim = hc * n_embd;
    float* gated = scratch_norm_gated;
    float* norm_gated = scratch_norm_gated + (size_t)M * hc_dim;
    ple_gate_and_norm_kernel<<<M * hc, 256, 0, stream>>>(
        res_hc, key, value, norm_key, norm_query, norm_conv,
        gated, norm_gated, M, hc, n_embd, eps);
    int blocks = (hc_dim + 255) / 256;
    int mc = (max_ckpts > 0) ? max_ckpts : (M - 1);
    if (conv_w_dt == DType::BF16) {
        ple_dilated_conv_add_kernel<true><<<blocks, 256, 0, stream>>>(
            res_hc, gated, norm_gated, (const uint16_t*)conv_w, conv_state,
            ckpt_base, ckpt_stride_elems, mc, M, hc_dim, kern, dil);
    } else {
        ple_dilated_conv_add_kernel<false><<<blocks, 256, 0, stream>>>(
            res_hc, gated, norm_gated, (const uint16_t*)conv_w, conv_state,
            ckpt_base, ckpt_stride_elems, mc, M, hc_dim, kern, dil);
    }
}

void gpu_deltanet_conv_silu_l2_gate(
    const float* qkvz, const float* ba, const float* conv_w,
    const float* ssm_dt, const float* ssm_a, float* conv_state,
    float* q_out, float* k_out, float* v_out, float* g_out, float* beta_out,
    int M, int H_k, int H_v, int S, int kern, float eps, cudaStream_t stream,
    float* ckpt_base, size_t ckpt_stride_elems, int max_ckpts,
    float* commit_conv_out) {
    int key_dim  = H_k * S;
    int val_dim  = H_v * S;
    int conv_dim = 2 * key_dim + val_dim;
    int mc = (max_ckpts > 0) ? max_ckpts : (M - 1);
    static const bool gdn_fused = [] {
        const char* e = std::getenv("Q4E_GDN_FUSED");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    if (gdn_fused && M <= 16 && S == 128 && kern == 4 && H_v <= 32) {
        q4e_launch_pdl(deltanet_conv_l2norm_gb_kernel, dim3((unsigned)(H_k + H_v)), dim3(128), 0, stream,
                       qkvz, ba, conv_w, ssm_dt, ssm_a, conv_state,
                       q_out, k_out, v_out, g_out, beta_out,
                       ckpt_base, ckpt_stride_elems, mc, M, H_k, H_v, eps, commit_conv_out);
        return;
    }
    deltanet_conv_silu_kernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        qkvz, conv_w, conv_state, q_out, k_out, v_out, ckpt_base, ckpt_stride_elems, mc,
        M, key_dim, val_dim, conv_dim, kern);
    deltanet_l2_norm_and_gb_kernel<<<M * H_k, 32, 0, stream>>>(
        q_out, k_out, ba, ssm_dt, ssm_a, g_out, beta_out, M, H_k, H_v, S, eps);
}

void gpu_deltanet_recurrence_gated_norm(
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    const float* qkvz, const float* ssm_norm, uint16_t* ssm_state, float* out,
    int M, int H_k, int H_v, int S, int conv_dim, float eps, cudaStream_t stream,
    uint16_t* ckpt_base, size_t ckpt_stride_elems, int max_ckpts,
    bool read_only_state) {
    static const bool gdn_fused = [] {
        const char* e = std::getenv("Q4E_GDN_FUSED");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    if (gdn_fused && M <= 16 && S == 128) {
        size_t nb_out = (size_t)M * H_v * (S >> 5);
        DevQ8_1* q8 = (M < 16) ? get_q8_slot_buf(Q8_SLOT_ATTN_OUT, nb_out) : get_pf_producer_slot_buf(Q8_SLOT_ATTN_OUT, nb_out);
        int mc = (max_ckpts > 0) ? max_ckpts : (M - 1);
        q4e_launch_pdl(deltanet_rec_gated_norm_q8_kernel, dim3((unsigned)H_v), dim3(512), 0, stream,
                       q, k, v, g, beta, qkvz, ssm_norm, ssm_state, out, q8,
                       ckpt_base, ckpt_stride_elems, mc, M, H_k, H_v, conv_dim, eps, read_only_state);
        return;
    }
    if (M >= 64 && S == 128 && ckpt_base == nullptr) {
        int n_chunks = M / 32;
        int M_chunk  = n_chunks * 32;
        dim3 cgrid(2, H_v);
        deltanet_chunkwise_tc_kernel<<<cgrid, 256, 0, stream>>>(
            q, k, v, g, beta, ssm_state, out, n_chunks, H_k, H_v);
        int M_rem = M - M_chunk;
        if (M_rem > 0) {
            dim3 grid((S + 3) / 4, H_v);
            deltanet_recurrence_kernel<<<grid, 128, 0, stream>>>(
                q + (size_t)M_chunk * H_k * S,
                k + (size_t)M_chunk * H_k * S,
                v + (size_t)M_chunk * H_v * S,
                g + (size_t)M_chunk * H_v,
                beta + (size_t)M_chunk * H_v,
                ssm_state,
                out + (size_t)M_chunk * H_v * S,
                nullptr, 0, 0, M_rem, H_k, H_v, S);
        }
    } else {
        dim3 grid((S + 3) / 4, H_v);
        int mc = (max_ckpts > 0) ? max_ckpts : (M - 1);
        deltanet_recurrence_kernel<<<grid, 128, 0, stream>>>(
            q, k, v, g, beta, ssm_state, out, ckpt_base, ckpt_stride_elems, mc, M, H_k, H_v, S);
    }
    size_t nb_out = (size_t)M * H_v * (S >> 5);
    DevQ8_1* q8 = (M < 16) ? get_q8_slot_buf(Q8_SLOT_ATTN_OUT, nb_out) : get_pf_producer_slot_buf(Q8_SLOT_ATTN_OUT, nb_out);
    deltanet_gated_norm_kernel<<<M * H_v, 32, 0, stream>>>(
        out, qkvz, ssm_norm, q8, M, H_v, S, conv_dim, eps);
}

void gpu_deltanet_commit_deferred(
    uint16_t* ssm_pool, float* conv_pool,
    const float* commit_k, const float* commit_v,
    const float* commit_g, const float* commit_beta,
    const float* commit_conv,
    int n_recr, int n_commit, int max_m,
    int H_k, int H_v, int S, int conv_dim,
    cudaStream_t stream) {
    if (n_recr <= 0 || n_commit <= 0 || S != 128) return;
    dim3 g_conv((unsigned)((conv_dim + 255) / 256), (unsigned)n_recr);
    conv_commit_all_layers_kernel<<<g_conv, 256, 0, stream>>>(
        conv_pool, commit_conv, n_recr, n_commit, max_m, conv_dim);
    dim3 g_ssm((unsigned)H_v, (unsigned)n_recr);
    deltanet_commit_all_layers_kernel<<<g_ssm, 512, 0, stream>>>(
        ssm_pool, commit_k, commit_v, commit_g, commit_beta,
        n_recr, n_commit, max_m, H_k, H_v);
}

void gpu_qsa_qkv_norm_imrope_kv_store(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, float* gate_out, void* k_cache, void* v_cache,
    void* k_spill, void* v_spill, int vram_kv_cap, int kv_quant,
    int start_pos, int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_freq_base, float eps, cudaStream_t stream,
    const int32_t* d_pos_ptr, size_t kv_chunk_stride) {
    qsa_q_norm_rope_kernel<<<M * n_head, 32, 0, stream>>>(
        q_full, q_norm_w, q_out, gate_out, start_pos, d_pos_ptr, M, n_head, head_dim, rope_dim, rope_freq_base, eps);
    qsa_kv_norm_rope_store_kernel<<<M * n_head_kv, 32, 0, stream>>>(
        k_in, v_in, k_norm_w, k_cache, v_cache, k_spill, v_spill, vram_kv_cap, kv_quant, kv_chunk_stride,
        start_pos, d_pos_ptr, M, n_head_kv, head_dim, rope_dim, rope_freq_base, eps);
}

void gpu_qsa_indexer_update_and_select(
    const float* idx_q_raw, const float* idx_k_raw,
    const float* idx_q_norm, const float* idx_k_norm,
    float* raw_k_cache, uint16_t* pooled_k_cache,
    float* scores_scratch, int32_t* sel_pos_out, int32_t* sel_cnt_out,
    int start_pos, int M, int n_idx_h, int idx_dim, int kpool, int top_k, int rope_dim,
    float rope_freq_base, float eps, cudaStream_t stream,
    const int32_t* d_pos_ptr) {
    int n_raw = M * idx_dim;
    qsa_indexer_store_raw_kernel<<<(n_raw + 255) / 256, 256, 0, stream>>>(
        idx_k_raw, raw_k_cache, start_pos, d_pos_ptr, M, idx_dim);

    int max_sel = top_k + kpool;
    if (d_pos_ptr != nullptr) {
        int max_new_pools = (M + kpool - 1) / kpool + 1;
        qsa_indexer_pool_blocks_kernel<<<max_new_pools, 32, 0, stream>>>(
            raw_k_cache, idx_k_norm, pooled_k_cache, 0, max_new_pools, d_pos_ptr,
            M, kpool, idx_dim, rope_dim, rope_freq_base, eps);
        qsa_indexer_q_norm_rope_kernel<<<M * n_idx_h, 32, 0, stream>>>(
            const_cast<float*>(idx_q_raw), idx_q_norm, 0, d_pos_ptr,
            M, n_idx_h, idx_dim, kpool, top_k, rope_dim, rope_freq_base, eps);
        dim3 sgrid(128, M);
        qsa_indexer_score_kernel<<<sgrid, 256, 0, stream>>>(
            idx_q_raw, pooled_k_cache, scores_scratch, 0, d_pos_ptr,
            M, 0, n_idx_h, idx_dim, kpool, top_k);
        qsa_indexer_topk_select_kernel<<<M, 256, 0, stream>>>(
            scores_scratch, sel_pos_out, sel_cnt_out, 0, d_pos_ptr,
            M, 0, kpool, top_k, max_sel);
        return;
    }

    int prev_pools  = start_pos / kpool;
    int total_pools = (start_pos + M) / kpool;
    int n_new_pools = total_pools - prev_pools;
    if (n_new_pools > 0) {
        qsa_indexer_pool_blocks_kernel<<<n_new_pools, 32, 0, stream>>>(
            raw_k_cache, idx_k_norm, pooled_k_cache,
            prev_pools, n_new_pools, nullptr, M, kpool, idx_dim, rope_dim, rope_freq_base, eps);
    }

    if (total_pools <= top_k / kpool) {
        qsa_indexer_topk_select_kernel<<<M, 256, 0, stream>>>(
            scores_scratch, sel_pos_out, sel_cnt_out,
            start_pos, nullptr, M, std::max(1, total_pools), kpool, top_k, max_sel);
        return;
    }

    qsa_indexer_q_norm_rope_kernel<<<M * n_idx_h, 32, 0, stream>>>(
        const_cast<float*>(idx_q_raw), idx_q_norm, start_pos, nullptr,
        M, n_idx_h, idx_dim, kpool, top_k, rope_dim, rope_freq_base, eps);

    // Sub-chunk scoring/selection by 128 tokens so d_idx_scr_ stays <= 32 MB even for M=4096 at 256K ctx!
    for (int m0 = 0; m0 < M; m0 += 128) {
        int m_sub = std::min(128, M - m0);
        if (m_sub >= 16 && idx_dim == 128 && n_idx_h == 4) {
            dim3 tc_grid((total_pools + 63) / 64, (m_sub + 63) / 64);
            qsa_indexer_score_tc_kernel<<<tc_grid, 128, 0, stream>>>(
                idx_q_raw + (size_t)m0 * n_idx_h * idx_dim, pooled_k_cache, scores_scratch,
                start_pos + m0, m_sub, total_pools, kpool);
        } else {
            dim3 sgrid((total_pools + 7) / 8, m_sub);
            qsa_indexer_score_kernel<<<sgrid, 256, 0, stream>>>(
                idx_q_raw + (size_t)m0 * n_idx_h * idx_dim, pooled_k_cache, scores_scratch, start_pos + m0, nullptr,
                m_sub, total_pools, n_idx_h, idx_dim, kpool, top_k);
        }

        qsa_indexer_topk_select_kernel<<<m_sub, 256, 0, stream>>>(
            scores_scratch, sel_pos_out + (size_t)m0 * max_sel, sel_cnt_out + m0,
            start_pos + m0, nullptr, m_sub, total_pools, kpool, top_k, max_sel);
    }
}

void gpu_qsa_sparse_attn_gated(
    const float* q, const float* gate,
    const void* k_cache, const void* v_cache,
    const void* k_spill, const void* v_spill,
    int vram_kv_cap, int kv_quant,
    const int32_t* sel_pos, const int32_t* sel_cnt, int max_sel,
    float* out, int start_pos, int M, int n_head, int n_head_kv, int head_dim,
    cudaStream_t stream,
    const int32_t* d_pos_ptr,
    uint16_t* kv_fp16_tmp,
    int kv_fp16_cap,
    size_t kv_chunk_stride) {
    int G = n_head / n_head_kv;
    if (M >= 16 && head_dim == 256 && G == 8 && d_pos_ptr == nullptr) {
        g_pf_slot_valid[Q8_SLOT_ATTN_OUT] = false;
        const void* kc_use = k_cache;
        const void* vc_use = v_cache;
        const void* ks_use = k_spill;
        const void* vs_use = v_spill;
        int vcap_use = vram_kv_cap;
        int q_use = kv_quant;
        bool head_major = false;
        size_t stride_use = kv_chunk_stride;
        int total_tok = start_pos + M;
        if (kv_quant != 0 && kv_fp16_tmp != nullptr && total_tok > 0 && total_tok <= kv_fp16_cap) {
            size_t half_elems = (size_t)kv_fp16_cap * n_head_kv * head_dim;
            uint16_t* k_f16 = kv_fp16_tmp;
            uint16_t* v_f16 = kv_fp16_tmp + half_elems;
            int total_blks = total_tok * n_head_kv * (head_dim >> 5);
            dequant_kv_to_fp16_kernel<<<(total_blks + 255) / 256, 256, 0, stream>>>(
                k_cache, v_cache, k_spill, v_spill, vram_kv_cap, kv_quant, kv_chunk_stride,
                total_tok, kv_fp16_cap, n_head_kv, head_dim, k_f16, v_f16);
            kc_use = k_f16; vc_use = v_f16;
            ks_use = nullptr; vs_use = nullptr;
            vcap_use = kv_fp16_cap;
            q_use = 0;
            head_major = true;
            stride_use = 0;
        }
        if (total_tok <= 65536 && max_sel <= 2056) {
            dim3 mq_grid((M + 3) / 4, n_head_kv);
            qsa_flash_prefill_mq_tc_kernel<<<mq_grid, 256, 0, stream>>>(
                q, gate, kc_use, vc_use, ks_use, vs_use, vcap_use, q_use, head_major, stride_use,
                sel_pos, sel_cnt, max_sel, out, start_pos, M, n_head, n_head_kv);
        } else {
            dim3 tc_grid(M, n_head_kv);
            qsa_flash_prefill_tc_kernel<<<tc_grid, 128, 0, stream>>>(
                q, gate, kc_use, vc_use, ks_use, vs_use, vcap_use, q_use, head_major, stride_use,
                sel_pos, sel_cnt, max_sel, out, start_pos, M, n_head, n_head_kv, head_dim);
        }
        return;
    }
    int n_splits = (M <= FD_MAX_M && n_head <= FD_MAX_HEADS) ? FD_MAX_SPLITS : 1;
    DevQ8_1* q8_out = (M < 16) ? get_q8_slot_buf(Q8_SLOT_ATTN_OUT, (size_t)M * n_head * (head_dim >> 5)) : nullptr;
    if (n_splits > 1) ensure_fd_buffers();

    dim3 grid(n_splits, n_head_kv, M);
    int threads = std::max(G * 32, head_dim); // 256 for G=8, head_dim=256!
    qsa_flash_decode_split_kernel<<<grid, threads, 0, stream>>>(
        q, gate, k_cache, v_cache, k_spill, v_spill, vram_kv_cap, kv_quant, kv_chunk_stride,
        sel_pos, sel_cnt, max_sel, out, q8_out, g_fd_m, g_fd_l, g_fd_o,
        start_pos, d_pos_ptr, M, n_head, n_head_kv, head_dim, n_splits);
    if (n_splits > 1) {
        dim3 rgrid(n_head, M);
        qsa_flash_decode_reduce_kernel<<<rgrid, 32, 0, stream>>>(
            g_fd_m, g_fd_l, g_fd_o, gate, out, q8_out, M, n_head, head_dim, n_splits);
    }
}

void gpu_moe_router_topk(const float* logits, int32_t* top_ids, float* top_weights,
                         int M, int n_exp, int top_k, cudaStream_t stream) {
    moe_router_topk_kernel<<<M, 256, 0, stream>>>(logits, top_ids, top_weights, M, n_exp, top_k);
}

void gpu_moe_router_dispatch_all_gpu(
    const float* logits,
    const uint8_t* const* d_exp_ptrs_layer,
    GpuHotDispatch* d_disp,
    int M, int n_exp, int top_k, cudaStream_t stream) {
    moe_router_dispatch_all_gpu_kernel<<<1, 256, 0, stream>>>(
        logits, d_exp_ptrs_layer, d_disp, M, n_exp, top_k);
}

void gpu_moe_router_publish_mailbox(
    const float* logits, const float* mixed_x,
    const uint8_t* const* d_hot_ptrs_layer,
    GpuHotDispatch* d_disp, MoeMailboxSlot* d_mb_mapped,
    int layer, int M, int n_exp, int top_k, int n_embd, uint32_t seq,
    cudaStream_t stream,
    const uint32_t* d_base_seq_ptr,
    float cold_skip_min_w) {
    q4e_launch_pdl(moe_router_topk_mailbox_kernel, dim3(1), dim3(256), 0, stream,
                   logits, mixed_x, d_hot_ptrs_layer, d_disp, d_mb_mapped,
                   layer, M, n_exp, top_k, n_embd, seq, d_base_seq_ptr, cold_skip_min_w);
}

// P0: cross-layer L3 prefetch hint. Reads predicted router logits [M, 256] produced
// one layer earlier (right after layer l-1's real router), computes ALL M tokens'
// exact Top-16 renormalized softmax IN PARALLEL (1 warp = 1 token, 16-pass warp shuffle,
// zero O(n^2) loops!), filters hot experts, and publishes up to n_pf unique COLD expert
// ids into target layer `layer`'s mapped mailbox. ~1.2 us; 100% CUDA-Graph compatible.
__global__ void xlayer_prefetch_hint_kernel(
    const float* __restrict__ logits,
    const uint8_t* const* __restrict__ hot_ptrs,
    MoeMailboxSlot* __restrict__ d_mb,
    int M, int n_exp, int layer, uint32_t seq_arg,
    const uint32_t* __restrict__ d_base_seq_ptr, int n_pf, float min_w) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ int s_maxw_bits[256]; // float bits of best predicted top-16 renormalized weight (all >= 0)
    const uint32_t seq = d_base_seq_ptr
        ? (*d_base_seq_ptr + (uint32_t)(layer + 1)) : seq_arg;
    s_maxw_bits[tid] = 0;
    __syncthreads();

    // Warp-per-token parallel Softmax + Top-16 selection (8 warps cover M <= 8 in 1 pass!)
    for (int m = wid; m < M; m += 8) {
        const float* lg = logits + (size_t)m * n_exp;
        float v[8];
        float mx = -3.0e38f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = j * 32 + lane;
            const float x = (idx < n_exp) ? lg[idx] : -3.0e38f;
            v[j] = x;
            mx = fmaxf(mx, x);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = j * 32 + lane;
            v[j] = (idx < n_exp) ? __expf(v[j] - mx) : 0.0f;
        }

        int   top_id = -1;
        float top_p  = 0.0f;
        float sum16  = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float bp = -1.0f;
            int   bi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (v[j] > bp) { bp = v[j]; bi = j * 32 + lane; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (op > bp || (op == bp && oi < bi)) { bp = op; bi = oi; }
            }
            if ((bi & 31) == lane) {
                const int jj = bi >> 5;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j == jj) v[j] = -2.0f;
            }
            if (lane == k) {
                top_id = bi;
                top_p  = bp;
            }
            sum16 += bp;
        }

        if (lane < 16 && top_id >= 0 && top_id < n_exp) {
            const float pn = top_p / fmaxf(sum16, 1e-20f);
            if (pn >= min_w && hot_ptrs[top_id] == nullptr) {
                atomicMax(&s_maxw_bits[top_id], __float_as_int(pn));
            }
        }
    }
    __syncthreads();

    // Warp 0 selects up to n_pf highest-weight unique cold experts via warp shuffle (zero 1280-step serial scan!)
    if (wid == 0) {
        if (n_pf > MAX_PF_COLD) n_pf = MAX_PF_COLD;
        float w[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = j * 32 + lane;
            w[j] = (idx < n_exp) ? __int_as_float(s_maxw_bits[idx]) : 0.0f;
        }
        int n = 0;
        for (int k = 0; k < n_pf; ++k) {
            float bw = 0.0f;
            int   be = -1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (w[j] > bw) { bw = w[j]; be = j * 32 + lane; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ow = __shfl_xor_sync(0xFFFFFFFFu, bw, off);
                const int   oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
                if (ow > bw || (ow == bw && oe >= 0 && (be < 0 || oe < be))) { bw = ow; be = oe; }
            }
            if (be < 0 || bw <= 0.0f) break;
            if ((be & 31) == lane) {
                const int jj = be >> 5;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j == jj) w[j] = 0.0f;
            }
            if (lane == 0) d_mb->prefetch_eids[n] = be;
            ++n;
        }
        if (lane == 0) {
            d_mb->n_prefetch_cold = n;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&d_mb->prefetch_seq), "r"(seq) : "memory");
        }
    }
}

void gpu_xlayer_prefetch_hint(
    const float* logits, const uint8_t* const* d_hot_ptrs_layer,
    MoeMailboxSlot* d_mb_mapped,
    int layer, int M, int n_exp, uint32_t seq,
    cudaStream_t stream, const uint32_t* d_base_seq_ptr, int n_pf, float min_w) {
    if (M <= 0 || M > MAX_DEC_M || n_exp <= 0 || n_exp > 256) return;
    xlayer_prefetch_hint_kernel<<<1, 256, 0, stream>>>(
        logits, d_hot_ptrs_layer, d_mb_mapped, M, n_exp, layer, seq,
        d_base_seq_ptr, n_pf, min_w);
}

void gpu_shexp_gate_up_silu(const void* W_gate, DType g_dt, const void* W_up, DType u_dt,
                            const float* X, float* inter_out, float* tmp_up,
                            int M, int n_ff_sh, int n_embd, cudaStream_t stream,
                            int q8_slot) {
    if (g_dt == DType::NVFP4 && u_dt == DType::NVFP4 && (n_embd & 255) == 0 && M >= 2 && M <= 15 &&
        gpu_dec_tc_nvfp4_gate_up_silu(W_gate, W_up, X, inter_out, M, n_ff_sh, n_embd, stream)) {
        return;
    }
    if (g_dt == DType::NVFP4 && u_dt == DType::NVFP4 && (n_embd & 255) == 0 && M >= 1 && M <= 8) {
        dim3 grid(n_ff_sh, 1);
        if (M == 1)      shexp_gate_up_silu_nvfp4_kernel<1><<<grid, 128, 0, stream>>>((const BlockNVFP4*)W_gate, (const BlockNVFP4*)W_up, X, inter_out, n_ff_sh, n_embd);
        else if (M == 2) shexp_gate_up_silu_nvfp4_kernel<2><<<grid, 128, 0, stream>>>((const BlockNVFP4*)W_gate, (const BlockNVFP4*)W_up, X, inter_out, n_ff_sh, n_embd);
        else if (M == 3) shexp_gate_up_silu_nvfp4_kernel<3><<<grid, 128, 0, stream>>>((const BlockNVFP4*)W_gate, (const BlockNVFP4*)W_up, X, inter_out, n_ff_sh, n_embd);
        else if (M == 4) shexp_gate_up_silu_nvfp4_kernel<4><<<grid, 128, 0, stream>>>((const BlockNVFP4*)W_gate, (const BlockNVFP4*)W_up, X, inter_out, n_ff_sh, n_embd);
        else if (M == 5) shexp_gate_up_silu_nvfp4_kernel<5><<<grid, 128, 0, stream>>>((const BlockNVFP4*)W_gate, (const BlockNVFP4*)W_up, X, inter_out, n_ff_sh, n_embd);
        else if (M == 6) shexp_gate_up_silu_nvfp4_kernel<6><<<grid, 128, 0, stream>>>((const BlockNVFP4*)W_gate, (const BlockNVFP4*)W_up, X, inter_out, n_ff_sh, n_embd);
        else if (M == 7) shexp_gate_up_silu_nvfp4_kernel<7><<<grid, 128, 0, stream>>>((const BlockNVFP4*)W_gate, (const BlockNVFP4*)W_up, X, inter_out, n_ff_sh, n_embd);
        else             shexp_gate_up_silu_nvfp4_kernel<8><<<grid, 128, 0, stream>>>((const BlockNVFP4*)W_gate, (const BlockNVFP4*)W_up, X, inter_out, n_ff_sh, n_embd);
    } else if (g_dt == DType::Q8_0 && u_dt == DType::Q8_0 && n_embd >= 2048 && M >= 1 && M <= 8) {
        int n_q8 = M * (n_embd >> 5);
        const DevQ8_1* xq = (q8_slot >= 0 && q8_slot < 4) ? get_q8_slot_buf(q8_slot, (size_t)n_q8) : nullptr;
        if (!xq) {
            DevQ8_1* tmp_xq = get_q8_1_buf((size_t)n_q8);
            quantize_q8_1_kernel<<<(n_q8 + 3) / 4, 128, 0, stream>>>(X, tmp_xq, n_q8);
            xq = tmp_xq;
        }
        dim3 grid(n_ff_sh, 1);
        if (M == 1)      shexp_gate_up_silu_q8_0_kernel<1><<<grid, 128, 0, stream>>>((const BlockQ8_0*)W_gate, (const BlockQ8_0*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 2) shexp_gate_up_silu_q8_0_kernel<2><<<grid, 128, 0, stream>>>((const BlockQ8_0*)W_gate, (const BlockQ8_0*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 3) shexp_gate_up_silu_q8_0_kernel<3><<<grid, 128, 0, stream>>>((const BlockQ8_0*)W_gate, (const BlockQ8_0*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 4) shexp_gate_up_silu_q8_0_kernel<4><<<grid, 128, 0, stream>>>((const BlockQ8_0*)W_gate, (const BlockQ8_0*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 5) shexp_gate_up_silu_q8_0_kernel<5><<<grid, 128, 0, stream>>>((const BlockQ8_0*)W_gate, (const BlockQ8_0*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 6) shexp_gate_up_silu_q8_0_kernel<6><<<grid, 128, 0, stream>>>((const BlockQ8_0*)W_gate, (const BlockQ8_0*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 7) shexp_gate_up_silu_q8_0_kernel<7><<<grid, 128, 0, stream>>>((const BlockQ8_0*)W_gate, (const BlockQ8_0*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else             shexp_gate_up_silu_q8_0_kernel<8><<<grid, 128, 0, stream>>>((const BlockQ8_0*)W_gate, (const BlockQ8_0*)W_up, xq, inter_out, n_ff_sh, n_embd);
    } else if (g_dt == DType::Q6_K && u_dt == DType::Q6_K && n_embd >= 256 && (n_embd & 255) == 0 && M >= 1 && M <= 8) {
        int n_q8 = M * (n_embd >> 5);
        const DevQ8_1* xq = (q8_slot >= 0 && q8_slot < 4) ? get_q8_slot_buf(q8_slot, (size_t)n_q8) : nullptr;
        if (!xq) {
            DevQ8_1* tmp_xq = get_q8_1_buf((size_t)n_q8);
            quantize_q8_1_kernel<<<(n_q8 + 3) / 4, 128, 0, stream>>>(X, tmp_xq, n_q8);
            xq = tmp_xq;
        }
        dim3 grid(n_ff_sh, 1);
        if (M == 1)      shexp_gate_up_silu_q6_k_kernel<1><<<grid, 128, 0, stream>>>((const BlockQ6_K*)W_gate, (const BlockQ6_K*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 2) shexp_gate_up_silu_q6_k_kernel<2><<<grid, 128, 0, stream>>>((const BlockQ6_K*)W_gate, (const BlockQ6_K*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 3) shexp_gate_up_silu_q6_k_kernel<3><<<grid, 128, 0, stream>>>((const BlockQ6_K*)W_gate, (const BlockQ6_K*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 4) shexp_gate_up_silu_q6_k_kernel<4><<<grid, 128, 0, stream>>>((const BlockQ6_K*)W_gate, (const BlockQ6_K*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 5) shexp_gate_up_silu_q6_k_kernel<5><<<grid, 128, 0, stream>>>((const BlockQ6_K*)W_gate, (const BlockQ6_K*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 6) shexp_gate_up_silu_q6_k_kernel<6><<<grid, 128, 0, stream>>>((const BlockQ6_K*)W_gate, (const BlockQ6_K*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else if (M == 7) shexp_gate_up_silu_q6_k_kernel<7><<<grid, 128, 0, stream>>>((const BlockQ6_K*)W_gate, (const BlockQ6_K*)W_up, xq, inter_out, n_ff_sh, n_embd);
        else             shexp_gate_up_silu_q6_k_kernel<8><<<grid, 128, 0, stream>>>((const BlockQ6_K*)W_gate, (const BlockQ6_K*)W_up, xq, inter_out, n_ff_sh, n_embd);
    } else {
        gpu_linear_q8(W_gate, g_dt, X, q8_slot, inter_out, M, n_ff_sh, n_embd, stream);
        gpu_linear_q8(W_up,   u_dt, X, q8_slot, tmp_up,    M, n_ff_sh, n_embd, stream);
        gpu_silu_mul(inter_out, tmp_up, inter_out, M * n_ff_sh, stream);
    }
}

void gpu_expert_multi_forward_soa(
    const GpuHotDispatch* d_disp, const ExpertLayerLayout& L,
    const float* X_all, float* d_inter_all, float* d_moe_out,
    int M, int n_embd, int n_ff, int max_hot_slots, cudaStream_t stream,
    int q8_slot,
    const void* lora_a_all, const void* lora_b_all,
    DType lora_dt, int lora_rank, float lora_scale, float* d_lora_h) {
    int n_q8 = M * (n_embd >> 5);
    const DevQ8_1* xq = (q8_slot >= 0 && q8_slot < 4) ? get_q8_slot_buf(q8_slot, (size_t)n_q8) : nullptr;
    if (!xq) {
        DevQ8_1* tmp_xq = get_q8_1_buf((size_t)n_q8);
        quantize_q8_1_kernel<<<(n_q8 + 3) / 4, 128, 0, stream>>>(X_all, tmp_xq, n_q8);
        xq = tmp_xq;
    }

    int blocks_per_job = n_ff >> 5;
    int max_iq = max_hot_slots * blocks_per_job;
    DevQ8_1* iq = get_q8_1_inter_buf((size_t)max_iq);
    static const bool moe_fused_q8 = [] {
        const char* e = std::getenv("Q4E_MOE_FUSED_Q8");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    static const bool moe_fused_q8_m1 = [] {
        const char* e = std::getenv("Q4E_MOE_Q8_M1");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    if (moe_fused_q8 && (M >= 2 || moe_fused_q8_m1) && (n_ff & 31) == 0) {
        dim3 g_gu((unsigned)(n_ff >> 5), (unsigned)max_hot_slots);
        q4e_launch_pdl(expert_multi_gate_up_swiglu_q8_soa_kernel, g_gu, dim3(256), 0, stream,
                       d_disp, L, xq, d_inter_all, iq, n_ff, n_embd);
    } else {
        dim3 g_gu((n_ff + WARPS_PER_BLK - 1) / WARPS_PER_BLK, max_hot_slots);
        expert_multi_gate_up_swiglu_soa_kernel<<<g_gu, WARPS_PER_BLK * 32, 0, stream>>>(
            d_disp, L, xq, d_inter_all, n_ff, n_embd);
        quantize_q8_1_multi_kernel<<<(max_iq + 3) / 4, 128, 0, stream>>>(
            d_disp, d_inter_all, iq, blocks_per_job);
    }

    const bool do_r2_lora = (lora_a_all != nullptr && lora_b_all != nullptr &&
                             lora_rank == 2 && d_inter_all != nullptr && d_lora_h != nullptr && M <= MAX_DEC_M);
    if (do_r2_lora) {
        q4e_launch_pdl(expert_multi_lora_a_r2_kernel, dim3((unsigned)max_hot_slots), dim3(128), 0, stream,
                       d_disp, lora_a_all, lora_dt, lora_scale, d_inter_all, d_lora_h, n_ff);
    }

    const void* lb_arg = do_r2_lora ? lora_b_all : nullptr;
    const float* lh_arg = do_r2_lora ? d_lora_h : nullptr;
    int g_dn = (n_embd + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    if (M <= 5) {
        q4e_launch_pdl(expert_multi_down_accum_soa_kernel<5>, dim3((unsigned)((n_embd + 1) / 2)), dim3(256), 0, stream,
                       d_disp, L, iq, d_moe_out, M, n_embd, n_ff, lb_arg, lora_dt, lh_arg);
    } else if (M <= 8) {
        q4e_launch_pdl(expert_multi_down_accum_soa_kernel<8>, dim3((unsigned)((n_embd + 1) / 2)), dim3(256), 0, stream,
                       d_disp, L, iq, d_moe_out, M, n_embd, n_ff, lb_arg, lora_dt, lh_arg);
    } else if (M <= 12) {
        q4e_launch_pdl(expert_multi_down_accum_soa_kernel<12>, dim3((unsigned)((n_embd + 1) / 2)), dim3(256), 0, stream,
                       d_disp, L, iq, d_moe_out, M, n_embd, n_ff, lb_arg, lora_dt, lh_arg);
    } else {
        int n4 = (M * n_embd) >> 2;
        zero_fp32_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(d_moe_out, n4);
        dim3 g_dn2(g_dn, max_hot_slots);
        expert_multi_down_job_soa_kernel<<<g_dn2, WARPS_PER_BLK * 32, 0, stream>>>(
            d_disp, L, iq, d_moe_out, n_embd, n_ff);
    }
}

__device__ __forceinline__ float d_load_lora(const void* ptr, DType dt, size_t idx) {
    if (dt == DType::F16)  return d_fp16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    if (dt == DType::BF16) return d_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    return __ldg(reinterpret_cast<const float*>(ptr) + idx);
}

// Boot-Time F32/F16/BF16/Q8_0 -> BlockQ8_0 Shadow Weight Quantizer (1 warp = 1 BlockQ8_0)
__global__ void quantize_dense_to_q8_0_kernel(
    const void* __restrict__ src, DType src_dt,
    BlockQ8_0* __restrict__ dst, int total_blks) {
    int blk_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk_idx >= total_blks) return;
    int lane = threadIdx.x & 31;
    if (src_dt == DType::Q8_0) {
        const BlockQ8_0* sb = static_cast<const BlockQ8_0*>(src) + blk_idx;
        dst[blk_idx].qs[lane] = sb->qs[lane];
        if (lane == 0) dst[blk_idx].d = sb->d;
        return;
    }
    const size_t idx = (size_t)blk_idx * 32 + (size_t)lane;
    const float w = d_load_lora(src, src_dt, idx);
    float amax = fabsf(w);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    dst[blk_idx].qs[lane] = (int8_t)__float2int_rn(w * id);
    if (lane == 0) {
        __half hd = __float2half_rn(d);
        memcpy(&dst[blk_idx].d, &hd, sizeof(uint16_t));
    }
}

// Boot-Time In-Place Q8_0 Dense LoRA Merger (1 warp = 1 BlockQ8_0, merges W += scale * B @ A in FP32!)
__global__ void fuse_lora_q8_0_kernel(
    BlockQ8_0* __restrict__ W,
    const void* __restrict__ lora_a, const void* __restrict__ lora_b,
    DType lora_dt, int rank, float scale, int N, int K) {
    int nb = K >> 5;
    int total_blks = N * nb;
    int blk_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk_idx >= total_blks) return;

    int lane = threadIdx.x & 31;
    int row  = blk_idx / nb;
    int sb   = blk_idx - row * nb;
    int col  = sb * 32 + lane;

    BlockQ8_0* blk = W + blk_idx;
    float w = d_fp16_to_f32(blk->d) * (float)blk->qs[lane];
    for (int r = 0; r < rank; ++r) {
        float bv = d_load_lora(lora_b, lora_dt, (size_t)row * rank + r);
        float av = d_load_lora(lora_a, lora_dt, (size_t)r * K + col);
        w += scale * bv * av;
    }

    float amax = fabsf(w);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d  = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    blk->qs[lane] = (int8_t)__float2int_rn(w * id);
    if (lane == 0) {
        __half hd = __float2half_rn(d);
        memcpy(&blk->d, &hd, sizeof(uint16_t));
    }
}

__device__ __forceinline__ float d_ue4m3_code_to_f32(uint8_t c) {
    uint16_t s16 = (uint16_t)(c & 0x7Fu);
    uint32_t sh2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sh2) : "h"(s16));
    return __low2float(*reinterpret_cast<const __half2*>(&sh2));
}

__device__ __forceinline__ uint8_t d_f32_to_e2m1_nib(float x, float inv_sc) {
    uint8_t sign = (x < 0.0f) ? 0x08u : 0x00u;
    float v = fabsf(x) * inv_sc;
    uint8_t mag = (v <= 0.25f) ? 0u : (v < 0.75f) ? 1u : (v <= 1.25f) ? 2u : (v < 1.75f) ? 3u :
                  (v <= 2.50f) ? 4u : (v < 3.50f) ? 5u : (v <= 5.00f) ? 6u : 7u;
    return (mag == 0u) ? 0u : (uint8_t)(sign | mag);
}

__device__ __forceinline__ float d_e2m1_nib_to_f32(uint8_t nib) {
    uint16_t b16 = (uint16_t)nib;
    uint32_t h2;
    asm("{ .reg .b8 b0, bz;\n\t"
        "  mov.b16 {b0, bz}, %1;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }" : "=r"(h2) : "h"(b16));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
}

// Boot-Time In-Place NVFP4 Dense LoRA Merger (1 warp = 1 BlockNVFP4 of 256 weights, MSE E4M3 scale search!)
__global__ void fuse_lora_nvfp4_kernel(
    BlockNVFP4* __restrict__ W,
    const void* __restrict__ lora_a, const void* __restrict__ lora_b,
    DType lora_dt, int rank, float scale, int N, int K) {
    int nb = K >> 8;
    int total_blks = N * nb;
    int blk_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk_idx >= total_blks) return;

    int lane = threadIdx.x & 31;
    int row  = blk_idx / nb;
    int sb   = blk_idx - row * nb;
    int col0 = sb * 256 + lane * 8;

    BlockNVFP4* blk = W + blk_idx;
    float sc_in, w[8];
    d_unpack_nvfp4_lane8(blk, lane, sc_in, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    #pragma unroll
    for (int j = 0; j < 8; ++j) w[j] *= sc_in;

    for (int r = 0; r < rank; ++r) {
        float bv = scale * d_load_lora(lora_b, lora_dt, (size_t)row * rank + r);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] += bv * d_load_lora(lora_a, lora_dt, (size_t)r * K + col0 + j);
        }
    }

    float lmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) lmax = fmaxf(lmax, fabsf(w[j]));
    float amax256 = lmax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax256 = fmaxf(amax256, __shfl_xor_sync(0xFFFFFFFFu, amax256, off));

    if (!(amax256 > 0.0f)) {
        if (lane == 0) blk->d = 0.0f;
        if ((lane & 1) == 0) blk->scales[lane >> 1] = 0u;
        reinterpret_cast<uint32_t*>(blk->qs)[lane] = 0u;
        return;
    }

    float d = amax256 * (1.0f / (6.0f * 448.0f));
    if (lane == 0) blk->d = d;

    float sub_max = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 1));
    if (!(sub_max > 0.0f)) {
        if ((lane & 1) == 0) blk->scales[lane >> 1] = 0u;
        reinterpret_cast<uint32_t*>(blk->qs)[lane] = 0u;
        return;
    }

    float target_s = fminf(448.0f, (sub_max / d) * (1.0f / 6.0f));
    uint16_t c0_16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(c0_16) : "f"(target_s), "f"(0.0f));
    int c0 = (int)(c0_16 & 0x7Fu);
    if (c0 < 1) c0 = 1;
    if (c0 > 0x7E) c0 = 0x7E;
    int c_lo = (c0 > 7) ? (c0 - 6) : 1;
    int c_hi = (c0 + 3 < 0x7E) ? (c0 + 3) : 0x7E;

    uint8_t best_c = (uint8_t)c0;
    float best_sse = 1e38f;
    for (int c = c_lo; c <= c_hi; ++c) {
        float sc = d * d_ue4m3_code_to_f32((uint8_t)c);
        float inv_sc = 1.0f / sc;
        float sse = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t nib = d_f32_to_e2m1_nib(w[j], inv_sc);
            float err = w[j] - sc * d_e2m1_nib_to_f32(nib);
            sse += err * err;
        }
        sse += __shfl_xor_sync(0xFFFFFFFFu, sse, 1);
        if (sse < best_sse) {
            best_sse = sse;
            best_c = (uint8_t)c;
        }
    }

    if ((lane & 1) == 0) blk->scales[lane >> 1] = best_c;
    float inv_best = 1.0f / (d * d_ue4m3_code_to_f32(best_c));
    uint32_t packed8 = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        packed8 |= ((uint32_t)d_f32_to_e2m1_nib(w[j], inv_best)) << (j * 4);
    }
    reinterpret_cast<uint32_t*>(blk->qs)[lane] = packed8;
}

// Zero-Atomic Coalesced Rank-2 FP16 MoE LoRA Down-Accum for M <= 5 (32 CTAs x 64 threads -> saturates all 26 SMs, 0 atomics!)
template <int MAX_TOK>
__global__ void expert_multi_lora_down_r2_noatomic_kernel(
    const GpuHotDispatch* __restrict__ d_disp,
    const uint16_t* __restrict__ lora_a_all,
    const uint16_t* __restrict__ lora_b_all,
    float lora_scale,
    const float* __restrict__ d_inter_all,
    float* __restrict__ d_moe_out,
    int M, int n_embd, int n_ff) {
    int nj = d_disp->n_jobs;
    if (nj <= 0) return;

    int tid  = threadIdx.x; // 0..63 (2 warps)
    int wid  = tid >> 5;
    int lane = tid & 31;

    __shared__ float   sh_h0[MAX_HOT_SLOTS];
    __shared__ float   sh_h1[MAX_HOT_SLOTS];
    __shared__ int32_t sh_m[MAX_HOT_SLOTS];
    __shared__ int32_t sh_eid[MAX_HOT_SLOTS];
    __shared__ int32_t sh_nt[MAX_HOT_SLOTS];
    __shared__ int32_t sh_soff[MAX_HOT_SLOTS];

    for (int job = wid; job < nj; job += 2) {
        int eid  = d_disp->exp_ids[job];
        int nt   = d_disp->n_tok[job];
        int soff = d_disp->slot_off[job];
        if (lane == 0) {
            sh_eid[job]  = eid;
            sh_nt[job]   = nt;
            sh_soff[job] = soff;
        }
        const __half2* a0 = reinterpret_cast<const __half2*>(lora_a_all + (size_t)eid * 2 * n_ff);
        const __half2* a1 = a0 + (n_ff >> 1);
        for (int t = 0; t < nt; ++t) {
            const float2* x2 = reinterpret_cast<const float2*>(d_inter_all + (size_t)(soff + t) * n_ff);
            float s0 = 0.0f, s1 = 0.0f;
            for (int i = lane; i < (n_ff >> 1); i += 32) {
                float2 xv  = __ldg(x2 + i);
                float2 av0 = __half22float2(a0[i]);
                float2 av1 = __half22float2(a1[i]);
                s0 += av0.x * xv.x + av0.y * xv.y;
                s1 += av1.x * xv.x + av1.y * xv.y;
            }
            s0 = warp_sum(s0);
            s1 = warp_sum(s1);
            if (lane == 0) {
                float wt = d_disp->weight[job][t] * lora_scale;
                sh_h0[soff + t] = s0 * wt;
                sh_h1[soff + t] = s1 * wt;
                sh_m[soff + t]  = d_disp->token_idx[job][t];
            }
        }
    }
    __syncthreads();

    int r = blockIdx.x * 64 + tid;
    if (r >= n_embd) return;

    float acc[MAX_TOK];
    #pragma unroll
    for (int m = 0; m < MAX_TOK; ++m) acc[m] = 0.0f;

    for (int job = 0; job < nj; ++job) {
        int eid  = sh_eid[job];
        int nt   = sh_nt[job];
        int soff = sh_soff[job];
        const __half2* b_e = reinterpret_cast<const __half2*>(lora_b_all + (size_t)eid * n_embd * 2);
        float2 bv = __half22float2(b_e[r]);
        for (int t = 0; t < nt; ++t) {
            int tm = sh_m[soff + t];
            float val = bv.x * sh_h0[soff + t] + bv.y * sh_h1[soff + t];
            #pragma unroll
            for (int m = 0; m < MAX_TOK; ++m) {
                if (m == tm) acc[m] += val;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_TOK; ++m) {
        if (m < M) d_moe_out[(size_t)m * n_embd + r] += acc[m];
    }
}

// 3D MoE Routed Expert LoRA Down-Accum for Decode/Verify Hot Experts (1 full 256-thread CTA/job -> saturates all 26 SMs!)
__global__ void expert_multi_lora_down_accum_kernel(
    const GpuHotDispatch* __restrict__ d_disp,
    const void* __restrict__ lora_a_all, const void* __restrict__ lora_b_all,
    DType lora_dt, int rank, float lora_scale,
    const float* __restrict__ d_inter_all, float* __restrict__ d_moe_out,
    int n_embd, int n_ff) {
    int job = blockIdx.x;
    if (job >= d_disp->n_jobs) return;
    int tid  = threadIdx.x; // 0..255 (8 warps)
    int wid  = tid >> 5;
    int lane = tid & 31;
    int eid  = d_disp->exp_ids[job];
    int nt   = d_disp->n_tok[job];
    int soff = d_disp->slot_off[job];

    size_t elem_sz = (lora_dt == DType::F32) ? 4u : 2u;
    const uint8_t* a_e = reinterpret_cast<const uint8_t*>(lora_a_all) + (size_t)eid * rank * n_ff * elem_sz;
    const uint8_t* b_e = reinterpret_cast<const uint8_t*>(lora_b_all) + (size_t)eid * n_embd * rank * elem_sz;

    __shared__ int32_t sh_m[MAX_DEC_M];
    __shared__ float   sh_w[MAX_DEC_M];
    __shared__ float   sh_part[8][MAX_DEC_M][8];
    __shared__ float   sh_h[MAX_DEC_M][64];

    if (tid < nt) {
        sh_m[tid] = d_disp->token_idx[job][tid];
        sh_w[tid] = d_disp->weight[job][tid] * lora_scale;
    }
    __syncthreads();

    if (rank <= 8) {
        // Cooperative 8-warp dot product over n_ff=512 (only 2 elements/thread!)
        for (int k = 0; k < rank; ++k) {
            for (int t = 0; t < nt; ++t) {
                const float* x = d_inter_all + (size_t)(soff + t) * n_ff;
                float acc = 0.0f;
                for (int i = tid; i < n_ff; i += 256) {
                    acc += d_load_lora(a_e, lora_dt, (size_t)k * n_ff + i) * __ldg(x + i);
                }
                float ws = warp_sum(acc);
                if (lane == 0) sh_part[wid][t][k] = ws;
            }
        }
        __syncthreads();
        if (wid == 0 && lane < nt) {
            float wt = sh_w[lane];
            for (int k = 0; k < rank; ++k) {
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) s += sh_part[w][lane][k];
                sh_h[lane][k] = s * wt;
            }
        }
        __syncthreads();
    } else {
        for (int t = wid; t < nt; t += 8) {
            const float* x = d_inter_all + (size_t)(soff + t) * n_ff;
            float wt = sh_w[t];
            for (int k = 0; k < rank; ++k) {
                float acc = 0.0f;
                for (int i = lane; i < n_ff; i += 32) {
                    acc += d_load_lora(a_e, lora_dt, (size_t)k * n_ff + i) * __ldg(x + i);
                }
                float ws = warp_sum(acc);
                if (lane == 0) sh_h[t][k] = ws * wt;
            }
        }
        __syncthreads();
    }

    // All 256 threads write n_embd=2048 in just 8 iterations (reading lora_b ONCE across all nt hitting tokens!)
    if (rank == 2) {
        for (int r = tid; r < n_embd; r += 256) {
            float b0 = d_load_lora(b_e, lora_dt, (size_t)r * 2 + 0);
            float b1 = d_load_lora(b_e, lora_dt, (size_t)r * 2 + 1);
            for (int t = 0; t < nt; ++t) {
                atomicAdd(&d_moe_out[(size_t)sh_m[t] * n_embd + r], b0 * sh_h[t][0] + b1 * sh_h[t][1]);
            }
        }
    } else {
        for (int r = tid; r < n_embd; r += 256) {
            for (int t = 0; t < nt; ++t) {
                float v = 0.0f;
                for (int k = 0; k < rank; ++k) {
                    v += d_load_lora(b_e, lora_dt, (size_t)r * rank + k) * sh_h[t][k];
                }
                atomicAdd(&d_moe_out[(size_t)sh_m[t] * n_embd + r], v);
            }
        }
    }
}

// 3D MoE Routed Expert LoRA Down-Accum for Batch Prefill (16 hitting tokens/CTA -> 16x lora_b reuse!)
__global__ void expert_batch_lora_down_accum_kernel(
    const void* __restrict__ lora_a_e, const void* __restrict__ lora_b_e,
    DType lora_dt, int rank, float lora_scale,
    const float* __restrict__ d_inter, const int32_t* __restrict__ d_tok_ids,
    const float* __restrict__ d_weights, int n_hit,
    float* __restrict__ d_moe_out, int n_embd, int n_ff) {
    int h0   = blockIdx.x * 16;
    int nt   = min(16, n_hit - h0);
    if (nt <= 0) return;
    int tid  = threadIdx.x; // 0..255 (8 warps)
    int wid  = tid >> 5;    // 0..7
    int lane = tid & 31;

    __shared__ int32_t sh_m[16];
    __shared__ float   sh_h[16][64];

    if (tid < nt) sh_m[tid] = d_tok_ids[h0 + tid];
    __syncthreads();

    // Phase 1: Each of 8 warps computes h[t][0..rank-1] for up to 2 hitting tokens (zero inner barriers!)
    for (int t = wid; t < nt; t += 8) {
        const float* x = d_inter + (size_t)(h0 + t) * n_ff;
        float wt = d_weights[h0 + t] * lora_scale;
        for (int k = 0; k < rank; ++k) {
            float acc = 0.0f;
            for (int i = lane; i < n_ff; i += 32) {
                acc += d_load_lora(lora_a_e, lora_dt, (size_t)k * n_ff + i) * __ldg(x + i);
            }
            float ws = warp_sum(acc);
            if (lane == 0) sh_h[t][k] = ws * wt;
        }
    }
    __syncthreads();

    // Phase 2: All 256 threads read lora_b_e[r, 0..rank-1] ONCE and update all nt <= 16 hitting tokens!
    for (int r = tid; r < n_embd; r += 256) {
        if (rank == 2) {
            float b0 = d_load_lora(lora_b_e, lora_dt, (size_t)r * 2 + 0);
            float b1 = d_load_lora(lora_b_e, lora_dt, (size_t)r * 2 + 1);
            for (int t = 0; t < nt; ++t) {
                d_moe_out[(size_t)sh_m[t] * n_embd + r] += b0 * sh_h[t][0] + b1 * sh_h[t][1];
            }
        } else {
            for (int t = 0; t < nt; ++t) {
                float v = 0.0f;
                for (int k = 0; k < rank; ++k) {
                    v += d_load_lora(lora_b_e, lora_dt, (size_t)r * rank + k) * sh_h[t][k];
                }
                d_moe_out[(size_t)sh_m[t] * n_embd + r] += v;
            }
        }
    }
}

void gpu_fuse_lora_q8_0(void* d_w_q8_0, const void* d_lora_a, const void* d_lora_b,
                        DType lora_dt, int rank, float scale, int N, int K, cudaStream_t stream) {
    if (!d_w_q8_0 || !d_lora_a || !d_lora_b || rank <= 0 || scale == 0.0f || (K & 31) != 0) return;
    int total_blks = N * (K >> 5);
    fuse_lora_q8_0_kernel<<<(total_blks + 7) / 8, 256, 0, stream>>>(
        static_cast<BlockQ8_0*>(d_w_q8_0), d_lora_a, d_lora_b, lora_dt, rank, scale, N, K);
}

void gpu_fuse_lora_nvfp4(void* d_w_nvfp4, const void* d_lora_a, const void* d_lora_b,
                         DType lora_dt, int rank, float scale, int N, int K, cudaStream_t stream) {
    if (!d_w_nvfp4 || !d_lora_a || !d_lora_b || rank <= 0 || scale == 0.0f || (K & 255) != 0) return;
    int total_blks = N * (K >> 8);
    fuse_lora_nvfp4_kernel<<<(total_blks + 7) / 8, 256, 0, stream>>>(
        static_cast<BlockNVFP4*>(d_w_nvfp4), d_lora_a, d_lora_b, lora_dt, rank, scale, N, K);
}

void gpu_quantize_dense_to_q8_0(const void* d_src, DType src_dt, void* d_dst_q8_0,
                                int N, int K, cudaStream_t stream) {
    if (!d_src || !d_dst_q8_0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    int total_blks = N * (K >> 5);
    quantize_dense_to_q8_0_kernel<<<(total_blks + 7) / 8, 256, 0, stream>>>(
        d_src, src_dt, static_cast<BlockQ8_0*>(d_dst_q8_0), total_blks);
}

void gpu_expert_multi_lora_down_accum(
    const GpuHotDispatch* d_disp,
    const void* lora_a_all, const void* lora_b_all, DType lora_dt, int rank, float lora_scale,
    const float* d_inter_all, float* d_moe_out,
    int M, int n_embd, int n_ff, int max_hot_slots, cudaStream_t stream) {
    if (!lora_a_all || !lora_b_all || rank <= 0 || rank > 64 || lora_scale == 0.0f || max_hot_slots <= 0) return;
    if (M <= 5 && rank == 2 && lora_dt == DType::F16 && (n_ff & 1) == 0) {
        expert_multi_lora_down_r2_noatomic_kernel<5><<<(n_embd + 63) / 64, 64, 0, stream>>>(
            d_disp, static_cast<const uint16_t*>(lora_a_all), static_cast<const uint16_t*>(lora_b_all),
            lora_scale, d_inter_all, d_moe_out, M, n_embd, n_ff);
        return;
    }
    if (M <= 8 && rank == 2 && lora_dt == DType::F16 && (n_ff & 1) == 0) {
        expert_multi_lora_down_r2_noatomic_kernel<8><<<(n_embd + 63) / 64, 64, 0, stream>>>(
            d_disp, static_cast<const uint16_t*>(lora_a_all), static_cast<const uint16_t*>(lora_b_all),
            lora_scale, d_inter_all, d_moe_out, M, n_embd, n_ff);
        return;
    }
    expert_multi_lora_down_accum_kernel<<<max_hot_slots, 256, 0, stream>>>(
        d_disp, lora_a_all, lora_b_all, lora_dt, rank, lora_scale,
        d_inter_all, d_moe_out, n_embd, n_ff);
}

void gpu_expert_batch_lora_down_accum(
    const void* lora_a_e, const void* lora_b_e, DType lora_dt, int rank, float lora_scale,
    const float* d_inter, const int32_t* d_tok_ids, const float* d_weights, int n_hit,
    float* d_moe_out, int n_embd, int n_ff, cudaStream_t stream) {
    if (!lora_a_e || !lora_b_e || rank <= 0 || rank > 64 || n_hit <= 0 || lora_scale == 0.0f) return;
    int grid = (n_hit + 15) / 16;
    expert_batch_lora_down_accum_kernel<<<grid, 256, 0, stream>>>(
        lora_a_e, lora_b_e, lora_dt, rank, lora_scale,
        d_inter, d_tok_ids, d_weights, n_hit, d_moe_out, n_embd, n_ff);
}

void gpu_expert_pcie_accum_in_graph(
    const GpuHotDispatch* d_pcie_disp_layer,
    const ExpertLayerLayout& L,
    float* d_pcie_inter, void* d_pcie_q8_inter, float* d_moe_out_accum,
    const void* lora_a_all, const void* lora_b_all, DType lora_dt, int lora_r, float lora_scale,
    int M, int n_embd, int n_ff, int max_pcie_slots, cudaStream_t stream,
    int q8_slot) {
    const DevQ8_1* xq = (q8_slot >= 0 && q8_slot < 4) ? get_q8_slot_buf(q8_slot, (size_t)M * (n_embd >> 5)) : nullptr;

    dim3 g_gu((n_ff + WARPS_PER_BLK - 1) / WARPS_PER_BLK, max_pcie_slots);
    expert_multi_gate_up_swiglu_soa_kernel<<<g_gu, WARPS_PER_BLK * 32, 0, stream>>>(
        d_pcie_disp_layer, L, xq, d_pcie_inter, n_ff, n_embd);

    int blocks_per_job = n_ff >> 5;
    int max_iq = max_pcie_slots * blocks_per_job;
    DevQ8_1* iq = static_cast<DevQ8_1*>(d_pcie_q8_inter);
    quantize_q8_1_multi_kernel<<<(max_iq + 3) / 4, 128, 0, stream>>>(
        d_pcie_disp_layer, d_pcie_inter, iq, blocks_per_job);

    int g_dn = (n_embd + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    if (M <= 5) {
        expert_multi_down_accum_soa_kernel<5, true><<<(n_embd + 1) / 2, 256, 0, stream>>>(
            d_pcie_disp_layer, L, iq, d_moe_out_accum, M, n_embd, n_ff);
    } else if (M <= 8) {
        expert_multi_down_accum_soa_kernel<8, true><<<(n_embd + 1) / 2, 256, 0, stream>>>(
            d_pcie_disp_layer, L, iq, d_moe_out_accum, M, n_embd, n_ff);
    } else if (M <= 12) {
        expert_multi_down_accum_soa_kernel<12, true><<<(n_embd + 1) / 2, 256, 0, stream>>>(
            d_pcie_disp_layer, L, iq, d_moe_out_accum, M, n_embd, n_ff);
    } else {
        dim3 g_dn2(g_dn, max_pcie_slots);
        expert_multi_down_job_soa_kernel<<<g_dn2, WARPS_PER_BLK * 32, 0, stream>>>(
            d_pcie_disp_layer, L, iq, d_moe_out_accum, n_embd, n_ff);
    }

    if (lora_a_all && lora_b_all && lora_r > 0 && lora_scale != 0.0f && max_pcie_slots > 0) {
        if (M <= 5 && lora_r == 2 && lora_dt == DType::F16 && (n_ff & 1) == 0) {
            expert_multi_lora_down_r2_noatomic_kernel<5><<<(n_embd + 63) / 64, 64, 0, stream>>>(
                d_pcie_disp_layer, static_cast<const uint16_t*>(lora_a_all), static_cast<const uint16_t*>(lora_b_all),
                lora_scale, d_pcie_inter, d_moe_out_accum, M, n_embd, n_ff);
        } else if (M <= 8 && lora_r == 2 && lora_dt == DType::F16 && (n_ff & 1) == 0) {
            expert_multi_lora_down_r2_noatomic_kernel<8><<<(n_embd + 63) / 64, 64, 0, stream>>>(
                d_pcie_disp_layer, static_cast<const uint16_t*>(lora_a_all), static_cast<const uint16_t*>(lora_b_all),
                lora_scale, d_pcie_inter, d_moe_out_accum, M, n_embd, n_ff);
        } else {
            expert_multi_lora_down_accum_kernel<<<max_pcie_slots, 256, 0, stream>>>(
                d_pcie_disp_layer, lora_a_all, lora_b_all, lora_dt, lora_r, lora_scale,
                d_pcie_inter, d_moe_out_accum, n_embd, n_ff);
        }
    }
}

void gpu_moe_wait_cpu_only(
    const GpuHotDispatch* d_disp, const MoeMailboxSlot* d_mb_mapped,
    int layer, uint32_t seq, cudaStream_t stream,
    const uint32_t* d_base_seq_ptr) {
    moe_wait_cpu_only_kernel<<<1, 32, 0, stream>>>(
        d_disp, d_mb_mapped, layer, seq, d_base_seq_ptr);
}

void gpu_moe_hc_combine_only(
    float* res_hc, const float* moe_gpu, const float* shexp_out, const float* shexp_logit,
    const float* inject, const float* cvec, float cvec_scale,
    const GpuHotDispatch* d_disp, const MoeMailboxSlot* d_mb_mapped,
    int M, int hc, int n_embd, cudaStream_t stream) {
    int n4 = n_embd >> 2;
    dim3 grid((n4 + 127) / 128, M);
    moe_hc_combine_multi_kernel<<<grid, 128, 0, stream>>>(
        res_hc, moe_gpu, shexp_out, shexp_logit, inject, cvec, cvec_scale,
        d_disp, d_mb_mapped, M, hc, n_embd);
}

void gpu_moe_wait_cpu_and_hc_combine(
    float* res_hc, const float* moe_gpu, const float* shexp_out, const float* shexp_logit,
    const float* inject, const float* cvec, float cvec_scale,
    const GpuHotDispatch* d_disp, const MoeMailboxSlot* d_mb_mapped,
    int layer, int M, int hc, int n_embd, uint32_t seq, cudaStream_t stream,
    const uint32_t* d_base_seq_ptr,
    const float* next_hc_attn_norm, float* d_xn_out, int xn_q8_slot,
    float eps) {
    gpu_moe_wait_cpu_only(d_disp, d_mb_mapped, layer, seq, stream, d_base_seq_ptr);
    if (next_hc_attn_norm != nullptr && d_xn_out != nullptr && M >= 1 && M <= 8 &&
        hc == 4 && n_embd >= 128 && n_embd <= 2048 && (n_embd & 127) == 0 &&
        ((((uintptr_t)res_hc | (uintptr_t)moe_gpu | (uintptr_t)shexp_out |
           (uintptr_t)next_hc_attn_norm | (uintptr_t)d_xn_out | (uintptr_t)cvec) & 15u) == 0u)) {
        size_t nb_xn = (size_t)M * hc * (n_embd >> 5);
        DevQ8_1* q8_xn = (xn_q8_slot >= 0 && xn_q8_slot < 4)
            ? get_q8_slot_buf(xn_q8_slot, nb_xn)
            : nullptr;
        moe_hc_combine_and_norm_v4_kernel<<<M, n_embd >> 2, 0, stream>>>(
            res_hc, moe_gpu, shexp_out, shexp_logit, inject, cvec, cvec_scale,
            d_disp, d_mb_mapped, next_hc_attn_norm, d_xn_out, q8_xn,
            M, n_embd, eps);
        return;
    }
    gpu_moe_hc_combine_only(res_hc, moe_gpu, shexp_out, shexp_logit, inject, cvec, cvec_scale,
                            d_disp, d_mb_mapped, M, hc, n_embd, stream);
    if (next_hc_attn_norm != nullptr && d_xn_out != nullptr && M > 0) {
        size_t nb_xn = (size_t)M * hc * (n_embd >> 5);
        DevQ8_1* q8_xn = nullptr;
        if (xn_q8_slot >= 0 && xn_q8_slot < 4) {
            q8_xn = (M < 16) ? get_q8_slot_buf(xn_q8_slot, nb_xn) : get_pf_producer_slot_buf(xn_q8_slot, nb_xn);
        }
        hc_grouped_rms_norm_kernel<<<M * hc, 256, 0, stream>>>(
            res_hc, next_hc_attn_norm, d_xn_out, q8_xn, M, hc, n_embd, eps);
    }
}

void gpu_silu_mul(const float* gate, const float* up, float* out, int n, cudaStream_t stream) {
    silu_mul_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n);
}

void gpu_shexp_gate_add(float* dst, const float* moe_out, const float* shexp_out,
                        const float* shexp_gate_logit, int M, int n_embd, cudaStream_t stream) {
    int n = M * n_embd;
    shexp_gate_add_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, moe_out, shexp_out, shexp_gate_logit, M, n_embd);
}

void gpu_add_inplace(float* dst, const float* src, int n, cudaStream_t stream) {
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, src, n);
}

void gpu_add_fp16_inplace(float* dst, const uint16_t* src_f16, int n, cudaStream_t stream) {
    add_fp16_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, src_f16, n);
}

void gpu_add_cvec(float* res_hc, const float* cvec, float scale, int M, int hc, int n_embd, cudaStream_t stream) {
    int n = M * hc * n_embd;
    add_cvec_kernel<<<(n + 255) / 256, 256, 0, stream>>>(res_hc, cvec, scale, M, hc, n_embd);
}

void gpu_rms_norm(const float* x, const float* w, float* y, int M, int N, float eps, cudaStream_t stream) {
    rms_norm_kernel<<<M, 256, 0, stream>>>(x, w, y, M, N, eps);
}

void gpu_set_prefill_q8_scratch(void* d_buf, size_t n_blocks, size_t mixed_blocks) {
    g_pf_q8_borrowed     = static_cast<DevQ8_1*>(d_buf);
    g_pf_q8_borrowed_cap = d_buf ? n_blocks : 0;
    if (d_buf && mixed_blocks > 0 && mixed_blocks < n_blocks) {
        g_pf_q8_mixed     = static_cast<DevQ8_1*>(d_buf);
        g_pf_q8_mixed_cap = mixed_blocks;
        g_pf_q8_work      = static_cast<DevQ8_1*>(d_buf) + mixed_blocks;
        g_pf_q8_work_cap  = n_blocks - mixed_blocks;
    } else {
        g_pf_q8_mixed     = nullptr;
        g_pf_q8_mixed_cap = 0;
        g_pf_q8_work      = static_cast<DevQ8_1*>(d_buf);
        g_pf_q8_work_cap  = d_buf ? n_blocks : 0;
    }
    for (int i = 0; i < 4; ++i) g_pf_slot_valid[i] = false;
}

bool gpu_pf_mixed_q8_valid() {
    return g_pf_q8_mixed != nullptr && g_pf_slot_valid[Q8_SLOT_MIXED];
}

void gpu_quantize_q8_1_ext(const float* X, void* d_q8_dst, int n_blocks, cudaStream_t stream) {
    if (n_blocks <= 0) return;
    quantize_q8_1_kernel<<<(n_blocks + 3) / 4, 128, 0, stream>>>(
        X, static_cast<DevQ8_1*>(d_q8_dst), n_blocks);
}

void gpu_expert_grouped_forward_soa_dev(
    const GroupedMoeTile* d_tiles, int n_tiles,
    const ExpertLayerLayout& L,
    const float* X_all, float* inter_all, float* Y_accum_all,
    int n_embd, int n_ff, cudaStream_t stream,
    const void* d_pre_x_q8,
    void* d_inter_q8_scratch,
    int inter_row_start,
    int inter_row_count) {
    if (n_tiles <= 0) return;

    if (d_pre_x_q8 != nullptr && d_inter_q8_scratch != nullptr && inter_row_count > 0) {
        const DevQ8_1* xq = static_cast<const DevQ8_1*>(d_pre_x_q8);
        dim3 g_gu((2 * n_ff + 63) / 64, n_tiles);
        if (L.gu_dtype == DType::IQ4_XS) {
            expert_grouped_tc_int8_gate_up_swiglu_soa_kernel<DType::IQ4_XS><<<g_gu, 256, 0, stream>>>(
                d_tiles, n_tiles, L, xq, inter_all, n_ff, n_embd);
        } else if (L.gu_dtype == DType::Q4_K) {
            expert_grouped_tc_int8_gate_up_swiglu_soa_kernel<DType::Q4_K><<<g_gu, 256, 0, stream>>>(
                d_tiles, n_tiles, L, xq, inter_all, n_ff, n_embd);
        } else {
            expert_grouped_tc_int8_gate_up_swiglu_soa_kernel<DType::Q5_K><<<g_gu, 256, 0, stream>>>(
                d_tiles, n_tiles, L, xq, inter_all, n_ff, n_embd);
        }

        int nb_ff = n_ff >> 5;
        int n_iq  = inter_row_count * nb_ff;
        DevQ8_1* iq_all = static_cast<DevQ8_1*>(d_inter_q8_scratch);
        quantize_q8_1_kernel<<<(n_iq + 3) / 4, 128, 0, stream>>>(
            inter_all + (size_t)inter_row_start * n_ff,
            iq_all + (size_t)inter_row_start * nb_ff, n_iq);

        dim3 g_dn((n_embd + 63) / 64, n_tiles);
        if (L.d_dtype == DType::Q4_K) {
            expert_grouped_tc_int8_down_accum_soa_kernel<DType::Q4_K><<<g_dn, 256, 0, stream>>>(
                d_tiles, n_tiles, L, iq_all, Y_accum_all, n_embd, n_ff);
        } else if (L.d_dtype == DType::IQ4_XS) {
            expert_grouped_tc_int8_down_accum_soa_kernel<DType::IQ4_XS><<<g_dn, 256, 0, stream>>>(
                d_tiles, n_tiles, L, iq_all, Y_accum_all, n_embd, n_ff);
        } else {
            expert_grouped_tc_int8_down_accum_soa_kernel<DType::Q5_K><<<g_dn, 256, 0, stream>>>(
                d_tiles, n_tiles, L, iq_all, Y_accum_all, n_embd, n_ff);
        }
        return;
    }

    dim3 g_gu((2 * n_ff + 63) / 64, n_tiles);
    if (L.gu_dtype == DType::IQ4_XS) {
        expert_grouped_tc_gate_up_swiglu_soa_kernel<DType::IQ4_XS><<<g_gu, 256, 0, stream>>>(
            d_tiles, n_tiles, L, X_all, inter_all, n_ff, n_embd);
    } else if (L.gu_dtype == DType::Q4_K) {
        expert_grouped_tc_gate_up_swiglu_soa_kernel<DType::Q4_K><<<g_gu, 256, 0, stream>>>(
            d_tiles, n_tiles, L, X_all, inter_all, n_ff, n_embd);
    } else {
        expert_grouped_tc_gate_up_swiglu_soa_kernel<DType::Q5_K><<<g_gu, 256, 0, stream>>>(
            d_tiles, n_tiles, L, X_all, inter_all, n_ff, n_embd);
    }

    dim3 g_dn((n_embd + 63) / 64, n_tiles);
    if (L.d_dtype == DType::Q4_K) {
        expert_grouped_tc_down_accum_soa_kernel<DType::Q4_K><<<g_dn, 256, 0, stream>>>(
            d_tiles, n_tiles, L, inter_all, Y_accum_all, n_embd, n_ff);
    } else if (L.d_dtype == DType::IQ4_XS) {
        expert_grouped_tc_down_accum_soa_kernel<DType::IQ4_XS><<<g_dn, 256, 0, stream>>>(
            d_tiles, n_tiles, L, inter_all, Y_accum_all, n_embd, n_ff);
    } else {
        expert_grouped_tc_down_accum_soa_kernel<DType::Q5_K><<<g_dn, 256, 0, stream>>>(
            d_tiles, n_tiles, L, inter_all, Y_accum_all, n_embd, n_ff);
    }
}

namespace {
__global__ void argmax_batch_stage1_kernel(
    const float* __restrict__ logits, int V,
    float* __restrict__ b_max, int32_t* __restrict__ b_id) {
    int m = blockIdx.y;
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int n_blks = gridDim.x;
    int stride = n_blks * blockDim.x;
    const float* row = logits + (size_t)m * V;
    float mx = -FLT_MAX;
    int32_t id = 0;
    for (int i = bid * blockDim.x + tid; i < V; i += stride) {
        float v = __ldg(row + i);
        if (v > mx) { mx = v; id = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   om = __shfl_down_sync(0xFFFFFFFFu, mx, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
        if (om > mx || (om == mx && oi < id)) { mx = om; id = oi; }
    }
    __shared__ float   sm_m[8];
    __shared__ int32_t sm_i[8];
    if ((tid & 31) == 0) { sm_m[tid >> 5] = mx; sm_i[tid >> 5] = id; }
    __syncthreads();
    if (tid == 0) {
        float gm = -FLT_MAX;
        int32_t gi = 0;
        for (int w = 0; w < 8; ++w) {
            if (sm_m[w] > gm || (sm_m[w] == gm && sm_i[w] < gi)) { gm = sm_m[w]; gi = sm_i[w]; }
        }
        b_max[m * n_blks + bid] = gm;
        b_id[m * n_blks + bid]  = gi;
    }
}

__global__ void argmax_batch_stage2_kernel(
    const float* __restrict__ b_max, const int32_t* __restrict__ b_id,
    int n_blks, int32_t* __restrict__ out_ids) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    float mx = (tid < n_blks) ? b_max[m * n_blks + tid] : -FLT_MAX;
    int32_t id = (tid < n_blks) ? b_id[m * n_blks + tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   om = __shfl_down_sync(0xFFFFFFFFu, mx, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
        if (om > mx || (om == mx && oi < id)) { mx = om; id = oi; }
    }
    __shared__ float   sm_m[8];
    __shared__ int32_t sm_i[8];
    if ((tid & 31) == 0) { sm_m[tid >> 5] = mx; sm_i[tid >> 5] = id; }
    __syncthreads();
    if (tid == 0) {
        float gm = -FLT_MAX;
        int32_t gi = 0;
        for (int w = 0; w < 8; ++w) {
            if (sm_m[w] > gm || (sm_m[w] == gm && sm_i[w] < gi)) { gm = sm_m[w]; gi = sm_i[w]; }
        }
        out_ids[m] = gi;
    }
}

__global__ void argmax_prob_stage1_kernel(
    const float* __restrict__ logits, int V,
    float* __restrict__ b_max, float* __restrict__ b_sum, int32_t* __restrict__ b_id) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x * blockDim.x;
    float mx = -FLT_MAX;
    int32_t id = 0;
    float sm = 0.0f;
    for (int i = bid * blockDim.x + tid; i < V; i += stride) {
        float v = __ldg(logits + i);
        if (v > mx) {
            sm = (mx == -FLT_MAX) ? 1.0f : (sm * expf(mx - v) + 1.0f);
            mx = v;
            id = i;
        } else if (v > mx - 20.0f) {
            sm += expf(v - mx);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   om = __shfl_down_sync(0xFFFFFFFFu, mx, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
        float   os = __shfl_down_sync(0xFFFFFFFFu, sm, off);
        if (om > mx || (om == mx && oi < id)) {
            sm = os + ((mx == -FLT_MAX) ? 0.0f : sm * expf(mx - om));
            mx = om;
            id = oi;
        } else if (om > -FLT_MAX * 0.5f) {
            sm += os * expf(om - mx);
        }
    }
    __shared__ float   sm_m[8];
    __shared__ float   sm_s[8];
    __shared__ int32_t sm_i[8];
    if ((tid & 31) == 0) {
        sm_m[tid >> 5] = mx;
        sm_s[tid >> 5] = sm;
        sm_i[tid >> 5] = id;
    }
    __syncthreads();
    if (tid == 0) {
        float gm = -FLT_MAX, gs = 0.0f;
        int32_t gi = 0;
        for (int w = 0; w < 8; ++w) {
            float om = sm_m[w], os = sm_s[w];
            int32_t oi = sm_i[w];
            if (om > gm || (om == gm && oi < gi)) {
                gs = os + ((gm == -FLT_MAX) ? 0.0f : gs * expf(gm - om));
                gm = om;
                gi = oi;
            } else if (om > -FLT_MAX * 0.5f) {
                gs += os * expf(om - gm);
            }
        }
        b_max[bid] = gm;
        b_sum[bid] = gs;
        b_id[bid]  = gi;
    }
}

__global__ void argmax_prob_stage2_kernel(
    const float* __restrict__ b_max, const float* __restrict__ b_sum, const int32_t* __restrict__ b_id,
    int n_blks, ArgmaxProbResult* __restrict__ out) {
    int tid = threadIdx.x;
    float mx = (tid < n_blks) ? b_max[tid] : -FLT_MAX;
    float sm = (tid < n_blks) ? b_sum[tid] : 0.0f;
    int32_t id = (tid < n_blks) ? b_id[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   om = __shfl_down_sync(0xFFFFFFFFu, mx, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
        float   os = __shfl_down_sync(0xFFFFFFFFu, sm, off);
        if (om > mx || (om == mx && oi < id)) {
            sm = os + ((mx == -FLT_MAX) ? 0.0f : sm * expf(mx - om));
            mx = om;
            id = oi;
        } else if (om > -FLT_MAX * 0.5f) {
            sm += os * expf(om - mx);
        }
    }
    __shared__ float sm_m[8], sm_s[8];
    __shared__ int32_t sm_i[8];
    if ((tid & 31) == 0) { sm_m[tid >> 5] = mx; sm_s[tid >> 5] = sm; sm_i[tid >> 5] = id; }
    __syncthreads();
    if (tid == 0) {
        float gm = -FLT_MAX, gs = 0.0f;
        int32_t gi = 0;
        for (int w = 0; w < 8; ++w) {
            float om = sm_m[w], os = sm_s[w];
            int32_t oi = sm_i[w];
            if (om > gm || (om == gm && oi < gi)) {
                gs = os + ((gm == -FLT_MAX) ? 0.0f : gs * expf(gm - om));
                gm = om;
                gi = oi;
            } else if (om > -FLT_MAX * 0.5f) {
                gs += os * expf(om - gm);
            }
        }
        out->id   = gi;
        out->prob = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    }
}

// 100% Exact 2-Stage GPU Top-32 Logit Extractor (0 stack frame, ~20 us, 256B D2H/tok instead of 1MB + CPU sort!)
__global__ void topk32_stage1_kernel(
    const float* __restrict__ logits, int V, TopKLogitPair* __restrict__ cand_out) {
    int bid = blockIdx.x; // 0..63
    int m   = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int stride = 64 * 256; // 16384 -> <= 16 elements per thread for V <= 262144!
    const float* row = logits + (size_t)m * V;

    float   rv[16];
    int32_t ri[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int idx = j * stride + bid * 256 + tid;
        if (idx < V) {
            rv[j] = __ldg(row + idx);
            ri[j] = idx;
        } else {
            rv[j] = -FLT_MAX;
            ri[j] = -1;
        }
    }
    // Fold any V > 262144 overflow cleanly into the minimum register slot
    for (int idx = 16 * stride + bid * 256 + tid; idx < V; idx += stride) {
        float v = __ldg(row + idx);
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

    __shared__ float   sm_m[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t sm_win_i;

    TopKLogitPair* dst = cand_out + (size_t)(m * 64 + bid) * K_TOPK_FAST;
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
            dst[k]   = {gm, gi < 0 ? 0 : gi};
            sm_win_i = gi;
        }
        __syncthreads();
        int32_t wi = sm_win_i;
        if (wi >= 0) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] == wi) { rv[j] = -FLT_MAX; ri[j] = -1; }
            }
        }
    }
}

__global__ void topk32_stage2_kernel(
    const TopKLogitPair* __restrict__ cand_in, TopKLogitPair* __restrict__ out) {
    int m   = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 8 candidates/thread = 2048 candidates!
    const TopKLogitPair* src = cand_in + (size_t)m * (64 * K_TOPK_FAST);

    float   rv[8];
    int32_t ri[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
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
            dst[k]   = {gm, gi < 0 ? 0 : gi};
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
} // namespace

void gpu_topk32_batch(const float* d_logits, int M, int V, TopKLogitPair* d_out, cudaStream_t stream) {
    if (M <= 0) return;
    ensure_ag_buffers();
    dim3 g1(64, M);
    topk32_stage1_kernel<<<g1, 256, 0, stream>>>(d_logits, V, g_tk_cand);
    topk32_stage2_kernel<<<M, 256, 0, stream>>>(g_tk_cand, d_out);
}

void gpu_argmax_and_prob(const float* d_logits, int V, ArgmaxProbResult* d_out, cudaStream_t stream) {
    ensure_ag_buffers();
    argmax_prob_stage1_kernel<<<256, 256, 0, stream>>>(d_logits, V, g_ag_max, g_ag_sum, g_ag_id);
    argmax_prob_stage2_kernel<<<1, 256, 0, stream>>>(g_ag_max, g_ag_sum, g_ag_id, 256, d_out);
}

void gpu_argmax_batch(const float* d_logits, int M, int V, int32_t* d_out_ids, cudaStream_t stream) {
    ensure_ag_buffers();
    constexpr int NB = 64;
    dim3 g1(NB, M);
    argmax_batch_stage1_kernel<<<g1, 256, 0, stream>>>(d_logits, V, g_ag_max, g_ag_id);
    argmax_batch_stage2_kernel<<<M, 256, 0, stream>>>(g_ag_max, g_ag_id, NB, d_out_ids);
}

void gpu_mtp_concat_eh(const float* e_norm, const float* h_norm, float* eh_in,
                       int M, int hc, int n_embd, cudaStream_t stream) {
    int n = M * hc * (2 * n_embd);
    mtp_concat_eh_kernel<<<(n + 255) / 256, 256, 0, stream>>>(e_norm, h_norm, eh_in, M, hc, n_embd);
}

} // namespace q4e
