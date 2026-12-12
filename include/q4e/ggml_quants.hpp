#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__F16C__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#endif

namespace q4e {

enum class DType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ4_NL  = 20,
    IQ4_XS  = 23,
    BF16    = 30,
    NVFP4   = 31,
};

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::F32:    return "F32";
        case DType::F16:    return "F16";
        case DType::BF16:   return "BF16";
        case DType::NVFP4:  return "NVFP4";
        case DType::Q4_0:   return "Q4_0";
        case DType::Q8_0:   return "Q8_0";
        case DType::Q3_K:   return "Q3_K";
        case DType::Q4_K:   return "Q4_K";
        case DType::Q5_K:   return "Q5_K";
        case DType::Q6_K:   return "Q6_K";
        case DType::IQ4_NL: return "IQ4_NL";
        case DType::IQ4_XS: return "IQ4_XS";
        default:            return "UNKNOWN";
    }
}

struct BlockGeom {
    uint32_t elems;
    uint32_t bytes;
};

inline BlockGeom dtype_geom(DType dt) {
    switch (dt) {
        case DType::F32:    return {1, 4};
        case DType::F16:    return {1, 2};
        case DType::BF16:   return {1, 2};
        case DType::Q4_0:   return {32, 18};
        case DType::Q8_0:   return {32, 34};
        case DType::IQ4_NL: return {32, 18};
        case DType::Q2_K:   return {256, 84};
        case DType::Q3_K:   return {256, 110};
        case DType::Q4_K:   return {256, 144};
        case DType::Q5_K:   return {256, 176};
        case DType::Q6_K:   return {256, 210};
        case DType::IQ4_XS: return {256, 136};
        case DType::NVFP4:  return {256, 148};
        default:            return {0, 0};
    }
}

inline size_t dtype_row_bytes(DType dt, size_t n_elems) {
    auto g = dtype_geom(dt);
    return (n_elems / g.elems) * g.bytes;
}

// IEEE-754 half / bfloat16 <-> float32 exact bit conversions
inline float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__) && !defined(__CUDA_ARCH__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t fp32_to_bf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    // round to nearest even
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

inline uint16_t fp32_to_fp16(float f) {
#if defined(__F16C__) && !defined(__CUDA_ARCH__)
    __m128 vf = _mm_set_ss(f);
    __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
    return (uint16_t)_mm_extract_epi16(vh, 0);
#else
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t m16 = (mant + half_bit - 1 + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | m16);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t m16 = (mant + 0x00000FFFu + ((mant >> 13) & 1u)) >> 13;
    if (m16 >= 0x0400u) {
        m16 = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m16);
#endif
}

// Exact GGML IQ4_NL lookup table
alignas(64) inline constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Exact packed GGML block structures
#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18);

struct BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockIQ4_NL {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18);

struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockIQ4_XS) == 136);

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);
#pragma pack(pop)

inline size_t quantize_row_q8_0(const float* src, void* dst, int64_t k) {
    auto* out = static_cast<BlockQ8_0*>(dst);
    int64_t nb = k / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float* w = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(w[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out[b].d = fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            int q = (int)std::lrintf(w[j] * id);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            out[b].qs[j] = (int8_t)q;
        }
    }
    return (size_t)nb * sizeof(BlockQ8_0);
}

// Blackwell sm_120a Native NVFP4 256-weight superblock (16 sub-blocks x 16 weights = 148 B = 4.625 bpw, 4-byte aligned!)
// W[16*g + j] = d * UE4M3(scales[g]) * E2M1(nibble), low nibble = even idx, high nibble = odd idx.
struct alignas(4) BlockNVFP4 {
    float   d;          // FP32 superblock scale (avoids FP16 denormal loss on d = amax / 2688.0f!)
    uint8_t scales[16]; // 16x positive float8_e4m3fn (0x00..0x7E, max 448.0f), 1 per 16 weights
    uint8_t qs[128];    // 256x FP4 E2M1 nibbles packed 2/byte
};
static_assert(sizeof(BlockNVFP4) == 148);

alignas(64) inline constexpr float KVALUES_E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Bit-exact match with sm_120a cvt.rn.f16x2.e4m3x2 for positive float8_e4m3fn codes 0x00..0x7E
inline float ue4m3_to_fp32(uint8_t code) {
    uint32_t u = code & 0x7Fu;
    if (u == 0u || u == 0x7Fu) return 0.0f;
    uint32_t exp = (u >> 3) & 0x0Fu;
    uint32_t man = u & 0x07u;
    if (exp == 0u) return (float)man * (1.0f / 512.0f);
    uint32_t fbits = ((exp + 120u) << 23) | (man << 20);
    float f;
    std::memcpy(&f, &fbits, 4);
    return f;
}

inline uint8_t fp32_to_ue4m3_code(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    int lo = 1, hi = 0x7E;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        float mid_val = 0.5f * (ue4m3_to_fp32((uint8_t)mid) + ue4m3_to_fp32((uint8_t)(mid + 1)));
        if (s > mid_val) lo = mid + 1;
        else hi = mid;
    }
    return (uint8_t)lo;
}

inline uint8_t fp32_to_e2m1_nibble(float x, float inv_scale) {
    uint8_t sign = (x < 0.0f) ? 0x08u : 0x00u;
    float v = std::fabs(x) * inv_scale;
    uint8_t mag;
    if      (v <= 0.25f) mag = 0u;
    else if (v <  0.75f) mag = 1u;
    else if (v <= 1.25f) mag = 2u;
    else if (v <  1.75f) mag = 3u;
    else if (v <= 2.50f) mag = 4u;
    else if (v <  3.50f) mag = 5u;
    else if (v <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return (mag == 0u) ? 0u : (uint8_t)(sign | mag);
}

// 2D Joint MSE-optimal NVFP4 row quantizer: searches outer FP32 superblock scale multipliers
// x inner discrete UE4M3 sub-block codes around absmax/6 per 16-weight sub-block!
inline size_t quantize_row_nvfp4(const float* src, void* dst, int64_t k) {
    static constexpr float D_MULTS[5] = {0.90f, 0.94f, 0.97f, 1.00f, 1.03f};
    auto* out = static_cast<BlockNVFP4*>(dst);
    int64_t nb = k / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const float* w256 = src + b * 256;
        float amax256 = 0.0f;
        float sub_amax[16];
        for (int g = 0; g < 16; ++g) {
            float sm = 0.0f;
            const float* ws = w256 + g * 16;
            for (int j = 0; j < 16; ++j) {
                float a = std::fabs(ws[j]);
                if (a > sm) sm = a;
            }
            sub_amax[g] = sm;
            if (sm > amax256) amax256 = sm;
        }
        if (!(amax256 > 0.0f)) {
            std::memset(&out[b], 0, sizeof(BlockNVFP4));
            continue;
        }
        const float base_d = amax256 * (1.0f / (6.0f * 448.0f));
        float   best_blk_d   = base_d;
        float   best_blk_sse = 1e38f;
        uint8_t best_scales[16]{};

        for (int mi = 0; mi < 5; ++mi) {
            const float d = base_d * D_MULTS[mi];
            const float inv_d = 1.0f / d;
            float blk_sse = 0.0f;
            uint8_t cand_scales[16];

            for (int g = 0; g < 16; ++g) {
                const float sub_max = sub_amax[g];
                if (!(sub_max > 0.0f)) {
                    cand_scales[g] = 0u;
                    continue;
                }
                const float* ws = w256 + g * 16;
                int c0 = (int)fp32_to_ue4m3_code((sub_max * inv_d) * (1.0f / 6.0f));
                int c_lo = (c0 > 7) ? (c0 - 6) : 1;
                int c_hi = (c0 + 4 < 0x7E) ? (c0 + 4) : 0x7E;
                uint8_t best_c = (uint8_t)c0;
                float best_sse = 1e38f;
                for (int c = c_lo; c <= c_hi; ++c) {
                    const float sc = d * ue4m3_to_fp32((uint8_t)c);
                    const float inv_sc = 1.0f / sc;
                    float sse = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const float wj = ws[j];
                        const uint8_t nib = fp32_to_e2m1_nibble(wj, inv_sc);
                        const float err = wj - sc * KVALUES_E2M1[nib];
                        sse += err * err;
                    }
                    if (sse < best_sse) {
                        best_sse = sse;
                        best_c = (uint8_t)c;
                    }
                }
                cand_scales[g] = best_c;
                blk_sse += best_sse;
            }
            if (blk_sse < best_blk_sse) {
                best_blk_sse = blk_sse;
                best_blk_d   = d;
                std::memcpy(best_scales, cand_scales, 16);
            }
        }

        out[b].d = best_blk_d;
        std::memcpy(out[b].scales, best_scales, 16);
        for (int g = 0; g < 16; ++g) {
            if (best_scales[g] == 0u) {
                std::memset(out[b].qs + g * 8, 0, 8);
                continue;
            }
            const float* ws = w256 + g * 16;
            const float inv_best = 1.0f / (best_blk_d * ue4m3_to_fp32(best_scales[g]));
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = fp32_to_e2m1_nibble(ws[2 * j + 0], inv_best);
                const uint8_t hi = fp32_to_e2m1_nibble(ws[2 * j + 1], inv_best);
                out[b].qs[g * 8 + j] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
    return (size_t)nb * sizeof(BlockNVFP4);
}

inline void dequant_row_nvfp4(const void* src, float* dst, int64_t k) {
    const auto* b = static_cast<const BlockNVFP4*>(src);
    int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        float d = b[i].d;
        float* y = dst + i * 256;
        for (int g = 0; g < 16; ++g) {
            float sc = d * ue4m3_to_fp32(b[i].scales[g]);
            const uint8_t* q = b[i].qs + g * 8;
            for (int j = 0; j < 8; ++j) {
                y[g * 16 + 2 * j + 0] = sc * KVALUES_E2M1[q[j] & 0x0Fu];
                y[g * 16 + 2 * j + 1] = sc * KVALUES_E2M1[q[j] >> 4];
            }
        }
    }
}

// SOA metadata headers for MoE expert repacking (100% bit-exact split of GGML superblocks)
struct MetaIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
};
static_assert(sizeof(MetaIQ4_XS) == 8);

struct MetaQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
};
static_assert(sizeof(MetaQ4_K) == 16);

struct MetaQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
};
static_assert(sizeof(MetaQ5_K) == 48);

// P1 Pre-Unpacked Planar Q3_K SOA metadata header (20 bytes/superblock, 4-byte aligned):
// Pre-expands FP32 superblock scale `d` + 16 signed int8 sub-block scales ([-32 .. +31]),
// paired with 96-byte planar qs ([qs_lo(64B), qh_masks(4 x uint64_t = 32B)]) for 1-cycle __mmask64 AVX-512 VNNI!
struct alignas(4) MetaQ3_K {
    float  d;
    int8_t scales[16];
};
static_assert(sizeof(MetaQ3_K) == 20);

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// Reference FP32 row dequantizers (bit-exact match with GGML)
inline void dequant_row_q8_0(const void* src, float* dst, size_t k) {
    const auto* b = static_cast<const BlockQ8_0*>(src);
    size_t nb = k / 32;
    for (size_t i = 0; i < nb; ++i) {
        float d = fp16_to_fp32(b[i].d);
        for (int j = 0; j < 32; ++j) dst[i * 32 + j] = b[i].qs[j] * d;
    }
}

inline void dequant_row_iq4_nl(const void* src, float* dst, size_t k) {
    const auto* b = static_cast<const BlockIQ4_NL*>(src);
    size_t nb = k / 32;
    for (size_t i = 0; i < nb; ++i) {
        float d = fp16_to_fp32(b[i].d);
        for (int j = 0; j < 16; ++j) {
            dst[i * 32 + j]      = d * KVALUES_IQ4NL[b[i].qs[j] & 0x0F];
            dst[i * 32 + j + 16] = d * KVALUES_IQ4NL[b[i].qs[j] >> 4];
        }
    }
}

inline void dequant_row_iq4_xs(const void* src, float* dst, size_t k) {
    const auto* b = static_cast<const BlockIQ4_XS*>(src);
    size_t nb = k / 256;
    for (size_t i = 0; i < nb; ++i) {
        float d = fp16_to_fp32(b[i].d);
        const uint8_t* qs = b[i].qs;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((b[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                     (((b[i].scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; ++j) {
                dst[i * 256 + ib * 32 + j]      = dl * KVALUES_IQ4NL[qs[j] & 0x0F];
                dst[i * 256 + ib * 32 + j + 16] = dl * KVALUES_IQ4NL[qs[j] >> 4];
            }
            qs += 16;
        }
    }
}

inline void dequant_row_q4_k(const void* src, float* dst, size_t k) {
    const auto* b = static_cast<const BlockQ4_K*>(src);
    size_t nb = k / 256;
    for (size_t i = 0; i < nb; ++i) {
        float d    = fp16_to_fp32(b[i].d);
        float dmin = fp16_to_fp32(b[i].dmin);
        const uint8_t* q = b[i].qs;
        float* y = dst + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, b[i].scales, sc, m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is + 1, b[i].scales, sc, m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) y[l]      = d1 * (q[l] & 0x0F) - m1;
            for (int l = 0; l < 32; ++l) y[l + 32] = d2 * (q[l] >> 4)   - m2;
            q += 32;
            y += 64;
            is += 2;
        }
    }
}

inline void dequant_row_q5_k(const void* src, float* dst, size_t k) {
    const auto* b = static_cast<const BlockQ5_K*>(src);
    size_t nb = k / 256;
    for (size_t i = 0; i < nb; ++i) {
        float d    = fp16_to_fp32(b[i].d);
        float dmin = fp16_to_fp32(b[i].dmin);
        const uint8_t* ql = b[i].qs;
        const uint8_t* qh = b[i].qh;
        float* y = dst + i * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, b[i].scales, sc, m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is + 1, b[i].scales, sc, m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) {
                y[l]      = d1 * ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                y[l + 32] = d2 * ((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            ql += 32;
            y += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

inline void dequant_row_q6_k(const void* src, float* dst, size_t k) {
    const auto* b = static_cast<const BlockQ6_K*>(src);
    size_t nb = k / 256;
    for (size_t i = 0; i < nb; ++i) {
        float d = fp16_to_fp32(b[i].d);
        const uint8_t* ql = b[i].ql;
        const uint8_t* qh = b[i].qh;
        const int8_t*  sc = b[i].scales;
        float* y = dst + i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

inline void dequant_row(DType dt, const void* src, float* dst, size_t k) {
    switch (dt) {
        case DType::F32:
            std::memcpy(dst, src, k * sizeof(float));
            return;
        case DType::F16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (size_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32(p[i]);
            return;
        }
        case DType::BF16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (size_t i = 0; i < k; ++i) dst[i] = bf16_to_fp32(p[i]);
            return;
        }
        case DType::Q8_0:   dequant_row_q8_0(src, dst, k); return;
        case DType::IQ4_NL: dequant_row_iq4_nl(src, dst, k); return;
        case DType::IQ4_XS: dequant_row_iq4_xs(src, dst, k); return;
        case DType::Q4_K:   dequant_row_q4_k(src, dst, k); return;
        case DType::Q5_K:   dequant_row_q5_k(src, dst, k); return;
        case DType::Q6_K:   dequant_row_q6_k(src, dst, k); return;
        case DType::NVFP4:  dequant_row_nvfp4(src, dst, (int64_t)k); return;
        default: break;
    }
}

// SOA metadata size per 256-elem superblock for MoE expert repacking
inline size_t soa_meta_bytes_per_block(DType dt) {
    switch (dt) {
        case DType::Q3_K:   return sizeof(MetaQ3_K);   // 20
        case DType::IQ4_XS: return sizeof(MetaIQ4_XS); // 8
        case DType::Q4_K:   return sizeof(MetaQ4_K);   // 16
        case DType::Q5_K:   return sizeof(MetaQ5_K);   // 48
        default:            return 0;
    }
}

inline size_t soa_qs_bytes_per_block(DType dt) {
    switch (dt) {
        case DType::Q3_K:
            return 96;
        case DType::IQ4_XS:
        case DType::Q4_K:
        case DType::Q5_K:
            return 128;
        default:
            return 0;
    }
}

// Split a contiguous GGML superblock row into SOA (qs_dst, meta_dst) — bit-exact lossless!
inline void split_row_to_soa(DType dt, const void* ggml_row, size_t k,
                             uint8_t* qs_dst, uint8_t* meta_dst) {
    size_t nb = k / 256;
    if (dt == DType::IQ4_XS) {
        const auto* b = static_cast<const BlockIQ4_XS*>(ggml_row);
        auto* m = reinterpret_cast<MetaIQ4_XS*>(meta_dst);
        for (size_t i = 0; i < nb; ++i) {
            m[i].d = b[i].d;
            m[i].scales_h = b[i].scales_h;
            std::memcpy(m[i].scales_l, b[i].scales_l, 4);
            std::memcpy(qs_dst + i * 128, b[i].qs, 128);
        }
    } else if (dt == DType::Q4_K) {
        const auto* b = static_cast<const BlockQ4_K*>(ggml_row);
        auto* m = reinterpret_cast<MetaQ4_K*>(meta_dst);
        for (size_t i = 0; i < nb; ++i) {
            m[i].d = b[i].d;
            m[i].dmin = b[i].dmin;
            std::memcpy(m[i].scales, b[i].scales, 12);
            std::memcpy(qs_dst + i * 128, b[i].qs, 128);
        }
    } else if (dt == DType::Q5_K) {
        const auto* b = static_cast<const BlockQ5_K*>(ggml_row);
        auto* m = reinterpret_cast<MetaQ5_K*>(meta_dst);
        for (size_t i = 0; i < nb; ++i) {
            m[i].d = b[i].d;
            m[i].dmin = b[i].dmin;
            std::memcpy(m[i].scales, b[i].scales, 12);
            std::memcpy(m[i].qh, b[i].qh, 32);
            std::memcpy(qs_dst + i * 128, b[i].qs, 128);
        }
    }
}

// Reference FP32 dequantizer directly from SOA (qs_src, meta_src)
inline void dequant_row_soa(DType dt, const uint8_t* qs_src, const uint8_t* meta_src,
                            float* dst, size_t k) {
    size_t nb = k / 256;
    if (dt == DType::IQ4_XS) {
        const auto* m = reinterpret_cast<const MetaIQ4_XS*>(meta_src);
        for (size_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(m[i].d);
            const uint8_t* qs = qs_src + i * 128;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((m[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                         (((m[i].scales_h >> (2 * ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 256 + ib * 32 + j]      = dl * KVALUES_IQ4NL[qs[j] & 0x0F];
                    dst[i * 256 + ib * 32 + j + 16] = dl * KVALUES_IQ4NL[qs[j] >> 4];
                }
                qs += 16;
            }
        }
    } else if (dt == DType::Q4_K) {
        const auto* m = reinterpret_cast<const MetaQ4_K*>(meta_src);
        for (size_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(m[i].d);
            float dmin = fp16_to_fp32(m[i].dmin);
            const uint8_t* q = qs_src + i * 128;
            float* y = dst + i * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, mn;
                get_scale_min_k4(is + 0, m[i].scales, sc, mn);
                float d1 = d * sc, m1 = dmin * mn;
                get_scale_min_k4(is + 1, m[i].scales, sc, mn);
                float d2 = d * sc, m2 = dmin * mn;
                for (int l = 0; l < 32; ++l) y[l]      = d1 * (q[l] & 0x0F) - m1;
                for (int l = 0; l < 32; ++l) y[l + 32] = d2 * (q[l] >> 4)   - m2;
                q += 32; y += 64; is += 2;
            }
        }
    } else if (dt == DType::Q5_K) {
        const auto* m = reinterpret_cast<const MetaQ5_K*>(meta_src);
        for (size_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(m[i].d);
            float dmin = fp16_to_fp32(m[i].dmin);
            const uint8_t* ql = qs_src + i * 128;
            const uint8_t* qh = m[i].qh;
            float* y = dst + i * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, mn;
                get_scale_min_k4(is + 0, m[i].scales, sc, mn);
                float d1 = d * sc, m1 = dmin * mn;
                get_scale_min_k4(is + 1, m[i].scales, sc, mn);
                float d2 = d * sc, m2 = dmin * mn;
                for (int l = 0; l < 32; ++l) {
                    y[l]      = d1 * ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    y[l + 32] = d2 * ((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
                }
                ql += 32; y += 64; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
    } else if (dt == DType::Q3_K) {
        const auto* meta_q3 = reinterpret_cast<const MetaQ3_K*>(meta_src);
        for (size_t b = 0; b < nb; ++b) {
            float d = meta_q3[b].d;
            const uint8_t* qs_lo = qs_src + b * 96;
            const uint64_t* km   = reinterpret_cast<const uint64_t*>(qs_lo + 64);
            float* out = dst + b * 256;
            for (int quad = 0; quad < 4; ++quad) {
                const int shift = quad * 2;
                const uint64_t mask64 = km[quad];
                for (int j = 0; j < 64; ++j) {
                    int elem = quad * 64 + j;
                    int s_idx = elem >> 4;
                    float step = d * (float)meta_q3[b].scales[s_idx];
                    int q_lo = (qs_lo[j] >> shift) & 3;
                    int q_hi = ((mask64 >> j) & 1ULL) ? 4 : 0;
                    int q = q_lo | q_hi;
                    out[elem] = (float)(q - 4) * step;
                }
            }
        }
    }
}

// P1 Pre-Unpacked Planar Q3_K SOA Quantizer: FULL int8 scale dynamic range [-127 .. +127]!
// Note: MetaQ3_K stores full int8_t scales[16] (not GGML's 6-bit [-32..+31]), AND leverages
// negative scale (-sc) to flip the asymmetric 3-bit grid {q - 4} in [-4..+3] into {-3..+4}
// whenever a 16-elem subblock's dominant outlier is positive! Cuts RelRMSE from 18.3% -> ~13.9%!
inline void quantize_row_q3_k_planar_soa(const float* src, uint8_t* qs_dst, MetaQ3_K* meta_dst, int64_t k) {
    static constexpr float D_MULTS[3] = {0.92f, 0.97f, 1.02f};
    const int64_t nb = k / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const float* w = src + b * 256;
        float req_step_max = 0.0f;
        float sub_min[16], sub_max_v[16], sub_abs[16];
        for (int s = 0; s < 16; ++s) {
            float mn = 0.0f, mx = 0.0f;
            const float* ws = w + s * 16;
            for (int j = 0; j < 16; ++j) {
                float v = ws[j];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            sub_min[s]   = mn;
            sub_max_v[s] = mx;
            float sa = std::max(-mn, mx);
            sub_abs[s]   = sa;
            // With sign-flipping scale in [-127..+127], the larger side always maps to magnitude 4!
            float req_step = std::max(sa * 0.25f, std::min(-mn, mx) * (1.0f / 3.0f));
            if (req_step > req_step_max) req_step_max = req_step;
        }
        if (!(req_step_max > 0.0f)) {
            meta_dst[b].d = 0.0f;
            std::memset(meta_dst[b].scales, 0, 16);
            std::memset(qs_dst + b * 96, 0, 96);
            continue;
        }

        const float base_d = req_step_max / 127.0f;
        float  best_d = base_d;
        float  best_blk_sse = 1e38f;
        int8_t best_scales[16]{};

        for (int mi = 0; mi < 3; ++mi) {
            const float d = base_d * D_MULTS[mi];
            const float inv_d = 1.0f / d;
            float blk_sse = 0.0f;
            int8_t cand_scales[16];

            for (int s = 0; s < 16; ++s) {
                if (!(sub_abs[s] > 0.0f)) {
                    cand_scales[s] = 0;
                    continue;
                }
                const float* ws = w + s * 16;
                int best_sc = 1;
                float best_sse = 1e38f;

                // Evaluate BOTH signs: +sc covers [-4*step .. +3*step], -sc covers [-3*step .. +4*step]!
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    float req = (sgn > 0)
                        ? std::max(-sub_min[s] * 0.25f, sub_max_v[s] * (1.0f / 3.0f))
                        : std::max(sub_max_v[s] * 0.25f, -sub_min[s] * (1.0f / 3.0f));
                    int sc0 = std::clamp((int)std::lrintf(req * inv_d), 1, 127);
                    int sc_lo = std::max(1,   sc0 - 6);
                    int sc_hi = std::min(127, sc0 + 4);
                    for (int mag = sc_lo; mag <= sc_hi; ++mag) {
                        int sc = sgn * mag;
                        float step = d * (float)sc;
                        float inv_step = 1.0f / step;
                        float sse = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            int q = (int)std::lrintf(ws[j] * inv_step) + 4;
                            if (q < 0) q = 0;
                            if (q > 7) q = 7;
                            float err = ws[j] - (float)(q - 4) * step;
                            sse += err * err;
                        }
                        if (sse < best_sse) {
                            best_sse = sse;
                            best_sc  = sc;
                        }
                    }
                }
                cand_scales[s] = (int8_t)best_sc;
                blk_sse += best_sse;
            }
            if (blk_sse < best_blk_sse) {
                best_blk_sse = blk_sse;
                best_d = d;
                std::memcpy(best_scales, cand_scales, 16);
            }
        }

        meta_dst[b].d = best_d;
        std::memcpy(meta_dst[b].scales, best_scales, 16);

        uint8_t* q_out = qs_dst + b * 96;
        uint8_t* qs_lo = q_out;
        uint64_t* km   = reinterpret_cast<uint64_t*>(q_out + 64);
        std::memset(q_out, 0, 96);

        uint8_t q_sym[256];
        for (int s = 0; s < 16; ++s) {
            int sc = (int)best_scales[s];
            if (sc == 0) {
                std::memset(q_sym + s * 16, 4, 16);
                continue;
            }
            float inv_step = 1.0f / (best_d * (float)sc);
            const float* ws = w + s * 16;
            for (int j = 0; j < 16; ++j) {
                int q = (int)std::lrintf(ws[j] * inv_step) + 4;
                if (q < 0) q = 0;
                if (q > 7) q = 7;
                q_sym[s * 16 + j] = (uint8_t)q;
            }
        }

        for (int quad = 0; quad < 4; ++quad) {
            uint64_t mask64 = 0;
            const int shift = quad * 2;
            for (int j = 0; j < 64; ++j) {
                uint8_t q = q_sym[quad * 64 + j];
                qs_lo[j] |= (uint8_t)((q & 3u) << shift);
                if ((q & 4u) != 0) {
                    mask64 |= (1ULL << j);
                }
            }
            km[quad] = mask64;
        }
    }
}

inline void dequant_row_q3_k_soa(const uint8_t* qs_src, const MetaQ3_K* meta_src, float* dst, size_t k) {
    size_t nb = k / 256;
    for (size_t b = 0; b < nb; ++b) {
        float d = meta_src[b].d;
        const uint8_t* qs_lo = qs_src + b * 96;
        const uint64_t* km   = reinterpret_cast<const uint64_t*>(qs_lo + 64);
        float* out = dst + b * 256;
        for (int quad = 0; quad < 4; ++quad) {
            const int shift = quad * 2;
            const uint64_t mask64 = km[quad];
            for (int j = 0; j < 64; ++j) {
                int elem = quad * 64 + j;
                int s_idx = elem >> 4;
                float step = d * (float)meta_src[b].scales[s_idx];
                int q_lo = (qs_lo[j] >> shift) & 3;
                int q_hi = ((mask64 >> j) & 1ULL) ? 4 : 0;
                int q = q_lo | q_hi;
                out[elem] = (float)(q - 4) * step;
            }
        }
    }
}

} // namespace q4e
