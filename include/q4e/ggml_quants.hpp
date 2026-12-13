#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if (defined(__F16C__) || defined(__AVX512F__)) && !defined(__CUDA_ARCH__)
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

namespace detail {
#if defined(__AVX512F__) && !defined(__CUDA_ARCH__)
inline void transpose_16x16_ps(const float* src, __m512 col[16]) {
    __m512 t[16], u[16], v[16];
    for (int k = 0; k < 8; ++k) {
        __m512 r0 = _mm512_loadu_ps(src + (2 * k + 0) * 16);
        __m512 r1 = _mm512_loadu_ps(src + (2 * k + 1) * 16);
        t[2 * k + 0] = _mm512_unpacklo_ps(r0, r1);
        t[2 * k + 1] = _mm512_unpackhi_ps(r0, r1);
    }
    for (int g = 0; g < 16; g += 4) {
        u[g + 0] = _mm512_shuffle_ps(t[g + 0], t[g + 2], 0x44);
        u[g + 1] = _mm512_shuffle_ps(t[g + 0], t[g + 2], 0xEE);
        u[g + 2] = _mm512_shuffle_ps(t[g + 1], t[g + 3], 0x44);
        u[g + 3] = _mm512_shuffle_ps(t[g + 1], t[g + 3], 0xEE);
    }
    for (int o = 0; o < 4; ++o) {
        v[0  + o] = _mm512_shuffle_f32x4(u[0 + o], u[4  + o], 0x88);
        v[4  + o] = _mm512_shuffle_f32x4(u[0 + o], u[4  + o], 0xDD);
        v[8  + o] = _mm512_shuffle_f32x4(u[8 + o], u[12 + o], 0x88);
        v[12 + o] = _mm512_shuffle_f32x4(u[8 + o], u[12 + o], 0xDD);
    }
    for (int o = 0; o < 4; ++o) {
        col[0  + o] = _mm512_shuffle_f32x4(v[0 + o], v[8  + o], 0x88);
        col[8  + o] = _mm512_shuffle_f32x4(v[0 + o], v[8  + o], 0xDD);
        col[4  + o] = _mm512_shuffle_f32x4(v[4 + o], v[12 + o], 0x88);
        col[12 + o] = _mm512_shuffle_f32x4(v[4 + o], v[12 + o], 0xDD);
    }
}
#endif
} // namespace detail

// MSE-optimal Q5_K row quantizer (256-elem superblock, 8x32 sub-blocks, bit-exact with BlockQ5_K / dequant_row_q5_k)
inline size_t quantize_row_q5_k(const float* src, void* dst, int64_t k) {
    static constexpr float SYM_CLIPS[8] = {1.02f, 1.00f, 0.96f, 0.92f, 0.88f, 0.83f, 0.78f, 0.72f};
    static constexpr float ONE_CLIPS[3] = {0.92f, 0.84f, 0.74f};

    auto* out = static_cast<BlockQ5_K*>(dst);
    const int64_t nb = k / 256;

    for (int64_t b = 0; b < nb; ++b) {
        const float* w256 = src + b * 256;
        float scales_f[8];
        float mins_f[8];
        float max_scale = 0.0f;
        float max_min   = 0.0f;

        for (int s = 0; s < 8; ++s) {
            const float* ws = w256 + s * 32;
            float xmin = ws[0], xmax = ws[0];
            double sum_x = 0.0;
            for (int j = 0; j < 32; ++j) {
                float v = ws[j];
                if (v < xmin) xmin = v;
                if (v > xmax) xmax = v;
                sum_x += (double)v;
            }
            if (xmin > 0.0f) xmin = 0.0f;
            float span = xmax - xmin;
            if (!(span > 0.0f)) {
                scales_f[s] = 0.0f;
                mins_f[s]   = (xmin < 0.0f) ? -xmin : 0.0f;
                if (mins_f[s] > max_min) max_min = mins_f[s];
                continue;
            }

            float best_sc = span * (1.0f / 31.0f);
            float best_mn = -xmin;
            double best_obj = 1e300;

            auto eval_candidate = [&](float lo, float hi) {
                float range = hi - lo;
                if (!(range > 0.0f)) return;
                float inv_step = 31.0f / range;
                double sum_q = 0.0, sum_qq = 0.0, sum_xq = 0.0;
                for (int j = 0; j < 32; ++j) {
                    int q = (int)std::lrintf((ws[j] - lo) * inv_step);
                    if (q < 0)  q = 0;
                    if (q > 31) q = 31;
                    double qd = (double)q;
                    sum_q  += qd;
                    sum_qq += qd * qd;
                    sum_xq += (double)ws[j] * qd;
                }
                double det = 32.0 * sum_qq - sum_q * sum_q;
                double sc = 0.0, mn = 0.0;
                if (det > 1e-12) {
                    sc = (32.0 * sum_xq - sum_q * sum_x) / det;
                    double off = (sum_qq * sum_x - sum_q * sum_xq) / det; // -mn
                    if (sc < 0.0) {
                        sc = 0.0;
                        mn = std::max(0.0, -sum_x * (1.0 / 32.0));
                    } else if (off > 0.0) {
                        mn = 0.0;
                        sc = (sum_qq > 0.0) ? std::max(0.0, sum_xq / sum_qq) : 0.0;
                    } else {
                        mn = -off;
                    }
                } else {
                    if (sum_x > 0.0 && sum_qq > 0.0) {
                        mn = 0.0;
                        sc = sum_xq / sum_qq;
                    } else {
                        sc = 0.0;
                        mn = std::max(0.0, -sum_x * (1.0 / 32.0));
                    }
                }
                // Exact SSE minus constant sum_xx
                double obj = sc * (sc * sum_qq - 2.0 * sum_xq - 2.0 * mn * sum_q)
                           + mn * (32.0 * mn + 2.0 * sum_x);
                if (obj < best_obj) {
                    best_obj = obj;
                    best_sc  = (float)sc;
                    best_mn  = (float)mn;
                }
            };

            float mid  = 0.5f * (xmin + xmax);
            float half = 0.5f * span;
            for (float c : SYM_CLIPS) {
                float lo = std::min(0.0f, mid - c * half);
                float hi = mid + c * half;
                eval_candidate(lo, hi);
            }
            for (float c : ONE_CLIPS) {
                eval_candidate(xmin, xmin + c * span);
                eval_candidate(std::min(0.0f, xmax - c * span), xmax);
            }
            // One coordinate-descent refinement step around best continuous (sc, mn)
            if (best_sc > 0.0f) {
                eval_candidate(-best_mn, 31.0f * best_sc - best_mn);
            }

            scales_f[s] = best_sc;
            mins_f[s]   = best_mn;
            if (best_sc > max_scale) max_scale = best_sc;
            if (best_mn > max_min)   max_min   = best_mn;
        }

        if (!(max_scale > 0.0f) && !(max_min > 0.0f)) {
            std::memset(&out[b], 0, sizeof(BlockQ5_K));
            continue;
        }

        uint16_t hd  = (max_scale > 0.0f) ? fp32_to_fp16(max_scale * (1.0f / 63.0f)) : 0u;
        uint16_t hdm = (max_min   > 0.0f) ? fp32_to_fp16(max_min   * (1.0f / 63.0f)) : 0u;
        float d      = fp16_to_fp32(hd);
        float dmin   = fp16_to_fp32(hdm);
        float inv_d    = (d    > 0.0f) ? (1.0f / d)    : 0.0f;
        float inv_dmin = (dmin > 0.0f) ? (1.0f / dmin) : 0.0f;

        uint8_t sc_q[8]{};
        uint8_t mn_q[8]{};
        uint8_t L[256];

        for (int s = 0; s < 8; ++s) {
            const float* ws = w256 + s * 32;
            int sc0 = (d    > 0.0f) ? std::clamp((int)std::lrintf(scales_f[s] * inv_d),    0, 63) : 0;
            int mn0 = (dmin > 0.0f) ? std::clamp((int)std::lrintf(mins_f[s]   * inv_dmin), 0, 63) : 0;

            int sc_lo = (d    > 0.0f) ? std::max(0,  sc0 - 1) : 0;
            int sc_hi = (d    > 0.0f) ? std::min(63, sc0 + 1) : 0;
            int mn_lo = (dmin > 0.0f) ? std::max(0,  mn0 - 1) : 0;
            int mn_hi = (dmin > 0.0f) ? std::min(63, mn0 + 1) : 0;

            int best_sq = sc0, best_mq = mn0;
            float best_sse = 1e38f;
            for (int sq = sc_lo; sq <= sc_hi; ++sq) {
                float d1  = d * (float)sq;
                float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
                for (int mq = mn_lo; mq <= mn_hi; ++mq) {
                    float m1 = dmin * (float)mq;
                    float sse = 0.0f;
                    if (d1 > 0.0f) {
                        for (int l = 0; l < 32; ++l) {
                            int q = (int)std::lrintf((ws[l] + m1) * id1);
                            if (q < 0)  q = 0;
                            if (q > 31) q = 31;
                            float err = ws[l] - (d1 * (float)q - m1);
                            sse += err * err;
                        }
                    } else {
                        for (int l = 0; l < 32; ++l) {
                            float err = ws[l] + m1;
                            sse += err * err;
                        }
                    }
                    if (sse < best_sse) {
                        best_sse = sse;
                        best_sq  = sq;
                        best_mq  = mq;
                    }
                }
            }

            sc_q[s] = (uint8_t)best_sq;
            mn_q[s] = (uint8_t)best_mq;
            float d1  = d * (float)best_sq;
            float m1  = dmin * (float)best_mq;
            float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
            for (int l = 0; l < 32; ++l) {
                int q = (d1 > 0.0f) ? std::clamp((int)std::lrintf((ws[l] + m1) * id1), 0, 31) : 0;
                L[s * 32 + l] = (uint8_t)q;
            }
        }

        out[b].d    = hd;
        out[b].dmin = hdm;
        std::memset(out[b].scales, 0, 12);
        for (int j = 0; j < 4; ++j) {
            out[b].scales[j]     = (uint8_t)(sc_q[j] & 63u);
            out[b].scales[j + 4] = (uint8_t)(mn_q[j] & 63u);
        }
        for (int j = 4; j < 8; ++j) {
            out[b].scales[j + 4]  = (uint8_t)((sc_q[j] & 0x0Fu) | ((mn_q[j] & 0x0Fu) << 4));
            out[b].scales[j - 4] |= (uint8_t)((sc_q[j] >> 4) << 6);
            out[b].scales[j]     |= (uint8_t)((mn_q[j] >> 4) << 6);
        }

        std::memset(out[b].qh, 0, 32);
        uint8_t u1 = 1u, u2 = 2u;
        for (int grp = 0; grp < 4; ++grp) {
            uint8_t* ql = out[b].qs + grp * 32;
            const uint8_t* L0 = L + grp * 64;
            const uint8_t* L1 = L0 + 32;
            for (int l = 0; l < 32; ++l) {
                uint8_t q0 = L0[l];
                uint8_t q1 = L1[l];
                ql[l] = (uint8_t)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
                if (q0 & 16u) out[b].qh[l] |= u1;
                if (q1 & 16u) out[b].qh[l] |= u2;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return (size_t)nb * sizeof(BlockQ5_K);
}

// MSE-optimal Q6_K row quantizer (256-elem superblock, 16x16 sub-blocks, signed int8 scales,
// bit-exact with BlockQ6_K / dequant_row_q6_k)
inline size_t quantize_row_q6_k(const float* src, void* dst, int64_t k) {
    auto* out = static_cast<BlockQ6_K*>(dst);
    const int64_t nb = k / 256;

#if defined(__AVX512F__) && !defined(__CUDA_ARCH__)
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vm32  = _mm512_set1_ps(-32.0f);
    const __m512 vp31  = _mm512_set1_ps( 31.0f);
    const __m512 vp32  = _mm512_set1_ps( 32.0f);
    const __m512 vinv_n32 = _mm512_set1_ps(-1.0f / 32.0f);
    constexpr int RND = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
#endif

    for (int64_t b = 0; b < nb; ++b) {
        const float* w256 = src + b * 256;
        alignas(64) float scales_f[16];
        float max_abs_sc = 0.0f;

#if defined(__AVX512F__) && !defined(__CUDA_ARCH__)
        __m512 col[16];
        detail::transpose_16x16_ps(w256, col);

        // Find signed max-abs element per sub-block across all 16 sub-blocks simultaneously
        __m512 vamax = _mm512_abs_ps(col[0]);
        __m512 vmaxv = col[0];
        for (int j = 1; j < 16; ++j) {
            __m512 va = _mm512_abs_ps(col[j]);
            __mmask16 gt = _mm512_cmp_ps_mask(va, vamax, _CMP_GT_OQ);
            vamax = _mm512_mask_mov_ps(vamax, gt, va);
            vmaxv = _mm512_mask_mov_ps(vmaxv, gt, col[j]);
        }
        __mmask16 nz = _mm512_cmp_ps_mask(vamax, vzero, _CMP_GT_OQ);
        if (nz == 0) {
            std::memset(&out[b], 0, sizeof(BlockQ6_K));
            continue;
        }
        // Phase-resonance fine search over [0.66 .. 1.22] step 0.02 (29 ratios)
        __m512 vbp_inv = _mm512_maskz_div_ps(nz, _mm512_set1_ps(-32.0f), vmaxv);
        __m512d vbest_sc_lo = _mm512_set1_pd(-1.0);
        __m512d vbest_sc_hi = _mm512_set1_pd(-1.0);
        __m512  vbest_step  = _mm512_mul_ps(vmaxv, vinv_n32);

        auto eval_q6_vec = [&](__m512 vinv) {
            __m512 vsxq = vzero, vsqq = vzero;
            for (int j = 0; j < 16; ++j) {
                __m512 vq = _mm512_roundscale_ps(_mm512_mul_ps(col[j], vinv), RND);
                vq = _mm512_min_ps(_mm512_max_ps(vq, vm32), vp31);
                vsxq = _mm512_fmadd_ps(col[j], vq, vsxq);
                vsqq = _mm512_fmadd_ps(vq, vq, vsqq);
            }
            __m512d sxq_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vsxq));
            __m512d sqq_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vsqq));
            __m512d sxq_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vsxq, 1));
            __m512d sqq_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vsqq, 1));
            __m512d vzero_d = _mm512_setzero_pd();
            __mmask8 ok_lo = _mm512_cmp_pd_mask(sqq_lo, vzero_d, _CMP_GT_OQ);
            __mmask8 ok_hi = _mm512_cmp_pd_mask(sqq_hi, vzero_d, _CMP_GT_OQ);
            __m512d st_lo  = _mm512_maskz_div_pd(ok_lo, sxq_lo, sqq_lo);
            __m512d st_hi  = _mm512_maskz_div_pd(ok_hi, sxq_hi, sqq_hi);
            __m512d sc_lo  = _mm512_maskz_mul_pd(ok_lo, sxq_lo, st_lo);
            __m512d sc_hi  = _mm512_maskz_mul_pd(ok_hi, sxq_hi, st_hi);
            __mmask8 bt_lo = _mm512_mask_cmp_pd_mask(ok_lo, sc_lo, vbest_sc_lo, _CMP_GT_OQ);
            __mmask8 bt_hi = _mm512_mask_cmp_pd_mask(ok_hi, sc_hi, vbest_sc_hi, _CMP_GT_OQ);
            vbest_sc_lo = _mm512_mask_mov_pd(vbest_sc_lo, bt_lo, sc_lo);
            vbest_sc_hi = _mm512_mask_mov_pd(vbest_sc_hi, bt_hi, sc_hi);
            __m512 vst_f = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(st_lo)),
                                              _mm512_cvtpd_ps(st_hi), 1);
            __mmask16 bt_all = (__mmask16)((uint16_t)bt_lo | ((uint16_t)bt_hi << 8));
            vbest_step = _mm512_mask_mov_ps(vbest_step, bt_all, vst_f);
        };

        for (int m = 66; m <= 122; m += 2) {
            eval_q6_vec(_mm512_mul_ps(vbp_inv, _mm512_set1_ps(100.0f / (float)m)));
        }
        _mm512_store_ps(scales_f, _mm512_maskz_mov_ps(nz, vbest_step));
        max_abs_sc = _mm512_reduce_max_ps(_mm512_abs_ps(_mm512_maskz_mov_ps(nz, vbest_step)));
#else
        for (int ib = 0; ib < 16; ++ib) {
            const float* ws = w256 + ib * 16;
            float max_v = 0.0f;
            float amax  = 0.0f;
            for (int j = 0; j < 16; ++j) {
                float a = std::fabs(ws[j]);
                if (a > amax) { amax = a; max_v = ws[j]; }
            }
            if (!(amax > 0.0f)) {
                scales_f[ib] = 0.0f;
                continue;
            }
            float best_step = -max_v * (1.0f / 32.0f);
            double best_score = -1.0;
            float bp = -max_v * (1.0f / 32.0f);
            for (int m = 66; m <= 122; m += 2) {
                float inv_step = 1.0f / (bp * ((float)m * 0.01f));
                double sxq = 0.0, sqq = 0.0;
                for (int j = 0; j < 16; ++j) {
                    int q = (int)std::lrintf(ws[j] * inv_step);
                    if (q < -32) q = -32;
                    if (q >  31) q =  31;
                    double qd = (double)q;
                    sxq += (double)ws[j] * qd;
                    sqq += qd * qd;
                }
                if (sqq > 0.0) {
                    double score = (sxq * sxq) / sqq;
                    if (score > best_score) {
                        best_score = score;
                        best_step  = (float)(sxq / sqq);
                    }
                }
            }
            scales_f[ib] = best_step;
            float asc = std::fabs(best_step);
            if (asc > max_abs_sc) max_abs_sc = asc;
        }
#endif

        if (!(max_abs_sc > 0.0f)) {
            std::memset(&out[b], 0, sizeof(BlockQ6_K));
            continue;
        }

        uint16_t hd = fp32_to_fp16(max_abs_sc * (1.0f / 127.0f));
        float d = fp16_to_fp32(hd);
        if (!(d > 0.0f)) {
            std::memset(&out[b], 0, sizeof(BlockQ6_K));
            continue;
        }
        float inv_d = 1.0f / d;

        alignas(64) uint8_t L[256];
        for (int ib = 0; ib < 16; ++ib) {
            const float* ws = w256 + ib * 16;
            if (scales_f[ib] == 0.0f) {
                out[b].scales[ib] = 0;
                std::memset(L + ib * 16, 32, 16);
                continue;
            }
            int sc0 = std::clamp((int)std::lrintf(scales_f[ib] * inv_d), -127, 127);
            int sc_lo = std::max(-127, sc0 - 3);
            int sc_hi = std::min( 127, sc0 + 3);
            int best_sc = sc0;
            float best_sse = 1e38f;
#if defined(__AVX512F__) && !defined(__CUDA_ARCH__)
            const __m512 vw = _mm512_loadu_ps(ws);
            __m512 best_vq = vzero;
            for (int sc = sc_lo; sc <= sc_hi; ++sc) {
                float sse;
                __m512 vq;
                if (sc == 0) {
                    vq  = vzero;
                    sse = _mm512_reduce_add_ps(_mm512_mul_ps(vw, vw));
                } else {
                    float step = d * (float)sc;
                    vq = _mm512_roundscale_ps(_mm512_mul_ps(vw, _mm512_set1_ps(1.0f / step)), RND);
                    vq = _mm512_min_ps(_mm512_max_ps(vq, vm32), vp31);
                    __m512 verr = _mm512_fnmadd_ps(vq, _mm512_set1_ps(step), vw);
                    sse = _mm512_reduce_add_ps(_mm512_mul_ps(verr, verr));
                }
                if (sse < best_sse) {
                    best_sse = sse;
                    best_sc  = sc;
                    best_vq  = vq;
                }
            }
            out[b].scales[ib] = (int8_t)best_sc;
            __m512i vqi = _mm512_cvtps_epi32(_mm512_add_ps(best_vq, vp32));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(L + ib * 16), _mm512_cvtepi32_epi8(vqi));
#else
            for (int sc = sc_lo; sc <= sc_hi; ++sc) {
                float sse = 0.0f;
                if (sc == 0) {
                    for (int j = 0; j < 16; ++j) sse += ws[j] * ws[j];
                } else {
                    float step = d * (float)sc;
                    float inv_step = 1.0f / step;
                    for (int j = 0; j < 16; ++j) {
                        int q = (int)std::lrintf(ws[j] * inv_step);
                        if (q < -32) q = -32;
                        if (q >  31) q =  31;
                        float err = ws[j] - (float)q * step;
                        sse += err * err;
                    }
                }
                if (sse < best_sse) {
                    best_sse = sse;
                    best_sc  = sc;
                }
            }
            out[b].scales[ib] = (int8_t)best_sc;
            if (best_sc == 0) {
                std::memset(L + ib * 16, 32, 16);
            } else {
                float inv_step = 1.0f / (d * (float)best_sc);
                for (int j = 0; j < 16; ++j) {
                    int q = (int)std::lrintf(ws[j] * inv_step);
                    if (q < -32) q = -32;
                    if (q >  31) q =  31;
                    L[ib * 16 + j] = (uint8_t)(q + 32);
                }
            }
#endif
        }

        out[b].d = hd;
        for (int h = 0; h < 2; ++h) {
            const uint8_t* Lh = L + h * 128;
            uint8_t* ql = out[b].ql + h * 64;
            uint8_t* qh = out[b].qh + h * 32;
            for (int l = 0; l < 32; ++l) {
                uint8_t q1 = Lh[l +  0];
                uint8_t q2 = Lh[l + 32];
                uint8_t q3 = Lh[l + 64];
                uint8_t q4 = Lh[l + 96];
                ql[l +  0] = (uint8_t)((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
                ql[l + 32] = (uint8_t)((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
                qh[l]      = (uint8_t)(((q1 >> 4) & 3u)
                                     | (((q2 >> 4) & 3u) << 2)
                                     | (((q3 >> 4) & 3u) << 4)
                                     | (((q4 >> 4) & 3u) << 6));
            }
        }
    }
    return (size_t)nb * sizeof(BlockQ6_K);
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

// P1 Pre-Unpacked Planar Q3_K SOA Quantizer: FULL int8 scale dynamic range [-127 .. +127]
// with wide outlier-clipping MSE search (0.44x..1.01x minimax across both signs + exact least-squares
// step projection + vertical 16x16 AVX-512F/BW fast path)! Keeps exact MetaQ3_K + 96B planar layout!
inline void quantize_row_q3_k_planar_soa(const float* src, uint8_t* qs_dst, MetaQ3_K* meta_dst, int64_t k) {
    static constexpr float INV_ALPHAS[8] = {
        1.0f / 0.44f, 1.0f / 0.51f, 1.0f / 0.58f, 1.0f / 0.66f,
        1.0f / 0.74f, 1.0f / 0.83f, 1.0f / 0.92f, 1.0f / 1.01f
    };
    const int64_t nb = k / 256;

#if defined(__AVX512F__) && !defined(__CUDA_ARCH__)
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vone  = _mm512_set1_ps( 1.0f);
    const __m512 vmone = _mm512_set1_ps(-1.0f);
    const __m512 vqtr  = _mm512_set1_ps( 0.25f);
    const __m512 vthd  = _mm512_set1_ps( 1.0f / 3.0f);
    const __m512 vm4   = _mm512_set1_ps(-4.0f);
    const __m512 vp3   = _mm512_set1_ps( 3.0f);
    const __m512 vp4   = _mm512_set1_ps( 4.0f);
    const __m512 vm127 = _mm512_set1_ps(-127.0f);
    const __m512 vp127 = _mm512_set1_ps( 127.0f);
    constexpr int RND  = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
#endif

    for (int64_t b = 0; b < nb; ++b) {
        const float* w = src + b * 256;
        alignas(64) uint8_t q_sym[256];

#if defined(__AVX512F__) && !defined(__CUDA_ARCH__)
        __m512 col[16];
        detail::transpose_16x16_ps(w, col);

        __m512 vmn = col[0], vmx = col[0];
        for (int j = 1; j < 16; ++j) {
            vmn = _mm512_min_ps(vmn, col[j]);
            vmx = _mm512_max_ps(vmx, col[j]);
        }
        __m512 vneg_mn = _mm512_sub_ps(vzero, vmn);
        __m512 vreq_p  = _mm512_max_ps(_mm512_mul_ps(vneg_mn, vqtr), _mm512_mul_ps(vmx, vthd));
        __m512 vreq_n  = _mm512_max_ps(_mm512_mul_ps(vmx, vqtr),     _mm512_mul_ps(vneg_mn, vthd));
        __mmask16 nz_p = _mm512_cmp_ps_mask(vreq_p, vzero, _CMP_GT_OQ);
        __mmask16 nz_n = _mm512_cmp_ps_mask(vreq_n, vzero, _CMP_GT_OQ);
        if ((nz_p | nz_n) == 0) {
            meta_dst[b].d = 0.0f;
            std::memset(meta_dst[b].scales, 0, 16);
            std::memset(qs_dst + b * 96, 0, 96);
            continue;
        }
        __m512 vinv_rp = _mm512_maskz_div_ps(nz_p, vone,  vreq_p);
        __m512 vinv_rn = _mm512_maskz_div_ps(nz_n, vmone, vreq_n);

        __m512 vbest_score = _mm512_set1_ps(-1.0f);
        __m512 vbest_step  = vzero;

        // Evaluate BOTH signs simultaneously per alpha (halves L1 loads of col[0..15]!)
        for (int a = 0; a < 8; ++a) {
            __m512 via   = _mm512_set1_ps(INV_ALPHAS[a]);
            __m512 vinv0 = _mm512_mul_ps(vinv_rp, via);
            __m512 vinv1 = _mm512_mul_ps(vinv_rn, via);
            __m512 vsxq0 = vzero, vsqq0 = vzero;
            __m512 vsxq1 = vzero, vsqq1 = vzero;
            for (int j = 0; j < 16; ++j) {
                __m512 cj  = col[j];
                __m512 vq0 = _mm512_roundscale_ps(_mm512_mul_ps(cj, vinv0), RND);
                __m512 vq1 = _mm512_roundscale_ps(_mm512_mul_ps(cj, vinv1), RND);
                vq0 = _mm512_min_ps(_mm512_max_ps(vq0, vm4), vp3);
                vq1 = _mm512_min_ps(_mm512_max_ps(vq1, vm4), vp3);
                vsxq0 = _mm512_fmadd_ps(cj,  vq0, vsxq0);
                vsqq0 = _mm512_fmadd_ps(vq0, vq0, vsqq0);
                vsxq1 = _mm512_fmadd_ps(cj,  vq1, vsxq1);
                vsqq1 = _mm512_fmadd_ps(vq1, vq1, vsqq1);
            }
            __mmask16 ok0 = _mm512_cmp_ps_mask(vsqq0, vzero, _CMP_GT_OQ);
            __m512 vst0   = _mm512_maskz_div_ps(ok0, vsxq0, vsqq0);
            __m512 vsc0   = _mm512_maskz_mul_ps(ok0, vsxq0, vst0);
            __mmask16 bt0 = _mm512_mask_cmp_ps_mask(ok0, vsc0, vbest_score, _CMP_GT_OQ);
            vbest_score   = _mm512_mask_mov_ps(vbest_score, bt0, vsc0);
            vbest_step    = _mm512_mask_mov_ps(vbest_step,  bt0, vst0);

            __mmask16 ok1 = _mm512_cmp_ps_mask(vsqq1, vzero, _CMP_GT_OQ);
            __m512 vst1   = _mm512_maskz_div_ps(ok1, vsxq1, vsqq1);
            __m512 vsc1   = _mm512_maskz_mul_ps(ok1, vsxq1, vst1);
            __mmask16 bt1 = _mm512_mask_cmp_ps_mask(ok1, vsc1, vbest_score, _CMP_GT_OQ);
            vbest_score   = _mm512_mask_mov_ps(vbest_score, bt1, vsc1);
            vbest_step    = _mm512_mask_mov_ps(vbest_step,  bt1, vst1);
        }
        // One coordinate-descent refinement pass
        {
            __mmask16 ok_r = _mm512_cmp_ps_mask(vbest_step, vzero, _CMP_NEQ_OQ);
            __m512 vinv_r  = _mm512_maskz_div_ps(ok_r, vone, vbest_step);
            __m512 vsxq = vzero, vsqq = vzero;
            for (int j = 0; j < 16; ++j) {
                __m512 cj = col[j];
                __m512 vq = _mm512_roundscale_ps(_mm512_mul_ps(cj, vinv_r), RND);
                vq = _mm512_min_ps(_mm512_max_ps(vq, vm4), vp3);
                vsxq = _mm512_fmadd_ps(cj, vq, vsxq);
                vsqq = _mm512_fmadd_ps(vq, vq, vsqq);
            }
            __mmask16 ok = _mm512_cmp_ps_mask(vsqq, vzero, _CMP_GT_OQ);
            __m512 vst   = _mm512_maskz_div_ps(ok, vsxq, vsqq);
            __m512 vsc   = _mm512_maskz_mul_ps(ok, vsxq, vst);
            __mmask16 bt = _mm512_mask_cmp_ps_mask(ok, vsc, vbest_score, _CMP_GT_OQ);
            vbest_step   = _mm512_mask_mov_ps(vbest_step, bt, vst);
        }

        float max_opt = _mm512_reduce_max_ps(_mm512_abs_ps(vbest_step));
        if (!(max_opt > 0.0f)) {
            meta_dst[b].d = 0.0f;
            std::memset(meta_dst[b].scales, 0, 16);
            std::memset(qs_dst + b * 96, 0, 96);
            continue;
        }
        const float d = max_opt * (1.0f / 127.0f);
        const float inv_d = 1.0f / d;
        meta_dst[b].d = d;

        __m512 vsc_f = _mm512_roundscale_ps(_mm512_mul_ps(vbest_step, _mm512_set1_ps(inv_d)), RND);
        vsc_f = _mm512_min_ps(_mm512_max_ps(vsc_f, vm127), vp127);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(meta_dst[b].scales),
                         _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(vsc_f)));

        alignas(64) float inv_steps[16];
        __mmask16 sc_nz = _mm512_cmp_ps_mask(vsc_f, vzero, _CMP_NEQ_OQ);
        __m512 vinv_f = _mm512_maskz_div_ps(sc_nz, vone, _mm512_mul_ps(vsc_f, _mm512_set1_ps(d)));
        _mm512_store_ps(inv_steps, vinv_f);

        for (int s = 0; s < 16; ++s) {
            __m512 vw = _mm512_loadu_ps(w + s * 16);
            __m512 vq = _mm512_roundscale_ps(_mm512_mul_ps(vw, _mm512_set1_ps(inv_steps[s])), RND);
            vq = _mm512_add_ps(_mm512_min_ps(_mm512_max_ps(vq, vm4), vp3), vp4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q_sym + s * 16),
                             _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(vq)));
        }
#else
        float opt_step[16];
        float max_opt = 0.0f;
        for (int s = 0; s < 16; ++s) {
            const float* ws = w + s * 16;
            float mn = ws[0], mx = ws[0];
            for (int j = 1; j < 16; ++j) {
                float v = ws[j];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if (mn == 0.0f && mx == 0.0f) {
                opt_step[s] = 0.0f;
                continue;
            }
            float req_pos = std::max(-mn * 0.25f,  mx * (1.0f / 3.0f));
            float req_neg = std::max( mx * 0.25f, -mn * (1.0f / 3.0f));
            float best_score = -1.0f;
            float best_step  = (req_pos > 0.0f) ? req_pos : -req_neg;

            auto eval_step = [&](float inv_step) {
                float sxq = 0.0f, sqq = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    int q = (int)std::lrintf(ws[j] * inv_step);
                    if (q < -4) q = -4;
                    if (q >  3) q =  3;
                    float qf = (float)q;
                    sxq += ws[j] * qf;
                    sqq += qf * qf;
                }
                if (sqq > 0.0f) {
                    float score = (sxq * sxq) / sqq;
                    if (score > best_score) {
                        best_score = score;
                        best_step  = sxq / sqq;
                    }
                }
            };
            if (req_pos > 0.0f) {
                float inv_rp = 1.0f / req_pos;
                for (float ia : INV_ALPHAS) eval_step(inv_rp * ia);
            }
            if (req_neg > 0.0f) {
                float inv_rn = -1.0f / req_neg;
                for (float ia : INV_ALPHAS) eval_step(inv_rn * ia);
            }
            if (best_step != 0.0f) eval_step(1.0f / best_step);
            opt_step[s] = best_step;
            float aopt = std::fabs(best_step);
            if (aopt > max_opt) max_opt = aopt;
        }
        if (!(max_opt > 0.0f)) {
            meta_dst[b].d = 0.0f;
            std::memset(meta_dst[b].scales, 0, 16);
            std::memset(qs_dst + b * 96, 0, 96);
            continue;
        }
        const float d = max_opt * (1.0f / 127.0f);
        const float inv_d = 1.0f / d;
        meta_dst[b].d = d;
        for (int s = 0; s < 16; ++s) {
            int sc = std::clamp((int)std::lrintf(opt_step[s] * inv_d), -127, 127);
            meta_dst[b].scales[s] = (int8_t)sc;
            if (sc == 0) {
                std::memset(q_sym + s * 16, 4, 16);
            } else {
                const float* ws = w + s * 16;
                float inv_step = 1.0f / (d * (float)sc);
                for (int j = 0; j < 16; ++j) {
                    int q = (int)std::lrintf(ws[j] * inv_step) + 4;
                    if (q < 0) q = 0;
                    if (q > 7) q = 7;
                    q_sym[s * 16 + j] = (uint8_t)q;
                }
            }
        }
#endif

        uint8_t* q_out = qs_dst + b * 96;
        uint8_t* qs_lo = q_out;
#if defined(__AVX512BW__) && !defined(__CUDA_ARCH__)
        const __m512i m3 = _mm512_set1_epi8(0x03);
        const __m512i m4 = _mm512_set1_epi8(0x04);
        uint64_t km[4];
        __m512i q0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(q_sym +   0));
        __m512i q1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(q_sym +  64));
        __m512i q2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(q_sym + 128));
        __m512i q3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(q_sym + 192));
        km[0] = (uint64_t)_mm512_test_epi8_mask(q0, m4);
        km[1] = (uint64_t)_mm512_test_epi8_mask(q1, m4);
        km[2] = (uint64_t)_mm512_test_epi8_mask(q2, m4);
        km[3] = (uint64_t)_mm512_test_epi8_mask(q3, m4);
        std::memcpy(q_out + 64, km, 32);
        __m512i l0 = _mm512_and_si512(q0, m3);
        __m512i l1 = _mm512_slli_epi16(_mm512_and_si512(q1, m3), 2);
        __m512i l2 = _mm512_slli_epi16(_mm512_and_si512(q2, m3), 4);
        __m512i l3 = _mm512_slli_epi16(_mm512_and_si512(q3, m3), 6);
        __m512i packed = _mm512_or_si512(_mm512_or_si512(l0, l1), _mm512_or_si512(l2, l3));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(qs_lo), packed);
#else
        uint64_t km[4] = {0, 0, 0, 0};
        std::memset(qs_lo, 0, 64);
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
        std::memcpy(q_out + 64, km, 32);
#endif
    }
}

inline void dequant_row_q3_k_soa(const uint8_t* qs_src, const MetaQ3_K* meta_src, float* dst, size_t k) {
    size_t nb = k / 256;
#if defined(__AVX512BW__) && !defined(__CUDA_ARCH__)
    const __m512i m3 = _mm512_set1_epi8(0x03);
    const __m512i v4 = _mm512_set1_epi8(0x04);
    for (size_t b = 0; b < nb; ++b) {
        float d = meta_src[b].d;
        const uint8_t* qs_lo = qs_src + b * 96;
        uint64_t km[4];
        std::memcpy(km, qs_lo + 64, 32);
        __m512i raw64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs_lo));

        __m512i q[4];
        q[0] = _mm512_and_si512(raw64, m3);
        q[1] = _mm512_and_si512(_mm512_srli_epi16(raw64, 2), m3);
        q[2] = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), m3);
        q[3] = _mm512_and_si512(_mm512_srli_epi16(raw64, 6), m3);

        float* out = dst + b * 256;
        for (int quad = 0; quad < 4; ++quad) {
            __m512i qs = _mm512_mask_sub_epi8(q[quad], (__mmask64)(~km[quad]), q[quad], v4);
            const int s0 = quad * 4;
            _mm512_storeu_ps(out + (s0 + 0) * 16,
                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qs, 0))),
                              _mm512_set1_ps(d * (float)meta_src[b].scales[s0 + 0])));
            _mm512_storeu_ps(out + (s0 + 1) * 16,
                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qs, 1))),
                              _mm512_set1_ps(d * (float)meta_src[b].scales[s0 + 1])));
            _mm512_storeu_ps(out + (s0 + 2) * 16,
                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qs, 2))),
                              _mm512_set1_ps(d * (float)meta_src[b].scales[s0 + 2])));
            _mm512_storeu_ps(out + (s0 + 3) * 16,
                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qs, 3))),
                              _mm512_set1_ps(d * (float)meta_src[b].scales[s0 + 3])));
        }
    }
#else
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
#endif
}

} // namespace q4e
