#include "q4e/cpu_moe.hpp"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace q4e {

namespace {

static std::vector<int> detect_physical_cores() {
    std::vector<int> cores;
    for (int c = 0; c < 64; ++c) {
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        FILE* f = std::fopen(path, "r");
        if (f) {
            int first = -1;
            if (std::fscanf(f, "%d", &first) == 1 && first == c) cores.push_back(c);
            std::fclose(f);
        }
    }
    if (cores.empty()) {
        for (int c = 0; c < 8; ++c) cores.push_back(c);
    }
    return cores;
}

static void pin_to_core(int core_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// Exact-precision (< 1.5 ULP, zero external libm/PLT calls, zero ZMM clobbers!) inline SIMD exp/SiLU.
// Range-clamped to [-87.33654475f, 88.0f] so 2^n is always a finite normal FP32 with zero NaN/Inf.
static inline __m128 exp_m128_ps(__m128 x) {
    x = _mm_min_ps(_mm_max_ps(x, _mm_set1_ps(-87.33654475f)), _mm_set1_ps(88.0f));
    const __m128 log2e  = _mm_set1_ps(1.44269504088896341f);
    const __m128 ln2_hi = _mm_set1_ps(0.693145751953125f);
    const __m128 ln2_lo = _mm_set1_ps(1.428606765330187045e-6f);
    __m128 fx = _mm_round_ps(_mm_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m128 r  = _mm_fnmadd_ps(fx, ln2_hi, x);
    r         = _mm_fnmadd_ps(fx, ln2_lo, r);
    // Degree-7 Taylor polynomial on [-ln(2)/2, +ln(2)/2]: max err ~5e-9 (< 0.5 ULP!)
    __m128 p = _mm_set1_ps(1.98412698e-4f);
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.38888889e-3f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(8.33333377e-3f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(4.16666679e-2f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.66666672e-1f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(5.00000000e-1f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f));
    __m128i emm = _mm_slli_epi32(_mm_add_epi32(_mm_cvtps_epi32(fx), _mm_set1_epi32(127)), 23);
    return _mm_mul_ps(p, _mm_castsi128_ps(emm));
}

static inline __m128 silu_mul_m128_ps(__m128 g, __m128 u) {
    __m128 neg_g = _mm_xor_ps(g, _mm_set1_ps(-0.0f));
    __m128 denom = _mm_add_ps(_mm_set1_ps(1.0f), exp_m128_ps(neg_g));
    return _mm_mul_ps(_mm_div_ps(g, denom), u);
}

inline float silu_mul_f32(float g, float u) {
    return _mm_cvtss_f32(silu_mul_m128_ps(_mm_set_ss(g), _mm_set_ss(u)));
}

inline float load_lora_scalar(const void* p, DType dt, size_t idx) {
    if (dt == DType::F16) return fp16_to_fp32(reinterpret_cast<const uint16_t*>(p)[idx]);
    if (dt == DType::BF16) {
        uint32_t u = (uint32_t)reinterpret_cast<const uint16_t*>(p)[idx] << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    return reinterpret_cast<const float*>(p)[idx];
}

// Batched multi-token FP16 R=2 LoRA down-projection: reads lora_a and lora_b ONCE for NT tokens!
template <int NT>
[[gnu::always_inline]]
static inline void apply_lora_down_f16_r2_ntok(const uint16_t* a16, const uint16_t* b16,
                                               const float* const* ib_ptrs, const float* wts,
                                               int n_ff, float* const* y_ptrs,
                                               int r_begin, int r_end) {
    const uint16_t* ar0 = a16;
    const uint16_t* ar1 = a16 + (size_t)n_ff;
    __m512 vs0[NT], vs1[NT];
    for (int t = 0; t < NT; ++t) {
        vs0[t] = _mm512_setzero_ps();
        vs1[t] = _mm512_setzero_ps();
    }
    int i = 0;
    for (; i + 16 <= n_ff; i += 16) {
        __m512 va0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ar0 + i)));
        __m512 va1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ar1 + i)));
        for (int t = 0; t < NT; ++t) {
            __m512 vx = _mm512_loadu_ps(ib_ptrs[t] + i);
            vs0[t] = _mm512_fmadd_ps(va0, vx, vs0[t]);
            vs1[t] = _mm512_fmadd_ps(va1, vx, vs1[t]);
        }
    }
    float h0[NT], h1[NT];
    for (int t = 0; t < NT; ++t) {
        float a0 = _mm512_reduce_add_ps(vs0[t]);
        float a1 = _mm512_reduce_add_ps(vs1[t]);
        for (int ii = i; ii < n_ff; ++ii) {
            float xv = ib_ptrs[t][ii];
            a0 += fp16_to_fp32(ar0[ii]) * xv;
            a1 += fp16_to_fp32(ar1[ii]) * xv;
        }
        h0[t] = a0 * wts[t];
        h1[t] = a1 * wts[t];
    }

    __m512 vh0[NT], vh1[NT];
    for (int t = 0; t < NT; ++t) {
        vh0[t] = _mm512_set1_ps(h0[t]);
        vh1[t] = _mm512_set1_ps(h1[t]);
    }
    const __m512i idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    int r = r_begin;
    for (; r + 16 <= r_end; r += 16) {
        __m512 vb_lo = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b16 + (size_t)r * 2)));
        __m512 vb_hi = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b16 + (size_t)(r + 8) * 2)));
        __m512 vb0   = _mm512_permutex2var_ps(vb_lo, idx_even, vb_hi);
        __m512 vb1   = _mm512_permutex2var_ps(vb_lo, idx_odd,  vb_hi);
        for (int t = 0; t < NT; ++t) {
            __m512 vy = _mm512_loadu_ps(y_ptrs[t] + r);
            vy = _mm512_fmadd_ps(vb0, vh0[t], vy);
            vy = _mm512_fmadd_ps(vb1, vh1[t], vy);
            _mm512_storeu_ps(y_ptrs[t] + r, vy);
        }
    }
    for (; r < r_end; ++r) {
        float b0 = fp16_to_fp32(b16[(size_t)r * 2]);
        float b1 = fp16_to_fp32(b16[(size_t)r * 2 + 1]);
        for (int t = 0; t < NT; ++t) {
            y_ptrs[t][r] += b0 * h0[t] + b1 * h1[t];
        }
    }
}

static inline void apply_lora_down_ntok_avx512(const void* lora_a, const void* lora_b, DType dt, int R,
                                               int n_tok, const float* const* ib_ptrs, const float* wts,
                                               int n_ff, float* const* y_ptrs, int r_begin, int r_end) {
    if (dt == DType::F16 && R == 2) {
        const uint16_t* a16 = reinterpret_cast<const uint16_t*>(lora_a);
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(lora_b);
        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            int nt = std::min(4, n_tok - t0);
            if      (nt == 1) apply_lora_down_f16_r2_ntok<1>(a16, b16, ib_ptrs + t0, wts + t0, n_ff, y_ptrs + t0, r_begin, r_end);
            else if (nt == 2) apply_lora_down_f16_r2_ntok<2>(a16, b16, ib_ptrs + t0, wts + t0, n_ff, y_ptrs + t0, r_begin, r_end);
            else if (nt == 3) apply_lora_down_f16_r2_ntok<3>(a16, b16, ib_ptrs + t0, wts + t0, n_ff, y_ptrs + t0, r_begin, r_end);
            else              apply_lora_down_f16_r2_ntok<4>(a16, b16, ib_ptrs + t0, wts + t0, n_ff, y_ptrs + t0, r_begin, r_end);
        }
        return;
    }
    // General batched fallback (reads lora_a and lora_b once per 4-token chunk!)
    for (int t0 = 0; t0 < n_tok; t0 += 4) {
        int nt = std::min(4, n_tok - t0);
        float h[4][64];
        if (dt == DType::F16) {
            const uint16_t* a16 = reinterpret_cast<const uint16_t*>(lora_a);
            const uint16_t* b16 = reinterpret_cast<const uint16_t*>(lora_b);
            for (int k = 0; k < R; ++k) {
                const uint16_t* ar = a16 + (size_t)k * n_ff;
                __m512 vs[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                int i = 0;
                for (; i + 16 <= n_ff; i += 16) {
                    __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ar + i)));
                    for (int t = 0; t < nt; ++t) {
                        vs[t] = _mm512_fmadd_ps(va, _mm512_loadu_ps(ib_ptrs[t0 + t] + i), vs[t]);
                    }
                }
                for (int t = 0; t < nt; ++t) {
                    float acc = _mm512_reduce_add_ps(vs[t]);
                    for (int ii = i; ii < n_ff; ++ii) acc += fp16_to_fp32(ar[ii]) * ib_ptrs[t0 + t][ii];
                    h[t][k] = acc * wts[t0 + t];
                }
            }
            for (int r = r_begin; r < r_end; ++r) {
                const uint16_t* br = b16 + (size_t)r * R;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = 0; k < R; ++k) {
                    float bk = fp16_to_fp32(br[k]);
                    for (int t = 0; t < nt; ++t) v[t] += bk * h[t][k];
                }
                for (int t = 0; t < nt; ++t) y_ptrs[t0 + t][r] += v[t];
            }
        } else {
            for (int k = 0; k < R; ++k) {
                size_t row_off = (size_t)k * n_ff;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int i = 0; i < n_ff; ++i) {
                    float av = load_lora_scalar(lora_a, dt, row_off + i);
                    for (int t = 0; t < nt; ++t) acc[t] += av * ib_ptrs[t0 + t][i];
                }
                for (int t = 0; t < nt; ++t) h[t][k] = acc[t] * wts[t0 + t];
            }
            for (int r = r_begin; r < r_end; ++r) {
                size_t boff = (size_t)r * R;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = 0; k < R; ++k) {
                    float bk = load_lora_scalar(lora_b, dt, boff + k);
                    for (int t = 0; t < nt; ++t) v[t] += bk * h[t][k];
                }
                for (int t = 0; t < nt; ++t) y_ptrs[t0 + t][r] += v[t];
            }
        }
    }
}

// KVALUES_IQ4NL shifted by +128 into unsigned [1..241] for AVX-512 VNNI vpdpbusd (u8 * i8)!
alignas(64) static constexpr uint8_t KVALUES_IQ4NL_U8_64[64] = {
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
};

// Fast in-register horizontal sum of 4 int32s per 128-bit lane -> __m128i (4 x int32, 1 per lane)
inline __m128i hsum_4x_lane32(__m512i v) {
    __m512i s1 = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, _MM_PERM_CDAB));
    __m512i s2 = _mm512_add_epi32(s1, _mm512_shuffle_epi32(s1, _MM_PERM_BADC));
    const __m512i idx = _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    return _mm512_castsi512_si128(_mm512_permutexvar_epi32(idx, s2));
}

// Fast in-register horizontal sum of 8 int32s per 256-bit half -> (low_half_sum, high_half_sum)
inline void hsum_2x_half256(__m512i v, int32_t& s_lo, int32_t& s_hi) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m128i lo128 = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
    lo128 = _mm_add_epi32(lo128, _mm_shuffle_epi32(lo128, _MM_SHUFFLE(1, 0, 3, 2)));
    lo128 = _mm_add_epi32(lo128, _mm_shuffle_epi32(lo128, _MM_SHUFFLE(2, 3, 0, 1)));
    s_lo = _mm_cvtsi128_si32(lo128);

    __m128i hi128 = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
    hi128 = _mm_add_epi32(hi128, _mm_shuffle_epi32(hi128, _MM_SHUFFLE(1, 0, 3, 2)));
    hi128 = _mm_add_epi32(hi128, _mm_shuffle_epi32(hi128, _MM_SHUFFLE(2, 3, 0, 1)));
    s_hi = _mm_cvtsi128_si32(hi128);
}

inline float hsum_m128_ps(__m128 v) {
    __m128 sh = _mm_movehdup_ps(v);
    __m128 s1 = _mm_add_ps(v, sh);
    return _mm_cvtss_f32(_mm_add_ss(s1, _mm_movehl_ps(sh, s1)));
}

inline float hsum_m256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    return hsum_m128_ps(_mm_add_ps(lo, hi));
}

// Pure SIMD IQ4_XS 8x scale decode -> __m256 [d * (ls[0..7] - 32)] (replaces ~50 scalar ops/row!)
[[gnu::always_inline]]
static inline __m256 decode_iq4_xs_scales_ps(const MetaIQ4_XS& m,
                                             __m256i vsh_shift, __m256i vmask30, __m256i v32) {
    uint32_t sl;
    std::memcpy(&sl, m.scales_l, 4);
    __m128i vsl = _mm_cvtsi32_si128((int)sl);
    __m128i m0f = _mm_set1_epi8(0x0F);
    __m128i slo = _mm_and_si128(vsl, m0f);
    __m128i shi = _mm_and_si128(_mm_srli_epi16(vsl, 4), m0f);
    __m256i lo8 = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(slo, shi));
    __m256i hi8 = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_set1_epi32((int)((uint32_t)m.scales_h << 4)), vsh_shift),
        vmask30);
    __m256i ls8 = _mm256_sub_epi32(_mm256_or_si256(lo8, hi8), v32);
    return _mm256_mul_ps(_mm256_cvtepi32_ps(ls8), _mm256_set1_ps(fp16_to_fp32(m.d)));
}

// Bit-parallel Q4_K 8x (scale, min) decode -> __m256 vsc_d = d*sc[0..7], vmn_dm = dmin*mn[0..7]
[[gnu::always_inline]]
static inline void decode_q4_k_scales_ps(const MetaQ4_K& m, __m256& vsc_d, __m256& vmn_dm) {
    uint32_t u0, u1, u2;
    std::memcpy(&u0, m.scales + 0, 4);
    std::memcpy(&u1, m.scales + 4, 4);
    std::memcpy(&u2, m.scales + 8, 4);
    uint32_t sc_lo = u0 & 0x3F3F3F3Fu;
    uint32_t mn_lo = u1 & 0x3F3F3F3Fu;
    uint32_t sc_hi = (u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u);
    uint32_t mn_hi = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u);
    uint64_t sc64  = (uint64_t)sc_lo | ((uint64_t)sc_hi << 32);
    uint64_t mn64  = (uint64_t)mn_lo | ((uint64_t)mn_hi << 32);
    __m256i vsc_i  = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)sc64));
    __m256i vmn_i  = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)mn64));
    vsc_d  = _mm256_mul_ps(_mm256_cvtepi32_ps(vsc_i), _mm256_set1_ps(fp16_to_fp32(m.d)));
    vmn_dm = _mm256_mul_ps(_mm256_cvtepi32_ps(vmn_i), _mm256_set1_ps(fp16_to_fp32(m.dmin)));
}

// Reduce Q4_K (a_lo, a_hi) -> 4 lanes [sb0, sb2, sb1, sb3] (4 int32s per lane, before 4->1 hsum)
[[gnu::always_inline]]
static inline __m512i q4k_combine_lo_hi(__m512i a_lo, __m512i a_hi) {
    __m512i ra = _mm512_shuffle_i32x4(a_lo, a_hi, _MM_SHUFFLE(2, 0, 2, 0));
    __m512i rb = _mm512_shuffle_i32x4(a_lo, a_hi, _MM_SHUFFLE(3, 1, 3, 1));
    return _mm512_add_epi32(ra, rb);
}

// Fold two 512-bit row accumulators (r0, r1) from 4 int32s/lane -> 2 int32s/lane in ONE ZMM!
// Output lane L: [r0_e0+e2, r0_e1+e3, r1_e0+e2, r1_e1+e3]
[[gnu::always_inline]]
static inline __m512i hsum_pair_fold64(__m512i r0, __m512i r1) {
    return _mm512_add_epi32(_mm512_unpacklo_epi64(r0, r1), _mm512_unpackhi_epi64(r0, r1));
}

// Finish 1-token dual-row reduction from hsum_pair_fold64 output -> __m256i [r0(4) | r1(4)]
[[gnu::always_inline]]
static inline __m256i hsum_pair_finish_1tok(__m512i s, __m512i idx_1tok) {
    __m512i s2 = _mm512_add_epi32(s, _mm512_shuffle_epi32(s, _MM_PERM_CDAB));
    return _mm512_castsi512_si256(_mm512_permutexvar_epi32(idx_1tok, s2));
}

// Finish 2-token dual-row reduction from (sA, sB) simultaneously using ONE vpermd!
// Output: dotsA = [tA_r0(4) | tA_r1(4)], dotsB = [tB_r0(4) | tB_r1(4)]
[[gnu::always_inline]]
static inline void hsum_pair_finish_2tok(__m512i sA, __m512i sB, __m512i idx_2tok,
                                         __m256i& dotsA, __m256i& dotsB) {
    __m512i evens = _mm512_castps_si512(_mm512_shuffle_ps(_mm512_castsi512_ps(sA), _mm512_castsi512_ps(sB), 0x88));
    __m512i odds  = _mm512_castps_si512(_mm512_shuffle_ps(_mm512_castsi512_ps(sA), _mm512_castsi512_ps(sB), 0xDD));
    __m512i both  = _mm512_permutexvar_epi32(idx_2tok, _mm512_add_epi32(evens, odds));
    dotsA = _mm512_castsi512_si256(both);
    dotsB = _mm512_extracti64x4_epi64(both, 1);
}

// Reduce Q4_K (a_lo, a_hi) -> 4 lanes [sb0, sb2, sb1, sb3] with horizontal sums replicated in each lane
[[gnu::always_inline]]
static inline __m512i q4k_reduce_half_lanes(__m512i a_lo, __m512i a_hi) {
    __m512i s = q4k_combine_lo_hi(a_lo, a_hi);
    s = _mm512_add_epi32(s, _mm512_shuffle_epi32(s, _MM_PERM_CDAB));
    s = _mm512_add_epi32(s, _mm512_shuffle_epi32(s, _MM_PERM_BADC));
    return s;
}

} // namespace

namespace {

// Dtype-targeted fast activation quantizer: writes ONLY the shuffled buffer & bias needed by `dt`!
// Cuts BlockQ8_32 write footprint by 3x (320B vs 960B per 256 elems) with zero store-forwarding stalls.
template <int MODE> // 0 = All (public API), 1 = IQ4_XS only, 2 = Q4_K only
[[gnu::always_inline]]
static inline void quantize_row_q8_32_impl(const float* x, BlockQ8_32* y, int k) {
    const int nb = k / 256;
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));

    auto quant_pair_sb = [&](const float* xi, int sb0, BlockQ8_32& yb) -> __m512i {
        __m128i q[4];
        for (int p = 0; p < 2; ++p) {
            const int sb = sb0 + p;
            const float* xs = xi + sb * 32;
            __m512 v0 = _mm512_loadu_ps(xs);
            __m512 v1 = _mm512_loadu_ps(xs + 16);
            __m512 vmax = _mm512_max_ps(_mm512_and_ps(v0, vabs_mask), _mm512_and_ps(v1, vabs_mask));
            float amax = _mm512_reduce_max_ps(vmax);
            if (amax == 0.0f) {
                yb.d[sb] = 0.0f;
                if constexpr (MODE == 0 || MODE == 2) yb.bsum_d[sb] = 0.0f;
                if constexpr (MODE == 0 || MODE == 1) yb.bsum128[sb] = 0;
                if constexpr (MODE == 0) {
                    yb.bsum16_x4[sb * 2 + 0] = 0;
                    yb.bsum16_x4[sb * 2 + 1] = 0;
                    yb.bsum32[sb] = 0;
                }
                q[p * 2 + 0] = _mm_setzero_si128();
                q[p * 2 + 1] = _mm_setzero_si128();
                continue;
            }
            float d  = amax / 127.0f;
            float id = 127.0f / amax;
            yb.d[sb] = d;
            __m512 vid = _mm512_set1_ps(id);
            __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vid));
            __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vid));
            int32_t s0 = _mm512_reduce_add_epi32(q0);
            int32_t s1 = _mm512_reduce_add_epi32(q1);
            int32_t s  = s0 + s1;
            if constexpr (MODE == 0) {
                yb.bsum16_x4[sb * 2 + 0] = s0 << 2;
                yb.bsum16_x4[sb * 2 + 1] = s1 << 2;
                yb.bsum32[sb] = (int16_t)s;
            }
            if constexpr (MODE == 0 || MODE == 1) yb.bsum128[sb] = s << 7;
            if constexpr (MODE == 0 || MODE == 2) yb.bsum_d[sb]  = (float)s * d;
            q[p * 2 + 0] = _mm512_cvtsepi32_epi8(q0);
            q[p * 2 + 1] = _mm512_cvtsepi32_epi8(q1);
        }
        __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(q[0]), q[1], 1);
        __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(q[2]), q[3], 1);
        return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    };

    for (int i = 0; i < nb; ++i) {
        const float* xi = x + i * 256;
        __m512i x0 = quant_pair_sb(xi, 0, y[i]);
        __m512i x1 = quant_pair_sb(xi, 2, y[i]);
        if constexpr (MODE == 0) {
            _mm512_store_si512((__m512i*)(y[i].qs +  0), x0);
            _mm512_store_si512((__m512i*)(y[i].qs + 64), x1);
        }
        if constexpr (MODE == 0 || MODE == 1) {
            _mm512_store_si512((__m512i*)(y[i].qs_iq4 +  0), _mm512_shuffle_i32x4(x0, x1, _MM_SHUFFLE(2, 0, 2, 0)));
            _mm512_store_si512((__m512i*)(y[i].qs_iq4 + 64), _mm512_shuffle_i32x4(x0, x1, _MM_SHUFFLE(3, 1, 3, 1)));
        }
        if constexpr (MODE == 0 || MODE == 2) {
            _mm512_store_si512((__m512i*)(y[i].qs_q4k +  0), _mm512_shuffle_i64x2(x0, x1, _MM_SHUFFLE(1, 0, 1, 0)));
            _mm512_store_si512((__m512i*)(y[i].qs_q4k + 64), _mm512_shuffle_i64x2(x0, x1, _MM_SHUFFLE(3, 2, 3, 2)));
        }

        __m512i x2 = quant_pair_sb(xi, 4, y[i]);
        __m512i x3 = quant_pair_sb(xi, 6, y[i]);
        if constexpr (MODE == 0) {
            _mm512_store_si512((__m512i*)(y[i].qs + 128), x2);
            _mm512_store_si512((__m512i*)(y[i].qs + 192), x3);
        }
        if constexpr (MODE == 0 || MODE == 1) {
            _mm512_store_si512((__m512i*)(y[i].qs_iq4 + 128), _mm512_shuffle_i32x4(x2, x3, _MM_SHUFFLE(2, 0, 2, 0)));
            _mm512_store_si512((__m512i*)(y[i].qs_iq4 + 192), _mm512_shuffle_i32x4(x2, x3, _MM_SHUFFLE(3, 1, 3, 1)));
        }
        if constexpr (MODE == 0 || MODE == 2) {
            _mm512_store_si512((__m512i*)(y[i].qs_q4k + 128), _mm512_shuffle_i64x2(x2, x3, _MM_SHUFFLE(1, 0, 1, 0)));
            _mm512_store_si512((__m512i*)(y[i].qs_q4k + 192), _mm512_shuffle_i64x2(x2, x3, _MM_SHUFFLE(3, 2, 3, 2)));
        }
    }
}

static inline void quantize_row_q8_32_for_dtype(const float* x, BlockQ8_32* y, int k, DType dt) {
    if (dt == DType::IQ4_XS)    quantize_row_q8_32_impl<1>(x, y, k);
    else if (dt == DType::Q4_K) quantize_row_q8_32_impl<2>(x, y, k);
    else                        quantize_row_q8_32_impl<0>(x, y, k);
}

} // namespace

void quantize_row_q8_32(const float* x, BlockQ8_32* y, int k) {
    quantize_row_q8_32_impl<0>(x, y, k);
}

// ============================================================================
// Ultra-Fast Pre-Shuffled + Fused Dual-Row Multi-Token AVX-512 VNNI Kernels
// ============================================================================

namespace {

// Fused dual-row x NT-token IQ4_XS dot product:
// - Loads x[0..NT-1] ONCE for both rows
// - Uses unpack64 + shufps 2-token fused horizontal reduction (cuts hsum ops from 9 -> 5 ZMM/tok!)
template <int NT, int FIXED_NB = 0>
[[gnu::always_inline]]
static inline void vec_dot_iq4_xs_pair_ntok_core(
    const uint8_t* qs0, const MetaIQ4_XS* meta0,
    const uint8_t* qs1, const MetaIQ4_XS* meta1,
    const BlockQ8_32* const* xs, int k,
    const __m512i mask0f, const __m512i lut_u8,
    const __m512i idx_1tok, const __m512i idx_2tok,
    const __m256i vsh_shift, const __m256i vmask30, const __m256i v32,
    __m256 vsum01[NT]) {
    const int nb = (FIXED_NB > 0) ? FIXED_NB : (k / 256);
    for (int t = 0; t < NT; ++t) vsum01[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if constexpr ((FIXED_NB == 0 || FIXED_NB > 2) && NT <= 2) {
            if (i + 3 < nb) {
                _mm_prefetch((const char*)(qs0 + (i + 3) * 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs0 + (i + 3) * 128 + 64), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + (i + 3) * 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + (i + 3) * 128 + 64), _MM_HINT_T0);
            }
        } else if constexpr ((FIXED_NB == 0 || FIXED_NB > 2) && NT == 3) {
            if (i + 2 < nb) {
                _mm_prefetch((const char*)(qs0 + (i + 2) * 128), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs0 + (i + 2) * 128 + 64), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs1 + (i + 2) * 128), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs1 + (i + 2) * 128 + 64), _MM_HINT_T1);
            }
        }
        const __m256 vdl0 = decode_iq4_xs_scales_ps(meta0[i], vsh_shift, vmask30, v32);
        const __m256 vdl1 = decode_iq4_xs_scales_ps(meta1[i], vsh_shift, vmask30, v32);
        const __m256 vdl01_h0 = _mm256_permute2f128_ps(vdl0, vdl1, 0x20);
        const __m256 vdl01_h1 = _mm256_permute2f128_ps(vdl0, vdl1, 0x31);

        const uint8_t* q0 = qs0 + i * 128;
        const uint8_t* q1 = qs1 + i * 128;

        auto run_half = [&](const uint8_t* q0h, const uint8_t* q1h, int qoff, int boff, __m256 vdl01) {
            __m512i p0 = _mm512_loadu_si512((const __m512i*)q0h);
            __m512i p1 = _mm512_loadu_si512((const __m512i*)q1h);
            __m512i w0_lo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(p0, mask0f));
            __m512i w1_lo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(p1, mask0f));
            __m512i w0_hi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f));
            __m512i w1_hi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f));

            auto dot_fold = [&](int t) -> __m512i {
                const BlockQ8_32& xb = xs[t][i];
                __m512i x_lo = _mm512_load_si512((const __m512i*)(xb.qs_iq4 + qoff));
                __m512i x_hi = _mm512_load_si512((const __m512i*)(xb.qs_iq4 + qoff + 64));
                __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_lo, x_lo);
                __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_lo, x_lo);
                a0 = _mm512_dpbusd_epi32(a0, w0_hi, x_hi);
                a1 = _mm512_dpbusd_epi32(a1, w1_hi, x_hi);
                return hsum_pair_fold64(a0, a1);
            };
            auto accum_tok = [&](int t, __m256i dots01) {
                const BlockQ8_32& xb = xs[t][i];
                __m256i bsum01 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(xb.bsum128 + boff)));
                __m256  corr_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(dots01, bsum01));
                __m256  xd01   = _mm256_broadcast_ps((const __m128*)(xb.d + boff));
                vsum01[t] = _mm256_fmadd_ps(_mm256_mul_ps(corr_f, xd01), vdl01, vsum01[t]);
            };

            if constexpr (NT >= 2) {
                __m512i s0 = dot_fold(0);
                __m512i s1 = dot_fold(1);
                __m256i d0, d1;
                hsum_pair_finish_2tok(s0, s1, idx_2tok, d0, d1);
                accum_tok(0, d0);
                accum_tok(1, d1);
            }
            if constexpr (NT == 4) {
                __m512i s2 = dot_fold(2);
                __m512i s3 = dot_fold(3);
                __m256i d2, d3;
                hsum_pair_finish_2tok(s2, s3, idx_2tok, d2, d3);
                accum_tok(2, d2);
                accum_tok(3, d3);
            } else if constexpr ((NT & 1) == 1) {
                __m512i s = dot_fold(NT - 1);
                accum_tok(NT - 1, hsum_pair_finish_1tok(s, idx_1tok));
            }
        };

        run_half(q0 +  0, q1 +  0,   0, 0, vdl01_h0);
        run_half(q0 + 64, q1 + 64, 128, 4, vdl01_h1);
    }
}

// Fused dual-row x NT-token Q4_K dot product:
// - Pure SIMD scale decode + unpack64/shufps 2-token fused reduction (11 ZMM ops/tok vs 15!)
template <int NT, int FIXED_NB = 0>
[[gnu::always_inline]]
static inline void vec_dot_q4_k_pair_ntok_core(
    const uint8_t* qs0, const MetaQ4_K* meta0,
    const uint8_t* qs1, const MetaQ4_K* meta1,
    const BlockQ8_32* const* xs, int k,
    const __m512i mask0f, const __m512i idx_q4k_1tok, const __m512i idx_q4k_2tok,
    __m256 vsum01[NT]) {
    const int nb = (FIXED_NB > 0) ? FIXED_NB : (k / 256);
    for (int t = 0; t < NT; ++t) vsum01[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if constexpr ((FIXED_NB == 0 || FIXED_NB > 2) && NT <= 2) {
            if (i + 3 < nb) {
                _mm_prefetch((const char*)(qs0 + (i + 3) * 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs0 + (i + 3) * 128 + 64), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + (i + 3) * 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + (i + 3) * 128 + 64), _MM_HINT_T0);
            }
        } else if constexpr ((FIXED_NB == 0 || FIXED_NB > 2) && NT == 3) {
            if (i + 2 < nb) {
                _mm_prefetch((const char*)(qs0 + (i + 2) * 128), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs0 + (i + 2) * 128 + 64), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs1 + (i + 2) * 128), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs1 + (i + 2) * 128 + 64), _MM_HINT_T1);
            }
        }
        __m256 vsc0, vmn0, vsc1, vmn1;
        decode_q4_k_scales_ps(meta0[i], vsc0, vmn0);
        decode_q4_k_scales_ps(meta1[i], vsc1, vmn1);
        const __m256 vsc01_h0 = _mm256_permute2f128_ps(vsc0, vsc1, 0x20);
        const __m256 vsc01_h1 = _mm256_permute2f128_ps(vsc0, vsc1, 0x31);
        const __m256 vmn01_h0 = _mm256_permute2f128_ps(vmn0, vmn1, 0x20);
        const __m256 vmn01_h1 = _mm256_permute2f128_ps(vmn0, vmn1, 0x31);

        const uint8_t* q0 = qs0 + i * 128;
        const uint8_t* q1 = qs1 + i * 128;

        auto run_half = [&](const uint8_t* q0h, const uint8_t* q1h, int qoff, int boff,
                            __m256 vsc01, __m256 vmn01) {
            __m512i p0 = _mm512_loadu_si512((const __m512i*)q0h);
            __m512i p1 = _mm512_loadu_si512((const __m512i*)q1h);
            __m512i w0_lo = _mm512_and_si512(p0, mask0f);
            __m512i w1_lo = _mm512_and_si512(p1, mask0f);
            __m512i w0_hi = _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f);
            __m512i w1_hi = _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f);

            auto dot_fold = [&](int t) -> __m512i {
                const BlockQ8_32& xb = xs[t][i];
                __m512i x_lo = _mm512_load_si512((const __m512i*)(xb.qs_q4k + qoff));
                __m512i x_hi = _mm512_load_si512((const __m512i*)(xb.qs_q4k + qoff + 64));
                __m512i a0_lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_lo, x_lo);
                __m512i a1_lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_lo, x_lo);
                __m512i a0_hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_hi, x_hi);
                __m512i a1_hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_hi, x_hi);
                return hsum_pair_fold64(q4k_combine_lo_hi(a0_lo, a0_hi), q4k_combine_lo_hi(a1_lo, a1_hi));
            };
            auto accum_tok = [&](int t, __m256i dots01) {
                const BlockQ8_32& xb = xs[t][i];
                __m256 xd01  = _mm256_broadcast_ps((const __m128*)(xb.d + boff));
                __m256 xbd01 = _mm256_broadcast_ps((const __m128*)(xb.bsum_d + boff));
                vsum01[t] = _mm256_fnmadd_ps(vmn01, xbd01, vsum01[t]);
                vsum01[t] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(dots01), xd01), vsc01, vsum01[t]);
            };

            if constexpr (NT >= 2) {
                __m512i s0 = dot_fold(0);
                __m512i s1 = dot_fold(1);
                __m256i d0, d1;
                hsum_pair_finish_2tok(s0, s1, idx_q4k_2tok, d0, d1);
                accum_tok(0, d0);
                accum_tok(1, d1);
            }
            if constexpr (NT == 4) {
                __m512i s2 = dot_fold(2);
                __m512i s3 = dot_fold(3);
                __m256i d2, d3;
                hsum_pair_finish_2tok(s2, s3, idx_q4k_2tok, d2, d3);
                accum_tok(2, d2);
                accum_tok(3, d3);
            } else if constexpr ((NT & 1) == 1) {
                __m512i s = dot_fold(NT - 1);
                accum_tok(NT - 1, hsum_pair_finish_1tok(s, idx_q4k_1tok));
            }
        };

        run_half(q0 +  0, q1 +  0,   0, 0, vsc01_h0, vmn01_h0);
        run_half(q0 + 64, q1 + 64, 128, 4, vsc01_h1, vmn01_h1);
    }
}

// Fused dual-row x NT-token Q3_K planar dot product
template <int NT, int FIXED_NB = 0>
[[gnu::always_inline]]
static inline void vec_dot_q3_k_pair_ntok_core(
    const uint8_t* qs0, const MetaQ3_K* meta0,
    const uint8_t* qs1, const MetaQ3_K* meta1,
    const BlockQ8_32* const* xs, int k,
    const __m512i mask03, const __m512i v_four, const __m512i idx_pair,
    const __m128i idx_d, const __m128i idx_d2,
    __m256 vsum01[NT]) {
    const int nb = (FIXED_NB > 0) ? FIXED_NB : (k / 256);
    for (int t = 0; t < NT; ++t) vsum01[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if constexpr (FIXED_NB == 0 || FIXED_NB > 2) {
            if (i + 2 < nb) {
                _mm_prefetch((const char*)(qs0 + (i + 2) * 96), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + (i + 2) * 96), _MM_HINT_T0);
            }
        }
        const uint8_t* qp0 = qs0 + i * 96;
        const uint8_t* qp1 = qs1 + i * 96;
        uint64_t km0[4], km1[4];
        std::memcpy(km0, qp0 + 64, 32);
        std::memcpy(km1, qp1 + 64, 32);
        __m512i raw0 = _mm512_loadu_si512((const __m512i*)qp0);
        __m512i raw1 = _mm512_loadu_si512((const __m512i*)qp1);

        __m128i sc_all0 = _mm_loadu_si128((const __m128i*)meta0[i].scales);
        __m128i sc_all1 = _mm_loadu_si128((const __m128i*)meta1[i].scales);
        __m128  vd0 = _mm_set1_ps(meta0[i].d);
        __m128  vd1 = _mm_set1_ps(meta1[i].d);

        auto run_quad = [&](int quad, __m512i r0_q, __m512i r1_q) {
            __m512i w0 = _mm512_mask_add_epi8(r0_q, (__mmask64)km0[quad], r0_q, v_four);
            __m512i w1 = _mm512_mask_add_epi8(r1_q, (__mmask64)km1[quad], r1_q, v_four);

            __m128i s0_i = _mm_cvtepi8_epi32(quad == 0 ? sc_all0 : (quad == 1 ? _mm_srli_si128(sc_all0, 4) : (quad == 2 ? _mm_srli_si128(sc_all0, 8) : _mm_srli_si128(sc_all0, 12))));
            __m128i s1_i = _mm_cvtepi8_epi32(quad == 0 ? sc_all1 : (quad == 1 ? _mm_srli_si128(sc_all1, 4) : (quad == 2 ? _mm_srli_si128(sc_all1, 8) : _mm_srli_si128(sc_all1, 12))));
            __m256 vds01 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_mul_ps(_mm_cvtepi32_ps(s0_i), vd0)),
                _mm_mul_ps(_mm_cvtepi32_ps(s1_i), vd1), 1);

            const int qoff = quad * 64;
            const int boff = quad * 4;
            const int doff = (quad >= 2) ? 4 : 0;
            const __m128i perm_d = (quad & 1) ? idx_d2 : idx_d;

            for (int t = 0; t < NT; ++t) {
                const BlockQ8_32& xb = xs[t][i];
                __m512i xv = _mm512_load_si512((const __m512i*)(xb.qs + qoff));
                __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, xv);
                __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, xv);

                p0 = _mm512_add_epi32(p0, _mm512_shuffle_epi32(p0, _MM_PERM_CDAB));
                p1 = _mm512_add_epi32(p1, _mm512_shuffle_epi32(p1, _MM_PERM_CDAB));
                p0 = _mm512_add_epi32(p0, _mm512_shuffle_epi32(p0, _MM_PERM_BADC));
                p1 = _mm512_add_epi32(p1, _mm512_shuffle_epi32(p1, _MM_PERM_BADC));

                __m256i dots01 = _mm512_castsi512_si256(_mm512_permutex2var_epi32(p0, idx_pair, p1));
                __m256i bsum01 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(xb.bsum16_x4 + boff)));
                __m256  corr_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(dots01, bsum01));
                __m128  xd_q   = _mm_permutevar_ps(_mm_loadu_ps(xb.d + doff), perm_d);
                __m256  xd01   = _mm256_insertf128_ps(_mm256_castps128_ps256(xd_q), xd_q, 1);
                vsum01[t] = _mm256_fmadd_ps(_mm256_mul_ps(corr_f, xd01), vds01, vsum01[t]);
            }
        };

        run_quad(0, _mm512_and_si512(raw0, mask03),                             _mm512_and_si512(raw1, mask03));
        run_quad(1, _mm512_and_si512(_mm512_srli_epi16(raw0, 2), mask03),       _mm512_and_si512(_mm512_srli_epi16(raw1, 2), mask03));
        run_quad(2, _mm512_and_si512(_mm512_srli_epi16(raw0, 4), mask03),       _mm512_and_si512(_mm512_srli_epi16(raw1, 4), mask03));
        run_quad(3, _mm512_and_si512(_mm512_srli_epi16(raw0, 6), mask03),       _mm512_and_si512(_mm512_srli_epi16(raw1, 6), mask03));
    }
}

// Extract (out0[t], out1[t]) from packed dual-row __m256 vsum01[t] = [row0(4f) | row1(4f)]
template <int NT>
[[gnu::always_inline]]
static inline void unpack_pair_sums(const __m256 vsum01[NT], float* out0, float* out1) {
    for (int t = 0; t < NT; ++t) {
        out0[t] = hsum_m128_ps(_mm256_castps256_ps128(vsum01[t]));
        out1[t] = hsum_m128_ps(_mm256_extractf128_ps(vsum01[t], 1));
    }
}

// Compute silu(g[t]) * u[t] for NT=1..4 in ONE inline SIMD op (zero expf@PLT calls!)
template <int NT>
[[gnu::always_inline]]
static inline void store_silu_mul_ntok(const __m256 vsum01[NT], float* const* out_ptrs, int r) {
    if constexpr (NT == 1) {
        float g = hsum_m128_ps(_mm256_castps256_ps128(vsum01[0]));
        float u = hsum_m128_ps(_mm256_extractf128_ps(vsum01[0], 1));
        out_ptrs[0][r] = silu_mul_f32(g, u);
    } else {
        float gv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float uv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int t = 0; t < NT; ++t) {
            gv[t] = hsum_m128_ps(_mm256_castps256_ps128(vsum01[t]));
            uv[t] = hsum_m128_ps(_mm256_extractf128_ps(vsum01[t], 1));
        }
        __m128 res = silu_mul_m128_ps(_mm_loadu_ps(gv), _mm_loadu_ps(uv));
        alignas(16) float rv[4];
        _mm_store_ps(rv, res);
        for (int t = 0; t < NT; ++t) out_ptrs[t][r] = rv[t];
    }
}

} // namespace

float vec_dot_iq4_xs_soa_avx512(const uint8_t* qs, const MetaIQ4_XS* meta, const BlockQ8_32* x, int k) {
    const int nb = k / 256;
    const __m512i mask0f    = _mm512_set1_epi8(0x0F);
    const __m512i lut_u8    = _mm512_load_si512((const __m512i*)KVALUES_IQ4NL_U8_64);
    const __m512i idx_pair  = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i vsh_shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i vmask30   = _mm256_set1_epi32(0x30);
    const __m256i v32       = _mm256_set1_epi32(32);
    __m256 vsum = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch((const char*)(qs + (i + 2) * 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs + (i + 2) * 128 + 64), _MM_HINT_T0);
        }
        const __m256 vdl8 = decode_iq4_xs_scales_ps(meta[i], vsh_shift, vmask30, v32);
        const uint8_t* q  = qs + i * 128;
        const int8_t*  xq = x[i].qs_iq4;

        __m512i p0 = _mm512_loadu_si512((const __m512i*)(q + 0));
        __m512i p1 = _mm512_loadu_si512((const __m512i*)(q + 64));

        __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
            _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(p0, mask0f)),
            _mm512_load_si512((const __m512i*)(xq + 0)));
        a0 = _mm512_dpbusd_epi32(a0,
            _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f)),
            _mm512_load_si512((const __m512i*)(xq + 64)));

        __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
            _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(p1, mask0f)),
            _mm512_load_si512((const __m512i*)(xq + 128)));
        a1 = _mm512_dpbusd_epi32(a1,
            _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f)),
            _mm512_load_si512((const __m512i*)(xq + 192)));

        a0 = _mm512_add_epi32(a0, _mm512_shuffle_epi32(a0, _MM_PERM_CDAB));
        a1 = _mm512_add_epi32(a1, _mm512_shuffle_epi32(a1, _MM_PERM_CDAB));
        a0 = _mm512_add_epi32(a0, _mm512_shuffle_epi32(a0, _MM_PERM_BADC));
        a1 = _mm512_add_epi32(a1, _mm512_shuffle_epi32(a1, _MM_PERM_BADC));

        __m256i dots8 = _mm512_castsi512_si256(_mm512_permutex2var_epi32(a0, idx_pair, a1));
        __m256i corr8 = _mm256_sub_epi32(dots8, _mm256_loadu_si256((const __m256i*)x[i].bsum128));
        vsum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(corr8), _mm256_loadu_ps(x[i].d)), vdl8, vsum);
    }
    return hsum_m256_ps(vsum);
}

void vec_dot_iq4_xs_pair_avx512(const uint8_t* qs0, const MetaIQ4_XS* meta0,
                                const uint8_t* qs1, const MetaIQ4_XS* meta1,
                                const BlockQ8_32* x, int k, float& out0, float& out1) {
    const __m512i mask0f    = _mm512_set1_epi8(0x0F);
    const __m512i lut_u8    = _mm512_load_si512((const __m512i*)KVALUES_IQ4NL_U8_64);
    const __m512i idx_1tok  = _mm512_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_2tok  = _mm512_setr_epi32(0, 4, 8, 12, 1, 5,  9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i vsh_shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i vmask30   = _mm256_set1_epi32(0x30);
    const __m256i v32       = _mm256_set1_epi32(32);
    const BlockQ8_32* xp[1] = {x};
    __m256 vsum01[1];
    vec_dot_iq4_xs_pair_ntok_core<1, 0>(qs0, meta0, qs1, meta1, xp, k,
                                        mask0f, lut_u8, idx_1tok, idx_2tok, vsh_shift, vmask30, v32, vsum01);
    out0 = hsum_m128_ps(_mm256_castps256_ps128(vsum01[0]));
    out1 = hsum_m128_ps(_mm256_extractf128_ps(vsum01[0], 1));
}

void vec_dot_iq4_xs_pair_ntok_avx512(const uint8_t* qs0, const MetaIQ4_XS* meta0,
                                     const uint8_t* qs1, const MetaIQ4_XS* meta1,
                                     const BlockQ8_32* const* xs, int nt, int k,
                                     float* out0, float* out1) {
    const __m512i mask0f    = _mm512_set1_epi8(0x0F);
    const __m512i lut_u8    = _mm512_load_si512((const __m512i*)KVALUES_IQ4NL_U8_64);
    const __m512i idx_1tok  = _mm512_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_2tok  = _mm512_setr_epi32(0, 4, 8, 12, 1, 5,  9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i vsh_shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i vmask30   = _mm256_set1_epi32(0x30);
    const __m256i v32       = _mm256_set1_epi32(32);
    if (nt == 1) {
        __m256 vs[1];
        vec_dot_iq4_xs_pair_ntok_core<1, 0>(qs0, meta0, qs1, meta1, xs, k, mask0f, lut_u8, idx_1tok, idx_2tok, vsh_shift, vmask30, v32, vs);
        unpack_pair_sums<1>(vs, out0, out1);
    } else if (nt == 2) {
        __m256 vs[2];
        vec_dot_iq4_xs_pair_ntok_core<2, 0>(qs0, meta0, qs1, meta1, xs, k, mask0f, lut_u8, idx_1tok, idx_2tok, vsh_shift, vmask30, v32, vs);
        unpack_pair_sums<2>(vs, out0, out1);
    } else if (nt == 3) {
        __m256 vs[3];
        vec_dot_iq4_xs_pair_ntok_core<3, 0>(qs0, meta0, qs1, meta1, xs, k, mask0f, lut_u8, idx_1tok, idx_2tok, vsh_shift, vmask30, v32, vs);
        unpack_pair_sums<3>(vs, out0, out1);
    } else {
        __m256 vs[4];
        vec_dot_iq4_xs_pair_ntok_core<4, 0>(qs0, meta0, qs1, meta1, xs, k, mask0f, lut_u8, idx_1tok, idx_2tok, vsh_shift, vmask30, v32, vs);
        unpack_pair_sums<4>(vs, out0, out1);
    }
}

float vec_dot_q4_k_soa_avx512(const uint8_t* qs, const MetaQ4_K* meta, const BlockQ8_32* x, int k) {
    const int nb = k / 256;
    const __m512i mask0f       = _mm512_set1_epi8(0x0F);
    const __m512i idx_q4k_pair = _mm512_setr_epi32(0, 8, 4, 12, 16, 24, 20, 28, 0, 0, 0, 0, 0, 0, 0, 0);
    __m256 vsum = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            _mm_prefetch((const char*)(qs + (i + 2) * 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs + (i + 2) * 128 + 64), _MM_HINT_T0);
        }
        __m256 vsc_d, vmn_dm;
        decode_q4_k_scales_ps(meta[i], vsc_d, vmn_dm);
        vsum = _mm256_fnmadd_ps(vmn_dm, _mm256_loadu_ps(x[i].bsum_d), vsum);

        const uint8_t* q  = qs + i * 128;
        const int8_t*  xq = x[i].qs_q4k;

        __m512i p0 = _mm512_loadu_si512((const __m512i*)(q + 0));
        __m512i a0_lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p0, mask0f),
                                            _mm512_load_si512((const __m512i*)(xq + 0)));
        __m512i a0_hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f),
                                            _mm512_load_si512((const __m512i*)(xq + 64)));
        __m512i s0 = q4k_reduce_half_lanes(a0_lo, a0_hi);

        __m512i p1 = _mm512_loadu_si512((const __m512i*)(q + 64));
        __m512i a1_lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p1, mask0f),
                                            _mm512_load_si512((const __m512i*)(xq + 128)));
        __m512i a1_hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f),
                                            _mm512_load_si512((const __m512i*)(xq + 192)));
        __m512i s1 = q4k_reduce_half_lanes(a1_lo, a1_hi);

        __m256i dots8 = _mm512_castsi512_si256(_mm512_permutex2var_epi32(s0, idx_q4k_pair, s1));
        vsum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(dots8), _mm256_loadu_ps(x[i].d)), vsc_d, vsum);
    }
    return hsum_m256_ps(vsum);
}

void vec_dot_q4_k_pair_avx512(const uint8_t* qs0, const MetaQ4_K* meta0,
                              const uint8_t* qs1, const MetaQ4_K* meta1,
                              const BlockQ8_32* x, int k, float& out0, float& out1) {
    const __m512i mask0f       = _mm512_set1_epi8(0x0F);
    const __m512i idx_q4k_1tok = _mm512_setr_epi32(0, 8, 4, 12, 2, 10, 6, 14, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_q4k_2tok = _mm512_setr_epi32(0, 8, 4, 12, 1,  9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15);
    const BlockQ8_32* xp[1] = {x};
    __m256 vsum01[1];
    vec_dot_q4_k_pair_ntok_core<1, 0>(qs0, meta0, qs1, meta1, xp, k, mask0f, idx_q4k_1tok, idx_q4k_2tok, vsum01);
    out0 = hsum_m128_ps(_mm256_castps256_ps128(vsum01[0]));
    out1 = hsum_m128_ps(_mm256_extractf128_ps(vsum01[0], 1));
}

void vec_dot_q4_k_pair_ntok_avx512(const uint8_t* qs0, const MetaQ4_K* meta0,
                                   const uint8_t* qs1, const MetaQ4_K* meta1,
                                   const BlockQ8_32* const* xs, int nt, int k,
                                   float* out0, float* out1) {
    const __m512i mask0f       = _mm512_set1_epi8(0x0F);
    const __m512i idx_q4k_1tok = _mm512_setr_epi32(0, 8, 4, 12, 2, 10, 6, 14, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_q4k_2tok = _mm512_setr_epi32(0, 8, 4, 12, 1,  9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15);
    if (nt == 1) {
        __m256 vs[1];
        vec_dot_q4_k_pair_ntok_core<1, 0>(qs0, meta0, qs1, meta1, xs, k, mask0f, idx_q4k_1tok, idx_q4k_2tok, vs);
        unpack_pair_sums<1>(vs, out0, out1);
    } else if (nt == 2) {
        __m256 vs[2];
        vec_dot_q4_k_pair_ntok_core<2, 0>(qs0, meta0, qs1, meta1, xs, k, mask0f, idx_q4k_1tok, idx_q4k_2tok, vs);
        unpack_pair_sums<2>(vs, out0, out1);
    } else if (nt == 3) {
        __m256 vs[3];
        vec_dot_q4_k_pair_ntok_core<3, 0>(qs0, meta0, qs1, meta1, xs, k, mask0f, idx_q4k_1tok, idx_q4k_2tok, vs);
        unpack_pair_sums<3>(vs, out0, out1);
    } else {
        __m256 vs[4];
        vec_dot_q4_k_pair_ntok_core<4, 0>(qs0, meta0, qs1, meta1, xs, k, mask0f, idx_q4k_1tok, idx_q4k_2tok, vs);
        unpack_pair_sums<4>(vs, out0, out1);
    }
}

float vec_dot_q5_k_soa_avx512(const uint8_t* qs, const MetaQ5_K* meta, const BlockQ8_32* x, int k) {
    const int nb = k / 256;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d_blk    = fp16_to_fp32(meta[i].d);
        const float dmin_blk = fp16_to_fp32(meta[i].dmin);
        const uint8_t* sc_arr = meta[i].scales;
        const uint8_t* q  = qs + i * 128;
        const uint8_t* qh_ptr = meta[i].qh;
        const int8_t*  xq = x[i].qs;

        uint8_t sc[8], mn[8];
        for (int is = 0; is < 8; ++is) get_scale_min_k4(is, sc_arr, sc[is], mn[is]);

        float blk_pos = 0.0f, blk_min = 0.0f;
        for (int is = 0; is < 8; ++is) blk_min += (float)mn[is] * x[i].bsum_d[is];

        __m256i qh256 = _mm256_loadu_si256((const __m256i*)qh_ptr);
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            __m256i ql = _mm256_loadu_si256((const __m256i*)(q + j * 32));
            __m256i m1 = _mm256_set1_epi8((char)u1);
            __m256i m2 = _mm256_set1_epi8((char)u2);
            __m256i hb1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh256, m1), m1), _mm256_set1_epi8(16));
            __m256i hb2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh256, m2), m2), _mm256_set1_epi8(16));

            __m256i qlo = _mm256_or_si256(_mm256_and_si256(ql, _mm256_set1_epi8(0x0F)), hb1);
            __m256i qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), _mm256_set1_epi8(0x0F)), hb2);

            __m512i w512 = _mm512_inserti64x4(_mm512_castsi256_si512(qlo), qhi, 1);
            __m512i x512 = _mm512_load_si512((const __m512i*)(xq + j * 64));
            __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512, x512);

            int32_t s0, s1;
            hsum_2x_half256(acc, s0, s1);
            blk_pos += (float)((int32_t)sc[j * 2] * s0) * x[i].d[j * 2] +
                       (float)((int32_t)sc[j * 2 + 1] * s1) * x[i].d[j * 2 + 1];
            u1 <<= 2;
            u2 <<= 2;
        }
        sumf += d_blk * blk_pos - dmin_blk * blk_min;
    }
    return sumf;
}

// ============================================================================
// P1: Pre-Unpacked Planar Q3_K SOA + 1-Cycle AVX-512 __mmask64 VNNI Kernels!
// ============================================================================
float vec_dot_q3_k_soa_avx512(const uint8_t* qs, const MetaQ3_K* meta, const BlockQ8_32* x, int k) {
    const int nb = k / 256;
    const __m512i mask03 = _mm512_set1_epi8(0x03);
    const __m512i v_four = _mm512_set1_epi8(0x04);
    const __m128i idx_d  = _mm_setr_epi32(0, 0, 1, 1);
    const __m128i idx_d2 = _mm_setr_epi32(2, 2, 3, 3);
    __m128 vsum = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (i + 1 < nb) {
            _mm_prefetch((const char*)(qs + (i + 1) * 96), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs + (i + 1) * 96 + 64), _MM_HINT_T0);
        }
        const uint8_t* q_ptr = qs + i * 96;
        uint64_t km[4];
        std::memcpy(km, q_ptr + 64, 32);
        __m512i raw64 = _mm512_loadu_si512((const __m512i*)q_ptr);

        __m512i q0 = _mm512_and_si512(raw64, mask03);
        __m512i q1 = _mm512_and_si512(_mm512_srli_epi16(raw64, 2), mask03);
        __m512i q2 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), mask03);
        __m512i q3 = _mm512_and_si512(_mm512_srli_epi16(raw64, 6), mask03);

        __m512i w0 = _mm512_mask_add_epi8(q0, (__mmask64)km[0], q0, v_four);
        __m512i w1 = _mm512_mask_add_epi8(q1, (__mmask64)km[1], q1, v_four);
        __m512i w2 = _mm512_mask_add_epi8(q2, (__mmask64)km[2], q2, v_four);
        __m512i w3 = _mm512_mask_add_epi8(q3, (__mmask64)km[3], q3, v_four);

        __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, _mm512_load_si512((const __m512i*)(x[i].qs +   0)));
        __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, _mm512_load_si512((const __m512i*)(x[i].qs +  64)));
        __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w2, _mm512_load_si512((const __m512i*)(x[i].qs + 128)));
        __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w3, _mm512_load_si512((const __m512i*)(x[i].qs + 192)));

        __m128i c0 = _mm_sub_epi32(hsum_4x_lane32(p0), _mm_loadu_si128((const __m128i*)(x[i].bsum16_x4 +  0)));
        __m128i c1 = _mm_sub_epi32(hsum_4x_lane32(p1), _mm_loadu_si128((const __m128i*)(x[i].bsum16_x4 +  4)));
        __m128i c2 = _mm_sub_epi32(hsum_4x_lane32(p2), _mm_loadu_si128((const __m128i*)(x[i].bsum16_x4 +  8)));
        __m128i c3 = _mm_sub_epi32(hsum_4x_lane32(p3), _mm_loadu_si128((const __m128i*)(x[i].bsum16_x4 + 12)));

        __m128i sc_all = _mm_loadu_si128((const __m128i*)meta[i].scales);
        __m128i sc0 = _mm_cvtepi8_epi32(sc_all);
        __m128i sc1 = _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 4));
        __m128i sc2 = _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 8));
        __m128i sc3 = _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 12));

        __m128 vd_blk = _mm_set1_ps(meta[i].d);
        __m128 xd_lo  = _mm_loadu_ps(x[i].d + 0);
        __m128 xd_hi  = _mm_loadu_ps(x[i].d + 4);

        __m128 vd0 = _mm_mul_ps(vd_blk, _mm_permutevar_ps(xd_lo, idx_d));
        __m128 vd1 = _mm_mul_ps(vd_blk, _mm_permutevar_ps(xd_lo, idx_d2));
        __m128 vd2 = _mm_mul_ps(vd_blk, _mm_permutevar_ps(xd_hi, idx_d));
        __m128 vd3 = _mm_mul_ps(vd_blk, _mm_permutevar_ps(xd_hi, idx_d2));

        vsum = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c0, sc0)), vd0, vsum);
        vsum = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c1, sc1)), vd1, vsum);
        vsum = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c2, sc2)), vd2, vsum);
        vsum = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c3, sc3)), vd3, vsum);
    }
    return hsum_m128_ps(vsum);
}

void vec_dot_q3_k_pair_avx512(const uint8_t* qs0, const MetaQ3_K* meta0,
                              const uint8_t* qs1, const MetaQ3_K* meta1,
                              const BlockQ8_32* x, int k, float& out0, float& out1) {
    const __m512i mask03   = _mm512_set1_epi8(0x03);
    const __m512i v_four   = _mm512_set1_epi8(0x04);
    const __m512i idx_pair = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i idx_d    = _mm_setr_epi32(0, 0, 1, 1);
    const __m128i idx_d2   = _mm_setr_epi32(2, 2, 3, 3);
    const BlockQ8_32* xp[1] = {x};
    __m256 vsum01[1];
    vec_dot_q3_k_pair_ntok_core<1, 0>(qs0, meta0, qs1, meta1, xp, k,
                                      mask03, v_four, idx_pair, idx_d, idx_d2, vsum01);
    out0 = hsum_m128_ps(_mm256_castps256_ps128(vsum01[0]));
    out1 = hsum_m128_ps(_mm256_extractf128_ps(vsum01[0], 1));
}

inline float vec_dot_soa(DType dt, const uint8_t* qs, const uint8_t* meta, const BlockQ8_32* x, int k) {
    if (dt == DType::Q3_K) {
        return vec_dot_q3_k_soa_avx512(qs, reinterpret_cast<const MetaQ3_K*>(meta), x, k);
    } else if (dt == DType::IQ4_XS) {
        return vec_dot_iq4_xs_soa_avx512(qs, reinterpret_cast<const MetaIQ4_XS*>(meta), x, k);
    } else if (dt == DType::Q4_K) {
        return vec_dot_q4_k_soa_avx512(qs, reinterpret_cast<const MetaQ4_K*>(meta), x, k);
    } else {
        return vec_dot_q5_k_soa_avx512(qs, reinterpret_cast<const MetaQ5_K*>(meta), x, k);
    }
}

inline void vec_dot_soa_pair(DType dt,
                             const uint8_t* qs0, const uint8_t* meta0,
                             const uint8_t* qs1, const uint8_t* meta1,
                             const BlockQ8_32* x, int k, float& o0, float& o1) {
    if (dt == DType::Q3_K) {
        vec_dot_q3_k_pair_avx512(qs0, reinterpret_cast<const MetaQ3_K*>(meta0),
                                 qs1, reinterpret_cast<const MetaQ3_K*>(meta1), x, k, o0, o1);
    } else if (dt == DType::IQ4_XS) {
        vec_dot_iq4_xs_pair_avx512(qs0, reinterpret_cast<const MetaIQ4_XS*>(meta0),
                                   qs1, reinterpret_cast<const MetaIQ4_XS*>(meta1), x, k, o0, o1);
    } else if (dt == DType::Q4_K) {
        vec_dot_q4_k_pair_avx512(qs0, reinterpret_cast<const MetaQ4_K*>(meta0),
                                 qs1, reinterpret_cast<const MetaQ4_K*>(meta1), x, k, o0, o1);
    } else {
        o0 = vec_dot_q5_k_soa_avx512(qs0, reinterpret_cast<const MetaQ5_K*>(meta0), x, k);
        o1 = vec_dot_q5_k_soa_avx512(qs1, reinterpret_cast<const MetaQ5_K*>(meta1), x, k);
    }
}

namespace {

// ============================================================================
// Hoisted-Constant Row-Loop GEMV Kernels (ZERO per-row PLT calls, ZERO spills!)
// Each (dtype, NT) specialization is noinline so GCC allocates ZMMs cleanly per loop.
// ============================================================================

template <int NT, int FIXED_NB>
[[gnu::noinline]]
static void run_gu_rows_iq4_xs(const uint8_t* gu_qs_base, const uint8_t* gu_meta_base,
                               size_t qs_row, size_t meta_row,
                               const BlockQ8_32* const* xptrs, int k,
                               int r_beg, int r_end, float* const* out_ptrs) {
    const __m512i mask0f    = _mm512_set1_epi8(0x0F);
    const __m512i lut_u8    = _mm512_load_si512((const __m512i*)KVALUES_IQ4NL_U8_64);
    const __m512i idx_1tok  = _mm512_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_2tok  = _mm512_setr_epi32(0, 4, 8, 12, 1, 5,  9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i vsh_shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i vmask30   = _mm256_set1_epi32(0x30);
    const __m256i v32       = _mm256_set1_epi32(32);

    const uint8_t* g_qs   = gu_qs_base   + (size_t)(2 * r_beg) * qs_row;
    const uint8_t* g_meta = gu_meta_base + (size_t)(2 * r_beg) * meta_row;
    for (int r = r_beg; r < r_end; ++r) {
        if (r + 1 < r_end) {
            _mm_prefetch((const char*)(g_qs + 2 * qs_row), _MM_HINT_T0);
            _mm_prefetch((const char*)(g_qs + 3 * qs_row), _MM_HINT_T0);
            _mm_prefetch((const char*)(g_meta + 2 * meta_row), _MM_HINT_T0);
            _mm_prefetch((const char*)(g_meta + 3 * meta_row), _MM_HINT_T0);
        }
        __m256 vsum01[NT];
        vec_dot_iq4_xs_pair_ntok_core<NT, FIXED_NB>(
            g_qs, reinterpret_cast<const MetaIQ4_XS*>(g_meta),
            g_qs + qs_row, reinterpret_cast<const MetaIQ4_XS*>(g_meta + meta_row),
            xptrs, k, mask0f, lut_u8, idx_1tok, idx_2tok, vsh_shift, vmask30, v32, vsum01);
        store_silu_mul_ntok<NT>(vsum01, out_ptrs, r);
        g_qs   += 2 * qs_row;
        g_meta += 2 * meta_row;
    }
}

template <int NT, int FIXED_NB>
[[gnu::noinline]]
static void run_gu_rows_q4_k(const uint8_t* gu_qs_base, const uint8_t* gu_meta_base,
                             size_t qs_row, size_t meta_row,
                             const BlockQ8_32* const* xptrs, int k,
                             int r_beg, int r_end, float* const* out_ptrs) {
    const __m512i mask0f       = _mm512_set1_epi8(0x0F);
    const __m512i idx_q4k_1tok = _mm512_setr_epi32(0, 8, 4, 12, 2, 10, 6, 14, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_q4k_2tok = _mm512_setr_epi32(0, 8, 4, 12, 1,  9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15);

    const uint8_t* g_qs   = gu_qs_base   + (size_t)(2 * r_beg) * qs_row;
    const uint8_t* g_meta = gu_meta_base + (size_t)(2 * r_beg) * meta_row;
    for (int r = r_beg; r < r_end; ++r) {
        if (r + 1 < r_end) {
            _mm_prefetch((const char*)(g_qs + 2 * qs_row), _MM_HINT_T0);
            _mm_prefetch((const char*)(g_qs + 3 * qs_row), _MM_HINT_T0);
            _mm_prefetch((const char*)(g_meta + 2 * meta_row), _MM_HINT_T0);
            _mm_prefetch((const char*)(g_meta + 3 * meta_row), _MM_HINT_T0);
        }
        __m256 vsum01[NT];
        vec_dot_q4_k_pair_ntok_core<NT, FIXED_NB>(
            g_qs, reinterpret_cast<const MetaQ4_K*>(g_meta),
            g_qs + qs_row, reinterpret_cast<const MetaQ4_K*>(g_meta + meta_row),
            xptrs, k, mask0f, idx_q4k_1tok, idx_q4k_2tok, vsum01);
        store_silu_mul_ntok<NT>(vsum01, out_ptrs, r);
        g_qs   += 2 * qs_row;
        g_meta += 2 * meta_row;
    }
}

template <int NT, int FIXED_NB>
[[gnu::noinline]]
static void run_gu_rows_q3_k(const uint8_t* gu_qs_base, const uint8_t* gu_meta_base,
                             size_t qs_row, size_t meta_row,
                             const BlockQ8_32* const* xptrs, int k,
                             int r_beg, int r_end, float* const* out_ptrs) {
    const __m512i mask03   = _mm512_set1_epi8(0x03);
    const __m512i v_four   = _mm512_set1_epi8(0x04);
    const __m512i idx_pair = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i idx_d    = _mm_setr_epi32(0, 0, 1, 1);
    const __m128i idx_d2   = _mm_setr_epi32(2, 2, 3, 3);

    const uint8_t* g_qs   = gu_qs_base   + (size_t)(2 * r_beg) * qs_row;
    const uint8_t* g_meta = gu_meta_base + (size_t)(2 * r_beg) * meta_row;
    for (int r = r_beg; r < r_end; ++r) {
        if (r + 1 < r_end) {
            _mm_prefetch((const char*)(g_qs + 2 * qs_row), _MM_HINT_T0);
            _mm_prefetch((const char*)(g_qs + 3 * qs_row), _MM_HINT_T0);
        }
        __m256 vsum01[NT];
        vec_dot_q3_k_pair_ntok_core<NT, FIXED_NB>(
            g_qs, reinterpret_cast<const MetaQ3_K*>(g_meta),
            g_qs + qs_row, reinterpret_cast<const MetaQ3_K*>(g_meta + meta_row),
            xptrs, k, mask03, v_four, idx_pair, idx_d, idx_d2, vsum01);
        store_silu_mul_ntok<NT>(vsum01, out_ptrs, r);
        g_qs   += 2 * qs_row;
        g_meta += 2 * meta_row;
    }
}

static inline void run_gu_rows(DType dt, const uint8_t* gu_qs_base, const uint8_t* gu_meta_base,
                               size_t qs_row, size_t meta_row,
                               const BlockQ8_32* const* xptrs, int nt, int k,
                               int r_beg, int r_end, float* const* out_ptrs) {
    if (dt == DType::IQ4_XS) {
        if (k == 2048) {
            if      (nt == 1) run_gu_rows_iq4_xs<1, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 2) run_gu_rows_iq4_xs<2, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 3) run_gu_rows_iq4_xs<3, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else              run_gu_rows_iq4_xs<4, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
        } else {
            if      (nt == 1) run_gu_rows_iq4_xs<1, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 2) run_gu_rows_iq4_xs<2, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 3) run_gu_rows_iq4_xs<3, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else              run_gu_rows_iq4_xs<4, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
        }
    } else if (dt == DType::Q4_K) {
        if (k == 2048) {
            if      (nt == 1) run_gu_rows_q4_k<1, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 2) run_gu_rows_q4_k<2, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 3) run_gu_rows_q4_k<3, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else              run_gu_rows_q4_k<4, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
        } else {
            if      (nt == 1) run_gu_rows_q4_k<1, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 2) run_gu_rows_q4_k<2, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 3) run_gu_rows_q4_k<3, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else              run_gu_rows_q4_k<4, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
        }
    } else if (dt == DType::Q3_K) {
        if (k == 2048) {
            if      (nt == 1) run_gu_rows_q3_k<1, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 2) run_gu_rows_q3_k<2, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 3) run_gu_rows_q3_k<3, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else              run_gu_rows_q3_k<4, 8>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
        } else {
            if      (nt == 1) run_gu_rows_q3_k<1, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 2) run_gu_rows_q3_k<2, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else if (nt == 3) run_gu_rows_q3_k<3, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
            else              run_gu_rows_q3_k<4, 0>(gu_qs_base, gu_meta_base, qs_row, meta_row, xptrs, k, r_beg, r_end, out_ptrs);
        }
    } else {
        for (int r = r_beg; r < r_end; ++r) {
            const uint8_t* g_qs   = gu_qs_base   + (size_t)(2 * r) * qs_row;
            const uint8_t* g_meta = gu_meta_base + (size_t)(2 * r) * meta_row;
            for (int t = 0; t < nt; ++t) {
                float g = vec_dot_q5_k_soa_avx512(g_qs, reinterpret_cast<const MetaQ5_K*>(g_meta), xptrs[t], k);
                float u = vec_dot_q5_k_soa_avx512(g_qs + qs_row, reinterpret_cast<const MetaQ5_K*>(g_meta + meta_row), xptrs[t], k);
                out_ptrs[t][r] = silu_mul_f32(g, u);
            }
        }
    }
}

// Down-projection Q4_K NT=1 k=512 (nb=2): keeps ALL 8 ZMMs of iq8[0..1].qs_q4k in registers
// across ALL 256-2048 rows -> ZERO activation qs loads inside the entire down loop!
[[gnu::noinline]]
static void run_down_rows_q4_k_1tok_nb2(const uint8_t* d_qs_base, const uint8_t* d_meta_base,
                                        size_t qs_row, size_t meta_row,
                                        const BlockQ8_32* iq8, float wt,
                                        int r_beg, int r_end, float* ydst) {
    const __m512i mask0f       = _mm512_set1_epi8(0x0F);
    const __m512i idx_q4k_1tok = _mm512_setr_epi32(0, 8, 4, 12, 2, 10, 6, 14, 0, 0, 0, 0, 0, 0, 0, 0);

    // Preload ALL 512 bytes of quantized activations ONCE into 8 ZMM registers!
    const __m512i x0_0 = _mm512_load_si512((const __m512i*)(iq8[0].qs_q4k +   0));
    const __m512i x0_1 = _mm512_load_si512((const __m512i*)(iq8[0].qs_q4k +  64));
    const __m512i x0_2 = _mm512_load_si512((const __m512i*)(iq8[0].qs_q4k + 128));
    const __m512i x0_3 = _mm512_load_si512((const __m512i*)(iq8[0].qs_q4k + 192));
    const __m512i x1_0 = _mm512_load_si512((const __m512i*)(iq8[1].qs_q4k +   0));
    const __m512i x1_1 = _mm512_load_si512((const __m512i*)(iq8[1].qs_q4k +  64));
    const __m512i x1_2 = _mm512_load_si512((const __m512i*)(iq8[1].qs_q4k + 128));
    const __m512i x1_3 = _mm512_load_si512((const __m512i*)(iq8[1].qs_q4k + 192));

    const __m256 xd0_h0  = _mm256_broadcast_ps((const __m128*)(iq8[0].d + 0));
    const __m256 xd0_h1  = _mm256_broadcast_ps((const __m128*)(iq8[0].d + 4));
    const __m256 xbd0_h0 = _mm256_broadcast_ps((const __m128*)(iq8[0].bsum_d + 0));
    const __m256 xbd0_h1 = _mm256_broadcast_ps((const __m128*)(iq8[0].bsum_d + 4));
    const __m256 xd1_h0  = _mm256_broadcast_ps((const __m128*)(iq8[1].d + 0));
    const __m256 xd1_h1  = _mm256_broadcast_ps((const __m128*)(iq8[1].d + 4));
    const __m256 xbd1_h0 = _mm256_broadcast_ps((const __m128*)(iq8[1].bsum_d + 0));
    const __m256 xbd1_h1 = _mm256_broadcast_ps((const __m128*)(iq8[1].bsum_d + 4));

    int r = r_beg;
    for (; r + 1 < r_end; r += 2) {
        const uint8_t* qs0   = d_qs_base   + (size_t)r * qs_row;
        const uint8_t* meta0 = d_meta_base + (size_t)r * meta_row;
        const uint8_t* qs1   = qs0   + qs_row;
        const uint8_t* meta1 = meta0 + meta_row;
        if (r + 7 < r_end) {
            _mm_prefetch((const char*)(qs0 + 6 * qs_row +   0), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs0 + 6 * qs_row +  64), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs0 + 6 * qs_row + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs0 + 6 * qs_row + 192), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs1 + 6 * qs_row +   0), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs1 + 6 * qs_row +  64), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs1 + 6 * qs_row + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs1 + 6 * qs_row + 192), _MM_HINT_T0);
            _mm_prefetch((const char*)(meta0 + 6 * meta_row), _MM_HINT_T0);
        }
        const auto* m0 = reinterpret_cast<const MetaQ4_K*>(meta0);
        const auto* m1 = reinterpret_cast<const MetaQ4_K*>(meta1);

        __m256 vsum01 = _mm256_setzero_ps();

        auto do_half = [&](const uint8_t* q0h, const uint8_t* q1h, __m512i xlo, __m512i xhi,
                           __m256 vsc01, __m256 vmn01, __m256 xd, __m256 xbd) {
            __m512i p0 = _mm512_loadu_si512((const __m512i*)q0h);
            __m512i p1 = _mm512_loadu_si512((const __m512i*)q1h);
            __m512i c0 = q4k_combine_lo_hi(
                _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p0, mask0f), xlo),
                _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f), xhi));
            __m512i c1 = q4k_combine_lo_hi(
                _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p1, mask0f), xlo),
                _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f), xhi));
            __m256i d01 = hsum_pair_finish_1tok(hsum_pair_fold64(c0, c1), idx_q4k_1tok);
            vsum01 = _mm256_fnmadd_ps(vmn01, xbd, vsum01);
            vsum01 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(d01), xd), vsc01, vsum01);
        };

        // Block 0
        {
            __m256 vsc0, vmn0, vsc1, vmn1;
            decode_q4_k_scales_ps(m0[0], vsc0, vmn0);
            decode_q4_k_scales_ps(m1[0], vsc1, vmn1);
            do_half(qs0 +  0, qs1 +  0, x0_0, x0_1,
                    _mm256_permute2f128_ps(vsc0, vsc1, 0x20), _mm256_permute2f128_ps(vmn0, vmn1, 0x20), xd0_h0, xbd0_h0);
            do_half(qs0 + 64, qs1 + 64, x0_2, x0_3,
                    _mm256_permute2f128_ps(vsc0, vsc1, 0x31), _mm256_permute2f128_ps(vmn0, vmn1, 0x31), xd0_h1, xbd0_h1);
        }
        // Block 1
        {
            __m256 vsc0, vmn0, vsc1, vmn1;
            decode_q4_k_scales_ps(m0[1], vsc0, vmn0);
            decode_q4_k_scales_ps(m1[1], vsc1, vmn1);
            do_half(qs0 + 128, qs1 + 128, x1_0, x1_1,
                    _mm256_permute2f128_ps(vsc0, vsc1, 0x20), _mm256_permute2f128_ps(vmn0, vmn1, 0x20), xd1_h0, xbd1_h0);
            do_half(qs0 + 192, qs1 + 192, x1_2, x1_3,
                    _mm256_permute2f128_ps(vsc0, vsc1, 0x31), _mm256_permute2f128_ps(vmn0, vmn1, 0x31), xd1_h1, xbd1_h1);
        }

        ydst[r + 0] += hsum_m128_ps(_mm256_castps256_ps128(vsum01)) * wt;
        ydst[r + 1] += hsum_m128_ps(_mm256_extractf128_ps(vsum01, 1)) * wt;
    }
    if (r < r_end) {
        ydst[r] += vec_dot_q4_k_soa_avx512(d_qs_base + (size_t)r * qs_row,
                                           reinterpret_cast<const MetaQ4_K*>(d_meta_base + (size_t)r * meta_row),
                                           iq8, 512) * wt;
    }
}

template <int NT, int FIXED_NB>
[[gnu::noinline]]
static void run_down_rows_q4_k(const uint8_t* d_qs_base, const uint8_t* d_meta_base,
                               size_t qs_row, size_t meta_row,
                               const BlockQ8_32* const* iqptrs, const float* wts, int k,
                               int r_beg, int r_end, float* const* yptrs) {
    const __m512i mask0f       = _mm512_set1_epi8(0x0F);
    const __m512i idx_q4k_1tok = _mm512_setr_epi32(0, 8, 4, 12, 2, 10, 6, 14, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_q4k_2tok = _mm512_setr_epi32(0, 8, 4, 12, 1,  9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15);

    int r = r_beg;
    for (; r + 1 < r_end; r += 2) {
        const uint8_t* qs0   = d_qs_base   + (size_t)r * qs_row;
        const uint8_t* meta0 = d_meta_base + (size_t)r * meta_row;
        const uint8_t* qs1   = qs0   + qs_row;
        const uint8_t* meta1 = meta0 + meta_row;
        if constexpr (NT <= 2) {
            if (r + 7 < r_end) {
                _mm_prefetch((const char*)(qs0 + 6 * qs_row +   0), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs0 + 6 * qs_row +  64), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs0 + 6 * qs_row + 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs0 + 6 * qs_row + 192), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + 6 * qs_row +   0), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + 6 * qs_row +  64), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + 6 * qs_row + 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + 6 * qs_row + 192), _MM_HINT_T0);
                _mm_prefetch((const char*)(meta0 + 6 * meta_row), _MM_HINT_T0);
            }
        } else if constexpr (NT == 3) {
            if (r + 5 < r_end) {
                _mm_prefetch((const char*)(qs0 + 4 * qs_row +   0), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs0 + 4 * qs_row + 128), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs1 + 4 * qs_row +   0), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs1 + 4 * qs_row + 128), _MM_HINT_T1);
                _mm_prefetch((const char*)(meta0 + 4 * meta_row), _MM_HINT_T1);
            }
        }
        __m256 vsum01[NT];
        vec_dot_q4_k_pair_ntok_core<NT, FIXED_NB>(
            qs0, reinterpret_cast<const MetaQ4_K*>(meta0),
            qs1, reinterpret_cast<const MetaQ4_K*>(meta1),
            iqptrs, k, mask0f, idx_q4k_1tok, idx_q4k_2tok, vsum01);
        for (int t = 0; t < NT; ++t) {
            float o0 = hsum_m128_ps(_mm256_castps256_ps128(vsum01[t]));
            float o1 = hsum_m128_ps(_mm256_extractf128_ps(vsum01[t], 1));
            yptrs[t][r + 0] += o0 * wts[t];
            yptrs[t][r + 1] += o1 * wts[t];
        }
    }
    if (r < r_end) {
        const uint8_t* qs0 = d_qs_base + (size_t)r * qs_row;
        const auto* meta0  = reinterpret_cast<const MetaQ4_K*>(d_meta_base + (size_t)r * meta_row);
        for (int t = 0; t < NT; ++t) {
            yptrs[t][r] += vec_dot_q4_k_soa_avx512(qs0, meta0, iqptrs[t], k) * wts[t];
        }
    }
}

template <int NT, int FIXED_NB>
[[gnu::noinline]]
static void run_down_rows_iq4_xs(const uint8_t* d_qs_base, const uint8_t* d_meta_base,
                                 size_t qs_row, size_t meta_row,
                                 const BlockQ8_32* const* iqptrs, const float* wts, int k,
                                 int r_beg, int r_end, float* const* yptrs) {
    const __m512i mask0f    = _mm512_set1_epi8(0x0F);
    const __m512i lut_u8    = _mm512_load_si512((const __m512i*)KVALUES_IQ4NL_U8_64);
    const __m512i idx_1tok  = _mm512_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_2tok  = _mm512_setr_epi32(0, 4, 8, 12, 1, 5,  9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i vsh_shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i vmask30   = _mm256_set1_epi32(0x30);
    const __m256i v32       = _mm256_set1_epi32(32);

    int r = r_beg;
    for (; r + 1 < r_end; r += 2) {
        const uint8_t* qs0   = d_qs_base   + (size_t)r * qs_row;
        const uint8_t* meta0 = d_meta_base + (size_t)r * meta_row;
        const uint8_t* qs1   = qs0   + qs_row;
        const uint8_t* meta1 = meta0 + meta_row;
        if constexpr (NT <= 2) {
            if (r + 7 < r_end) {
                _mm_prefetch((const char*)(qs0 + 6 * qs_row +   0), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs0 + 6 * qs_row +  64), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs0 + 6 * qs_row + 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs0 + 6 * qs_row + 192), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + 6 * qs_row +   0), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + 6 * qs_row +  64), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + 6 * qs_row + 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(qs1 + 6 * qs_row + 192), _MM_HINT_T0);
                _mm_prefetch((const char*)(meta0 + 6 * meta_row), _MM_HINT_T0);
            }
        } else if constexpr (NT == 3) {
            if (r + 5 < r_end) {
                _mm_prefetch((const char*)(qs0 + 4 * qs_row +   0), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs0 + 4 * qs_row + 128), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs1 + 4 * qs_row +   0), _MM_HINT_T1);
                _mm_prefetch((const char*)(qs1 + 4 * qs_row + 128), _MM_HINT_T1);
                _mm_prefetch((const char*)(meta0 + 4 * meta_row), _MM_HINT_T1);
            }
        }
        __m256 vsum01[NT];
        vec_dot_iq4_xs_pair_ntok_core<NT, FIXED_NB>(
            qs0, reinterpret_cast<const MetaIQ4_XS*>(meta0),
            qs1, reinterpret_cast<const MetaIQ4_XS*>(meta1),
            iqptrs, k, mask0f, lut_u8, idx_1tok, idx_2tok, vsh_shift, vmask30, v32, vsum01);
        for (int t = 0; t < NT; ++t) {
            float o0 = hsum_m128_ps(_mm256_castps256_ps128(vsum01[t]));
            float o1 = hsum_m128_ps(_mm256_extractf128_ps(vsum01[t], 1));
            yptrs[t][r + 0] += o0 * wts[t];
            yptrs[t][r + 1] += o1 * wts[t];
        }
    }
    if (r < r_end) {
        const uint8_t* qs0 = d_qs_base + (size_t)r * qs_row;
        const auto* meta0  = reinterpret_cast<const MetaIQ4_XS*>(d_meta_base + (size_t)r * meta_row);
        for (int t = 0; t < NT; ++t) {
            yptrs[t][r] += vec_dot_iq4_xs_soa_avx512(qs0, meta0, iqptrs[t], k) * wts[t];
        }
    }
}

template <int NT, int FIXED_NB>
[[gnu::noinline]]
static void run_down_rows_q3_k(const uint8_t* d_qs_base, const uint8_t* d_meta_base,
                               size_t qs_row, size_t meta_row,
                               const BlockQ8_32* const* iqptrs, const float* wts, int k,
                               int r_beg, int r_end, float* const* yptrs) {
    const __m512i mask03   = _mm512_set1_epi8(0x03);
    const __m512i v_four   = _mm512_set1_epi8(0x04);
    const __m512i idx_pair = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i idx_d    = _mm_setr_epi32(0, 0, 1, 1);
    const __m128i idx_d2   = _mm_setr_epi32(2, 2, 3, 3);

    int r = r_beg;
    for (; r + 1 < r_end; r += 2) {
        const uint8_t* qs0   = d_qs_base   + (size_t)r * qs_row;
        const uint8_t* meta0 = d_meta_base + (size_t)r * meta_row;
        const uint8_t* qs1   = qs0   + qs_row;
        const uint8_t* meta1 = meta0 + meta_row;
        if (r + 5 < r_end) {
            _mm_prefetch((const char*)(qs0 + 4 * qs_row), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs1 + 4 * qs_row), _MM_HINT_T0);
        }
        __m256 vsum01[NT];
        vec_dot_q3_k_pair_ntok_core<NT, FIXED_NB>(
            qs0, reinterpret_cast<const MetaQ3_K*>(meta0),
            qs1, reinterpret_cast<const MetaQ3_K*>(meta1),
            iqptrs, k, mask03, v_four, idx_pair, idx_d, idx_d2, vsum01);
        for (int t = 0; t < NT; ++t) {
            float o0 = hsum_m128_ps(_mm256_castps256_ps128(vsum01[t]));
            float o1 = hsum_m128_ps(_mm256_extractf128_ps(vsum01[t], 1));
            yptrs[t][r + 0] += o0 * wts[t];
            yptrs[t][r + 1] += o1 * wts[t];
        }
    }
    if (r < r_end) {
        const uint8_t* qs0 = d_qs_base + (size_t)r * qs_row;
        const auto* meta0  = reinterpret_cast<const MetaQ3_K*>(d_meta_base + (size_t)r * meta_row);
        for (int t = 0; t < NT; ++t) {
            yptrs[t][r] += vec_dot_q3_k_soa_avx512(qs0, meta0, iqptrs[t], k) * wts[t];
        }
    }
}

static inline void run_down_rows(DType dt, const uint8_t* d_qs_base, const uint8_t* d_meta_base,
                                 size_t qs_row, size_t meta_row,
                                 const BlockQ8_32* const* iqptrs, const float* wts, int nt, int k,
                                 int r_beg, int r_end, float* const* yptrs) {
    if (dt == DType::Q4_K) {
        if (k == 512) {
            if      (nt == 1) run_down_rows_q4_k_1tok_nb2(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs[0], wts[0], r_beg, r_end, yptrs[0]);
            else if (nt == 2) run_down_rows_q4_k<2, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 3) run_down_rows_q4_k<3, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else              run_down_rows_q4_k<4, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
        } else {
            if      (nt == 1) run_down_rows_q4_k<1, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 2) run_down_rows_q4_k<2, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 3) run_down_rows_q4_k<3, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else              run_down_rows_q4_k<4, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
        }
    } else if (dt == DType::IQ4_XS) {
        if (k == 512) {
            if      (nt == 1) run_down_rows_iq4_xs<1, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 2) run_down_rows_iq4_xs<2, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 3) run_down_rows_iq4_xs<3, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else              run_down_rows_iq4_xs<4, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
        } else {
            if      (nt == 1) run_down_rows_iq4_xs<1, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 2) run_down_rows_iq4_xs<2, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 3) run_down_rows_iq4_xs<3, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else              run_down_rows_iq4_xs<4, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
        }
    } else if (dt == DType::Q3_K) {
        if (k == 512) {
            if      (nt == 1) run_down_rows_q3_k<1, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 2) run_down_rows_q3_k<2, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 3) run_down_rows_q3_k<3, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else              run_down_rows_q3_k<4, 2>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
        } else {
            if      (nt == 1) run_down_rows_q3_k<1, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 2) run_down_rows_q3_k<2, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else if (nt == 3) run_down_rows_q3_k<3, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
            else              run_down_rows_q3_k<4, 0>(d_qs_base, d_meta_base, qs_row, meta_row, iqptrs, wts, k, r_beg, r_end, yptrs);
        }
    } else {
        for (int r = r_beg; r < r_end; ++r) {
            const uint8_t* qs0 = d_qs_base + (size_t)r * qs_row;
            const auto* meta0  = reinterpret_cast<const MetaQ5_K*>(d_meta_base + (size_t)r * meta_row);
            for (int t = 0; t < nt; ++t) {
                yptrs[t][r] += vec_dot_q5_k_soa_avx512(qs0, meta0, iqptrs[t], k) * wts[t];
            }
        }
    }
}

} // namespace

// ============================================================================
// Multi-token (M=1..4) Zero-Syscall Spin-Then-Park AVX-512 Worker Pool
// ============================================================================

CpuMoePool::~CpuMoePool() {
    shutdown();
}

void CpuMoePool::init(int n_threads, int n_embd, int n_ff_exp) {
    shutdown();
    auto phys = detect_physical_cores();
    n_threads_ = std::max(1, std::min(n_threads, std::min((int)phys.size(), MAX_THREADS)));
    pinned_cores_.assign(phys.begin(), phys.begin() + n_threads_);
    n_embd_   = n_embd;
    n_ff_exp_ = n_ff_exp;

    constexpr int MAX_JOBS = 96;
    inter_buf_.resize((size_t)MAX_JOBS * MAX_M * n_ff_exp_);
    inter_q8_.resize((size_t)MAX_JOBS * MAX_M * (n_ff_exp_ / 256));
    dec_y_tls_.resize((size_t)n_threads_ * MAX_M * n_embd_);

    stop_.store(false, std::memory_order_relaxed);
    epoch_.store(0, std::memory_order_relaxed);
    remaining_.store(0, std::memory_order_relaxed);
    sleeping_.store(0, std::memory_order_relaxed);

    // Spawn (n_threads_ - 1) pinned workers on phys[1..n_threads_-1]; caller runs shard 0 directly!
    // Eliminates the wasted spinning core so --threads 8 uses ALL 8 physical Zen 4 cores with zero oversubscription!
    workers_.reserve((size_t)(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) {
        workers_.emplace_back(&CpuMoePool::worker_main, this, t);
    }
}

void CpuMoePool::shutdown() {
    if (!workers_.empty()) {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(park_mu_);
            epoch_.fetch_add(1, std::memory_order_acq_rel);
        }
        park_cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
    }
}

void CpuMoePool::dispatch_phase(int ph) {
    if (n_threads_ > 1 && !pinned_cores_.empty()) {
        thread_local int tl_pinned = -1;
        if (tl_pinned != pinned_cores_[0]) {
            pin_to_core(pinned_cores_[0]);
            tl_pinned = pinned_cores_[0];
        }
    }
    phase_.store(ph, std::memory_order_release);
    if (n_threads_ > 1) {
        remaining_.store(n_threads_ - 1, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(park_mu_);
            park_cv_.notify_all();
        }
    }
    if (ph == 1) exec_gate_up_shard(0);
    else if (ph == 2) exec_down_shard(0);
    else if (ph == 3) exec_batch_shard(0);
    else if (ph == 4) exec_batch_reduce_shard(0);
    else if (ph == 5) exec_fused_decode_shard(0);
    if (n_threads_ > 1) {
        while (remaining_.load(std::memory_order_acquire) > 0) _mm_pause();
    }
}

namespace {

enum class PfMode : int {
    Scalar = 0, // Default: low-power 64B-strided scalar uint64_t loads on tid=1..pf_threads (0 AVX-512!)
    Touch  = 1, // Legacy: AVX-512 streaming loads across all n_threads_
    Hint   = 2, // Legacy: software _mm_prefetch T2 + 1B page touch across all n_threads_
};

static PfMode get_pf_mode() {
    static const PfMode mode = [] {
        const char* e = std::getenv("Q4E_XLAYER_PF_MODE");
        if (!e || !e[0]) return PfMode::Scalar;
        if (e[0] == 't' || e[0] == 'T') return PfMode::Touch;
        if (e[0] == 'h' || e[0] == 'H') return PfMode::Hint;
        return PfMode::Scalar;
    }();
    return mode;
}

static int get_pf_threads(int max_workers) {
    static const int env_nt = [] {
        const char* e = std::getenv("Q4E_XLAYER_PF_THREADS");
        return e ? std::atoi(e) : 3;
    }();
    if (max_workers <= 0) return 0;
    return std::clamp(env_nt, 1, max_workers);
}

// Separate noinline pure-scalar helper so NO YMM/ZMM registers or AVX-512 state transitions
// are ever emitted on the default low-power L3 prefetch path!
[[gnu::noinline]]
static bool pf_stream_range_scalar(const uint8_t* base, size_t off_beg, size_t off_end,
                                   const uint32_t* gpu_seq_ptr, uint32_t target_seq,
                                   const std::atomic<uint32_t>& abort_flag,
                                   uint64_t& local_fetched, bool& aborted, uint64_t& s_acc) {
    constexpr size_t CHUNK = 4096; // ~0.12 us abort granularity -> zero barrier bubble when GPU arrives!
    size_t sr = off_beg & ~size_t(63);
    const size_t er = off_end;
    uint64_t acc = s_acc;
    while (sr < er) {
        if (gpu_seq_ptr != nullptr) {
            const uint32_t gs = __atomic_load_n(gpu_seq_ptr, __ATOMIC_ACQUIRE);
            if ((int32_t)(gs - target_seq) >= 0) {
                s_acc = acc;
                aborted = true;
                return false;
            }
        }
        if (abort_flag.load(std::memory_order_acquire) != 0) {
            s_acc = acc;
            aborted = true;
            return false;
        }
        const size_t step_end = (sr + CHUNK < er) ? (sr + CHUNK) : er;
        const uint8_t* ptr = base + sr;
        const uint8_t* end = base + step_end;
        for (; ptr + 256 <= end; ptr += 256) {
            acc ^= *reinterpret_cast<const volatile uint64_t*>(ptr +   0);
            acc ^= *reinterpret_cast<const volatile uint64_t*>(ptr +  64);
            acc ^= *reinterpret_cast<const volatile uint64_t*>(ptr + 128);
            acc ^= *reinterpret_cast<const volatile uint64_t*>(ptr + 192);
        }
        for (; ptr + 8 <= end; ptr += 64) {
            acc ^= *reinterpret_cast<const volatile uint64_t*>(ptr);
        }
        if (ptr < end) {
            acc ^= *reinterpret_cast<const volatile uint8_t*>(ptr);
        }
        local_fetched += (step_end - sr);
        sr = step_end;
    }
    s_acc = acc;
    return true;
}

[[gnu::noinline]]
static bool pf_stream_range_touch_or_hint(const uint8_t* base, size_t off_beg, size_t off_end,
                                          bool hint_only,
                                          const uint32_t* gpu_seq_ptr, uint32_t target_seq,
                                          const std::atomic<uint32_t>& abort_flag,
                                          uint64_t& local_fetched, bool& aborted) {
    constexpr size_t CHUNK = 4096;
    size_t sr = off_beg & ~size_t(63);
    const size_t er = off_end;
    __m512i acc = _mm512_setzero_si512();
    while (sr < er) {
        if (gpu_seq_ptr != nullptr) {
            const uint32_t gs = __atomic_load_n(gpu_seq_ptr, __ATOMIC_ACQUIRE);
            if ((int32_t)(gs - target_seq) >= 0) {
                aborted = true;
                asm volatile("" :: "v"(acc) : "memory");
                return false;
            }
        }
        if (abort_flag.load(std::memory_order_acquire) != 0) {
            aborted = true;
            asm volatile("" :: "v"(acc) : "memory");
            return false;
        }
        const size_t step_end = (sr + CHUNK < er) ? (sr + CHUNK) : er;
        if (!hint_only) {
            for (size_t off = sr; off < step_end; off += 64) {
                acc = _mm512_xor_si512(acc, _mm512_loadu_si512(reinterpret_cast<const void*>(base + off)));
            }
        } else {
            volatile uint8_t sink = base[sr];
            (void)sink;
            for (size_t off = sr; off < step_end; off += 64) {
                _mm_prefetch(reinterpret_cast<const char*>(base + off), _MM_HINT_T2);
            }
        }
        local_fetched += (step_end - sr);
        sr = step_end;
    }
    asm volatile("" :: "v"(acc) : "memory");
    return true;
}

} // namespace

// ---- P0: preemptible low-power L3 prefetch (default: scalar on tid=1..pf_threads, 0 AVX-512!) ----
void CpuMoePool::start_l3_prefetch(const PfBlob* blobs, int n_blobs,
                                   const uint32_t* abort_gpu_seq, uint32_t target_seq) {
    if (n_threads_ <= 1 || n_blobs <= 0) return;
    if (!pinned_cores_.empty()) {
        thread_local int tl_pinned = -1;
        if (tl_pinned != pinned_cores_[0]) {
            pin_to_core(pinned_cores_[0]);
            tl_pinned = pinned_cores_[0];
        }
    }
    if (n_blobs > PF_MAX_BLOBS) n_blobs = PF_MAX_BLOBS;
    for (int i = 0; i < n_blobs; ++i) {
        pf_ptr_[i]    = blobs[i].ptr;
        pf_layout_[i] = blobs[i].layout;
    }
    pf_n_blobs_     = n_blobs;
    pf_gpu_seq_ptr_ = abort_gpu_seq;
    pf_target_seq_  = target_seq;
    pf_abort_.store(0, std::memory_order_relaxed);
    pf_remaining_.store(n_threads_ - 1, std::memory_order_release);
    phase_.store(7, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    if (sleeping_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(park_mu_);
        park_cv_.notify_all();
    }
}

void CpuMoePool::run_caller_prefetch_shard() {
    if (n_threads_ <= 1 || pf_n_blobs_ <= 0) return;
    // In default low-power scalar mode, core 0 stays spinning low-power on mb.gpu_seq
    // (instant wakeup/abort + zero extra CPU TDP so GPU Dynamic Boost stays maxed out!).
    if (get_pf_mode() == PfMode::Scalar) return;
    exec_prefetch_shard(0);
}

void CpuMoePool::finish_l3_prefetch() {
    if (n_threads_ <= 1) return;
    pf_abort_.store(1, std::memory_order_release);
    while (pf_remaining_.load(std::memory_order_acquire) > 0) _mm_pause();
}

void CpuMoePool::exec_prefetch_shard(int tid) {
    const PfMode mode = get_pf_mode();
    const int nt = n_threads_;
    if (tid < 0 || tid >= nt || pf_n_blobs_ <= 0) return;

    int wi = tid;
    int denom = nt;
    if (mode == PfMode::Scalar) {
        const int pf_nt = get_pf_threads(nt - 1);
        if (tid < 1 || tid > pf_nt) return; // Only workers tid=1..pf_nt prefetch; caller + idle workers stay low-power!
        wi = tid - 1;
        denom = pf_nt;
    }

    const int gu_r0 = (2 * n_ff_exp_ * wi) / denom;
    const int gu_r1 = (2 * n_ff_exp_ * (wi + 1)) / denom;
    const int d_r0  = (n_embd_ * wi) / denom;
    const int d_r1  = (n_embd_ * (wi + 1)) / denom;
    const size_t nb_gu = (size_t)(n_embd_ / 256);
    const size_t nb_d  = (size_t)(n_ff_exp_ / 256);
    const int n_blobs = pf_n_blobs_; // Prefetch ALL predicted blobs (up to PF_MAX_BLOBS=6, ~8-9.7 MiB < 16 MiB L3!)

    bool aborted = false;
    uint64_t local_fetched = 0;
    uint64_t s_acc = 0;

    auto stream_part = [&](const uint8_t* base, size_t off_beg, size_t off_end) -> bool {
        if (mode == PfMode::Scalar) {
            return pf_stream_range_scalar(base, off_beg, off_end, pf_gpu_seq_ptr_, pf_target_seq_,
                                          pf_abort_, local_fetched, aborted, s_acc);
        }
        return pf_stream_range_touch_or_hint(base, off_beg, off_end, mode == PfMode::Hint,
                                             pf_gpu_seq_ptr_, pf_target_seq_,
                                             pf_abort_, local_fetched, aborted);
    };

    // Pass 1: Prioritize gu_qs + gu_meta across ALL blobs first so exec_gate_up_shard hits warm L3 immediately!
    for (int i = 0; i < n_blobs && !aborted; ++i) {
        const uint8_t* p = pf_ptr_[i];
        const ExpertLayerLayout* L = pf_layout_[i];
        if (!p || !L) continue;
        const size_t gu_qs_row   = nb_gu * soa_qs_bytes_per_block(L->gu_dtype);
        const size_t gu_meta_row = nb_gu * soa_meta_bytes_per_block(L->gu_dtype);
        if (!stream_part(p + L->gu_qs_off,   (size_t)gu_r0 * gu_qs_row,   (size_t)gu_r1 * gu_qs_row))   break;
        if (!stream_part(p + L->gu_meta_off, (size_t)gu_r0 * gu_meta_row, (size_t)gu_r1 * gu_meta_row)) break;
    }

    // Pass 2: Then stream d_qs + d_meta across ALL blobs into shared L3
    for (int i = 0; i < n_blobs && !aborted; ++i) {
        const uint8_t* p = pf_ptr_[i];
        const ExpertLayerLayout* L = pf_layout_[i];
        if (!p || !L) continue;
        const size_t d_qs_row   = nb_d * soa_qs_bytes_per_block(L->d_dtype);
        const size_t d_meta_row = nb_d * soa_meta_bytes_per_block(L->d_dtype);
        if (!stream_part(p + L->d_qs_off,   (size_t)d_r0 * d_qs_row,   (size_t)d_r1 * d_qs_row))   break;
        if (!stream_part(p + L->d_meta_off, (size_t)d_r0 * d_meta_row, (size_t)d_r1 * d_meta_row)) break;
    }

    if (local_fetched > 0) pf_bytes_fetched_.fetch_add(local_fetched, std::memory_order_relaxed);
    if (aborted) pf_aborts_.fetch_add(1, std::memory_order_relaxed);
    if (mode == PfMode::Scalar) {
        asm volatile("" :: "r"(s_acc) : "memory");
    }
}

void CpuMoePool::worker_main(int tid) {
    pin_to_core(pinned_cores_[tid]);
    uint64_t seen = 0;

    while (true) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            constexpr int SPIN_ITERS = 45000; // ~0.55ms: spin-warm across L00..L39, sleep during LM-Head+MTP for GPU Dynamic Boost!
            for (int s = 0; s < SPIN_ITERS; ++s) {
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != seen || stop_.load(std::memory_order_relaxed)) break;
                _mm_pause();
            }
            if (cur == seen && !stop_.load(std::memory_order_relaxed)) {
                sleeping_.fetch_add(1, std::memory_order_acq_rel);
                {
                    std::unique_lock<std::mutex> lk(park_mu_);
                    park_cv_.wait(lk, [&] {
                        return stop_.load(std::memory_order_relaxed) ||
                               epoch_.load(std::memory_order_acquire) != seen;
                    });
                }
                sleeping_.fetch_sub(1, std::memory_order_acq_rel);
                cur = epoch_.load(std::memory_order_acquire);
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = cur;

        int ph = phase_.load(std::memory_order_acquire);
        if (ph == 7) {
            exec_prefetch_shard(tid);
            pf_remaining_.fetch_sub(1, std::memory_order_acq_rel);
            continue;  // prefetch uses its own completion counter, not remaining_
        }
        if (ph == 1) exec_gate_up_shard(tid);
        else if (ph == 2) exec_down_shard(tid);
        else if (ph == 3) exec_batch_shard(tid);
        else if (ph == 4) exec_batch_reduce_shard(tid);
        else if (ph == 5) exec_fused_decode_shard(tid);
        else if (ph == 6) exec_batch_workers_async(tid);

        remaining_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void CpuMoePool::exec_gate_up_shard(int tid) {
    const int blks_per_job = n_ff_exp_ / 256;
    const size_t nb_gu = n_embd_ / 256;

    if (gu_fuse_q8_) {
        const int total_blks = cur_n_jobs_ * blks_per_job;
        const int b_begin = (total_blks * tid) / n_threads_;
        const int b_end   = (total_blks * (tid + 1)) / n_threads_;
        for (int b_idx = b_begin; b_idx < b_end; ++b_idx) {
            int j   = b_idx / blks_per_job;
            int sb  = b_idx % blks_per_job;
            int r0  = sb * 256;
            const auto& job = cur_jobs_[j];
            const auto& L   = *job.layout;
            const size_t qs_row   = nb_gu * soa_qs_bytes_per_block(L.gu_dtype);
            const size_t meta_row = nb_gu * soa_meta_bytes_per_block(L.gu_dtype);
            const uint8_t* gu_qs_base   = job.expert_blob + L.gu_qs_off;
            const uint8_t* gu_meta_base = job.expert_blob + L.gu_meta_off;

            for (int t0 = 0; t0 < job.n_tokens; t0 += 4) {
                int nt = std::min(4, job.n_tokens - t0);
                const BlockQ8_32* xptrs[4];
                float* out_ptrs[4];
                for (int t = 0; t < nt; ++t) {
                    xptrs[t]    = x_q8_[job.token_idx[t0 + t]];
                    out_ptrs[t] = inter_buf_.data() + ((size_t)j * MAX_M + (t0 + t)) * n_ff_exp_;
                }
                run_gu_rows(L.gu_dtype, gu_qs_base, gu_meta_base, qs_row, meta_row,
                            xptrs, nt, n_embd_, r0, r0 + 256, out_ptrs);
                for (int t = 0; t < nt; ++t) {
                    quantize_row_q8_32_for_dtype(out_ptrs[t] + r0,
                                                 inter_q8_.data() + ((size_t)j * MAX_M + (t0 + t)) * blks_per_job + sb,
                                                 256, L.d_dtype);
                }
            }
        }
        return;
    }

    // Weighted exact row-split across ALL threads: eliminates 2x imbalance on nj=5,6,7 and mixed n_tokens!
    // Also quantizes any 256-row block strictly owned by this thread right while L1-hot!
    const int r_begin = gu_split_[tid];
    const int r_end   = gu_split_[tid + 1];
    const bool can_blk_q8 = ((n_ff_exp_ & 255) == 0);

    int idx = r_begin;
    while (idx < r_end) {
        int j  = idx / n_ff_exp_;
        int r0 = idx % n_ff_exp_;
        int r1 = std::min(n_ff_exp_, r0 + (r_end - idx));
        const auto& job = cur_jobs_[j];
        const auto& L   = *job.layout;
        const size_t qs_row   = nb_gu * soa_qs_bytes_per_block(L.gu_dtype);
        const size_t meta_row = nb_gu * soa_meta_bytes_per_block(L.gu_dtype);
        const uint8_t* gu_qs_base   = job.expert_blob + L.gu_qs_off;
        const uint8_t* gu_meta_base = job.expert_blob + L.gu_meta_off;

        for (int t0 = 0; t0 < job.n_tokens; t0 += 4) {
            int nt = std::min(4, job.n_tokens - t0);
            const BlockQ8_32* xptrs[4];
            float* out_ptrs[4];
            for (int t = 0; t < nt; ++t) {
                xptrs[t]    = x_q8_[job.token_idx[t0 + t]];
                out_ptrs[t] = inter_buf_.data() + ((size_t)j * MAX_M + (t0 + t)) * n_ff_exp_;
            }
            run_gu_rows(L.gu_dtype, gu_qs_base, gu_meta_base, qs_row, meta_row,
                        xptrs, nt, n_embd_, r0, r1, out_ptrs);
            if (can_blk_q8) {
                for (int sb = 0; sb < blks_per_job; ++sb) {
                    int b0 = sb * 256;
                    if (b0 >= r0 && b0 + 256 <= r1) {
                        for (int t = 0; t < nt; ++t) {
                            quantize_row_q8_32_for_dtype(
                                out_ptrs[t] + b0,
                                inter_q8_.data() + ((size_t)j * MAX_M + (t0 + t)) * blks_per_job + sb,
                                256, L.d_dtype);
                        }
                    }
                }
            }
        }
        idx += (r1 - r0);
    }
}

void CpuMoePool::exec_down_shard(int tid) {
    const int r_begin = (n_embd_ * tid) / n_threads_;
    const int r_end   = (n_embd_ * (tid + 1)) / n_threads_;
    const size_t nb_d = n_ff_exp_ / 256;

    for (int m = 0; m < cur_M_; ++m) {
        std::memset(cur_y_out_ + (size_t)m * n_embd_ + r_begin, 0, (size_t)(r_end - r_begin) * sizeof(float));
    }

    for (int j = 0; j < cur_n_jobs_; ++j) {
        const auto& job = cur_jobs_[j];
        const auto& L   = *job.layout;
        const size_t qs_row   = nb_d * soa_qs_bytes_per_block(L.d_dtype);
        const size_t meta_row = nb_d * soa_meta_bytes_per_block(L.d_dtype);
        const uint8_t* d_qs_base   = job.expert_blob + L.d_qs_off;
        const uint8_t* d_meta_base = job.expert_blob + L.d_meta_off;

        for (int t0 = 0; t0 < job.n_tokens; t0 += 4) {
            int nt = std::min(4, job.n_tokens - t0);
            const BlockQ8_32* iqptrs[4];
            float* yptrs[4];
            float wts[4];
            for (int t = 0; t < nt; ++t) {
                iqptrs[t] = inter_q8_.data() + ((size_t)j * MAX_M + (t0 + t)) * nb_d;
                yptrs[t]  = cur_y_out_ + (size_t)job.token_idx[t0 + t] * n_embd_;
                wts[t]    = job.weight[t0 + t];
            }
            run_down_rows(L.d_dtype, d_qs_base, d_meta_base, qs_row, meta_row,
                          iqptrs, wts, nt, n_ff_exp_, r_begin, r_end, yptrs);
        }

        // Batched multi-token per-expert 3D LoRA down-projection (reads lora_a & lora_b ONCE!)
        if (job.lora_a && job.lora_b && job.lora_r > 0 && job.lora_r <= 64 && job.lora_scale != 0.0f) {
            const float* ib_ptrs[MAX_M];
            float* y_ptrs[MAX_M];
            float lwts[MAX_M];
            for (int ti = 0; ti < job.n_tokens; ++ti) {
                ib_ptrs[ti] = inter_buf_.data() + ((size_t)j * MAX_M + ti) * n_ff_exp_;
                y_ptrs[ti]  = cur_y_out_ + (size_t)job.token_idx[ti] * n_embd_;
                lwts[ti]    = job.weight[ti] * job.lora_scale;
            }
            apply_lora_down_ntok_avx512(job.lora_a, job.lora_b, job.lora_dt, job.lora_r,
                                        job.n_tokens, ib_ptrs, lwts, n_ff_exp_, y_ptrs, r_begin, r_end);
        }
    }
}

// Single-barrier L1/L2-resident per-expert Decode shard (eliminates 40 barriers/step + maximizes DDR5 stream!)
void CpuMoePool::exec_fused_decode_shard(int tid) {
    const int M = cur_M_;
    const size_t nb_gu = n_embd_ / 256;
    const size_t nb_d  = n_ff_exp_ / 256;
    float* my_y = dec_y_tls_.data() + (size_t)tid * MAX_M * n_embd_;
    std::memset(my_y, 0, (size_t)M * n_embd_ * sizeof(float));

    alignas(64) float      inter_loc[MAX_M * 512];
    alignas(64) BlockQ8_32 iq8_loc[MAX_M * 2];

    while (true) {
        int j = batch_next_job_.fetch_add(1, std::memory_order_relaxed);
        if (j >= cur_n_jobs_) break;

        const auto& job = cur_jobs_[j];
        const auto& L   = *job.layout;
        const int n_tok = job.n_tokens;

        // 1. Gate + Up + SwiGLU -> L1-resident inter_loc
        const size_t gu_qs_row   = nb_gu * soa_qs_bytes_per_block(L.gu_dtype);
        const size_t gu_meta_row = nb_gu * soa_meta_bytes_per_block(L.gu_dtype);
        const uint8_t* gu_qs_base   = job.expert_blob + L.gu_qs_off;
        const uint8_t* gu_meta_base = job.expert_blob + L.gu_meta_off;

        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            int nt = std::min(4, n_tok - t0);
            const BlockQ8_32* xptrs[4];
            float* out_ptrs[4];
            for (int t = 0; t < nt; ++t) {
                xptrs[t]    = x_q8_[job.token_idx[t0 + t]];
                out_ptrs[t] = inter_loc + (size_t)(t0 + t) * n_ff_exp_;
            }
            run_gu_rows(L.gu_dtype, gu_qs_base, gu_meta_base, gu_qs_row, gu_meta_row,
                        xptrs, nt, n_embd_, 0, n_ff_exp_, out_ptrs);
        }

        // 2. Quantize L1-hot intermediates (dtype-targeted!)
        for (int ti = 0; ti < n_tok; ++ti) {
            quantize_row_q8_32_for_dtype(inter_loc + (size_t)ti * n_ff_exp_,
                                         iq8_loc + (size_t)ti * nb_d, n_ff_exp_, L.d_dtype);
        }

        // 3. Down + weighted accumulate into thread-local my_y
        const size_t d_qs_row   = nb_d * soa_qs_bytes_per_block(L.d_dtype);
        const size_t d_meta_row = nb_d * soa_meta_bytes_per_block(L.d_dtype);
        const uint8_t* d_qs_base   = job.expert_blob + L.d_qs_off;
        const uint8_t* d_meta_base = job.expert_blob + L.d_meta_off;

        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            int nt = std::min(4, n_tok - t0);
            const BlockQ8_32* iqptrs[4];
            float* yptrs[4];
            float wts[4];
            for (int t = 0; t < nt; ++t) {
                iqptrs[t] = iq8_loc + (size_t)(t0 + t) * nb_d;
                yptrs[t]  = my_y + (size_t)job.token_idx[t0 + t] * n_embd_;
                wts[t]    = job.weight[t0 + t];
            }
            run_down_rows(L.d_dtype, d_qs_base, d_meta_base, d_qs_row, d_meta_row,
                          iqptrs, wts, nt, n_ff_exp_, 0, n_embd_, yptrs);
        }

        if (job.lora_a && job.lora_b && job.lora_r > 0 && job.lora_r <= 64 && job.lora_scale != 0.0f) {
            const float* ib_ptrs[MAX_M];
            float* y_ptrs[MAX_M];
            float lwts[MAX_M];
            for (int ti = 0; ti < n_tok; ++ti) {
                ib_ptrs[ti] = inter_loc + (size_t)ti * n_ff_exp_;
                y_ptrs[ti]  = my_y + (size_t)job.token_idx[ti] * n_embd_;
                lwts[ti]    = job.weight[ti] * job.lora_scale;
            }
            apply_lora_down_ntok_avx512(job.lora_a, job.lora_b, job.lora_dt, job.lora_r,
                                        n_tok, ib_ptrs, lwts, n_ff_exp_, y_ptrs, 0, n_embd_);
        }
    }
}

void CpuMoePool::run_experts(const float* x_in, int M,
                             const ColdExpertJob* jobs, int n_jobs,
                             float* y_out) {
    if (n_jobs <= 0 || M <= 0) {
        if (M > 0) std::memset(y_out, 0, (size_t)M * n_embd_ * sizeof(float));
        return;
    }

    // Check if all jobs share the same gu_dtype (always true per layer!) -> 3x faster targeted Q8 quant!
    DType common_gu_dt = jobs[0].layout->gu_dtype;
    bool uniform_gu_dt = true;
    int first_nt = jobs[0].n_tokens;
    bool uniform_nt = true;
    for (int j = 1; j < n_jobs; ++j) {
        if (jobs[j].layout->gu_dtype != common_gu_dt) uniform_gu_dt = false;
        if (jobs[j].n_tokens != first_nt) uniform_nt = false;
    }

    for (int m = 0; m < M; ++m) {
        if (uniform_gu_dt) {
            quantize_row_q8_32_for_dtype(x_in + (size_t)m * n_embd_, x_q8_[m], n_embd_, common_gu_dt);
        } else {
            quantize_row_q8_32(x_in + (size_t)m * n_embd_, x_q8_[m], n_embd_);
        }
    }

    cur_jobs_   = jobs;
    cur_n_jobs_ = n_jobs;
    cur_M_      = M;
    cur_y_out_  = y_out;

    // Single-barrier L1-fused per-expert path when >= 3 experts/thread exist
    // (weighted row-split Phase 1+2 beats Phase 5 through n_jobs=16 by eliminating tail bubbles & TLS reduce!)
    if (n_jobs >= 3 * n_threads_ && n_ff_exp_ <= 512) {
        batch_next_job_.store(0, std::memory_order_release);
        dispatch_phase(5);

        const size_t total = (size_t)M * n_embd_;
        const size_t stride = (size_t)MAX_M * n_embd_;
        size_t i = 0;
        for (; i + 16 <= total; i += 16) {
            __m512 acc = _mm512_loadu_ps(dec_y_tls_.data() + i);
            for (int t = 1; t < n_threads_; ++t) {
                acc = _mm512_add_ps(acc, _mm512_loadu_ps(dec_y_tls_.data() + (size_t)t * stride + i));
            }
            _mm512_storeu_ps(y_out + i, acc);
        }
        for (; i < total; ++i) {
            float acc = dec_y_tls_[i];
            for (int t = 1; t < n_threads_; ++t) acc += dec_y_tls_[(size_t)t * stride + i];
            y_out[i] = acc;
        }
        return;
    }

    const int blks_per_job = n_ff_exp_ / 256;
    const bool can_blk_q8  = ((n_ff_exp_ & 255) == 0);
    // Use 256-row block-fused path ONLY when blocks divide evenly across threads AND n_tokens is uniform!
    gu_fuse_q8_ = can_blk_q8 && uniform_nt &&
                  (n_jobs * blks_per_job >= n_threads_) &&
                  ((n_jobs * blks_per_job) % n_threads_ == 0);

    if (!gu_fuse_q8_) {
        // Compute weighted exact row-split boundaries gu_split_[0..n_threads_]
        // Per-row cost model: ~9 units memory bandwidth + 1 unit compute per token (empirically matches 31->38 us!)
        int64_t total_work = 0;
        int job_w[96];
        for (int j = 0; j < n_jobs; ++j) {
            job_w[j] = 9 + jobs[j].n_tokens;
            total_work += (int64_t)n_ff_exp_ * job_w[j];
        }
        gu_split_[0] = 0;
        int cur_j = 0;
        int64_t acc_w = 0;
        for (int t = 1; t < n_threads_; ++t) {
            int64_t target = (total_work * t + (n_threads_ / 2)) / n_threads_;
            while (cur_j + 1 < n_jobs && acc_w + (int64_t)n_ff_exp_ * job_w[cur_j] <= target) {
                acc_w += (int64_t)n_ff_exp_ * job_w[cur_j];
                cur_j++;
            }
            int64_t rem = target - acc_w;
            int r = (int)((rem + job_w[cur_j] / 2) / job_w[cur_j]);
            if (r < 0) r = 0;
            if (r > n_ff_exp_) r = n_ff_exp_;
            int g = cur_j * n_ff_exp_ + r;
            if (g < gu_split_[t - 1]) g = gu_split_[t - 1];
            gu_split_[t] = g;
        }
        gu_split_[n_threads_] = n_jobs * n_ff_exp_;
    }

    dispatch_phase(1);

    if (!gu_fuse_q8_) {
        if (can_blk_q8) {
            // Quantize ONLY the <= (n_threads_ - 1) boundary 256-row blocks that were split across threads!
            const int total_blks = n_jobs * blks_per_job;
            for (int b = 0; b < total_blks; ++b) {
                int b0 = b * 256;
                int b1 = b0 + 256;
                bool split = false;
                for (int t = 1; t < n_threads_; ++t) {
                    if (gu_split_[t] > b0 && gu_split_[t] < b1) { split = true; break; }
                }
                if (!split) continue;
                int j  = b / blks_per_job;
                int sb = b % blks_per_job;
                int r0 = sb * 256;
                DType d_dt = jobs[j].layout->d_dtype;
                for (int ti = 0; ti < jobs[j].n_tokens; ++ti) {
                    const float* ib = inter_buf_.data() + ((size_t)j * MAX_M + ti) * n_ff_exp_ + r0;
                    BlockQ8_32* iq8 = inter_q8_.data()  + ((size_t)j * MAX_M + ti) * blks_per_job + sb;
                    quantize_row_q8_32_for_dtype(ib, iq8, 256, d_dt);
                }
            }
        } else {
            const size_t nb_d = (size_t)blks_per_job;
            for (int j = 0; j < n_jobs; ++j) {
                DType d_dt = jobs[j].layout->d_dtype;
                for (int ti = 0; ti < jobs[j].n_tokens; ++ti) {
                    const float* ib = inter_buf_.data() + ((size_t)j * MAX_M + ti) * n_ff_exp_;
                    BlockQ8_32* iq8 = inter_q8_.data()  + ((size_t)j * MAX_M + ti) * nb_d;
                    quantize_row_q8_32_for_dtype(ib, iq8, n_ff_exp_, d_dt);
                }
            }
        }
    }

    dispatch_phase(2);
}

void CpuMoePool::exec_batch_shard(int tid) {
    const int M = cur_M_;
    const size_t nb_gu = n_embd_ / 256;
    const size_t nb_d  = n_ff_exp_ / 256;

    float* my_y     = batch_y_tls_.data()     + (size_t)tid * batch_cap_M_ * n_embd_;
    float* my_inter = batch_inter_tls_.data() + (size_t)tid * batch_cap_M_ * n_ff_exp_;
    BlockQ8_32* my_iq8 = batch_iq8_tls_.data() + (size_t)tid * batch_cap_M_ * nb_d;

    std::memset(my_y, 0, (size_t)M * n_embd_ * sizeof(float));

    while (true) {
        int j = batch_next_job_.fetch_add(1, std::memory_order_relaxed);
        if (j >= cur_n_jobs_) break;

        const auto& job = cur_batch_jobs_[j];
        const auto& L   = *job.layout;
        const int n_tok = job.n_tokens;

        // 1. Gate + Up + SwiGLU (fused dual-row x 4-token register-tiled!)
        const size_t gu_qs_row   = nb_gu * soa_qs_bytes_per_block(L.gu_dtype);
        const size_t gu_meta_row = nb_gu * soa_meta_bytes_per_block(L.gu_dtype);
        const uint8_t* gu_qs_base   = job.expert_blob + L.gu_qs_off;
        const uint8_t* gu_meta_base = job.expert_blob + L.gu_meta_off;

        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            int n_t = std::min(4, n_tok - t0);
            const BlockQ8_32* xptrs[4];
            float* out_ptrs[4];
            for (int t = 0; t < n_t; ++t) {
                xptrs[t]    = batch_x_q8_.data() + (size_t)job.token_ids[t0 + t] * nb_gu;
                out_ptrs[t] = my_inter + (size_t)(t0 + t) * n_ff_exp_;
            }
            run_gu_rows(L.gu_dtype, gu_qs_base, gu_meta_base, gu_qs_row, gu_meta_row,
                        xptrs, n_t, n_embd_, 0, n_ff_exp_, out_ptrs);
        }

        // 2. Quantize intermediates into private L2-resident my_iq8 (dtype-targeted!)
        for (int ti = 0; ti < n_tok; ++ti) {
            quantize_row_q8_32_for_dtype(my_inter + (size_t)ti * n_ff_exp_,
                                         my_iq8 + (size_t)ti * nb_d, n_ff_exp_, L.d_dtype);
        }

        // 3. Down + Weighted Accumulate into thread-local my_y (fused dual-row x 4-token!)
        const size_t d_qs_row   = nb_d * soa_qs_bytes_per_block(L.d_dtype);
        const size_t d_meta_row = nb_d * soa_meta_bytes_per_block(L.d_dtype);
        const uint8_t* d_qs_base   = job.expert_blob + L.d_qs_off;
        const uint8_t* d_meta_base = job.expert_blob + L.d_meta_off;

        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            int n_t = std::min(4, n_tok - t0);
            const BlockQ8_32* iqptrs[4];
            float* yptrs[4];
            float wts[4];
            for (int t = 0; t < n_t; ++t) {
                iqptrs[t] = my_iq8 + (size_t)(t0 + t) * nb_d;
                yptrs[t]  = my_y   + (size_t)job.token_ids[t0 + t] * n_embd_;
                wts[t]    = job.weights[t0 + t];
            }
            run_down_rows(L.d_dtype, d_qs_base, d_meta_base, d_qs_row, d_meta_row,
                          iqptrs, wts, n_t, n_ff_exp_, 0, n_embd_, yptrs);
        }

        if (job.lora_a && job.lora_b && job.lora_r > 0 && job.lora_r <= 64 && job.lora_scale != 0.0f) {
            for (int t0 = 0; t0 < n_tok; t0 += 4) {
                int nt = std::min(4, n_tok - t0);
                const float* ib_ptrs[4];
                float* y_ptrs[4];
                float lwts[4];
                for (int t = 0; t < nt; ++t) {
                    ib_ptrs[t] = my_inter + (size_t)(t0 + t) * n_ff_exp_;
                    y_ptrs[t]  = my_y + (size_t)job.token_ids[t0 + t] * n_embd_;
                    lwts[t]    = job.weights[t0 + t] * job.lora_scale;
                }
                apply_lora_down_ntok_avx512(job.lora_a, job.lora_b, job.lora_dt, job.lora_r,
                                            nt, ib_ptrs, lwts, n_ff_exp_, y_ptrs, 0, n_embd_);
            }
        }
    }
}

void CpuMoePool::exec_batch_reduce_shard(int tid) {
    const size_t total = (size_t)cur_M_ * n_embd_;
    const size_t beg = ((total * tid) / n_threads_) & ~size_t(15);
    const size_t end = (tid + 1 == n_threads_) ? total : (((total * (tid + 1)) / n_threads_) & ~size_t(15));
    const size_t stride = (size_t)batch_cap_M_ * n_embd_;

    size_t i = beg;
    for (; i + 16 <= end; i += 16) {
        __m512 acc = _mm512_loadu_ps(batch_y_tls_.data() + i);
        for (int t = 1; t < n_threads_; ++t) {
            acc = _mm512_add_ps(acc, _mm512_loadu_ps(batch_y_tls_.data() + (size_t)t * stride + i));
        }
        _mm512_storeu_ps(cur_y_out_ + i, acc);
    }
    for (; i < end; ++i) {
        float acc = batch_y_tls_[i];
        for (int t = 1; t < n_threads_; ++t) acc += batch_y_tls_[(size_t)t * stride + i];
        cur_y_out_[i] = acc;
    }
}

void CpuMoePool::run_experts_batch(const float* x_in, int M,
                                   const BatchColdExpertJob* jobs, int n_jobs,
                                   float* y_out) {
    if (n_jobs <= 0 || M <= 0) {
        if (M > 0) std::memset(y_out, 0, (size_t)M * n_embd_ * sizeof(float));
        return;
    }

    const size_t nb_gu = n_embd_ / 256;
    const size_t nb_d  = n_ff_exp_ / 256;
    if (M > batch_cap_M_) {
        batch_cap_M_ = M;
        batch_x_q8_.resize((size_t)batch_cap_M_ * nb_gu);
        batch_y_tls_.resize((size_t)n_threads_ * batch_cap_M_ * n_embd_);
        batch_inter_tls_.resize((size_t)n_threads_ * batch_cap_M_ * n_ff_exp_);
        batch_iq8_tls_.resize((size_t)n_threads_ * batch_cap_M_ * nb_d);
    }

    for (int m = 0; m < M; ++m) {
        quantize_row_q8_32(x_in + (size_t)m * n_embd_, batch_x_q8_.data() + (size_t)m * nb_gu, n_embd_);
    }

    cur_batch_jobs_ = jobs;
    cur_n_jobs_     = n_jobs;
    cur_M_          = M;
    cur_y_out_      = y_out;
    batch_next_job_.store(0, std::memory_order_release);

    dispatch_phase(3);
    dispatch_phase(4);
}

void CpuMoePool::exec_batch_workers_async(int tid) {
    const int nw = n_threads_ - 1;
    const int wi = tid - 1;
    const size_t nb_gu = (size_t)(n_embd_ / 256);

    // 1. Parallel Q8_32 activation quantization across the nw worker threads
    int m_beg = (cur_M_ * wi) / nw;
    int m_end = (cur_M_ * (wi + 1)) / nw;
    for (int m = m_beg; m < m_end; ++m) {
        quantize_row_q8_32(cur_x_in_ + (size_t)m * n_embd_, batch_x_q8_.data() + (size_t)m * nb_gu, n_embd_);
    }
    if (batch_q_rem_.fetch_sub(1, std::memory_order_acq_rel) > 1) {
        while (batch_q_rem_.load(std::memory_order_acquire) > 0) _mm_pause();
    }

    // 2. Dynamic work-stealing cold MoE execution into private batch_y_tls_[tid]
    exec_batch_shard(tid);
    if (batch_e_rem_.fetch_sub(1, std::memory_order_acq_rel) > 1) {
        while (batch_e_rem_.load(std::memory_order_acquire) > 0) _mm_pause();
    }

    // 3. Parallel reduce over workers 1..n_threads_-1 + AVX-512 FP32->FP16 packing (2x smaller H2D!)
    const size_t total = (size_t)cur_M_ * n_embd_;
    const size_t beg = ((total * wi) / nw) & ~size_t(15);
    const size_t end = (wi + 1 == nw) ? total : (((total * (wi + 1)) / nw) & ~size_t(15));
    const size_t stride = (size_t)batch_cap_M_ * n_embd_;

    size_t i = beg;
    for (; i + 16 <= end; i += 16) {
        __m512 acc = _mm512_loadu_ps(batch_y_tls_.data() + stride + i);
        for (int t = 2; t < n_threads_; ++t) {
            acc = _mm512_add_ps(acc, _mm512_loadu_ps(batch_y_tls_.data() + (size_t)t * stride + i));
        }
        __m256i h16 = _mm512_cvtps_ph(acc, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cur_y_out_f16_ + i), h16);
    }
    for (; i < end; ++i) {
        float acc = 0.0f;
        for (int t = 1; t < n_threads_; ++t) acc += batch_y_tls_[(size_t)t * stride + i];
        __m128 vf = _mm_set_ss(acc);
        __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        cur_y_out_f16_[i] = (uint16_t)_mm_extract_epi16(vh, 0);
    }
}

void CpuMoePool::submit_experts_batch_async_f16(const float* x_in, int M,
                                                const BatchColdExpertJob* jobs, int n_jobs,
                                                uint16_t* y_out_f16) {
    if (n_jobs <= 0 || M <= 0 || n_threads_ <= 1) {
        async_active_ = false;
        return;
    }
    const size_t nb_gu = n_embd_ / 256;
    const size_t nb_d  = n_ff_exp_ / 256;
    if (M > batch_cap_M_) {
        batch_cap_M_ = M;
        batch_x_q8_.resize((size_t)batch_cap_M_ * nb_gu);
        batch_y_tls_.resize((size_t)n_threads_ * batch_cap_M_ * n_embd_);
        batch_inter_tls_.resize((size_t)n_threads_ * batch_cap_M_ * n_ff_exp_);
        batch_iq8_tls_.resize((size_t)n_threads_ * batch_cap_M_ * nb_d);
    }

    cur_x_in_       = x_in;
    cur_batch_jobs_ = jobs;
    cur_n_jobs_     = n_jobs;
    cur_M_          = M;
    cur_y_out_f16_  = y_out_f16;
    int nw = n_threads_ - 1;
    batch_next_job_.store(0, std::memory_order_release);
    batch_q_rem_.store(nw, std::memory_order_release);
    batch_e_rem_.store(nw, std::memory_order_release);
    phase_.store(6, std::memory_order_release);
    remaining_.store(nw, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    if (sleeping_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(park_mu_);
        park_cv_.notify_all();
    }
    async_active_ = true;
}

void CpuMoePool::wait_experts_batch_async() {
    if (!async_active_) return;
    while (remaining_.load(std::memory_order_acquire) > 0) _mm_pause();
    async_active_ = false;
}

} // namespace q4e
