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

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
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

inline void apply_lora_down_avx512(const void* lora_a, const void* lora_b, DType dt, int R, float wt,
                                   const float* ib, int n_ff, float* ydst, int r_begin, int r_end) {
    float h[64];
    if (dt == DType::F16) {
        const uint16_t* a16 = reinterpret_cast<const uint16_t*>(lora_a);
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(lora_b);
        for (int k = 0; k < R; ++k) {
            const uint16_t* ar = a16 + (size_t)k * n_ff;
            __m512 vsum = _mm512_setzero_ps();
            int i = 0;
            for (; i + 16 <= n_ff; i += 16) {
                __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ar + i)));
                __m512 vx = _mm512_loadu_ps(ib + i);
                vsum = _mm512_fmadd_ps(va, vx, vsum);
            }
            float acc = _mm512_reduce_add_ps(vsum);
            for (; i < n_ff; ++i) acc += fp16_to_fp32(ar[i]) * ib[i];
            h[k] = acc * wt;
        }
        if (R == 2) {
            const __m512 vh0 = _mm512_set1_ps(h[0]);
            const __m512 vh1 = _mm512_set1_ps(h[1]);
            const __m512i idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            const __m512i idx_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
            int r = r_begin;
            for (; r + 16 <= r_end; r += 16) {
                __m512 vb_lo = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b16 + (size_t)r * 2)));
                __m512 vb_hi = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b16 + (size_t)(r + 8) * 2)));
                __m512 vb0   = _mm512_permutex2var_ps(vb_lo, idx_even, vb_hi);
                __m512 vb1   = _mm512_permutex2var_ps(vb_lo, idx_odd,  vb_hi);
                __m512 vy    = _mm512_loadu_ps(ydst + r);
                vy = _mm512_fmadd_ps(vb0, vh0, vy);
                vy = _mm512_fmadd_ps(vb1, vh1, vy);
                _mm512_storeu_ps(ydst + r, vy);
            }
            for (; r < r_end; ++r) {
                ydst[r] += fp16_to_fp32(b16[(size_t)r * 2]) * h[0] + fp16_to_fp32(b16[(size_t)r * 2 + 1]) * h[1];
            }
            return;
        }
        for (int r = r_begin; r < r_end; ++r) {
            float v = 0.0f;
            const uint16_t* br = b16 + (size_t)r * R;
            for (int k = 0; k < R; ++k) v += fp16_to_fp32(br[k]) * h[k];
            ydst[r] += v;
        }
        return;
    }
    for (int k = 0; k < R; ++k) {
        float acc = 0.0f;
        size_t row_off = (size_t)k * n_ff;
        for (int i = 0; i < n_ff; ++i) acc += load_lora_scalar(lora_a, dt, row_off + i) * ib[i];
        h[k] = acc * wt;
    }
    for (int r = r_begin; r < r_end; ++r) {
        float v = 0.0f;
        size_t boff = (size_t)r * R;
        for (int k = 0; k < R; ++k) v += load_lora_scalar(lora_b, dt, boff + k) * h[k];
        ydst[r] += v;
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

inline void decode_iq4_xs_scales(const MetaIQ4_XS& m, int32_t ls[8]) {
    const uint16_t sh = m.scales_h;
    const uint8_t* sl = m.scales_l;
    ls[0] = ((sl[0] & 0x0F) | (((sh >>  0) & 3) << 4)) - 32;
    ls[1] = ((sl[0] >> 4)   | (((sh >>  2) & 3) << 4)) - 32;
    ls[2] = ((sl[1] & 0x0F) | (((sh >>  4) & 3) << 4)) - 32;
    ls[3] = ((sl[1] >> 4)   | (((sh >>  6) & 3) << 4)) - 32;
    ls[4] = ((sl[2] & 0x0F) | (((sh >>  8) & 3) << 4)) - 32;
    ls[5] = ((sl[2] >> 4)   | (((sh >> 10) & 3) << 4)) - 32;
    ls[6] = ((sl[3] & 0x0F) | (((sh >> 12) & 3) << 4)) - 32;
    ls[7] = ((sl[3] >> 4)   | (((sh >> 14) & 3) << 4)) - 32;
}

} // namespace

void quantize_row_q8_32(const float* x, BlockQ8_32* y, int k) {
    const int nb = k / 256;
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (int i = 0; i < nb; ++i) {
        const float* xi = x + i * 256;
        for (int sb = 0; sb < 8; ++sb) {
            const float* xs = xi + sb * 32;
            __m512 v0 = _mm512_loadu_ps(xs);
            __m512 v1 = _mm512_loadu_ps(xs + 16);
            __m512 vmax = _mm512_max_ps(_mm512_and_ps(v0, vabs_mask), _mm512_and_ps(v1, vabs_mask));
            float amax = _mm512_reduce_max_ps(vmax);
            if (amax == 0.0f) {
                y[i].d[sb] = 0.0f;
                y[i].bsum_d[sb] = 0.0f;
                y[i].bsum128[sb] = 0;
                y[i].bsum16_x4[sb * 2 + 0] = 0;
                y[i].bsum16_x4[sb * 2 + 1] = 0;
                y[i].bsum32[sb] = 0;
                std::memset(y[i].qs + sb * 32, 0, 32);
                continue;
            }
            float d  = amax / 127.0f;
            float id = 127.0f / amax;
            y[i].d[sb] = d;
            __m512 vid = _mm512_set1_ps(id);
            __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vid));
            __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vid));
            int32_t s0 = _mm512_reduce_add_epi32(q0);
            int32_t s1 = _mm512_reduce_add_epi32(q1);
            int32_t s  = s0 + s1;
            y[i].bsum16_x4[sb * 2 + 0] = s0 << 2;
            y[i].bsum16_x4[sb * 2 + 1] = s1 << 2;
            y[i].bsum32[sb]  = (int16_t)s;
            y[i].bsum128[sb] = s << 7;
            y[i].bsum_d[sb]  = (float)s * d;
            _mm_store_si128((__m128i*)(y[i].qs + sb * 32),      _mm512_cvtsepi32_epi8(q0));
            _mm_store_si128((__m128i*)(y[i].qs + sb * 32 + 16), _mm512_cvtsepi32_epi8(q1));
        }

        // Pre-shuffle activation layouts ONCE per block -> ZERO shuffles inside all 1024-2048 weight rows!
        __m512i x0 = _mm512_load_si512((const __m512i*)(y[i].qs + 0));
        __m512i x1 = _mm512_load_si512((const __m512i*)(y[i].qs + 64));
        __m512i x2 = _mm512_load_si512((const __m512i*)(y[i].qs + 128));
        __m512i x3 = _mm512_load_si512((const __m512i*)(y[i].qs + 192));

        // IQ4_XS pre-shuffled: [h0_lo, h0_hi, h1_lo, h1_hi]
        _mm512_store_si512((__m512i*)(y[i].qs_iq4 + 0),   _mm512_shuffle_i32x4(x0, x1, _MM_SHUFFLE(2, 0, 2, 0)));
        _mm512_store_si512((__m512i*)(y[i].qs_iq4 + 64),  _mm512_shuffle_i32x4(x0, x1, _MM_SHUFFLE(3, 1, 3, 1)));
        _mm512_store_si512((__m512i*)(y[i].qs_iq4 + 128), _mm512_shuffle_i32x4(x2, x3, _MM_SHUFFLE(2, 0, 2, 0)));
        _mm512_store_si512((__m512i*)(y[i].qs_iq4 + 192), _mm512_shuffle_i32x4(x2, x3, _MM_SHUFFLE(3, 1, 3, 1)));

        // Q4_K pre-shuffled: [h0_lo, h0_hi, h1_lo, h1_hi]
        _mm512_store_si512((__m512i*)(y[i].qs_q4k + 0),   _mm512_shuffle_i64x2(x0, x1, _MM_SHUFFLE(1, 0, 1, 0)));
        _mm512_store_si512((__m512i*)(y[i].qs_q4k + 64),  _mm512_shuffle_i64x2(x0, x1, _MM_SHUFFLE(3, 2, 3, 2)));
        _mm512_store_si512((__m512i*)(y[i].qs_q4k + 128), _mm512_shuffle_i64x2(x2, x3, _MM_SHUFFLE(1, 0, 1, 0)));
        _mm512_store_si512((__m512i*)(y[i].qs_q4k + 192), _mm512_shuffle_i64x2(x2, x3, _MM_SHUFFLE(3, 2, 3, 2)));
    }
}

// ============================================================================
// Ultra-Fast Pre-Shuffled + Fused Dual-Row AVX-512 VNNI SOA Dot Products
// ============================================================================

float vec_dot_iq4_xs_soa_avx512(const uint8_t* qs, const MetaIQ4_XS* meta, const BlockQ8_32* x, int k) {
    const int nb = k / 256;
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i lut_u8 = _mm512_load_si512((const __m512i*)KVALUES_IQ4NL_U8_64);
    __m128 vsum = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (i + 1 < nb) {
            _mm_prefetch((const char*)(qs + (i + 1) * 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs + (i + 1) * 128 + 64), _MM_HINT_T0);
        }
        const float d_blk = fp16_to_fp32(meta[i].d);
        int32_t ls[8];
        decode_iq4_xs_scales(meta[i], ls);
        const uint8_t* q  = qs + i * 128;
        const int8_t*  xq = x[i].qs_iq4;

        // Half 0
        {
            __m512i packed = _mm512_loadu_si512((const __m512i*)q);
            __m512i w_lo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(packed, mask0f));
            __m512i w_hi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0f));
            __m512i x_lo = _mm512_load_si512((const __m512i*)(xq + 0));
            __m512i x_hi = _mm512_load_si512((const __m512i*)(xq + 64));
            __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_lo, x_lo);
            acc = _mm512_dpbusd_epi32(acc, w_hi, x_hi);

            __m128i dots = hsum_4x_lane32(acc);
            __m128i corr = _mm_sub_epi32(dots, _mm_loadu_si128((const __m128i*)(x[i].bsum128)));
            __m128i vls  = _mm_loadu_si128((const __m128i*)(ls));
            __m128  vd   = _mm_mul_ps(_mm_set1_ps(d_blk), _mm_loadu_ps(x[i].d));
            vsum = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(corr, vls)), vd, vsum);
        }
        // Half 1
        {
            __m512i packed = _mm512_loadu_si512((const __m512i*)(q + 64));
            __m512i w_lo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(packed, mask0f));
            __m512i w_hi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0f));
            __m512i x_lo = _mm512_load_si512((const __m512i*)(xq + 128));
            __m512i x_hi = _mm512_load_si512((const __m512i*)(xq + 192));
            __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_lo, x_lo);
            acc = _mm512_dpbusd_epi32(acc, w_hi, x_hi);

            __m128i dots = hsum_4x_lane32(acc);
            __m128i corr = _mm_sub_epi32(dots, _mm_loadu_si128((const __m128i*)(x[i].bsum128 + 4)));
            __m128i vls  = _mm_loadu_si128((const __m128i*)(ls + 4));
            __m128  vd   = _mm_mul_ps(_mm_set1_ps(d_blk), _mm_loadu_ps(x[i].d + 4));
            vsum = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(corr, vls)), vd, vsum);
        }
    }
    return hsum_m128_ps(vsum);
}

// FUSED DUAL-ROW IQ4_XS: Loads X ONCE for BOTH rows (Gate+Up OR 2 consecutive Down rows) -> 2x ILP & half X loads!
void vec_dot_iq4_xs_pair_avx512(const uint8_t* qs0, const MetaIQ4_XS* meta0,
                                const uint8_t* qs1, const MetaIQ4_XS* meta1,
                                const BlockQ8_32* x, int k, float& out0, float& out1) {
    const int nb = k / 256;
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i lut_u8 = _mm512_load_si512((const __m512i*)KVALUES_IQ4NL_U8_64);
    __m128 vsum0 = _mm_setzero_ps();
    __m128 vsum1 = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (i + 1 < nb) {
            _mm_prefetch((const char*)(qs0 + (i + 1) * 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs0 + (i + 1) * 128 + 64), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs1 + (i + 1) * 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs1 + (i + 1) * 128 + 64), _MM_HINT_T0);
        }
        const float d0 = fp16_to_fp32(meta0[i].d);
        const float d1 = fp16_to_fp32(meta1[i].d);
        int32_t ls0[8], ls1[8];
        decode_iq4_xs_scales(meta0[i], ls0);
        decode_iq4_xs_scales(meta1[i], ls1);

        const uint8_t* q0 = qs0 + i * 128;
        const uint8_t* q1 = qs1 + i * 128;
        const int8_t*  xq = x[i].qs_iq4;

        // Half 0 (shared X load!)
        {
            __m512i x_lo = _mm512_load_si512((const __m512i*)(xq + 0));
            __m512i x_hi = _mm512_load_si512((const __m512i*)(xq + 64));
            __m128i b128 = _mm_loadu_si128((const __m128i*)(x[i].bsum128));
            __m128  xd   = _mm_loadu_ps(x[i].d);

            __m512i p0 = _mm512_loadu_si512((const __m512i*)q0);
            __m512i p1 = _mm512_loadu_si512((const __m512i*)q1);

            __m512i w0_lo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(p0, mask0f));
            __m512i w1_lo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(p1, mask0f));
            __m512i w0_hi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f));
            __m512i w1_hi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f));

            __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_lo, x_lo);
            __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_lo, x_lo);
            a0 = _mm512_dpbusd_epi32(a0, w0_hi, x_hi);
            a1 = _mm512_dpbusd_epi32(a1, w1_hi, x_hi);

            __m128i c0 = _mm_sub_epi32(hsum_4x_lane32(a0), b128);
            __m128i c1 = _mm_sub_epi32(hsum_4x_lane32(a1), b128);
            vsum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c0, _mm_loadu_si128((const __m128i*)ls0))),
                                 _mm_mul_ps(_mm_set1_ps(d0), xd), vsum0);
            vsum1 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c1, _mm_loadu_si128((const __m128i*)ls1))),
                                 _mm_mul_ps(_mm_set1_ps(d1), xd), vsum1);
        }
        // Half 1 (shared X load!)
        {
            __m512i x_lo = _mm512_load_si512((const __m512i*)(xq + 128));
            __m512i x_hi = _mm512_load_si512((const __m512i*)(xq + 192));
            __m128i b128 = _mm_loadu_si128((const __m128i*)(x[i].bsum128 + 4));
            __m128  xd   = _mm_loadu_ps(x[i].d + 4);

            __m512i p0 = _mm512_loadu_si512((const __m512i*)(q0 + 64));
            __m512i p1 = _mm512_loadu_si512((const __m512i*)(q1 + 64));

            __m512i w0_lo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(p0, mask0f));
            __m512i w1_lo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(p1, mask0f));
            __m512i w0_hi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f));
            __m512i w1_hi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f));

            __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_lo, x_lo);
            __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_lo, x_lo);
            a0 = _mm512_dpbusd_epi32(a0, w0_hi, x_hi);
            a1 = _mm512_dpbusd_epi32(a1, w1_hi, x_hi);

            __m128i c0 = _mm_sub_epi32(hsum_4x_lane32(a0), b128);
            __m128i c1 = _mm_sub_epi32(hsum_4x_lane32(a1), b128);
            vsum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c0, _mm_loadu_si128((const __m128i*)(ls0 + 4)))),
                                 _mm_mul_ps(_mm_set1_ps(d0), xd), vsum0);
            vsum1 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c1, _mm_loadu_si128((const __m128i*)(ls1 + 4)))),
                                 _mm_mul_ps(_mm_set1_ps(d1), xd), vsum1);
        }
    }
    out0 = hsum_m128_ps(vsum0);
    out1 = hsum_m128_ps(vsum1);
}

float vec_dot_q4_k_soa_avx512(const uint8_t* qs, const MetaQ4_K* meta, const BlockQ8_32* x, int k) {
    const int nb = k / 256;
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 1 < nb) {
            _mm_prefetch((const char*)(qs + (i + 1) * 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs + (i + 1) * 128 + 64), _MM_HINT_T0);
        }
        const float d_blk    = fp16_to_fp32(meta[i].d);
        const float dmin_blk = fp16_to_fp32(meta[i].dmin);
        const uint8_t* sc_arr = meta[i].scales;
        const uint8_t* q  = qs + i * 128;
        const int8_t*  xq = x[i].qs_q4k;

        uint8_t sc[8], mn[8];
        for (int is = 0; is < 8; ++is) get_scale_min_k4(is, sc_arr, sc[is], mn[is]);

        float blk_pos = 0.0f, blk_min = 0.0f;
        for (int is = 0; is < 8; ++is) blk_min += (float)mn[is] * x[i].bsum_d[is];

        for (int half = 0; half < 2; ++half) {
            __m512i packed = _mm512_loadu_si512((const __m512i*)(q + half * 64));
            __m512i lo = _mm512_and_si512(packed, mask0f);
            __m512i hi = _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0f);

            __m512i x_lo = _mm512_load_si512((const __m512i*)(xq + half * 128 + 0));
            __m512i x_hi = _mm512_load_si512((const __m512i*)(xq + half * 128 + 64));

            __m512i acc_lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, x_lo);
            __m512i acc_hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), hi, x_hi);

            int32_t s0, s2, s1, s3;
            hsum_2x_half256(acc_lo, s0, s2);
            hsum_2x_half256(acc_hi, s1, s3);
            int base = half * 4;
            blk_pos += (float)((int32_t)sc[base + 0] * s0) * x[i].d[base + 0] +
                       (float)((int32_t)sc[base + 1] * s1) * x[i].d[base + 1] +
                       (float)((int32_t)sc[base + 2] * s2) * x[i].d[base + 2] +
                       (float)((int32_t)sc[base + 3] * s3) * x[i].d[base + 3];
        }
        sumf += d_blk * blk_pos - dmin_blk * blk_min;
    }
    return sumf;
}

// FUSED DUAL-ROW Q4_K: Loads X ONCE for BOTH rows (Down 2-row unroll & Gate+Up on Q4_K_M models!)
void vec_dot_q4_k_pair_avx512(const uint8_t* qs0, const MetaQ4_K* meta0,
                              const uint8_t* qs1, const MetaQ4_K* meta1,
                              const BlockQ8_32* x, int k, float& out0, float& out1) {
    const int nb = k / 256;
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    float sum0 = 0.0f, sum1 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 1 < nb) {
            _mm_prefetch((const char*)(qs0 + (i + 1) * 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs1 + (i + 1) * 128), _MM_HINT_T0);
        }
        const float d0 = fp16_to_fp32(meta0[i].d), dm0 = fp16_to_fp32(meta0[i].dmin);
        const float d1 = fp16_to_fp32(meta1[i].d), dm1 = fp16_to_fp32(meta1[i].dmin);
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        for (int is = 0; is < 8; ++is) {
            get_scale_min_k4(is, meta0[i].scales, sc0[is], mn0[is]);
            get_scale_min_k4(is, meta1[i].scales, sc1[is], mn1[is]);
        }
        float bmin0 = 0.0f, bmin1 = 0.0f;
        for (int is = 0; is < 8; ++is) {
            float bd = x[i].bsum_d[is];
            bmin0 += (float)mn0[is] * bd;
            bmin1 += (float)mn1[is] * bd;
        }

        const uint8_t* q0 = qs0 + i * 128;
        const uint8_t* q1 = qs1 + i * 128;
        const int8_t*  xq = x[i].qs_q4k;
        float bpos0 = 0.0f, bpos1 = 0.0f;

        for (int half = 0; half < 2; ++half) {
            __m512i x_lo = _mm512_load_si512((const __m512i*)(xq + half * 128 + 0));
            __m512i x_hi = _mm512_load_si512((const __m512i*)(xq + half * 128 + 64));

            __m512i p0 = _mm512_loadu_si512((const __m512i*)(q0 + half * 64));
            __m512i p1 = _mm512_loadu_si512((const __m512i*)(q1 + half * 64));

            __m512i a0_lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p0, mask0f), x_lo);
            __m512i a1_lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p1, mask0f), x_lo);
            __m512i a0_hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f), x_hi);
            __m512i a1_hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f), x_hi);

            int32_t s0_0, s0_2, s0_1, s0_3;
            int32_t s1_0, s1_2, s1_1, s1_3;
            hsum_2x_half256(a0_lo, s0_0, s0_2);
            hsum_2x_half256(a0_hi, s0_1, s0_3);
            hsum_2x_half256(a1_lo, s1_0, s1_2);
            hsum_2x_half256(a1_hi, s1_1, s1_3);

            int base = half * 4;
            float xd0 = x[i].d[base + 0], xd1 = x[i].d[base + 1], xd2 = x[i].d[base + 2], xd3 = x[i].d[base + 3];
            bpos0 += (float)((int32_t)sc0[base + 0] * s0_0) * xd0 + (float)((int32_t)sc0[base + 1] * s0_1) * xd1 +
                     (float)((int32_t)sc0[base + 2] * s0_2) * xd2 + (float)((int32_t)sc0[base + 3] * s0_3) * xd3;
            bpos1 += (float)((int32_t)sc1[base + 0] * s1_0) * xd0 + (float)((int32_t)sc1[base + 1] * s1_1) * xd1 +
                     (float)((int32_t)sc1[base + 2] * s1_2) * xd2 + (float)((int32_t)sc1[base + 3] * s1_3) * xd3;
        }
        sum0 += d0 * bpos0 - dm0 * bmin0;
        sum1 += d1 * bpos1 - dm1 * bmin1;
    }
    out0 = sum0;
    out1 = sum1;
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
    const int nb = k / 256;
    const __m512i mask03 = _mm512_set1_epi8(0x03);
    const __m512i v_four = _mm512_set1_epi8(0x04);
    const __m128i idx_d  = _mm_setr_epi32(0, 0, 1, 1);
    const __m128i idx_d2 = _mm_setr_epi32(2, 2, 3, 3);
    __m128 vsum0 = _mm_setzero_ps();
    __m128 vsum1 = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (i + 1 < nb) {
            _mm_prefetch((const char*)(qs0 + (i + 1) * 96), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs1 + (i + 1) * 96), _MM_HINT_T0);
        }
        __m512i x0 = _mm512_load_si512((const __m512i*)(x[i].qs +   0));
        __m512i x1 = _mm512_load_si512((const __m512i*)(x[i].qs +  64));
        __m512i x2 = _mm512_load_si512((const __m512i*)(x[i].qs + 128));
        __m512i x3 = _mm512_load_si512((const __m512i*)(x[i].qs + 192));

        __m128i bs0 = _mm_loadu_si128((const __m128i*)(x[i].bsum16_x4 +  0));
        __m128i bs1 = _mm_loadu_si128((const __m128i*)(x[i].bsum16_x4 +  4));
        __m128i bs2 = _mm_loadu_si128((const __m128i*)(x[i].bsum16_x4 +  8));
        __m128i bs3 = _mm_loadu_si128((const __m128i*)(x[i].bsum16_x4 + 12));

        __m128 xd_lo = _mm_loadu_ps(x[i].d + 0);
        __m128 xd_hi = _mm_loadu_ps(x[i].d + 4);
        __m128 xd0   = _mm_permutevar_ps(xd_lo, idx_d);
        __m128 xd1   = _mm_permutevar_ps(xd_lo, idx_d2);
        __m128 xd2   = _mm_permutevar_ps(xd_hi, idx_d);
        __m128 xd3   = _mm_permutevar_ps(xd_hi, idx_d2);

        // Row 0
        {
            const uint8_t* q_ptr = qs0 + i * 96;
            uint64_t km[4];
            std::memcpy(km, q_ptr + 64, 32);
            __m512i raw64 = _mm512_loadu_si512((const __m512i*)q_ptr);
            __m512i q0 = _mm512_and_si512(raw64, mask03);
            __m512i q1 = _mm512_and_si512(_mm512_srli_epi16(raw64, 2), mask03);
            __m512i q2 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), mask03);
            __m512i q3 = _mm512_and_si512(_mm512_srli_epi16(raw64, 6), mask03);

            __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_mask_add_epi8(q0, (__mmask64)km[0], q0, v_four), x0);
            __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_mask_add_epi8(q1, (__mmask64)km[1], q1, v_four), x1);
            __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_mask_add_epi8(q2, (__mmask64)km[2], q2, v_four), x2);
            __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_mask_add_epi8(q3, (__mmask64)km[3], q3, v_four), x3);

            __m128i sc_all = _mm_loadu_si128((const __m128i*)meta0[i].scales);
            __m128 vd = _mm_set1_ps(meta0[i].d);
            vsum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(_mm_sub_epi32(hsum_4x_lane32(p0), bs0), _mm_cvtepi8_epi32(sc_all))),                     _mm_mul_ps(vd, xd0), vsum0);
            vsum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(_mm_sub_epi32(hsum_4x_lane32(p1), bs1), _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 4)))),  _mm_mul_ps(vd, xd1), vsum0);
            vsum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(_mm_sub_epi32(hsum_4x_lane32(p2), bs2), _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 8)))),  _mm_mul_ps(vd, xd2), vsum0);
            vsum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(_mm_sub_epi32(hsum_4x_lane32(p3), bs3), _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 12)))), _mm_mul_ps(vd, xd3), vsum0);
        }

        // Row 1
        {
            const uint8_t* q_ptr = qs1 + i * 96;
            uint64_t km[4];
            std::memcpy(km, q_ptr + 64, 32);
            __m512i raw64 = _mm512_loadu_si512((const __m512i*)q_ptr);
            __m512i q0 = _mm512_and_si512(raw64, mask03);
            __m512i q1 = _mm512_and_si512(_mm512_srli_epi16(raw64, 2), mask03);
            __m512i q2 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), mask03);
            __m512i q3 = _mm512_and_si512(_mm512_srli_epi16(raw64, 6), mask03);

            __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_mask_add_epi8(q0, (__mmask64)km[0], q0, v_four), x0);
            __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_mask_add_epi8(q1, (__mmask64)km[1], q1, v_four), x1);
            __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_mask_add_epi8(q2, (__mmask64)km[2], q2, v_four), x2);
            __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_mask_add_epi8(q3, (__mmask64)km[3], q3, v_four), x3);

            __m128i sc_all = _mm_loadu_si128((const __m128i*)meta1[i].scales);
            __m128 vd = _mm_set1_ps(meta1[i].d);
            vsum1 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(_mm_sub_epi32(hsum_4x_lane32(p0), bs0), _mm_cvtepi8_epi32(sc_all))),                     _mm_mul_ps(vd, xd0), vsum1);
            vsum1 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(_mm_sub_epi32(hsum_4x_lane32(p1), bs1), _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 4)))),  _mm_mul_ps(vd, xd1), vsum1);
            vsum1 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(_mm_sub_epi32(hsum_4x_lane32(p2), bs2), _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 8)))),  _mm_mul_ps(vd, xd2), vsum1);
            vsum1 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(_mm_sub_epi32(hsum_4x_lane32(p3), bs3), _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 12)))), _mm_mul_ps(vd, xd3), vsum1);
        }
    }
    out0 = hsum_m128_ps(vsum0);
    out1 = hsum_m128_ps(vsum1);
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

namespace {
static inline void vec_dot_soa_ntok(DType dt, const uint8_t* qs, const uint8_t* meta,
                                    const BlockQ8_32* const* xs, int n_t, int k, float* out);
}

void CpuMoePool::exec_gate_up_shard(int tid) {
    const int blks_per_job = n_ff_exp_ / 256;
    const bool fuse_q8 = ((n_ff_exp_ & 255) == 0) && (cur_n_jobs_ * blks_per_job >= n_threads_);
    const size_t nb_gu = n_embd_ / 256;

    if (fuse_q8) {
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

            if (job.n_tokens == 1) {
                const BlockQ8_32* xp = x_q8_[job.token_idx[0]];
                float* ib = inter_buf_.data() + ((size_t)j * MAX_M + 0) * n_ff_exp_ + r0;
                for (int r = 0; r < 256; ++r) {
                    const uint8_t* g_qs   = job.expert_blob + L.gu_qs_off   + (size_t)(2 * (r0 + r)) * qs_row;
                    const uint8_t* g_meta = job.expert_blob + L.gu_meta_off + (size_t)(2 * (r0 + r)) * meta_row;
                    if (r + 1 < 256) {
                        _mm_prefetch((const char*)(g_qs + 2 * qs_row), _MM_HINT_T0);
                        _mm_prefetch((const char*)(g_qs + 3 * qs_row), _MM_HINT_T0);
                    }
                    float g, u;
                    vec_dot_soa_pair(L.gu_dtype, g_qs, g_meta, g_qs + qs_row, g_meta + meta_row, xp, n_embd_, g, u);
                    ib[r] = silu_f32(g) * u;
                }
                quantize_row_q8_32(ib, inter_q8_.data() + ((size_t)j * MAX_M + 0) * blks_per_job + sb, 256);
            } else {
                for (int t0 = 0; t0 < job.n_tokens; t0 += 4) {
                    int nt = std::min(4, job.n_tokens - t0);
                    const BlockQ8_32* xptrs[4];
                    for (int t = 0; t < nt; ++t) xptrs[t] = x_q8_[job.token_idx[t0 + t]];
                    for (int r = 0; r < 256; ++r) {
                        const uint8_t* g_qs   = job.expert_blob + L.gu_qs_off   + (size_t)(2 * (r0 + r)) * qs_row;
                        const uint8_t* g_meta = job.expert_blob + L.gu_meta_off + (size_t)(2 * (r0 + r)) * meta_row;
                        if (r + 1 < 256) {
                            _mm_prefetch((const char*)(g_qs + 2 * qs_row), _MM_HINT_T0);
                            _mm_prefetch((const char*)(g_qs + 3 * qs_row), _MM_HINT_T0);
                        }
                        float gv[4], uv[4];
                        vec_dot_soa_ntok(L.gu_dtype, g_qs, g_meta, xptrs, nt, n_embd_, gv);
                        vec_dot_soa_ntok(L.gu_dtype, g_qs + qs_row, g_meta + meta_row, xptrs, nt, n_embd_, uv);
                        for (int t = 0; t < nt; ++t) {
                            inter_buf_[((size_t)j * MAX_M + (t0 + t)) * n_ff_exp_ + r0 + r] = silu_f32(gv[t]) * uv[t];
                        }
                    }
                    for (int t = 0; t < nt; ++t) {
                        const float* ib = inter_buf_.data() + ((size_t)j * MAX_M + (t0 + t)) * n_ff_exp_ + r0;
                        quantize_row_q8_32(ib, inter_q8_.data() + ((size_t)j * MAX_M + (t0 + t)) * blks_per_job + sb, 256);
                    }
                }
            }
        }
        return;
    }

    const int total_rows = cur_n_jobs_ * n_ff_exp_;
    const int r_begin = (total_rows * tid) / n_threads_;
    const int r_end   = (total_rows * (tid + 1)) / n_threads_;

    for (int idx = r_begin; idx < r_end; ++idx) {
        int j = idx / n_ff_exp_;
        int r = idx % n_ff_exp_;
        const auto& job = cur_jobs_[j];
        const auto& L   = *job.layout;

        const size_t qs_row   = nb_gu * soa_qs_bytes_per_block(L.gu_dtype);
        const size_t meta_row = nb_gu * soa_meta_bytes_per_block(L.gu_dtype);
        const uint8_t* g_qs   = job.expert_blob + L.gu_qs_off   + (size_t)(2 * r)     * qs_row;
        const uint8_t* g_meta = job.expert_blob + L.gu_meta_off + (size_t)(2 * r)     * meta_row;
        const uint8_t* u_qs   = g_qs   + qs_row;
        const uint8_t* u_meta = g_meta + meta_row;

        if (r + 1 < n_ff_exp_) {
            _mm_prefetch((const char*)(g_qs + 2 * qs_row), _MM_HINT_T0);
            _mm_prefetch((const char*)(u_qs + 2 * qs_row), _MM_HINT_T0);
        }

        if (job.n_tokens == 1) {
            float g, u;
            vec_dot_soa_pair(L.gu_dtype, g_qs, g_meta, u_qs, u_meta, x_q8_[job.token_idx[0]], n_embd_, g, u);
            inter_buf_[((size_t)j * MAX_M + 0) * n_ff_exp_ + r] = silu_f32(g) * u;
        } else {
            for (int t0 = 0; t0 < job.n_tokens; t0 += 4) {
                int nt = std::min(4, job.n_tokens - t0);
                const BlockQ8_32* xptrs[4];
                for (int t = 0; t < nt; ++t) xptrs[t] = x_q8_[job.token_idx[t0 + t]];
                float gv[4], uv[4];
                vec_dot_soa_ntok(L.gu_dtype, g_qs, g_meta, xptrs, nt, n_embd_, gv);
                vec_dot_soa_ntok(L.gu_dtype, u_qs, u_meta, xptrs, nt, n_embd_, uv);
                for (int t = 0; t < nt; ++t) {
                    inter_buf_[((size_t)j * MAX_M + (t0 + t)) * n_ff_exp_ + r] = silu_f32(gv[t]) * uv[t];
                }
            }
        }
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

        if (job.n_tokens == 1) {
            int tok = job.token_idx[0];
            float wt = job.weight[0];
            const BlockQ8_32* iq8 = inter_q8_.data() + ((size_t)j * MAX_M + 0) * nb_d;
            int r = r_begin;
            for (; r + 1 < r_end; r += 2) {
                const uint8_t* qs0   = d_qs_base   + (size_t)r * qs_row;
                const uint8_t* meta0 = d_meta_base + (size_t)r * meta_row;
                const uint8_t* qs1   = qs0   + qs_row;
                const uint8_t* meta1 = meta0 + meta_row;
                if (r + 3 < r_end) {
                    _mm_prefetch((const char*)(qs0 + 2 * qs_row), _MM_HINT_T0);
                    _mm_prefetch((const char*)(qs1 + 2 * qs_row), _MM_HINT_T0);
                }
                float v0, v1;
                vec_dot_soa_pair(L.d_dtype, qs0, meta0, qs1, meta1, iq8, n_ff_exp_, v0, v1);
                cur_y_out_[(size_t)tok * n_embd_ + r + 0] += v0 * wt;
                cur_y_out_[(size_t)tok * n_embd_ + r + 1] += v1 * wt;
            }
            for (; r < r_end; ++r) {
                float val = vec_dot_soa(L.d_dtype, d_qs_base + (size_t)r * qs_row,
                                        d_meta_base + (size_t)r * meta_row, iq8, n_ff_exp_);
                cur_y_out_[(size_t)tok * n_embd_ + r] += val * wt;
            }
        } else {
            for (int t0 = 0; t0 < job.n_tokens; t0 += 4) {
                int nt = std::min(4, job.n_tokens - t0);
                const BlockQ8_32* iqptrs[4];
                for (int t = 0; t < nt; ++t) iqptrs[t] = inter_q8_.data() + ((size_t)j * MAX_M + (t0 + t)) * nb_d;
                for (int r = r_begin; r < r_end; ++r) {
                    const uint8_t* qs0   = d_qs_base   + (size_t)r * qs_row;
                    const uint8_t* meta0 = d_meta_base + (size_t)r * meta_row;
                    if (r + 1 < r_end) _mm_prefetch((const char*)(qs0 + qs_row), _MM_HINT_T0);
                    float vals[4];
                    vec_dot_soa_ntok(L.d_dtype, qs0, meta0, iqptrs, nt, n_ff_exp_, vals);
                    for (int t = 0; t < nt; ++t) {
                        cur_y_out_[(size_t)job.token_idx[t0 + t] * n_embd_ + r] += vals[t] * job.weight[t0 + t];
                    }
                }
            }
        }

        // Optional per-expert 3D LoRA down-projection (AVX-512 FP16C vectorized!)
        if (job.lora_a && job.lora_b && job.lora_r > 0 && job.lora_r <= 64 && job.lora_scale != 0.0f) {
            for (int ti = 0; ti < job.n_tokens; ++ti) {
                const float* ib = inter_buf_.data() + ((size_t)j * MAX_M + ti) * n_ff_exp_;
                float* ydst = cur_y_out_ + (size_t)job.token_idx[ti] * n_embd_;
                apply_lora_down_avx512(job.lora_a, job.lora_b, job.lora_dt, job.lora_r,
                                       job.weight[ti] * job.lora_scale, ib, n_ff_exp_, ydst, r_begin, r_end);
            }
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

        if (n_tok == 1) {
            const BlockQ8_32* xp = x_q8_[job.token_idx[0]];
            for (int r = 0; r < n_ff_exp_; ++r) {
                const uint8_t* g_qs   = gu_qs_base   + (size_t)(2 * r) * gu_qs_row;
                const uint8_t* g_meta = gu_meta_base + (size_t)(2 * r) * gu_meta_row;
                if (r + 1 < n_ff_exp_) {
                    _mm_prefetch((const char*)(g_qs + 2 * gu_qs_row), _MM_HINT_T0);
                    _mm_prefetch((const char*)(g_qs + 3 * gu_qs_row), _MM_HINT_T0);
                }
                float g, u;
                vec_dot_soa_pair(L.gu_dtype, g_qs, g_meta, g_qs + gu_qs_row, g_meta + gu_meta_row, xp, n_embd_, g, u);
                inter_loc[r] = silu_f32(g) * u;
            }
        } else {
            for (int t0 = 0; t0 < n_tok; t0 += 4) {
                int nt = std::min(4, n_tok - t0);
                const BlockQ8_32* xptrs[4];
                for (int t = 0; t < nt; ++t) xptrs[t] = x_q8_[job.token_idx[t0 + t]];
                for (int r = 0; r < n_ff_exp_; ++r) {
                    const uint8_t* g_qs   = gu_qs_base   + (size_t)(2 * r) * gu_qs_row;
                    const uint8_t* g_meta = gu_meta_base + (size_t)(2 * r) * gu_meta_row;
                    if (r + 1 < n_ff_exp_) {
                        _mm_prefetch((const char*)(g_qs + 2 * gu_qs_row), _MM_HINT_T0);
                        _mm_prefetch((const char*)(g_qs + 3 * gu_qs_row), _MM_HINT_T0);
                    }
                    float gv[4], uv[4];
                    vec_dot_soa_ntok(L.gu_dtype, g_qs, g_meta, xptrs, nt, n_embd_, gv);
                    vec_dot_soa_ntok(L.gu_dtype, g_qs + gu_qs_row, g_meta + gu_meta_row, xptrs, nt, n_embd_, uv);
                    for (int t = 0; t < nt; ++t) {
                        inter_loc[(size_t)(t0 + t) * n_ff_exp_ + r] = silu_f32(gv[t]) * uv[t];
                    }
                }
            }
        }

        // 2. Quantize L1-hot intermediates
        for (int ti = 0; ti < n_tok; ++ti) {
            quantize_row_q8_32(inter_loc + (size_t)ti * n_ff_exp_, iq8_loc + (size_t)ti * nb_d, n_ff_exp_);
        }

        // 3. Down + weighted accumulate into thread-local my_y
        const size_t d_qs_row   = nb_d * soa_qs_bytes_per_block(L.d_dtype);
        const size_t d_meta_row = nb_d * soa_meta_bytes_per_block(L.d_dtype);
        const uint8_t* d_qs_base   = job.expert_blob + L.d_qs_off;
        const uint8_t* d_meta_base = job.expert_blob + L.d_meta_off;

        if (n_tok == 1) {
            float* ydst = my_y + (size_t)job.token_idx[0] * n_embd_;
            float wt = job.weight[0];
            int r = 0;
            for (; r + 1 < n_embd_; r += 2) {
                const uint8_t* qs0   = d_qs_base   + (size_t)r * d_qs_row;
                const uint8_t* meta0 = d_meta_base + (size_t)r * d_meta_row;
                if (r + 3 < n_embd_) {
                    _mm_prefetch((const char*)(qs0 + 2 * d_qs_row), _MM_HINT_T0);
                    _mm_prefetch((const char*)(qs0 + 3 * d_qs_row), _MM_HINT_T0);
                }
                float v0, v1;
                vec_dot_soa_pair(L.d_dtype, qs0, meta0, qs0 + d_qs_row, meta0 + d_meta_row, iq8_loc, n_ff_exp_, v0, v1);
                ydst[r + 0] += v0 * wt;
                ydst[r + 1] += v1 * wt;
            }
            for (; r < n_embd_; ++r) {
                ydst[r] += vec_dot_soa(L.d_dtype, d_qs_base + (size_t)r * d_qs_row,
                                       d_meta_base + (size_t)r * d_meta_row, iq8_loc, n_ff_exp_) * wt;
            }
        } else {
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
                for (int r = 0; r < n_embd_; ++r) {
                    const uint8_t* qs0   = d_qs_base   + (size_t)r * d_qs_row;
                    const uint8_t* meta0 = d_meta_base + (size_t)r * d_meta_row;
                    if (r + 1 < n_embd_) _mm_prefetch((const char*)(qs0 + d_qs_row), _MM_HINT_T0);
                    float vals[4];
                    vec_dot_soa_ntok(L.d_dtype, qs0, meta0, iqptrs, nt, n_ff_exp_, vals);
                    for (int t = 0; t < nt; ++t) yptrs[t][r] += vals[t] * wts[t];
                }
            }
        }

        if (job.lora_a && job.lora_b && job.lora_r > 0 && job.lora_r <= 64 && job.lora_scale != 0.0f) {
            for (int ti = 0; ti < n_tok; ++ti) {
                float* ydst = my_y + (size_t)job.token_idx[ti] * n_embd_;
                apply_lora_down_avx512(job.lora_a, job.lora_b, job.lora_dt, job.lora_r,
                                       job.weight[ti] * job.lora_scale,
                                       inter_loc + (size_t)ti * n_ff_exp_, n_ff_exp_, ydst, 0, n_embd_);
            }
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

    for (int m = 0; m < M; ++m) {
        quantize_row_q8_32(x_in + (size_t)m * n_embd_, x_q8_[m], n_embd_);
    }

    cur_jobs_   = jobs;
    cur_n_jobs_ = n_jobs;
    cur_M_      = M;
    cur_y_out_  = y_out;

    // Single-barrier L1-fused per-expert path when >= 2 experts/thread exist
    if (n_jobs >= 2 * n_threads_ && n_ff_exp_ <= 512) {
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

    dispatch_phase(1);

    const int blks_per_job = n_ff_exp_ / 256;
    const bool fused_q8 = ((n_ff_exp_ & 255) == 0) && (n_jobs * blks_per_job >= n_threads_);
    if (!fused_q8) {
        const size_t nb_d = (size_t)blks_per_job;
        for (int j = 0; j < n_jobs; ++j) {
            for (int ti = 0; ti < jobs[j].n_tokens; ++ti) {
                const float* ib = inter_buf_.data() + ((size_t)j * MAX_M + ti) * n_ff_exp_;
                BlockQ8_32* iq8 = inter_q8_.data()  + ((size_t)j * MAX_M + ti) * nb_d;
                quantize_row_q8_32(ib, iq8, n_ff_exp_);
            }
        }
    }

    dispatch_phase(2);
}

// ============================================================================
// M3 4-Token Register-Tiled AVX-512 VNNI Prefill Kernels (4x weight reuse in DDR5!)
// ============================================================================
namespace {

static inline void vec_dot_iq4_xs_ntok_avx512(
    const uint8_t* qs, const MetaIQ4_XS* meta,
    const BlockQ8_32* const* xs, int n_t, int k, float* out) {
    const int nb = k / 256;
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i lut_u8 = _mm512_load_si512((const __m512i*)KVALUES_IQ4NL_U8_64);
    __m128 vsum[5] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};

    for (int i = 0; i < nb; ++i) {
        if (i + 1 < nb) {
            _mm_prefetch((const char*)(qs + (i + 1) * 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs + (i + 1) * 128 + 64), _MM_HINT_T0);
        }
        const float d_blk = fp16_to_fp32(meta[i].d);
        int32_t ls[8];
        decode_iq4_xs_scales(meta[i], ls);
        const __m128i vls0 = _mm_loadu_si128((const __m128i*)(ls));
        const __m128i vls1 = _mm_loadu_si128((const __m128i*)(ls + 4));
        const __m128  vd_blk = _mm_set1_ps(d_blk);
        const uint8_t* q = qs + i * 128;

        // Half 0: unpack weights ONCE for all n_t tokens!
        {
            __m512i packed = _mm512_loadu_si512((const __m512i*)q);
            __m512i w_lo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(packed, mask0f));
            __m512i w_hi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0f));
            for (int t = 0; t < n_t; ++t) {
                const BlockQ8_32& xb = xs[t][i];
                __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_lo, _mm512_load_si512((const __m512i*)(xb.qs_iq4 + 0)));
                acc = _mm512_dpbusd_epi32(acc, w_hi, _mm512_load_si512((const __m512i*)(xb.qs_iq4 + 64)));
                __m128i corr = _mm_sub_epi32(hsum_4x_lane32(acc), _mm_loadu_si128((const __m128i*)(xb.bsum128)));
                vsum[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(corr, vls0)),
                                       _mm_mul_ps(vd_blk, _mm_loadu_ps(xb.d)), vsum[t]);
            }
        }
        // Half 1: unpack weights ONCE for all n_t tokens!
        {
            __m512i packed = _mm512_loadu_si512((const __m512i*)(q + 64));
            __m512i w_lo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(packed, mask0f));
            __m512i w_hi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0f));
            for (int t = 0; t < n_t; ++t) {
                const BlockQ8_32& xb = xs[t][i];
                __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_lo, _mm512_load_si512((const __m512i*)(xb.qs_iq4 + 128)));
                acc = _mm512_dpbusd_epi32(acc, w_hi, _mm512_load_si512((const __m512i*)(xb.qs_iq4 + 192)));
                __m128i corr = _mm_sub_epi32(hsum_4x_lane32(acc), _mm_loadu_si128((const __m128i*)(xb.bsum128 + 4)));
                vsum[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(corr, vls1)),
                                       _mm_mul_ps(vd_blk, _mm_loadu_ps(xb.d + 4)), vsum[t]);
            }
        }
    }
    for (int t = 0; t < n_t; ++t) out[t] = hsum_m128_ps(vsum[t]);
}

static inline void vec_dot_q4_k_ntok_avx512(
    const uint8_t* qs, const MetaQ4_K* meta,
    const BlockQ8_32* const* xs, int n_t, int k, float* out) {
    const int nb = k / 256;
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    float sumf[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = 0; i < nb; ++i) {
        if (i + 1 < nb) {
            _mm_prefetch((const char*)(qs + (i + 1) * 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs + (i + 1) * 128 + 64), _MM_HINT_T0);
        }
        const float d_blk    = fp16_to_fp32(meta[i].d);
        const float dmin_blk = fp16_to_fp32(meta[i].dmin);
        uint8_t sc[8], mn[8];
        for (int is = 0; is < 8; ++is) get_scale_min_k4(is, meta[i].scales, sc[is], mn[is]);

        float blk_pos[5] = {0, 0, 0, 0, 0};
        float blk_min[5] = {0, 0, 0, 0, 0};
        for (int t = 0; t < n_t; ++t) {
            const float* bd = xs[t][i].bsum_d;
            float bm = 0.0f;
            for (int is = 0; is < 8; ++is) bm += (float)mn[is] * bd[is];
            blk_min[t] = bm;
        }

        const uint8_t* q = qs + i * 128;
        for (int half = 0; half < 2; ++half) {
            __m512i packed = _mm512_loadu_si512((const __m512i*)(q + half * 64));
            __m512i lo = _mm512_and_si512(packed, mask0f);
            __m512i hi = _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0f);
            int base = half * 4;
            for (int t = 0; t < n_t; ++t) {
                const BlockQ8_32& xb = xs[t][i];
                __m512i acc_lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, _mm512_load_si512((const __m512i*)(xb.qs_q4k + half * 128 + 0)));
                __m512i acc_hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), hi, _mm512_load_si512((const __m512i*)(xb.qs_q4k + half * 128 + 64)));
                int32_t d0, d1, d2, d3;
                hsum_2x_half256(acc_lo, d0, d2);
                hsum_2x_half256(acc_hi, d1, d3);
                blk_pos[t] += (float)sc[base + 0] * xb.d[base + 0] * (float)d0
                            + (float)sc[base + 1] * xb.d[base + 1] * (float)d1
                            + (float)sc[base + 2] * xb.d[base + 2] * (float)d2
                            + (float)sc[base + 3] * xb.d[base + 3] * (float)d3;
            }
        }
        for (int t = 0; t < n_t; ++t) sumf[t] += d_blk * blk_pos[t] - dmin_blk * blk_min[t];
    }
    for (int t = 0; t < n_t; ++t) out[t] = sumf[t];
}

static inline void vec_dot_q3_k_ntok_avx512(
    const uint8_t* qs, const MetaQ3_K* meta,
    const BlockQ8_32* const* xs, int n_t, int k, float* out) {
    const int nb = k / 256;
    const __m512i mask03 = _mm512_set1_epi8(0x03);
    const __m512i v_four = _mm512_set1_epi8(0x04);
    const __m128i idx_d  = _mm_setr_epi32(0, 0, 1, 1);
    const __m128i idx_d2 = _mm_setr_epi32(2, 2, 3, 3);
    __m128 vsum[5] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};

    for (int i = 0; i < nb; ++i) {
        if (i + 1 < nb) {
            _mm_prefetch((const char*)(qs + (i + 1) * 96), _MM_HINT_T0);
            _mm_prefetch((const char*)(qs + (i + 1) * 96 + 64), _MM_HINT_T0);
        }
        // Unpack 256 3-bit weights ONCE across all n_t tokens!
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

        __m128i sc_all = _mm_loadu_si128((const __m128i*)meta[i].scales);
        __m128i sc0 = _mm_cvtepi8_epi32(sc_all);
        __m128i sc1 = _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 4));
        __m128i sc2 = _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 8));
        __m128i sc3 = _mm_cvtepi8_epi32(_mm_srli_si128(sc_all, 12));
        __m128 vd_blk = _mm_set1_ps(meta[i].d);

        for (int t = 0; t < n_t; ++t) {
            const BlockQ8_32& xb = xs[t][i];
            __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, _mm512_load_si512((const __m512i*)(xb.qs +   0)));
            __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, _mm512_load_si512((const __m512i*)(xb.qs +  64)));
            __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w2, _mm512_load_si512((const __m512i*)(xb.qs + 128)));
            __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w3, _mm512_load_si512((const __m512i*)(xb.qs + 192)));

            __m128i c0 = _mm_sub_epi32(hsum_4x_lane32(p0), _mm_loadu_si128((const __m128i*)(xb.bsum16_x4 +  0)));
            __m128i c1 = _mm_sub_epi32(hsum_4x_lane32(p1), _mm_loadu_si128((const __m128i*)(xb.bsum16_x4 +  4)));
            __m128i c2 = _mm_sub_epi32(hsum_4x_lane32(p2), _mm_loadu_si128((const __m128i*)(xb.bsum16_x4 +  8)));
            __m128i c3 = _mm_sub_epi32(hsum_4x_lane32(p3), _mm_loadu_si128((const __m128i*)(xb.bsum16_x4 + 12)));

            __m128 xd_lo = _mm_loadu_ps(xb.d + 0);
            __m128 xd_hi = _mm_loadu_ps(xb.d + 4);
            vsum[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c0, sc0)), _mm_mul_ps(vd_blk, _mm_permutevar_ps(xd_lo, idx_d)),  vsum[t]);
            vsum[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c1, sc1)), _mm_mul_ps(vd_blk, _mm_permutevar_ps(xd_lo, idx_d2)), vsum[t]);
            vsum[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c2, sc2)), _mm_mul_ps(vd_blk, _mm_permutevar_ps(xd_hi, idx_d)),  vsum[t]);
            vsum[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(c3, sc3)), _mm_mul_ps(vd_blk, _mm_permutevar_ps(xd_hi, idx_d2)), vsum[t]);
        }
    }
    for (int t = 0; t < n_t; ++t) out[t] = hsum_m128_ps(vsum[t]);
}

static inline void vec_dot_soa_ntok(
    DType dt, const uint8_t* qs, const uint8_t* meta,
    const BlockQ8_32* const* xs, int n_t, int k, float* out) {
    if (dt == DType::Q3_K) {
        vec_dot_q3_k_ntok_avx512(qs, reinterpret_cast<const MetaQ3_K*>(meta), xs, n_t, k, out);
    } else if (dt == DType::IQ4_XS) {
        vec_dot_iq4_xs_ntok_avx512(qs, reinterpret_cast<const MetaIQ4_XS*>(meta), xs, n_t, k, out);
    } else if (dt == DType::Q4_K) {
        vec_dot_q4_k_ntok_avx512(qs, reinterpret_cast<const MetaQ4_K*>(meta), xs, n_t, k, out);
    } else {
        for (int t = 0; t < n_t; ++t) {
            out[t] = vec_dot_q5_k_soa_avx512(qs, reinterpret_cast<const MetaQ5_K*>(meta), xs[t], k);
        }
    }
}

} // namespace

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

        // 1. Gate + Up + SwiGLU (tile 4 tokens at a time -> loads every expert row ONCE per 4 tokens!)
        const size_t gu_qs_row   = nb_gu * soa_qs_bytes_per_block(L.gu_dtype);
        const size_t gu_meta_row = nb_gu * soa_meta_bytes_per_block(L.gu_dtype);
        const uint8_t* gu_qs_base   = job.expert_blob + L.gu_qs_off;
        const uint8_t* gu_meta_base = job.expert_blob + L.gu_meta_off;

        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            int n_t = std::min(4, n_tok - t0);
            const BlockQ8_32* xptrs[4];
            for (int t = 0; t < n_t; ++t) xptrs[t] = batch_x_q8_.data() + (size_t)job.token_ids[t0 + t] * nb_gu;

            for (int r = 0; r < n_ff_exp_; ++r) {
                const uint8_t* g_qs   = gu_qs_base   + (size_t)(2 * r) * gu_qs_row;
                const uint8_t* g_meta = gu_meta_base + (size_t)(2 * r) * gu_meta_row;
                const uint8_t* u_qs   = g_qs   + gu_qs_row;
                const uint8_t* u_meta = g_meta + gu_meta_row;
                if (r + 1 < n_ff_exp_) {
                    _mm_prefetch((const char*)(g_qs + 2 * gu_qs_row), _MM_HINT_T0);
                    _mm_prefetch((const char*)(u_qs + 2 * gu_qs_row), _MM_HINT_T0);
                }
                float gv[4], uv[4];
                if (n_t == 1) {
                    vec_dot_soa_pair(L.gu_dtype, g_qs, g_meta, u_qs, u_meta, xptrs[0], n_embd_, gv[0], uv[0]);
                } else {
                    vec_dot_soa_ntok(L.gu_dtype, g_qs, g_meta, xptrs, n_t, n_embd_, gv);
                    vec_dot_soa_ntok(L.gu_dtype, u_qs, u_meta, xptrs, n_t, n_embd_, uv);
                }
                for (int t = 0; t < n_t; ++t) {
                    my_inter[(size_t)(t0 + t) * n_ff_exp_ + r] = silu_f32(gv[t]) * uv[t];
                }
            }
        }

        // 2. Quantize intermediates into private L2-resident my_iq8
        for (int ti = 0; ti < n_tok; ++ti) {
            quantize_row_q8_32(my_inter + (size_t)ti * n_ff_exp_, my_iq8 + (size_t)ti * nb_d, n_ff_exp_);
        }

        // 3. Down + Weighted Accumulate into thread-local my_y (zero cross-core contention!)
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

            if (n_t == 1) {
                int r = 0;
                for (; r + 1 < n_embd_; r += 2) {
                    const uint8_t* qs0   = d_qs_base   + (size_t)r * d_qs_row;
                    const uint8_t* meta0 = d_meta_base + (size_t)r * d_meta_row;
                    float v0, v1;
                    vec_dot_soa_pair(L.d_dtype, qs0, meta0, qs0 + d_qs_row, meta0 + d_meta_row, iqptrs[0], n_ff_exp_, v0, v1);
                    yptrs[0][r + 0] += wts[0] * v0;
                    yptrs[0][r + 1] += wts[0] * v1;
                }
                for (; r < n_embd_; ++r) {
                    float v = vec_dot_soa(L.d_dtype, d_qs_base + (size_t)r * d_qs_row,
                                          d_meta_base + (size_t)r * d_meta_row, iqptrs[0], n_ff_exp_);
                    yptrs[0][r] += wts[0] * v;
                }
            } else {
                for (int r = 0; r < n_embd_; ++r) {
                    const uint8_t* qs0   = d_qs_base   + (size_t)r * d_qs_row;
                    const uint8_t* meta0 = d_meta_base + (size_t)r * d_meta_row;
                    if (r + 1 < n_embd_) _mm_prefetch((const char*)(qs0 + d_qs_row), _MM_HINT_T0);
                    float vals[4];
                    vec_dot_soa_ntok(L.d_dtype, qs0, meta0, iqptrs, n_t, n_ff_exp_, vals);
                    for (int t = 0; t < n_t; ++t) yptrs[t][r] += wts[t] * vals[t];
                }
            }
        }

        if (job.lora_a && job.lora_b && job.lora_r > 0 && job.lora_r <= 64 && job.lora_scale != 0.0f) {
            for (int ti = 0; ti < n_tok; ++ti) {
                const float* ib = my_inter + (size_t)ti * n_ff_exp_;
                float* ydst = my_y + (size_t)job.token_ids[ti] * n_embd_;
                apply_lora_down_avx512(job.lora_a, job.lora_b, job.lora_dt, job.lora_r,
                                       job.weights[ti] * job.lora_scale, ib, n_ff_exp_, ydst, 0, n_embd_);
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
