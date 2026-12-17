#include "q4e/dflash2.hpp"
#include "q4e/ggml_quants.hpp"
#include "q4e/json.hpp"

#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace fs = std::filesystem;

#define Q4E_DF_CUDA_CHECK(call)                                                                 \
    do {                                                                                        \
        cudaError_t err__ = (call);                                                             \
        if (err__ != cudaSuccess) {                                                             \
            throw std::runtime_error(std::string("DFlash2 CUDA error: ") +                      \
                                     cudaGetErrorString(err__) + " at " + __FILE__ + ":" +      \
                                     std::to_string(__LINE__));                                 \
        }                                                                                       \
    } while (0)

namespace q4e {

namespace {

inline size_t align_up_df(size_t v, size_t a = 256) {
    return (v + a - 1) & ~(a - 1);
}

inline uint16_t fp32_to_fp16_fast(float f) {
#if defined(__F16C__)
    return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
#endif
}

struct STTensorView {
    std::string          dtype;
    std::vector<int64_t> shape;
    const uint8_t*       data   = nullptr;
    size_t               nbytes = 0;

    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= (size_t)d;
        return n;
    }
};

inline float read_st_elem(const STTensorView& tv, size_t idx) {
    if (tv.dtype == "BF16") {
        uint16_t u;
        std::memcpy(&u, tv.data + idx * 2, 2);
        return bf16_to_fp32(u);
    } else if (tv.dtype == "F16") {
        uint16_t u;
        std::memcpy(&u, tv.data + idx * 2, 2);
        return fp16_to_fp32(u);
    } else if (tv.dtype == "F32") {
        float f;
        std::memcpy(&f, tv.data + idx * 4, 4);
        return f;
    }
    throw std::runtime_error("Unsupported DFlash2 safetensors dtype: " + tv.dtype);
}

void convert_st_to_f32(const STTensorView& tv, float* dst, size_t expected_elems) {
    if (tv.numel() != expected_elems) {
        throw std::runtime_error("DFlash2 tensor size mismatch (got " +
                                 std::to_string(tv.numel()) + ", expected " +
                                 std::to_string(expected_elems) + ")");
    }
    for (size_t i = 0; i < expected_elems; ++i) {
        dst[i] = read_st_elem(tv, i);
    }
}

void convert_st_to_bf16(const STTensorView& tv, uint16_t* dst, size_t expected_elems) {
    if (tv.numel() != expected_elems) {
        throw std::runtime_error("DFlash2 codebook size mismatch");
    }
    if (tv.dtype == "BF16") {
        std::memcpy(dst, tv.data, expected_elems * sizeof(uint16_t));
        return;
    }
    for (size_t i = 0; i < expected_elems; ++i) {
        dst[i] = fp32_to_bf16(read_st_elem(tv, i));
    }
}

// Multi-threaded exact symmetric BlockQ8_0 quantizer (32 elems/block -> FP16 scale + 32 int8)
void quantize_st_to_q8_0(const STTensorView& tv, BlockQ8_0* dst, size_t rows, size_t cols) {
    if (tv.shape.size() != 2 || (size_t)tv.shape[0] != rows || (size_t)tv.shape[1] != cols) {
        throw std::runtime_error("DFlash2 2D weight shape mismatch");
    }
    if ((cols & 31) != 0) {
        throw std::runtime_error("DFlash2 Q8_0 cols must be divisible by 32");
    }
    const size_t n_blocks = (rows * cols) >> 5;
    const bool is_bf16 = (tv.dtype == "BF16");
    const uint16_t* bf_src = reinterpret_cast<const uint16_t*>(tv.data);

    int nt = (n_blocks >= 16384) ? 8 : 1;
    auto worker = [&](int tid) {
        size_t b0 = (n_blocks * (size_t)tid) / (size_t)nt;
        size_t b1 = (n_blocks * (size_t)(tid + 1)) / (size_t)nt;
        for (size_t b = b0; b < b1; ++b) {
            float vals[32];
            float amax = 0.0f;
            size_t base = b * 32;
            if (is_bf16) {
                for (int i = 0; i < 32; ++i) {
                    float v = bf16_to_fp32(bf_src[base + (size_t)i]);
                    vals[i] = v;
                    float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
            } else {
                for (int i = 0; i < 32; ++i) {
                    float v = read_st_elem(tv, base + (size_t)i);
                    vals[i] = v;
                    float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
            }
            float d = amax / 127.0f;
            uint16_t dh = fp32_to_fp16_fast(d);
            float d_eff = fp16_to_fp32(dh);
            float id = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
            dst[b].d = dh;
            for (int i = 0; i < 32; ++i) {
                int q = (int)std::nearbyintf(vals[i] * id);
                q = std::clamp(q, -127, 127);
                dst[b].qs[i] = (int8_t)q;
            }
        }
    };
    if (nt == 1) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve((size_t)nt);
        for (int t = 0; t < nt; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
    }
}

#if defined(__AVX512F__)
// Load 16 BF16 elements, zero-extend to uint32, shift left 16 -> __m512 FP32!
inline __m512 load_bf16x16_avx512(const uint16_t* p) {
    __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    __m512i u32 = _mm512_cvtepu16_epi32(u16);
    return _mm512_castsi512_ps(_mm512_slli_epi32(u32, 16));
}

// Bit-exact AVX-512 vectorized version of q4e::quantize_row_nvfp4 (16-weight sub-block = 1 ZMM register!)
inline void quantize_row_nvfp4_avx512(const float* src, BlockNVFP4* out, int64_t k) {
    static constexpr float D_MULTS[5] = {0.90f, 0.94f, 0.97f, 1.00f, 1.03f};
    static const std::array<float, 128> ue4m3_lut = []() {
        std::array<float, 128> t{};
        for (int i = 0; i < 128; ++i) t[(size_t)i] = ue4m3_to_fp32((uint8_t)i);
        return t;
    }();
    auto fast_fp32_to_ue4m3 = [&](float s) -> uint8_t {
        if (!(s > 0.0f)) return 0u;
        if (s >= 448.0f) return 0x7Eu;
        int lo = 1, hi = 0x7E;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            float mid_val = 0.5f * (ue4m3_lut[(size_t)mid] + ue4m3_lut[(size_t)(mid + 1)]);
            if (s > mid_val) lo = mid + 1;
            else hi = mid;
        }
        return (uint8_t)lo;
    };

    const __m512 v0_0  = _mm512_setzero_ps();
    const __m512 v0_25 = _mm512_set1_ps(0.25f);
    const __m512 v0_5  = _mm512_set1_ps(0.5f);
    const __m512 v0_75 = _mm512_set1_ps(0.75f);
    const __m512 v1_0  = _mm512_set1_ps(1.0f);
    const __m512 v1_25 = _mm512_set1_ps(1.25f);
    const __m512 v1_5  = _mm512_set1_ps(1.5f);
    const __m512 v1_75 = _mm512_set1_ps(1.75f);
    const __m512 v2_0  = _mm512_set1_ps(2.0f);
    const __m512 v2_50 = _mm512_set1_ps(2.50f);
    const __m512 v3_0  = _mm512_set1_ps(3.0f);
    const __m512 v3_50 = _mm512_set1_ps(3.50f);
    const __m512 v4_0  = _mm512_set1_ps(4.0f);
    const __m512 v5_00 = _mm512_set1_ps(5.00f);
    const __m512 v6_0  = _mm512_set1_ps(6.0f);

    const int64_t nb = k >> 8;
    for (int64_t b = 0; b < nb; ++b) {
        const float* w256 = src + b * 256;
        __m512 vabs[16];
        float sub_amax[16];
        float amax256 = 0.0f;
        for (int g = 0; g < 16; ++g) {
            vabs[g] = _mm512_abs_ps(_mm512_loadu_ps(w256 + g * 16));
            float sm = _mm512_reduce_max_ps(vabs[g]);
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
                const __m512 va = vabs[g];
                int c0 = (int)fast_fp32_to_ue4m3((sub_max * inv_d) * (1.0f / 6.0f));
                int c_lo = (c0 > 7) ? (c0 - 6) : 1;
                int c_hi = (c0 + 4 < 0x7E) ? (c0 + 4) : 0x7E;
                uint8_t best_c = (uint8_t)c0;
                float best_sse = 1e38f;
                for (int c = c_lo; c <= c_hi; ++c) {
                    const float sc = d * ue4m3_lut[(size_t)c];
                    const __m512 vinv_sc = _mm512_set1_ps(1.0f / sc);
                    const __m512 vsc     = _mm512_set1_ps(sc);
                    const __m512 vv = _mm512_mul_ps(va, vinv_sc);
                    __m512 vq = v0_0;
                    vq = _mm512_mask_mov_ps(vq, _mm512_cmp_ps_mask(vv, v0_25, _CMP_GT_OQ), v0_5);
                    vq = _mm512_mask_mov_ps(vq, _mm512_cmp_ps_mask(vv, v0_75, _CMP_GE_OQ), v1_0);
                    vq = _mm512_mask_mov_ps(vq, _mm512_cmp_ps_mask(vv, v1_25, _CMP_GT_OQ), v1_5);
                    vq = _mm512_mask_mov_ps(vq, _mm512_cmp_ps_mask(vv, v1_75, _CMP_GE_OQ), v2_0);
                    vq = _mm512_mask_mov_ps(vq, _mm512_cmp_ps_mask(vv, v2_50, _CMP_GT_OQ), v3_0);
                    vq = _mm512_mask_mov_ps(vq, _mm512_cmp_ps_mask(vv, v3_50, _CMP_GE_OQ), v4_0);
                    vq = _mm512_mask_mov_ps(vq, _mm512_cmp_ps_mask(vv, v5_00, _CMP_GT_OQ), v6_0);
                    __m512 verr = _mm512_fnmadd_ps(vsc, vq, va);
                    float sse = _mm512_reduce_add_ps(_mm512_mul_ps(verr, verr));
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
            const float inv_best = 1.0f / (best_blk_d * ue4m3_lut[best_scales[g]]);
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = fp32_to_e2m1_nibble(ws[2 * j + 0], inv_best);
                const uint8_t hi = fp32_to_e2m1_nibble(ws[2 * j + 1], inv_best);
                out[b].qs[g * 8 + j] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}
#endif

// Multi-threaded 2D Joint MSE-optimal Blackwell Native BlockNVFP4 quantizer (256 elems/superblock = 148 B)
void quantize_st_to_nvfp4(const STTensorView& tv, BlockNVFP4* dst, size_t rows, size_t cols) {
    if (tv.shape.size() != 2 || (size_t)tv.shape[0] != rows || (size_t)tv.shape[1] != cols) {
        throw std::runtime_error("DFlash2 2D weight shape mismatch");
    }
    if ((cols & 255) != 0) {
        throw std::runtime_error("DFlash2 NVFP4 cols must be divisible by 256");
    }
    const size_t nb_row = cols >> 8;
    const bool is_bf16 = (tv.dtype == "BF16");
    const uint16_t* bf_src = reinterpret_cast<const uint16_t*>(tv.data);

    unsigned hw = std::thread::hardware_concurrency();
    int nt = (rows * nb_row >= 512) ? (int)std::clamp<unsigned>(hw ? hw : 8u, 1u, 16u) : 1;
    if ((size_t)nt > rows) nt = (int)rows;
    auto worker = [&](int tid) {
        size_t r0 = (rows * (size_t)tid) / (size_t)nt;
        size_t r1 = (rows * (size_t)(tid + 1)) / (size_t)nt;
        std::vector<float> row_f32(cols);
        for (size_t r = r0; r < r1; ++r) {
            size_t base = r * cols;
            if (is_bf16) {
#if defined(__AVX512F__)
                for (size_t c = 0; c < cols; c += 16) {
                    _mm512_storeu_ps(row_f32.data() + c, load_bf16x16_avx512(bf_src + base + c));
                }
#else
                for (size_t c = 0; c < cols; ++c) {
                    row_f32[c] = bf16_to_fp32(bf_src[base + c]);
                }
#endif
            } else {
                for (size_t c = 0; c < cols; ++c) {
                    row_f32[c] = read_st_elem(tv, base + c);
                }
            }
#if defined(__AVX512F__)
            quantize_row_nvfp4_avx512(row_f32.data(), dst + r * nb_row, (int64_t)cols);
#else
            quantize_row_nvfp4(row_f32.data(), dst + r * nb_row, (int64_t)cols);
#endif
        }
    };
    if (nt == 1) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve((size_t)nt);
        for (int t = 0; t < nt; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
    }
}

void quantize_st_linear(const STTensorView& tv, uint8_t* dst, size_t rows, size_t cols, DType dt) {
    if (dt == DType::NVFP4) {
        quantize_st_to_nvfp4(tv, reinterpret_cast<BlockNVFP4*>(dst), rows, cols);
    } else {
        quantize_st_to_q8_0(tv, reinterpret_cast<BlockQ8_0*>(dst), rows, cols);
    }
}

} // namespace

DFlash2Drafter::~DFlash2Drafter() {
    unload();
}

void DFlash2Drafter::destroy_graphs() {
    for (int b = 0; b <= MAX_DFLASH_B; ++b) {
        if (graphs_[b]) {
            cudaGraphExecDestroy(graphs_[b]);
            graphs_[b] = nullptr;
        }
        graph_taps_ptr_[b] = nullptr;
    }
    graph_gen_ = 0;
}

void DFlash2Drafter::free_shortlist() {
    if (d_short_lm_head_q4_) { cudaFree(d_short_lm_head_q4_); d_short_lm_head_q4_ = nullptr; }
    if (d_short_ids_)        { cudaFree(d_short_ids_);        d_short_ids_        = nullptr; }
    if (d_short_topk_cand_)  { cudaFree(d_short_topk_cand_);  d_short_topk_cand_  = nullptr; }
    shortlist_state_.clear();
    shortlist_state_.shrink_to_fit();
    shortlist_dyn_toks_.clear();
    shortlist_dyn_toks_.shrink_to_fit();
    shortlist_k_          = 0;
    shortlist_static_k_   = 0;
    shortlist_dyn_cap_    = 0;
    shortlist_dyn_cursor_ = 0;
    shortlist_n_vocab_    = 0;
    shortlist_src_lm_     = nullptr;
    shortlist_vram_bytes_ = 0;
}

void DFlash2Drafter::unload() {
    destroy_graphs();
    free_shortlist();
    if (weights_vram_)   { cudaFree(weights_vram_);   weights_vram_   = nullptr; }
    if (kv_pool_vram_)   { cudaFree(kv_pool_vram_);   kv_pool_vram_   = nullptr; }
    if (d_inv_freq_)     { cudaFree(d_inv_freq_);     d_inv_freq_     = nullptr; }

    if (h_params_)       { cudaFreeHost(h_params_);       h_params_       = nullptr; }
    if (d_params_)       { cudaFree(d_params_);           d_params_       = nullptr; }
    if (h_pin_tok_emb_)  { cudaFreeHost(h_pin_tok_emb_);  h_pin_tok_emb_  = nullptr; }
    if (h_pin_topk_)     { cudaFreeHost(h_pin_topk_);     h_pin_topk_     = nullptr; }
    if (h_pin_sel_h_)    { cudaFreeHost(h_pin_sel_h_);    h_pin_sel_h_    = nullptr; }

    if (d_ctx_h_)        { cudaFree(d_ctx_h_);        d_ctx_h_        = nullptr; }
    if (d_ctx_kv_)       { cudaFree(d_ctx_kv_);       d_ctx_kv_       = nullptr; }
    if (d_res_)          { cudaFree(d_res_);          d_res_          = nullptr; }
    if (d_norm_)         { cudaFree(d_norm_);         d_norm_         = nullptr; }
    if (d_conv_coeff_)   { cudaFree(d_conv_coeff_);   d_conv_coeff_   = nullptr; }
    if (d_conv_mid_)     { cudaFree(d_conv_mid_);     d_conv_mid_     = nullptr; }
    if (d_qkv_)          { cudaFree(d_qkv_);          d_qkv_          = nullptr; }
    if (d_q_)            { cudaFree(d_q_);            d_q_            = nullptr; }
    if (d_attn_out_)     { cudaFree(d_attn_out_);     d_attn_out_     = nullptr; }
    if (d_proj_out_)     { cudaFree(d_proj_out_);     d_proj_out_     = nullptr; }
    if (d_mlp_g_)        { cudaFree(d_mlp_g_);        d_mlp_g_        = nullptr; }
    if (d_mlp_u_)        { cudaFree(d_mlp_u_);        d_mlp_u_        = nullptr; }
    if (d_part_m_)       { cudaFree(d_part_m_);       d_part_m_       = nullptr; }
    if (d_part_l_)       { cudaFree(d_part_l_);       d_part_l_       = nullptr; }
    if (d_part_o_)       { cudaFree(d_part_o_);       d_part_o_       = nullptr; }
    if (d_draft_logits_) { cudaFree(d_draft_logits_); d_draft_logits_ = nullptr; }
    draft_logits_elems_ = 0;
    if (d_draft_topk_)   { cudaFree(d_draft_topk_);   d_draft_topk_   = nullptr; }
    if (d_sel_h_)        { cudaFree(d_sel_h_);        d_sel_h_        = nullptr; }
    if (d_q8_taps_)      { cudaFree(d_q8_taps_);      d_q8_taps_      = nullptr; }
    if (d_q8_act_)       { cudaFree(d_q8_act_);       d_q8_act_       = nullptr; }
    if (d_q8_mlp_)       { cudaFree(d_q8_mlp_);       d_q8_mlp_       = nullptr; }

    pred_codebook_bf16_.clear();
    pred_codebook_bf16_.shrink_to_fit();
    succ_codebook_bf16_.clear();
    succ_codebook_bf16_.shrink_to_fit();
    layers_.clear();
    fc_w_               = nullptr;
    hidden_norm_f32_    = nullptr;
    final_norm_f32_     = nullptr;
    sel_hidden_proj_q8_ = nullptr;
    loaded_             = false;
    linear_dtype_       = DType::NVFP4;
    total_vram_bytes_   = 0;
    total_ram_bytes_    = 0;
}

void DFlash2Drafter::load(const std::string& dir_path, cudaStream_t stream) {
    unload();
    auto t0 = std::chrono::steady_clock::now();

    fs::path dir(dir_path);
    fs::path cfg_p = dir / "config.json";
    fs::path st_p  = dir / "model.safetensors";
    if (!fs::exists(cfg_p) || !fs::exists(st_p)) {
        throw std::runtime_error("DFlash2 directory missing config.json or model.safetensors: " + dir_path);
    }

    // 1. Parse config.json
    {
        std::ifstream cf(cfg_p);
        std::string txt((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
        Json j;
        std::string err;
        if (!Json::parse(txt, j, &err)) {
            throw std::runtime_error("Failed to parse DFlash2 config.json: " + err);
        }
        const Json* dfc = j.find("dflash_config");
        auto get_int = [&](const char* k, int def) -> int {
            if (dfc && dfc->find(k) && dfc->find(k)->is_number()) return (int)dfc->find(k)->as_int(def);
            if (j.find(k) && j.find(k)->is_number()) return (int)j.find(k)->as_int(def);
            return def;
        };
        auto get_flt = [&](const char* k, float def) -> float {
            if (dfc && dfc->find(k) && dfc->find(k)->is_number()) return (float)dfc->find(k)->as_double(def);
            if (j.find(k) && j.find(k)->is_number()) return (float)j.find(k)->as_double(def);
            return def;
        };

        cfg_.hidden_size             = get_int("hidden_size", 2048);
        cfg_.intermediate_size       = get_int("intermediate_size", 6144);
        cfg_.num_layers              = get_int("num_hidden_layers", 5);
        cfg_.vocab_size              = get_int("vocab_size", 248320);
        cfg_.num_heads               = get_int("num_attention_heads", 16);
        cfg_.num_kv_heads            = get_int("num_key_value_heads", 2);
        cfg_.head_dim                = get_int("head_dim", 128);
        cfg_.sliding_window          = get_int("sliding_window", 2048);
        cfg_.rms_norm_eps            = get_flt("rms_norm_eps", 1e-6f);
        cfg_.rope_theta              = get_flt("rope_theta", 10000000.0f);
        cfg_.block_size              = get_int("block_size", 8);
        cfg_.mask_token_id           = get_int("mask_token_id", 248077);
        cfg_.conv_kernel_size        = get_int("conv_kernel_size", 2);
        cfg_.conv_group_size         = get_int("conv_group_size", 16);
        cfg_.selector_rank           = get_int("selector_rank", 256);
        cfg_.selector_top_k          = get_int("selector_top_k", 16);
        cfg_.output_multiplier       = get_flt("output_multiplier", 1.0f);
        cfg_.final_logit_softcapping = get_flt("final_logit_softcapping", 0.0f);
        cfg_.input_embedding_scale   = get_flt("input_embedding_scale", 1.0f);

        const Json* tl = (dfc && dfc->find("target_layer_ids")) ? dfc->find("target_layer_ids") : j.find("target_layer_ids");
        if (tl && tl->is_array() && !tl->aval.empty()) {
            cfg_.target_layer_ids.clear();
            for (const auto& item : tl->aval) cfg_.target_layer_ids.push_back((int)item.as_int());
        }
    }

    if (cfg_.hidden_size != 2048 || cfg_.intermediate_size != 6144 || cfg_.num_layers != 5 ||
        cfg_.num_heads != 16 || cfg_.num_kv_heads != 2 || cfg_.head_dim != 128 ||
        cfg_.conv_kernel_size != 2 || cfg_.conv_group_size != 16 ||
        cfg_.selector_rank != 256 || cfg_.selector_top_k != 16 ||
        (int)cfg_.target_layer_ids.size() != 5) {
        throw std::runtime_error("Unsupported DFlash2 architecture shape in " + dir_path);
    }

    // 2. Mmap model.safetensors read-only and parse tensor directory
    int fd = ::open(st_p.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open " + st_p.string());
    struct stat st_stat{};
    if (::fstat(fd, &st_stat) != 0 || st_stat.st_size < 16) {
        ::close(fd);
        throw std::runtime_error("Invalid safetensors file: " + st_p.string());
    }
    size_t file_sz = (size_t)st_stat.st_size;
    void* map_ptr = ::mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map_ptr == MAP_FAILED) throw std::runtime_error("mmap failed for " + st_p.string());

    struct MmapGuard {
        void* p; size_t sz;
        ~MmapGuard() { if (p && p != MAP_FAILED) ::munmap(p, sz); }
    } mguard{map_ptr, file_sz};

    const uint8_t* raw = static_cast<const uint8_t*>(map_ptr);
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, raw, 8);
    if (8 + hdr_len > file_sz) throw std::runtime_error("Corrupt safetensors header length");

    Json st_hdr;
    std::string st_err;
    if (!Json::parse(std::string_view(reinterpret_cast<const char*>(raw + 8), (size_t)hdr_len), st_hdr, &st_err)) {
        throw std::runtime_error("Corrupt safetensors JSON header: " + st_err);
    }

    const uint8_t* data_base = raw + 8 + hdr_len;
    size_t data_cap = file_sz - (8 + (size_t)hdr_len);
    std::unordered_map<std::string, STTensorView> tmap;
    for (const auto& kv : st_hdr.oval) {
        if (kv.first == "__metadata__") continue;
        const Json& meta = kv.second;
        const Json* dt = meta.find("dtype");
        const Json* sh = meta.find("shape");
        const Json* of = meta.find("data_offsets");
        if (!dt || !sh || !of || !sh->is_array() || !of->is_array() || of->aval.size() != 2) continue;

        STTensorView tv;
        tv.dtype = dt->as_string();
        for (const auto& d : sh->aval) tv.shape.push_back(d.as_int());
        size_t o0 = (size_t)of->aval[0].as_int();
        size_t o1 = (size_t)of->aval[1].as_int();
        if (o1 < o0 || o1 > data_cap) throw std::runtime_error("Safetensors offset out of bounds: " + kv.first);
        tv.data   = data_base + o0;
        tv.nbytes = o1 - o0;

        std::string key = kv.first;
        if (key.rfind("model.", 0) == 0) key.erase(0, 6);
        tmap[key] = std::move(tv);
    }

    auto need = [&](const std::string& name) -> const STTensorView& {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            auto it2 = tmap.find(name + ".weight");
            if (it2 != tmap.end()) return it2->second;
            throw std::runtime_error("Missing DFlash2 tensor: " + name);
        }
        return it->second;
    };

    // 3. Keep 254 MB codebooks in Host RAM (0 MB VRAM!)
    const size_t cb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.selector_rank;
    pred_codebook_bf16_.resize(cb_elems);
    succ_codebook_bf16_.resize(cb_elems);
    convert_st_to_bf16(need("candidate_selector.predecessor_codebook"), pred_codebook_bf16_.data(), cb_elems);
    convert_st_to_bf16(need("candidate_selector.successor_codebook"),   succ_codebook_bf16_.data(), cb_elems);
    total_ram_bytes_ = 2 * cb_elems * sizeof(uint16_t);

    // 4. Plan contiguous VRAM weight arena (heavy 5-layer linears in NVFP4 or Q8_0; conv/selector in Q8_0; norms in FP32)
    linear_dtype_ = DType::NVFP4;
    if (const char* env_dt = std::getenv("Q4E_DFLASH_DTYPE"); env_dt && env_dt[0] != '\0') {
        std::string s(env_dt);
        for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
        if (s == "q8_0" || s == "q8") {
            linear_dtype_ = DType::Q8_0;
        } else if (s == "nvfp4" || s == "fp4") {
            linear_dtype_ = DType::NVFP4;
        } else {
            std::fprintf(stderr, "[q4e] Warning: unrecognized Q4E_DFLASH_DTYPE='%s', defaulting to nvfp4\n", env_dt);
        }
    }
    const bool use_nvfp4 = (linear_dtype_ == DType::NVFP4);

    auto q8_bytes    = [](size_t rows, size_t cols) { return align_up_df(((rows * cols) >> 5) * sizeof(BlockQ8_0), 256); };
    auto heavy_bytes = [&](size_t rows, size_t cols) {
        return align_up_df(rows * dtype_row_bytes(linear_dtype_, cols), 256);
    };
    auto f32_bytes = [](size_t elems) { return align_up_df(elems * sizeof(float), 256); };

    size_t w_total = 0;
    size_t off_fc          = w_total; w_total += heavy_bytes(2048, 10240);
    size_t off_hidden_norm = w_total; w_total += f32_bytes(2048);
    size_t off_final_norm  = w_total; w_total += f32_bytes(2048);
    size_t off_sel_proj    = w_total; w_total += q8_bytes(256, 2048);

    struct LayerOffs {
        size_t in_norm, post_norm, q_norm, k_norm;
        size_t ac_proj, ac_base;
        size_t qkv_proj, o_proj;
        size_t mc_proj, mc_base;
        size_t gate_proj, up_proj, down_proj;
    };
    std::vector<LayerOffs> loffs(5);
    for (int l = 0; l < 5; ++l) {
        auto& o = loffs[(size_t)l];
        o.in_norm   = w_total; w_total += f32_bytes(2048);
        o.post_norm = w_total; w_total += f32_bytes(2048);
        o.q_norm    = w_total; w_total += f32_bytes(128);
        o.k_norm    = w_total; w_total += f32_bytes(128);
        o.ac_proj   = w_total; w_total += q8_bytes(512, 2048);
        o.ac_base   = w_total; w_total += f32_bytes(2 * 2 * 2048);
        o.qkv_proj  = w_total; w_total += heavy_bytes(2560, 2048); // Q(2048) + K(256) + V(256) contiguous!
        o.o_proj    = w_total; w_total += heavy_bytes(2048, 2048);
        o.mc_proj   = w_total; w_total += q8_bytes(512, 2048);
        o.mc_base   = w_total; w_total += f32_bytes(2 * 2 * 2048);
        o.gate_proj = w_total; w_total += heavy_bytes(6144, 2048);
        o.up_proj   = w_total; w_total += heavy_bytes(6144, 2048);
        o.down_proj = w_total; w_total += heavy_bytes(2048, 6144);
    }

    std::vector<uint8_t> host_w(w_total, 0);
    quantize_st_linear(need("fc.weight"), host_w.data() + off_fc, 2048, 10240, linear_dtype_);
    convert_st_to_f32(need("hidden_norm.weight"), reinterpret_cast<float*>(host_w.data() + off_hidden_norm), 2048);
    convert_st_to_f32(need("norm.weight"),        reinterpret_cast<float*>(host_w.data() + off_final_norm),  2048);
    quantize_st_to_q8_0(need("candidate_selector.hidden_projection.weight"),
                        reinterpret_cast<BlockQ8_0*>(host_w.data() + off_sel_proj), 256, 2048);

    const size_t heavy_row2048_bytes = dtype_row_bytes(linear_dtype_, 2048);
    for (int l = 0; l < 5; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        const auto& o = loffs[(size_t)l];
        convert_st_to_f32(need(p + "input_layernorm.weight"),          reinterpret_cast<float*>(host_w.data() + o.in_norm),   2048);
        convert_st_to_f32(need(p + "post_attention_layernorm.weight"), reinterpret_cast<float*>(host_w.data() + o.post_norm), 2048);
        convert_st_to_f32(need(p + "self_attn.q_norm.weight"),         reinterpret_cast<float*>(host_w.data() + o.q_norm),    128);
        convert_st_to_f32(need(p + "self_attn.k_norm.weight"),         reinterpret_cast<float*>(host_w.data() + o.k_norm),    128);

        quantize_st_to_q8_0(need(p + "attention_conv.kernel_projection.weight"),
                            reinterpret_cast<BlockQ8_0*>(host_w.data() + o.ac_proj), 512, 2048);
        convert_st_to_f32(need(p + "attention_conv.base_kernel"),
                          reinterpret_cast<float*>(host_w.data() + o.ac_base), 2 * 2 * 2048);

        uint8_t* qkv_dst = host_w.data() + o.qkv_proj;
        quantize_st_linear(need(p + "self_attn.q_proj.weight"), qkv_dst,                             2048, 2048, linear_dtype_);
        quantize_st_linear(need(p + "self_attn.k_proj.weight"), qkv_dst + 2048 * heavy_row2048_bytes, 256, 2048, linear_dtype_);
        quantize_st_linear(need(p + "self_attn.v_proj.weight"), qkv_dst + 2304 * heavy_row2048_bytes, 256, 2048, linear_dtype_);
        quantize_st_linear(need(p + "self_attn.o_proj.weight"), host_w.data() + o.o_proj,            2048, 2048, linear_dtype_);

        quantize_st_to_q8_0(need(p + "mlp_conv.kernel_projection.weight"),
                            reinterpret_cast<BlockQ8_0*>(host_w.data() + o.mc_proj), 512, 2048);
        convert_st_to_f32(need(p + "mlp_conv.base_kernel"),
                          reinterpret_cast<float*>(host_w.data() + o.mc_base), 2 * 2 * 2048);

        quantize_st_linear(need(p + "mlp.gate_proj.weight"), host_w.data() + o.gate_proj, 6144, 2048, linear_dtype_);
        quantize_st_linear(need(p + "mlp.up_proj.weight"),   host_w.data() + o.up_proj,   6144, 2048, linear_dtype_);
        quantize_st_linear(need(p + "mlp.down_proj.weight"), host_w.data() + o.down_proj, 2048, 6144, linear_dtype_);
    }

    Q4E_DF_CUDA_CHECK(cudaMalloc(&weights_vram_, w_total));
    Q4E_DF_CUDA_CHECK(cudaMemcpyAsync(weights_vram_, host_w.data(), w_total, cudaMemcpyHostToDevice, stream));

    fc_w_               = weights_vram_ + off_fc;
    hidden_norm_f32_    = reinterpret_cast<const float*>(weights_vram_ + off_hidden_norm);
    final_norm_f32_     = reinterpret_cast<const float*>(weights_vram_ + off_final_norm);
    sel_hidden_proj_q8_ = weights_vram_ + off_sel_proj;

    // 5. Allocate 5-layer x 4096-slot BF16 Sliding-Window KV Ring Buffer (20.0 MiB VRAM)
    const size_t kv_layer_elems = (size_t)DFLASH_KV_RING * 2 * 128; // 1,048,576 uint16 = 2.0 MiB
    const size_t kv_total_elems = 5 * 2 * kv_layer_elems;           // 20.0 MiB
    Q4E_DF_CUDA_CHECK(cudaMalloc(&kv_pool_vram_, kv_total_elems * sizeof(uint16_t)));
    Q4E_DF_CUDA_CHECK(cudaMemsetAsync(kv_pool_vram_, 0, kv_total_elems * sizeof(uint16_t), stream));

    layers_.resize(5);
    for (int l = 0; l < 5; ++l) {
        const auto& o = loffs[(size_t)l];
        auto& L = layers_[(size_t)l];
        L.input_norm      = reinterpret_cast<const float*>(weights_vram_ + o.in_norm);
        L.post_attn_norm  = reinterpret_cast<const float*>(weights_vram_ + o.post_norm);
        L.q_norm          = reinterpret_cast<const float*>(weights_vram_ + o.q_norm);
        L.k_norm          = reinterpret_cast<const float*>(weights_vram_ + o.k_norm);
        L.attn_conv_proj  = weights_vram_ + o.ac_proj;
        L.attn_conv_base0 = reinterpret_cast<const float*>(weights_vram_ + o.ac_base);
        L.attn_conv_base1 = L.attn_conv_base0 + 2 * 2048;
        L.qkv_proj        = weights_vram_ + o.qkv_proj;
        L.kv_proj         = static_cast<const uint8_t*>(L.qkv_proj) + 2048 * heavy_row2048_bytes;
        L.o_proj          = weights_vram_ + o.o_proj;
        L.mlp_conv_proj   = weights_vram_ + o.mc_proj;
        L.mlp_conv_base0  = reinterpret_cast<const float*>(weights_vram_ + o.mc_base);
        L.mlp_conv_base1  = L.mlp_conv_base0 + 2 * 2048;
        L.gate_proj       = weights_vram_ + o.gate_proj;
        L.up_proj         = weights_vram_ + o.up_proj;
        L.down_proj       = weights_vram_ + o.down_proj;
        L.kv_k_ring       = kv_pool_vram_ + (size_t)(2 * l + 0) * kv_layer_elems;
        L.kv_v_ring       = kv_pool_vram_ + (size_t)(2 * l + 1) * kv_layer_elems;
    }

    // 6. Precompute 128-dim NeOX RoPE inv_freq[64] in double -> float
    float h_inv_freq[64];
    for (int i = 0; i < 64; ++i) {
        h_inv_freq[i] = (float)(1.0 / std::pow((double)cfg_.rope_theta, (double)(2 * i) / 128.0));
    }
    Q4E_DF_CUDA_CHECK(cudaMalloc(&d_inv_freq_, 64 * sizeof(float)));
    Q4E_DF_CUDA_CHECK(cudaMemcpyAsync(d_inv_freq_, h_inv_freq, 64 * sizeof(float), cudaMemcpyHostToDevice, stream));

    // 7. Allocate permanent scratch buffers
    Q4E_DF_CUDA_CHECK(cudaHostAlloc(&h_params_,      sizeof(DFlashGraphParams), cudaHostAllocDefault));
    Q4E_DF_CUDA_CHECK(cudaMalloc(&d_params_,         sizeof(DFlashGraphParams)));
    Q4E_DF_CUDA_CHECK(cudaHostAlloc(&h_pin_tok_emb_, (size_t)MAX_DFLASH_B * 2048 * sizeof(float), cudaHostAllocDefault));
    Q4E_DF_CUDA_CHECK(cudaHostAlloc(&h_pin_topk_,    (size_t)MAX_DFLASH_B * K_TOPK_FAST * sizeof(TopKLogitPair), cudaHostAllocDefault));
    Q4E_DF_CUDA_CHECK(cudaHostAlloc(&h_pin_sel_h_,   (size_t)MAX_DFLASH_B * 256 * sizeof(float), cudaHostAllocDefault));

    size_t scratch_b = 0;
    auto df_alloc = [&]<typename T>(T*& ptr, size_t cnt) {
        Q4E_DF_CUDA_CHECK(cudaMalloc(&ptr, cnt * sizeof(T)));
        scratch_b += cnt * sizeof(T);
    };
    df_alloc(d_ctx_h_,        (size_t)CTX_BATCH_CAP * 2048);
    df_alloc(d_ctx_kv_,       (size_t)CTX_BATCH_CAP * 512);
    df_alloc(d_res_,          (size_t)MAX_DFLASH_B * 2048);
    df_alloc(d_norm_,         (size_t)MAX_DFLASH_B * 2048);
    df_alloc(d_conv_coeff_,   (size_t)MAX_DFLASH_B * 512);
    if (use_nvfp4) {
        df_alloc(d_conv_mid_, (size_t)MAX_DFLASH_B * 2048);
        df_alloc(d_attn_out_, (size_t)MAX_DFLASH_B * 2048);
        df_alloc(d_mlp_g_,    (size_t)MAX_DFLASH_B * 6144);
        df_alloc(d_mlp_u_,    (size_t)MAX_DFLASH_B * 6144);
    }
    df_alloc(d_qkv_,          (size_t)MAX_DFLASH_B * 2560);
    df_alloc(d_q_,            (size_t)MAX_DFLASH_B * 2048);
    df_alloc(d_proj_out_,     (size_t)MAX_DFLASH_B * 2048);
    df_alloc(d_part_m_,       (size_t)DFLASH_SPLITS * 16 * MAX_DFLASH_B);
    df_alloc(d_part_l_,       (size_t)DFLASH_SPLITS * 16 * MAX_DFLASH_B);
    df_alloc(d_part_o_,       (size_t)DFLASH_SPLITS * 16 * MAX_DFLASH_B * 128);
    df_alloc(d_draft_logits_, (size_t)MAX_DFLASH_B * (size_t)cfg_.vocab_size);
    draft_logits_elems_ = (size_t)MAX_DFLASH_B * (size_t)cfg_.vocab_size;
    df_alloc(d_draft_topk_,   (size_t)MAX_DFLASH_B * K_TOPK_FAST);
    df_alloc(d_sel_h_,        (size_t)MAX_DFLASH_B * 256);
    if (!use_nvfp4) {
        df_alloc(d_q8_taps_,  (size_t)MAX_DFLASH_B * (10240 / 32));
        df_alloc(d_q8_mlp_,   (size_t)MAX_DFLASH_B * (6144 / 32));
    }
    df_alloc(d_q8_act_,       (size_t)MAX_DFLASH_B * (2048 / 32));

    // Pre-warm gpu_topk32_batch internal buffers outside CUDA Graph capture!
    gpu_topk32_batch(d_draft_logits_, 1, cfg_.vocab_size, d_draft_topk_, stream);
    Q4E_DF_CUDA_CHECK(cudaStreamSynchronize(stream));

    total_vram_bytes_ = w_total + kv_total_elems * sizeof(uint16_t) + scratch_b;
    loaded_ = true;

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[q4e] Loaded DFlash2 block-diffusion drafter from %s in %.0f ms (%.1f MB VRAM %s+KV + %.1f MB Host-RAM codebooks, taps=[%d,%d,%d,%d,%d], mask=%d)\n",
                dir_path.c_str(), ms, total_vram_bytes_ / 1e6, dtype_name(linear_dtype_), total_ram_bytes_ / 1e6,
                cfg_.target_layer_ids[0], cfg_.target_layer_ids[1], cfg_.target_layer_ids[2],
                cfg_.target_layer_ids[3], cfg_.target_layer_ids[4], cfg_.mask_token_id);
}

void DFlash2Drafter::init_vocab_shortlist(
    const std::string& dflash_dir,
    const void* d_lm_head,
    DType lm_head_dt,
    int n_vocab,
    int shortlist_k,
    cudaStream_t stream) {
    if (!loaded_) return;
    destroy_graphs();
    free_shortlist();

    if (!d_lm_head || shortlist_k <= 0 || shortlist_k >= n_vocab) {
        // Ensure full-vocab logits buffer is allocated for fallback path
        size_t full_elems = (size_t)MAX_DFLASH_B * (size_t)cfg_.vocab_size;
        if (draft_logits_elems_ < full_elems) {
            if (d_draft_logits_) { cudaFree(d_draft_logits_); d_draft_logits_ = nullptr; }
            total_vram_bytes_ -= draft_logits_elems_ * sizeof(float);
            Q4E_DF_CUDA_CHECK(cudaMalloc(&d_draft_logits_, full_elems * sizeof(float)));
            draft_logits_elems_ = full_elems;
            total_vram_bytes_ += draft_logits_elems_ * sizeof(float);
        }
        return; // keep full d_lm_head fallback
    }
    auto t0 = std::chrono::steady_clock::now();

    // 1. Compute lm_head tail-mean cosine cone on GPU (~1.4 ms)
    std::vector<float> neg_cos((size_t)n_vocab, 0.0f);
    {
        float* d_tail_mean = nullptr;
        float* d_neg_cos   = nullptr;
        Q4E_DF_CUDA_CHECK(cudaMalloc(&d_tail_mean, 2048 * sizeof(float)));
        Q4E_DF_CUDA_CHECK(cudaMalloc(&d_neg_cos, (size_t)n_vocab * sizeof(float)));
        gpu_dflash_compute_lm_head_cone(d_lm_head, lm_head_dt, n_vocab, d_tail_mean, d_neg_cos, stream);
        Q4E_DF_CUDA_CHECK(cudaMemcpyAsync(neg_cos.data(), d_neg_cos, (size_t)n_vocab * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream));
        Q4E_DF_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d_tail_mean);
        cudaFree(d_neg_cos);
    }

    double sum_c = 0.0, sum_c2 = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        double c = neg_cos[(size_t)i];
        sum_c  += c;
        sum_c2 += c * c;
    }
    double mean_c = sum_c / n_vocab;
    double std_c  = std::sqrt(std::max(1e-12, sum_c2 / n_vocab - mean_c * mean_c));

    // 2. Compute codebook norms (succ + 0.5*pred) for DFlash2 CandidateSelector activity hint
    std::vector<float> cb_z((size_t)n_vocab, 0.0f);
    if ((int)succ_codebook_bf16_.size() >= n_vocab * 256 && (int)pred_codebook_bf16_.size() >= n_vocab * 256) {
        double sum_sn = 0.0, sum_sn2 = 0.0, sum_pn = 0.0, sum_pn2 = 0.0;
        std::vector<float> sn(n_vocab), pn(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            const uint16_t* sp = succ_codebook_bf16_.data() + (size_t)i * 256;
            const uint16_t* pp = pred_codebook_bf16_.data() + (size_t)i * 256;
            float s2 = 0.0f, p2 = 0.0f;
            for (int d = 0; d < 256; ++d) {
                float sv = bf16_to_fp32(sp[d]);
                float pv = bf16_to_fp32(pp[d]);
                s2 += sv * sv;
                p2 += pv * pv;
            }
            sn[(size_t)i] = std::sqrt(s2);
            pn[(size_t)i] = std::sqrt(p2);
            sum_sn += sn[(size_t)i]; sum_sn2 += (double)sn[(size_t)i] * sn[(size_t)i];
            sum_pn += pn[(size_t)i]; sum_pn2 += (double)pn[(size_t)i] * pn[(size_t)i];
        }
        double msn = sum_sn / n_vocab, ssn = std::sqrt(std::max(1e-12, sum_sn2 / n_vocab - msn * msn));
        double mpn = sum_pn / n_vocab, spn = std::sqrt(std::max(1e-12, sum_pn2 / n_vocab - mpn * mpn));
        for (int i = 0; i < n_vocab; ++i) {
            cb_z[(size_t)i] = (float)(((sn[(size_t)i] - msn) / ssn) + 0.5 * ((pn[(size_t)i] - mpn) / spn));
        }
    }

    // 3. Locate tokenizer.q4e / tokenizer.json for script + BPE rank stratification
    std::vector<std::string> tok_strs;
    std::vector<int32_t> tok_types;
    auto try_load_tok_q4e = [&](const fs::path& p) -> bool {
        if (!fs::exists(p)) return false;
        std::ifstream is(p, std::ios::binary);
        if (!is) return false;
        auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; is.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto rd_i32 = [&]() -> int32_t  { int32_t  v = 0; is.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto rd_str = [&]() -> std::string {
            uint32_t l = rd_u32();
            std::string s(l, '\0');
            if (l) is.read(s.data(), l);
            return s;
        };
        if (rd_u32() != Q4E_MAGIC || rd_u32() != Q4E_VERSION) return false;
        (void)rd_str(); (void)rd_str(); (void)rd_i32(); (void)rd_i32();
        uint32_t nt = rd_u32();
        if ((int)nt != n_vocab) return false;
        tok_strs.resize(nt);
        tok_types.resize(nt);
        for (uint32_t i = 0; i < nt; ++i) {
            tok_strs[i]  = rd_str();
            tok_types[i] = rd_i32();
        }
        return (bool)is;
    };

    const fs::path df_p(dflash_dir);
    if (!try_load_tok_q4e(df_p / "tokenizer.q4e") &&
        !try_load_tok_q4e("/mnt/data/ai-models/engine/packs/qwen4-35b-a3b-ud-iq4_xs/tokenizer.q4e")) {
        try_load_tok_q4e("/mnt/data/ai-models/engine/packs/qwen4-35b-a3b-obliterated-q4_k_m/tokenizer.q4e");
    }

    // Build GPT-2 byte <-> UTF-8 reverse table to decode token strings to UTF-8
    int cp_to_byte[512];
    std::fill_n(cp_to_byte, 512, -1);
    {
        std::vector<int> bs;
        for (int b = 0x21; b <= 0x7E; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                cp_to_byte[256 + extra++] = b;
            } else {
                cp_to_byte[b] = b;
            }
        }
    }

    auto decode_utf8 = [&](int id, std::string& out_utf8) -> bool {
        out_utf8.clear();
        if (tok_strs.empty() || id < 0 || id >= (int)tok_strs.size()) return false;
        if (tok_types[(size_t)id] != 1) { out_utf8 = tok_strs[(size_t)id]; return true; }
        const std::string& s = tok_strs[(size_t)id];
        for (size_t i = 0; i < s.size(); ) {
            unsigned char c = (unsigned char)s[i];
            uint32_t cp = c; size_t l = 1;
            if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                cp = ((c & 0x1Fu) << 6) | ((unsigned char)s[i + 1] & 0x3Fu); l = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                cp = ((c & 0x0Fu) << 12) | (((unsigned char)s[i + 1] & 0x3Fu) << 6) | ((unsigned char)s[i + 2] & 0x3Fu); l = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
                cp = ((c & 0x07u) << 18) | (((unsigned char)s[i + 1] & 0x3Fu) << 12) | (((unsigned char)s[i + 2] & 0x3Fu) << 6) | ((unsigned char)s[i + 3] & 0x3Fu); l = 4;
            }
            if (cp < 512 && cp_to_byte[cp] >= 0) out_utf8.push_back((char)cp_to_byte[cp]);
            else out_utf8.append(s.data() + i, l);
            i += l;
        }
        // Validate UTF-8
        for (size_t i = 0; i < out_utf8.size(); ) {
            unsigned char c = (unsigned char)out_utf8[i];
            if (c < 0x80) { ++i; continue; }
            size_t len = ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : ((c & 0xF8) == 0xF0) ? 4 : 0;
            if (len == 0 || i + len > out_utf8.size()) return false;
            for (size_t k = 1; k < len; ++k) if (((unsigned char)out_utf8[i + k] & 0xC0) != 0x80) return false;
            i += len;
        }
        return true;
    };

    // 4. Select K_short = K_static + K_dyn_ring
    shortlist_k_        = shortlist_k;
    shortlist_dyn_cap_  = (shortlist_k >= 8192) ? std::min(1024, shortlist_k / 32) : 0;
    shortlist_static_k_ = shortlist_k_ - shortlist_dyn_cap_;
    shortlist_n_vocab_  = n_vocab;
    shortlist_src_lm_   = d_lm_head;
    shortlist_src_dt_   = lm_head_dt;
    shortlist_state_.assign((size_t)n_vocab, 0);
    shortlist_dyn_toks_.assign((size_t)shortlist_dyn_cap_, -1);
    shortlist_dyn_cursor_ = 0;

    std::vector<int32_t> selected_ids;
    selected_ids.reserve((size_t)shortlist_k_);
    auto add_static = [&](int32_t id) {
        if ((int)selected_ids.size() < shortlist_static_k_ && id >= 0 && id < n_vocab && shortlist_state_[(size_t)id] == 0) {
            shortlist_state_[(size_t)id] = 1;
            selected_ids.push_back(id);
        }
    };

    // Mandatory base: early byte/ASCII tokens (0..2047) + special/control tokens (248044..248085) + partial UTF-8 bytes
    for (int i = 0; i < std::min(2048, n_vocab); ++i) add_static(i);
    for (int i = 248044; i < std::min(248085, n_vocab); ++i) add_static(i);
    for (size_t i = 0; i < tok_types.size(); ++i) {
        if (tok_types[i] == 3 || tok_types[i] == 4) add_static((int32_t)i);
    }

    std::string u8;
    if (!tok_strs.empty()) {
        for (int i = 0; i < std::min(97500, n_vocab); ++i) {
            if (!decode_utf8(i, u8)) add_static(i);
        }

        // Partition remaining tokens into CJK (0..148275) vs EN/Code/Math (0..95726)
        struct Cand { float score; int32_t id; };
        std::vector<Cand> zh_cands, en_cands;
        const char* code_syms = "_\\{}[]()<>+-*/=$^|&~%#@`:\t\n;.,!?\"'0123456789";

        int zh_limit = std::min(148275, n_vocab);
        int en_limit = std::min(95726, n_vocab);
        std::vector<int32_t> zh_ids, en_ids;
        for (int i = 0; i < zh_limit; ++i) {
            if (shortlist_state_[(size_t)i] != 0 || !decode_utf8(i, u8)) continue;
            bool has_zh = false, bad = false;
            int cp_cnt = 0;
            for (size_t p = 0; p < u8.size(); ) {
                unsigned char c = (unsigned char)u8[p];
                uint32_t cp = c; size_t l = 1;
                if ((c & 0xE0) == 0xC0) { cp = ((c & 0x1Fu) << 6) | ((unsigned char)u8[p+1] & 0x3Fu); l = 2; }
                else if ((c & 0xF0) == 0xE0) { cp = ((c & 0x0Fu) << 12) | (((unsigned char)u8[p+1] & 0x3Fu) << 6) | ((unsigned char)u8[p+2] & 0x3Fu); l = 3; }
                else if ((c & 0xF8) == 0xF0) { cp = ((c & 0x07u) << 18) | (((unsigned char)u8[p+1] & 0x3Fu) << 12) | (((unsigned char)u8[p+2] & 0x3Fu) << 6) | ((unsigned char)u8[p+3] & 0x3Fu); l = 4; }
                p += l; ++cp_cnt;
                if (cp < 0x80) continue;
                if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
                    (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF00 && cp <= 0xFFEF)) {
                    has_zh = true; continue;
                }
                if ((cp >= 0x2000 && cp <= 0x2BFF) || (cp >= 0x0370 && cp <= 0x03FF)) continue;
                bad = true; break;
            }
            if (has_zh && !bad) zh_ids.push_back(i);
            else if (i < en_limit && !has_zh) {
                bool ok_en = true;
                for (size_t p = 0; p < u8.size(); ) {
                    unsigned char c = (unsigned char)u8[p];
                    uint32_t cp = c; size_t l = 1;
                    if ((c & 0xE0) == 0xC0) { cp = ((c & 0x1Fu) << 6) | ((unsigned char)u8[p+1] & 0x3Fu); l = 2; }
                    else if ((c & 0xF0) == 0xE0) { cp = ((c & 0x0Fu) << 12) | (((unsigned char)u8[p+1] & 0x3Fu) << 6) | ((unsigned char)u8[p+2] & 0x3Fu); l = 3; }
                    else if ((c & 0xF8) == 0xF0) { cp = ((c & 0x07u) << 18) | (((unsigned char)u8[p+1] & 0x3Fu) << 12) | (((unsigned char)u8[p+2] & 0x3Fu) << 6) | ((unsigned char)u8[p+3] & 0x3Fu); l = 4; }
                    p += l;
                    if (cp < 0x80 || (cp >= 0x2000 && cp <= 0x2BFF) || (cp >= 0x0370 && cp <= 0x03FF) ||
                        cp == 0xA0 || cp == 0xA7 || cp == 0xB0 || cp == 0xB1 || cp == 0xB2 ||
                        cp == 0xB3 || cp == 0xB5 || cp == 0xB7 || cp == 0xD7 || cp == 0xF7) continue;
                    ok_en = false; break;
                }
                if (ok_en) en_ids.push_back(i);
            }
        }

        zh_cands.reserve(zh_ids.size());
        for (size_t r = 0; r < zh_ids.size(); ++r) {
            int32_t tid = zh_ids[r];
            (void)decode_utf8(tid, u8);
            int cp_cnt = 0;
            for (unsigned char c : u8) if ((c & 0xC0) != 0x80 && c != ' ') ++cp_cnt;
            float zc = (float)((neg_cos[(size_t)tid] - mean_c) / std_c);
            float zipf = 2.6f / (1.0f + (float)r / 5000.0f) - 0.7f * ((float)r / std::max<float>(1.0f, (float)zh_ids.size()));
            float len_b = (cp_cnt <= 1) ? 0.80f : ((cp_cnt >= 3) ? -0.30f * (float)(cp_cnt - 2) : 0.0f);
            zh_cands.push_back({zc + 0.22f * cb_z[(size_t)tid] + zipf + len_b, tid});
        }
        std::sort(zh_cands.begin(), zh_cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });

        int zh_quota = std::min((int)zh_cands.size(), (int)(shortlist_k_ * 0.33));
        for (int i = 0; i < zh_quota; ++i) add_static(zh_cands[(size_t)i].id);

        en_cands.reserve(en_ids.size());
        for (size_t r = 0; r < en_ids.size(); ++r) {
            int32_t tid = en_ids[r];
            (void)decode_utf8(tid, u8);
            bool has_sym = false;
            for (char ch : u8) if (std::strchr(code_syms, ch)) { has_sym = true; break; }
            size_t st = 0; while (st < u8.size() && u8[st] == ' ') ++st;
            bool is_title = false, is_camel = false;
            if (!has_sym && u8.size() - st >= 2) {
                bool upper0 = (u8[st] >= 'A' && u8[st] <= 'Z');
                bool any_upper_rest = false, all_lower_rest = true;
                for (size_t p = st + 1; p < u8.size(); ++p) {
                    if (u8[p] >= 'A' && u8[p] <= 'Z') any_upper_rest = true;
                    if (!(u8[p] >= 'a' && u8[p] <= 'z')) all_lower_rest = false;
                }
                is_camel = any_upper_rest;
                is_title = (u8.size() - st >= 3) && upper0 && all_lower_rest;
            }
            float zc = (float)((neg_cos[(size_t)tid] - mean_c) / std_c);
            float zipf = 2.8f / (1.0f + (float)r / 6000.0f) - 0.7f * ((float)r / std::max<float>(1.0f, (float)en_ids.size()));
            float lex = has_sym ? 0.65f : (is_camel ? 0.30f : ((is_title && tid > 10000) ? -0.65f : 0.0f));
            en_cands.push_back({zc + 0.22f * cb_z[(size_t)tid] + zipf + lex, tid});
        }
        std::sort(en_cands.begin(), en_cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
        for (const auto& c : en_cands) {
            if ((int)selected_ids.size() >= shortlist_static_k_) break;
            add_static(c.id);
        }
    }

    // Fallback fill if tokenizer.q4e was unavailable or static budget still has room
    for (int i = 0; i < n_vocab && (int)selected_ids.size() < shortlist_static_k_; ++i) add_static(i);
    // Initialize dynamic ring slots with top remaining IDs (or valid IDs) so all K_short rows are valid Q4_0 weights
    for (int slot = 0; slot < shortlist_dyn_cap_; ++slot) {
        int32_t seed_id = (slot < n_vocab) ? slot : 0;
        shortlist_dyn_toks_[(size_t)slot] = seed_id;
        selected_ids.push_back(seed_id);
    }

    // 5. Allocate Q4_0 shortlist weights + IDs + TopK scratch on GPU and quantize one-time on GPU!
    size_t q4_bytes   = (size_t)shortlist_k_ * 64 * sizeof(BlockQ4_0);
    size_t ids_bytes  = (size_t)shortlist_k_ * sizeof(int32_t);
    size_t cand_bytes = (size_t)MAX_DFLASH_B * DFLASH_SHORT_CHUNKS * K_TOPK_FAST * sizeof(TopKLogitPair);
    Q4E_DF_CUDA_CHECK(cudaMalloc(&d_short_lm_head_q4_, q4_bytes));
    Q4E_DF_CUDA_CHECK(cudaMalloc(&d_short_ids_, ids_bytes));
    Q4E_DF_CUDA_CHECK(cudaMalloc(&d_short_topk_cand_, cand_bytes));
    shortlist_vram_bytes_ = q4_bytes + ids_bytes + cand_bytes;

    Q4E_DF_CUDA_CHECK(cudaMemcpyAsync(d_short_ids_, selected_ids.data(), ids_bytes, cudaMemcpyHostToDevice, stream));
    gpu_dflash_build_shortlist_q4_0(d_lm_head, lm_head_dt, d_short_ids_, d_short_lm_head_q4_, shortlist_k_, stream);
    Q4E_DF_CUDA_CHECK(cudaStreamSynchronize(stream));

    // Reclaim unused full-vocab draft logits scratch VRAM (~6.6 MB) when shortlist is active
    size_t want_logits_elems = (size_t)MAX_DFLASH_B * (size_t)shortlist_k_;
    if (draft_logits_elems_ > want_logits_elems) {
        if (d_draft_logits_) { cudaFree(d_draft_logits_); d_draft_logits_ = nullptr; }
        total_vram_bytes_ -= draft_logits_elems_ * sizeof(float);
        Q4E_DF_CUDA_CHECK(cudaMalloc(&d_draft_logits_, want_logits_elems * sizeof(float)));
        draft_logits_elems_ = want_logits_elems;
        total_vram_bytes_ += draft_logits_elems_ * sizeof(float);
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[q4e] DFlash2 Q4_0 draft vocab shortlist: K=%d (%d static + %d dynamic ring, %.2f MB VRAM) built in %.1f ms\n",
                shortlist_k_, shortlist_static_k_, shortlist_dyn_cap_, shortlist_vram_bytes_ / 1e6, ms);
}

void DFlash2Drafter::ingest_context_taps(const float* d_taps, int n_tokens, int start_pos, cudaStream_t stream) {
    if (!loaded_ || !d_taps || n_tokens <= 0) return;

    // Only the last `sliding_window` (2048) tokens can ever be attended to!
    if (n_tokens > cfg_.sliding_window) {
        int skip = n_tokens - cfg_.sliding_window;
        d_taps    += (size_t)skip * 10240;
        start_pos += skip;
        n_tokens   = cfg_.sliding_window;
    }

    for (int off = 0; off < n_tokens; off += CTX_BATCH_CAP) {
        int cur = std::min(CTX_BATCH_CAP, n_tokens - off);
        const float* src = d_taps + (size_t)off * 10240;

        gpu_linear(fc_w_, linear_dtype_, src, d_ctx_h_, cur, 2048, 10240, stream);
        gpu_dflash_rmsnorm(d_ctx_h_, hidden_norm_f32_, d_ctx_h_, cur, 2048, cfg_.rms_norm_eps, stream);

        for (int l = 0; l < 5; ++l) {
            const auto& L = layers_[(size_t)l];
            gpu_linear(L.kv_proj, linear_dtype_, d_ctx_h_, d_ctx_kv_, cur, 512, 2048, stream);
            gpu_dflash_store_ctx_kv(
                d_ctx_kv_, L.k_norm, d_inv_freq_, L.kv_k_ring, L.kv_v_ring,
                start_pos + off, cur, nullptr, cur, cfg_.rms_norm_eps, stream);
        }
    }
}

void DFlash2Drafter::enqueue_propose_body(
    int B,
    const float* d_pending_taps,
    const void* d_tok_embd_mapped,
    DType tok_embd_dt,
    int n_vocab,
    int pad_token_id,
    const void* d_lm_head,
    DType lm_head_dt,
    cudaStream_t stream) {
    const int gamma = B - 1;
    const bool use_nvfp4 = (linear_dtype_ == DType::NVFP4);

    static const bool prof_df = [] {
        const char* e = std::getenv("Q4E_PROF_DFLASH");
        return (e && *e && std::atoi(e) != 0);
    }();
    static cudaEvent_t ev[12]{};
    if (prof_df && !ev[0]) {
        for (int i = 0; i < 12; ++i) cudaEventCreate(&ev[i]);
    }
    auto ev_rec = [&](int idx) { if (prof_df) cudaEventRecord(ev[idx], stream); };

    ev_rec(0);
    Q4E_DF_CUDA_CHECK(cudaMemcpyAsync(d_params_, h_params_, sizeof(DFlashGraphParams),
                                      cudaMemcpyHostToDevice, stream));

    // 1. In-Graph Context KV Ingest for up to B newly verified Trunk tokens
    if (d_pending_taps != nullptr) {
        if (use_nvfp4) {
            gpu_linear(fc_w_, DType::NVFP4, d_pending_taps, d_ctx_h_, B, 2048, 10240, stream);
            gpu_dflash_rmsnorm_q8(d_ctx_h_, hidden_norm_f32_, d_ctx_h_, nullptr, B, 2048, cfg_.rms_norm_eps, d_params_, stream);
            for (int l = 0; l < 5; ++l) {
                const auto& L = layers_[(size_t)l];
                gpu_linear(L.kv_proj, DType::NVFP4, d_ctx_h_, d_ctx_kv_, B, 512, 2048, stream);
                gpu_dflash_store_ctx_kv(
                    d_ctx_kv_, L.k_norm, d_inv_freq_, L.kv_k_ring, L.kv_v_ring,
                    0, 0, d_params_, B, cfg_.rms_norm_eps, stream);
            }
        } else {
            gpu_dflash_quantize_q8_1(d_pending_taps, d_q8_taps_, B, 10240, d_params_, stream);
            gpu_dflash_linear_q8_0(fc_w_, d_q8_taps_, d_ctx_h_, B, 2048, 10240, d_params_, stream);
            gpu_dflash_rmsnorm_q8(d_ctx_h_, hidden_norm_f32_, nullptr, d_q8_act_, B, 2048, cfg_.rms_norm_eps, d_params_, stream);
            for (int l = 0; l < 5; ++l) {
                const auto& L = layers_[(size_t)l];
                gpu_dflash_linear_q8_0(L.kv_proj, d_q8_act_, d_ctx_kv_, B, 512, 2048, d_params_, stream);
                gpu_dflash_store_ctx_kv(
                    d_ctx_kv_, L.k_norm, d_inv_freq_, L.kv_k_ring, L.kv_v_ring,
                    0, 0, d_params_, B, cfg_.rms_norm_eps, stream);
            }
        }
    }
    ev_rec(1);

    // 2. Noise Block Input Embeddings [anchor_token, MASK x (B - 1)]
    if (d_tok_embd_mapped != nullptr) {
        gpu_tok_embd_gather(d_tok_embd_mapped, tok_embd_dt, d_params_->tokens,
                            d_res_, nullptr, B, n_vocab, pad_token_id, 2048, 4, stream);
    } else {
        Q4E_DF_CUDA_CHECK(cudaMemcpyAsync(d_res_, h_pin_tok_emb_, (size_t)B * 2048 * sizeof(float),
                                          cudaMemcpyHostToDevice, stream));
    }
    if (cfg_.input_embedding_scale != 1.0f) {
        gpu_dflash_scale_inplace(d_res_, cfg_.input_embedding_scale, B * 2048, stream);
    }

    // 3. Layer 0 Input RMSNorm -> FP32 + DFlashQ8_1 + 5 Causal Sliding-Window GQA + 2-Tap Dynamic Conv Layers
    gpu_dflash_rmsnorm_q8(d_res_, layers_[0].input_norm, d_norm_, d_q8_act_, B, 2048, cfg_.rms_norm_eps, nullptr, stream);

    for (int l = 0; l < 5; ++l) {
        const auto& L = layers_[(size_t)l];

        if (l == 0) ev_rec(5);
        // Attention Dynamic Conv Prepare (kernel_projection stays Q8_0 for acceptance rate!)
        gpu_dflash_linear_q8_0(L.attn_conv_proj, d_q8_act_, d_conv_coeff_, B, 512, 2048, nullptr, stream);
        if (use_nvfp4) {
            gpu_dflash_conv_prepare(d_norm_, d_conv_coeff_, L.attn_conv_base0, d_conv_mid_, B, 2048, stream);
            if (l == 0) ev_rec(6);

            // Fused QKV (NVFP4) + q/k RMSNorm + 128-dim NeOX RoPE + Sliding-Window GQA (-> FP32) + O Proj (NVFP4)
            gpu_linear(L.qkv_proj, DType::NVFP4, d_conv_mid_, d_qkv_, B, 2560, 2048, stream);
            gpu_dflash_qkv_rope_kv_store(
                d_qkv_, L.q_norm, L.k_norm, d_inv_freq_, d_q_, L.kv_k_ring, L.kv_v_ring,
                d_params_, B, cfg_.rms_norm_eps, stream);
            if (l == 0) ev_rec(7);
            gpu_dflash_gqa_attn(
                d_q_, L.kv_k_ring, L.kv_v_ring, d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                d_params_, B, cfg_.sliding_window, stream);
            if (l == 0) ev_rec(8);
            gpu_linear(L.o_proj, DType::NVFP4, d_attn_out_, d_proj_out_, B, 2048, 2048, stream);
        } else {
            gpu_dflash_conv_prepare_q8(d_norm_, d_conv_coeff_, L.attn_conv_base0, d_q8_act_, B, 2048, stream);
            if (l == 0) ev_rec(6);

            // Fused QKV (Q8_0) + q/k RMSNorm + 128-dim NeOX RoPE + Sliding-Window GQA (-> d_q8_act_) + O Proj (Q8_0)
            gpu_dflash_linear_q8_0(L.qkv_proj, d_q8_act_, d_qkv_, B, 2560, 2048, nullptr, stream);
            gpu_dflash_qkv_rope_kv_store(
                d_qkv_, L.q_norm, L.k_norm, d_inv_freq_, d_q_, L.kv_k_ring, L.kv_v_ring,
                d_params_, B, cfg_.rms_norm_eps, stream);
            if (l == 0) ev_rec(7);
            gpu_dflash_gqa_attn_q8(
                d_q_, L.kv_k_ring, L.kv_v_ring, d_part_m_, d_part_l_, d_part_o_, d_q8_act_,
                d_params_, B, cfg_.sliding_window, stream);
            if (l == 0) ev_rec(8);
            gpu_dflash_linear_q8_0(L.o_proj, d_q8_act_, d_proj_out_, B, 2048, 2048, nullptr, stream);
        }

        // Fused Attention Dynamic Conv Finish + Residual Add + Post-Attn RMSNorm (-> d_norm_ + d_q8_act_)
        gpu_dflash_conv_finish_add_rmsnorm_q8(
            d_proj_out_, d_conv_coeff_, L.attn_conv_base1, d_res_, L.post_attn_norm, d_norm_, d_q8_act_,
            B, 2048, cfg_.rms_norm_eps, stream);
        if (l == 0) ev_rec(9);

        // MLP Dynamic Conv Prepare (kernel_projection stays Q8_0 for acceptance rate!)
        gpu_dflash_linear_q8_0(L.mlp_conv_proj, d_q8_act_, d_conv_coeff_, B, 512, 2048, nullptr, stream);
        if (use_nvfp4) {
            gpu_dflash_conv_prepare(d_norm_, d_conv_coeff_, L.mlp_conv_base0, d_conv_mid_, B, 2048, stream);

            // Fused Blackwell NVFP4 SwiGLU MLP (gate + up + SiLU -> FP32 d_mlp_g_) + NVFP4 Down Proj
            gpu_shexp_gate_up_silu(L.gate_proj, DType::NVFP4, L.up_proj, DType::NVFP4,
                                   d_conv_mid_, d_mlp_g_, d_mlp_u_, B, 6144, 2048, stream);
            if (l == 0) ev_rec(10);
            gpu_linear(L.down_proj, DType::NVFP4, d_mlp_g_, d_proj_out_, B, 2048, 6144, stream);
        } else {
            gpu_dflash_conv_prepare_q8(d_norm_, d_conv_coeff_, L.mlp_conv_base0, d_q8_act_, B, 2048, stream);

            // Fused SwiGLU MLP (6144 -> d_q8_mlp_) + Down Proj
            gpu_dflash_gate_up_silu_q8(L.gate_proj, L.up_proj, d_q8_act_, d_q8_mlp_, B, 6144, 2048, stream);
            if (l == 0) ev_rec(10);
            gpu_dflash_linear_q8_0(L.down_proj, d_q8_mlp_, d_proj_out_, B, 2048, 6144, nullptr, stream);
        }

        // Fused MLP Dynamic Conv Finish + Residual Add + Next Input RMSNorm (or Final Norm -> d_q8_act_ on L4!)
        const float* next_nw = (l + 1 < 5) ? layers_[(size_t)(l + 1)].input_norm : final_norm_f32_;
        float* next_fp32_out = (l + 1 < 5) ? d_norm_ : nullptr;
        gpu_dflash_conv_finish_add_rmsnorm_q8(
            d_proj_out_, d_conv_coeff_, L.mlp_conv_base1, d_res_, next_nw, next_fp32_out, d_q8_act_,
            B, 2048, cfg_.rms_norm_eps, stream);
        if (l == 0) ev_rec(11);
    }

    // 4. Shared Target LM Head (Q4_0 Shortlist or Full Fallback) + Exact Top-32 + Selector Hidden Projection on rows 1..B-1!
    ev_rec(2);
    const DFlashQ8_1* d_pred_h_q8 = d_q8_act_ + 64;
    if (shortlist_k_ > 0 && d_short_lm_head_q4_ != nullptr && d_short_ids_ != nullptr) {
        gpu_dflash_shortlist_lm_head_topk32(
            d_short_lm_head_q4_, d_short_ids_, d_pred_h_q8,
            d_draft_logits_, d_short_topk_cand_, d_draft_topk_,
            gamma, shortlist_k_, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
    } else {
        // Full-vocab fallback requires FP32 d_pred_h; re-norm or run from d_norm_ if needed
        gpu_dflash_rmsnorm_q8(d_res_ + 2048, final_norm_f32_, d_norm_ + 2048, nullptr, gamma, 2048, cfg_.rms_norm_eps, nullptr, stream);
        const float* d_pred_h = d_norm_ + 2048;
        gpu_linear(d_lm_head, lm_head_dt, d_pred_h, d_draft_logits_, gamma, n_vocab, 2048, stream);
        gpu_dflash_logits_transform(d_draft_logits_, cfg_.output_multiplier, cfg_.final_logit_softcapping,
                                    gamma * n_vocab, stream);
        gpu_topk32_batch(d_draft_logits_, gamma, n_vocab, d_draft_topk_, stream);
    }
    ev_rec(3);
    gpu_dflash_linear_q8_0(sel_hidden_proj_q8_, d_pred_h_q8, d_sel_h_, gamma, 256, 2048, nullptr, stream);

    Q4E_DF_CUDA_CHECK(cudaMemcpyAsync(h_pin_topk_, d_draft_topk_,
                                      (size_t)gamma * K_TOPK_FAST * sizeof(TopKLogitPair),
                                      cudaMemcpyDeviceToHost, stream));
    Q4E_DF_CUDA_CHECK(cudaMemcpyAsync(h_pin_sel_h_, d_sel_h_,
                                      (size_t)gamma * 256 * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
    ev_rec(4);
    if (prof_df) {
        cudaStreamSynchronize(stream);
        float t_ctx = 0, t_layers = 0, t_short = 0, t_tail = 0, t_tot = 0;
        float l_conv = 0, l_qkv = 0, l_gqa = 0, l_o = 0, l_gu = 0, l_dn = 0;
        cudaEventElapsedTime(&t_ctx,    ev[0], ev[1]);
        cudaEventElapsedTime(&t_layers, ev[1], ev[2]);
        cudaEventElapsedTime(&t_short,  ev[2], ev[3]);
        cudaEventElapsedTime(&t_tail,   ev[3], ev[4]);
        cudaEventElapsedTime(&t_tot,    ev[0], ev[4]);
        cudaEventElapsedTime(&l_conv,   ev[5], ev[6]);
        cudaEventElapsedTime(&l_qkv,    ev[6], ev[7]);
        cudaEventElapsedTime(&l_gqa,    ev[7], ev[8]);
        cudaEventElapsedTime(&l_o,      ev[8], ev[9]);
        cudaEventElapsedTime(&l_gu,     ev[9], ev[10]);
        cudaEventElapsedTime(&l_dn,     ev[10], ev[11]);
        std::fprintf(stderr, "  [df-ops B=%d] ctx=%.0f layers=%.0f (L0: conv=%.0f qkv=%.0f gqa=%.0f o=%.0f gu=%.0f dn=%.0f) short=%.0f tail=%.0f | tot=%.0fus\n",
                     B, t_ctx * 1000.0f, t_layers * 1000.0f,
                     l_conv * 1000.0f, l_qkv * 1000.0f, l_gqa * 1000.0f, l_o * 1000.0f, l_gu * 1000.0f, l_dn * 1000.0f,
                     t_short * 1000.0f, t_tail * 1000.0f, t_tot * 1000.0f);
    }
}

int DFlash2Drafter::propose_block(
    int B,
    int32_t anchor_token,
    int draft_pos,
    int pending_ctx_pos,
    int pending_ctx_len,
    const float* d_pending_taps,
    const void* d_tok_embd_mapped,
    const uint8_t* h_tok_embd_base,
    DType tok_embd_dt,
    int n_vocab,
    int pad_token_id,
    const void* d_lm_head,
    DType lm_head_dt,
    float temperature,
    float dflash_min_p,
    std::mt19937_64& rng,
    int32_t* out_drafts,
    std::vector<std::pair<int32_t, float>>* out_draft_dists,
    cudaStream_t stream) {
    if (!loaded_ || B < 2) return 0;
    B = std::min(B, MAX_DFLASH_B);
    const int gamma = B - 1;

    // If anchor_token is outside the static+dynamic shortlist, admit it into the dynamic ring (~1.5 us)!
    if (shortlist_dyn_cap_ > 0 && d_short_lm_head_q4_ != nullptr &&
        anchor_token >= 0 && anchor_token < shortlist_n_vocab_ &&
        shortlist_state_[(size_t)anchor_token] == 0 &&
        shortlist_src_lm_ != nullptr) {
        int slot_local = shortlist_dyn_cursor_;
        shortlist_dyn_cursor_ = (slot_local + 1) % shortlist_dyn_cap_;
        int32_t old_tok = shortlist_dyn_toks_[(size_t)slot_local];
        if (old_tok >= 0 && old_tok < shortlist_n_vocab_ && shortlist_state_[(size_t)old_tok] == 2) {
            shortlist_state_[(size_t)old_tok] = 0;
        }
        shortlist_dyn_toks_[(size_t)slot_local] = anchor_token;
        shortlist_state_[(size_t)anchor_token] = 2;
        gpu_dflash_update_shortlist_slot_q4_0(
            shortlist_src_lm_, shortlist_src_dt_, anchor_token,
            shortlist_static_k_ + slot_local, d_short_lm_head_q4_, d_short_ids_, stream);
    }

    // If pending_ctx_len > B (e.g. after 9-token suffix lookup or reduced tail B), flush eagerly before graph!
    if (pending_ctx_len > B && d_pending_taps != nullptr) {
        ingest_context_taps(d_pending_taps, pending_ctx_len, pending_ctx_pos, stream);
        pending_ctx_len = 0;
    }

    h_params_->ctx_pos   = pending_ctx_pos;
    h_params_->ctx_len   = (d_pending_taps != nullptr) ? pending_ctx_len : 0;
    h_params_->draft_pos = draft_pos;
    h_params_->pad0      = 0;
    h_params_->tokens[0] = anchor_token;
    for (int j = 1; j < MAX_DFLASH_B; ++j) h_params_->tokens[j] = cfg_.mask_token_id;

    if (d_tok_embd_mapped == nullptr && h_tok_embd_base != nullptr) {
        size_t row_b = dtype_row_bytes(tok_embd_dt, 2048);
        for (int j = 0; j < B; ++j) {
            int32_t tid = h_params_->tokens[j];
            if (tid < 0 || tid >= n_vocab) tid = pad_token_id;
            dequant_row(tok_embd_dt, h_tok_embd_base + (size_t)tid * row_b, h_pin_tok_emb_ + (size_t)j * 2048, 2048);
        }
    }

    const uint64_t cur_gen = gpu_scratch_generation();
    if (graph_gen_ != cur_gen) {
        destroy_graphs();
        graph_gen_ = cur_gen;
    }

    static const bool prof_df_no_graph = [] {
        const char* e = std::getenv("Q4E_PROF_DFLASH");
        return (e && *e && std::atoi(e) != 0);
    }();
    if (d_pending_taps != nullptr && !prof_df_no_graph) {
        if (!graphs_[B] || graph_taps_ptr_[B] != d_pending_taps) {
            if (graphs_[B]) { cudaGraphExecDestroy(graphs_[B]); graphs_[B] = nullptr; }
            Q4E_DF_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaGraph_t g = nullptr;
            Q4E_DF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            enqueue_propose_body(B, d_pending_taps, d_tok_embd_mapped, tok_embd_dt,
                                 n_vocab, pad_token_id, d_lm_head, lm_head_dt, stream);
            Q4E_DF_CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            Q4E_DF_CUDA_CHECK(cudaGraphInstantiate(&graphs_[B], g, nullptr, nullptr, 0));
            Q4E_DF_CUDA_CHECK(cudaGraphDestroy(g));
            graph_taps_ptr_[B] = d_pending_taps;
        }
        Q4E_DF_CUDA_CHECK(cudaGraphLaunch(graphs_[B], stream));
    } else {
        enqueue_propose_body(B, d_pending_taps, d_tok_embd_mapped, tok_embd_dt,
                             n_vocab, pad_token_id, d_lm_head, lm_head_dt, stream);
    }

    Q4E_DF_CUDA_CHECK(cudaStreamSynchronize(stream));

    // Ultra-Fast AVX-512 CandidateSelector Path Walk on Host-RAM Codebooks (~2.5 us for all 7 tokens!)
    const int top_k = cfg_.selector_top_k; // 16
    int32_t pred_id = std::clamp(anchor_token, 0, cfg_.vocab_size - 1);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    float surv = 1.0f;
    int out_count = 0;

    for (int pos = 0; pos < gamma; ++pos) {
        if (pos > 0 && dflash_min_p > 0.0f && surv < dflash_min_p) {
            break;
        }
        const TopKLogitPair* tk_row = h_pin_topk_  + (size_t)pos * K_TOPK_FAST;
        const float*         h_row  = h_pin_sel_h_ + (size_t)pos * 256;
        const uint16_t*      p_cb   = pred_codebook_bf16_.data() + (size_t)pred_id * 256;

        float scores[16];
        int32_t cids[16];

#if defined(__AVX512F__)
        __m512 ph[16];
        for (int g = 0; g < 16; ++g) {
            ph[g] = _mm512_mul_ps(load_bf16x16_avx512(p_cb + g * 16), _mm512_loadu_ps(h_row + g * 16));
        }
        for (int k = 0; k < top_k; ++k) {
            int32_t cid = std::clamp(tk_row[k].id, 0, cfg_.vocab_size - 1);
            cids[k] = cid;
            const uint16_t* s_cb = succ_codebook_bf16_.data() + (size_t)cid * 256;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (int g = 0; g < 16; g += 2) {
                acc0 = _mm512_fmadd_ps(ph[g],     load_bf16x16_avx512(s_cb + g * 16),       acc0);
                acc1 = _mm512_fmadd_ps(ph[g + 1], load_bf16x16_avx512(s_cb + (g + 1) * 16), acc1);
            }
            float dot = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            scores[k] = tk_row[k].val + dot;
        }
#else
        float ph[256];
        for (int r = 0; r < 256; ++r) ph[r] = bf16_to_fp32(p_cb[r]) * h_row[r];
        for (int k = 0; k < top_k; ++k) {
            int32_t cid = std::clamp(tk_row[k].id, 0, cfg_.vocab_size - 1);
            cids[k] = cid;
            const uint16_t* s_cb = succ_codebook_bf16_.data() + (size_t)cid * 256;
            float dot = 0.0f;
            for (int r = 0; r < 256; ++r) dot += ph[r] * bf16_to_fp32(s_cb[r]);
            scores[k] = tk_row[k].val + dot;
        }
#endif

        // Temperature-1.0 canonical draft confidence (works identically for greedy T=0 and T>0!)
        float mx1 = scores[0];
        for (int k = 1; k < top_k; ++k) mx1 = std::max(mx1, scores[k]);
        float sum1 = 0.0f;
        for (int k = 0; k < top_k; ++k) sum1 += std::exp(scores[k] - mx1);

        int chosen = 0;
        if (temperature <= 0.0f) {
            float best_s = scores[0];
            for (int k = 1; k < top_k; ++k) {
                if (scores[k] > best_s) { best_s = scores[k]; chosen = k; }
            }
        } else {
            float inv_t = 1.0f / temperature;
            float mx = scores[0] * inv_t;
            for (int k = 1; k < top_k; ++k) mx = std::max(mx, scores[k] * inv_t);
            float q[16];
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                q[k] = std::exp(scores[k] * inv_t - mx);
                sum += q[k];
            }
            float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / (float)top_k);
            for (int k = 0; k < top_k; ++k) q[k] *= inv_sum;

            float r = u01(rng);
            float cdf = 0.0f;
            chosen = top_k - 1;
            for (int k = 0; k < top_k; ++k) {
                cdf += q[k];
                if (r <= cdf) { chosen = k; break; }
            }
            if (out_draft_dists != nullptr) {
                auto& dist = out_draft_dists[pos];
                dist.clear();
                dist.reserve((size_t)top_k);
                for (int k = 0; k < top_k; ++k) dist.emplace_back(cids[k], q[k]);
            }
        }

        float p1_chosen = (sum1 > 0.0f) ? (std::exp(scores[chosen] - mx1) / sum1) : 0.0f;
        surv *= p1_chosen;
        pred_id = cids[chosen];
        out_drafts[pos] = pred_id;
        out_count = pos + 1;
    }

    return out_count;
}

void DFlash2Drafter::save_kv_snapshot(int pos, std::vector<uint8_t>& out_k, std::vector<uint8_t>& out_v) const {
    out_k.clear();
    out_v.clear();
    if (!loaded_ || pos <= 0) return;

    const int n_slots = std::min(pos, DFLASH_KV_RING);
    const size_t row_bytes   = 2 * 128 * sizeof(uint16_t); // 512 B/slot
    const size_t layer_bytes = (size_t)n_slots * row_bytes;
    out_k.resize(5 * layer_bytes);
    out_v.resize(5 * layer_bytes);

    for (int l = 0; l < 5; ++l) {
        Q4E_DF_CUDA_CHECK(cudaMemcpy(out_k.data() + (size_t)l * layer_bytes,
                                     layers_[(size_t)l].kv_k_ring, layer_bytes, cudaMemcpyDeviceToHost));
        Q4E_DF_CUDA_CHECK(cudaMemcpy(out_v.data() + (size_t)l * layer_bytes,
                                     layers_[(size_t)l].kv_v_ring, layer_bytes, cudaMemcpyDeviceToHost));
    }
}

void DFlash2Drafter::restore_kv_snapshot(int pos, const std::vector<uint8_t>& in_k, const std::vector<uint8_t>& in_v, cudaStream_t stream) {
    if (!loaded_ || pos <= 0 || in_k.empty() || in_k.size() != in_v.size()) return;

    const int n_slots = std::min(pos, DFLASH_KV_RING);
    const size_t row_bytes   = 2 * 128 * sizeof(uint16_t);
    const size_t layer_bytes = (size_t)n_slots * row_bytes;
    if (in_k.size() < 5 * layer_bytes) return;

    for (int l = 0; l < 5; ++l) {
        Q4E_DF_CUDA_CHECK(cudaMemcpyAsync(layers_[(size_t)l].kv_k_ring,
                                          in_k.data() + (size_t)l * layer_bytes,
                                          layer_bytes, cudaMemcpyHostToDevice, stream));
        Q4E_DF_CUDA_CHECK(cudaMemcpyAsync(layers_[(size_t)l].kv_v_ring,
                                          in_v.data() + (size_t)l * layer_bytes,
                                          layer_bytes, cudaMemcpyHostToDevice, stream));
    }
    Q4E_DF_CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace q4e
