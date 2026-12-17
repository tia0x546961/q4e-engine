#pragma once

#include "q4e/cuda_kernels.cuh"
#include "q4e/pack_format.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace q4e {

static constexpr int MAX_DFLASH_B   = 8;
static constexpr int DFLASH_KV_RING = 4096; // Power-of-2 >= sliding_window (2048) + MAX_DFLASH_B
static constexpr int DFLASH_KV_MASK = DFLASH_KV_RING - 1;
static constexpr int DFLASH_SPLITS       = 16;
static constexpr int DFLASH_SHORT_CHUNKS = 52; // 2x 26 SMs on Blackwell sm_120a (0 wave tail!)

struct DFlash2Config {
    int   hidden_size             = 2048;
    int   intermediate_size       = 6144;
    int   num_layers              = 5;
    int   vocab_size              = 248320;
    int   num_heads               = 16;
    int   num_kv_heads            = 2;
    int   head_dim                = 128;
    int   sliding_window          = 2048;
    float rms_norm_eps            = 1e-6f;
    float rope_theta              = 10000000.0f;
    int   block_size              = 8;
    int   mask_token_id           = 248077;
    int   conv_kernel_size        = 2;
    int   conv_group_size         = 16;
    int   selector_rank           = 256;
    int   selector_top_k          = 16;
    float output_multiplier       = 1.0f;
    float final_logit_softcapping = 0.0f;
    float input_embedding_scale   = 1.0f;
    std::vector<int> target_layer_ids = {19, 23, 27, 31, 35};
};

struct alignas(64) DFlashGraphParams {
    int32_t ctx_pos;
    int32_t ctx_len;
    int32_t draft_pos;
    int32_t pad0;
    int32_t tokens[MAX_DFLASH_B];
};

struct alignas(4) DFlashQ8_1 {
    float  d;
    int8_t qs[32];
};
static_assert(sizeof(DFlashQ8_1) == 36);

// Dedicated Blackwell sm_120a DFlash 2 CUDA Kernels (implemented in src/dflash2_kernels.cu)
void gpu_dflash_store_tap(
    const float* d_mixed_src, float* d_taps_dst,
    int n_rows, int tap_slot, int n_taps, int n_embd, cudaStream_t stream);

void gpu_dflash_rmsnorm(
    const float* d_x, const float* d_w, float* d_y,
    int n_rows, int n_embd, float eps, cudaStream_t stream);

void gpu_dflash_rmsnorm_q8(
    const float* d_x, const float* d_w, float* d_y_opt, DFlashQ8_1* d_q8_out,
    int n_rows, int n_embd, float eps, const DFlashGraphParams* d_params, cudaStream_t stream);

void gpu_dflash_quantize_q8_1(
    const float* d_x, DFlashQ8_1* d_q8_out,
    int max_rows, int n_cols, const DFlashGraphParams* d_params, cudaStream_t stream);

void gpu_dflash_scale_inplace(
    float* d_x, float scale, int n_elems, cudaStream_t stream);

void gpu_dflash_conv_prepare(
    const float* d_x, const float* d_coeffs, const float* d_base0,
    float* d_out, int B, int n_embd, cudaStream_t stream);

void gpu_dflash_conv_prepare_q8(
    const float* d_x, const float* d_coeffs, const float* d_base0,
    DFlashQ8_1* d_q8_out, int B, int n_embd, cudaStream_t stream);

void gpu_dflash_conv_finish_add_rmsnorm(
    const float* d_x, const float* d_coeffs, const float* d_base1,
    float* d_residual_inout, const float* d_next_norm_w, float* d_norm_out,
    int B, int n_embd, float eps, cudaStream_t stream);

void gpu_dflash_conv_finish_add_rmsnorm_q8(
    const float* d_x, const float* d_coeffs, const float* d_base1,
    float* d_residual_inout, const float* d_next_norm_w, float* d_norm_out,
    DFlashQ8_1* d_q8_out, int B, int n_embd, float eps, cudaStream_t stream);

void gpu_dflash_store_ctx_kv(
    const float* d_ctx_kv, const float* d_k_norm, const float* d_inv_freq,
    uint16_t* d_k_ring, uint16_t* d_v_ring,
    int start_pos, int M_ctx, const DFlashGraphParams* d_params,
    int max_rows, float eps, cudaStream_t stream);

void gpu_dflash_qkv_rope_kv_store(
    const float* d_qkv, const float* d_q_norm, const float* d_k_norm, const float* d_inv_freq,
    float* d_q_out, uint16_t* d_k_ring, uint16_t* d_v_ring,
    const DFlashGraphParams* d_params, int B, float eps, cudaStream_t stream);

void gpu_dflash_gqa_attn(
    const float* d_q, const uint16_t* d_k_ring, const uint16_t* d_v_ring,
    float* d_part_m, float* d_part_l, float* d_part_o, float* d_attn_out,
    const DFlashGraphParams* d_params, int B, int sliding_window, cudaStream_t stream);

void gpu_dflash_gqa_attn_q8(
    const float* d_q, const uint16_t* d_k_ring, const uint16_t* d_v_ring,
    float* d_part_m, float* d_part_l, float* d_part_o, DFlashQ8_1* d_q8_out,
    const DFlashGraphParams* d_params, int B, int sliding_window, cudaStream_t stream);

void gpu_dflash_linear_q8_0(
    const void* d_w_q8, const DFlashQ8_1* d_x_q8, float* d_y,
    int M, int N, int K, const DFlashGraphParams* d_params, cudaStream_t stream);

void gpu_dflash_gate_up_silu_q8(
    const void* d_w_gate_q8, const void* d_w_up_q8,
    const DFlashQ8_1* d_x_q8, DFlashQ8_1* d_mlp_q8_out,
    int B, int n_ff, int n_embd, cudaStream_t stream);

void gpu_dflash_logits_transform(
    float* d_logits, float multiplier, float softcap, int n_elems, cudaStream_t stream);

void gpu_dflash_compute_lm_head_cone(
    const void* d_lm_head, DType lm_head_dt, int n_vocab,
    float* d_tail_mean_scratch, float* d_neg_cos_out, cudaStream_t stream);

void gpu_dflash_build_shortlist_q4_0(
    const void* d_lm_head, DType lm_head_dt, const int32_t* d_short_ids,
    BlockQ4_0* d_short_q4_out, int shortlist_k, cudaStream_t stream);

void gpu_dflash_update_shortlist_slot_q4_0(
    const void* d_lm_head, DType lm_head_dt, int32_t vocab_id, int32_t slot_idx,
    BlockQ4_0* d_short_q4_inout, int32_t* d_short_ids_inout, cudaStream_t stream);

void gpu_dflash_shortlist_lm_head_topk32(
    const BlockQ4_0* d_short_q4, const int32_t* d_short_ids, const DFlashQ8_1* d_pred_h_q8,
    float* d_short_logits_scratch, TopKLogitPair* d_cand_scratch, TopKLogitPair* d_topk_out,
    int gamma, int shortlist_k, float multiplier, float softcap, cudaStream_t stream);

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    void load(const std::string& dir_path, cudaStream_t stream);
    void unload();
    bool is_loaded() const { return loaded_; }
    const DFlash2Config& config() const { return cfg_; }
    size_t vram_bytes() const { return total_vram_bytes_; }
    size_t ram_bytes() const { return total_ram_bytes_; }
    int    shortlist_size() const { return shortlist_k_; }
    DType  weight_dtype() const { return linear_dtype_; }

    void destroy_graphs();

    // Build Q4_0 Top-K multilingual (English + Code + Math + CJK/Chinese + Special) draft vocab shortlist
    // from target `d_lm_head`. If `shortlist_k <= 0 || shortlist_k >= n_vocab`, keeps full `d_lm_head` fallback.
    void init_vocab_shortlist(
        const std::string& dflash_dir,
        const void* d_lm_head,
        DType lm_head_dt,
        int n_vocab,
        int shortlist_k = 40960,
        cudaStream_t stream = nullptr);

    // Ingest `n_tokens` trunk context taps `[n_tokens, 10240]` FP32 at sequence positions `[start_pos .. start_pos + n_tokens - 1]`.
    // Used at the end of prefill chunks (up to 2048 tail tokens) and before prefix snapshots.
    void ingest_context_taps(const float* d_taps, int n_tokens, int start_pos, cudaStream_t stream);

    // Propose `B - 1` parallel draft tokens (`2 <= B <= MAX_DFLASH_B`) in a single CUDA Graph launch + 2.5 us AVX-512 path walk!
    // Optionally ingests `pending_ctx_len` (`0 <= pending_ctx_len <= MAX_DFLASH_B`) verified taps from `d_pending_taps` inside the SAME graph!
    int propose_block(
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
        cudaStream_t stream);

    // Save / restore sliding-window KV ring buffer for multi-turn PrefixCache
    void save_kv_snapshot(int pos, std::vector<uint8_t>& out_k, std::vector<uint8_t>& out_v) const;
    void restore_kv_snapshot(int pos, const std::vector<uint8_t>& in_k, const std::vector<uint8_t>& in_v, cudaStream_t stream);

private:
    struct LayerGPU {
        const float* input_norm     = nullptr; // [2048] FP32
        const float* post_attn_norm = nullptr; // [2048] FP32
        const float* q_norm         = nullptr; // [128]  FP32
        const float* k_norm         = nullptr; // [128]  FP32

        const void*  attn_conv_proj  = nullptr; // [512, 2048] Q8_0
        const float* attn_conv_base0 = nullptr; // [2, 2048]   FP32
        const float* attn_conv_base1 = nullptr; // [2, 2048]   FP32

        const void*  qkv_proj = nullptr; // [2560, 2048] NVFP4 or Q8_0 (Q[2048] | K[256] | V[256])
        const void*  kv_proj  = nullptr; // [512, 2048]  NVFP4 or Q8_0 pointer into qkv_proj + 2048 rows!
        const void*  o_proj   = nullptr; // [2048, 2048] NVFP4 or Q8_0

        const void*  mlp_conv_proj  = nullptr; // [512, 2048] Q8_0
        const float* mlp_conv_base0 = nullptr; // [2, 2048]   FP32
        const float* mlp_conv_base1 = nullptr; // [2, 2048]   FP32

        const void*  gate_proj = nullptr; // [6144, 2048] NVFP4 or Q8_0
        const void*  up_proj   = nullptr; // [6144, 2048] NVFP4 or Q8_0
        const void*  down_proj = nullptr; // [2048, 6144] NVFP4 or Q8_0

        uint16_t* kv_k_ring = nullptr; // [DFLASH_KV_RING, 2, 128] BF16
        uint16_t* kv_v_ring = nullptr; // [DFLASH_KV_RING, 2, 128] BF16
    };

    bool          loaded_           = false;
    DFlash2Config cfg_{};
    DType         linear_dtype_     = DType::NVFP4;
    size_t        total_vram_bytes_ = 0;
    size_t        total_ram_bytes_  = 0;

    // Contiguous GPU weight & KV allocations
    uint8_t*  weights_vram_ = nullptr;
    uint16_t* kv_pool_vram_ = nullptr;
    float*    d_inv_freq_   = nullptr; // [64] FP32

    const void*  fc_w_                = nullptr; // [2048, 10240] NVFP4 or Q8_0
    const float* hidden_norm_f32_     = nullptr; // [2048] FP32
    const float* final_norm_f32_      = nullptr; // [2048] FP32
    const void*  sel_hidden_proj_q8_  = nullptr; // [256, 2048] Q8_0
    std::vector<LayerGPU> layers_;

    // Host-RAM BF16 Codebooks (0 MB VRAM! Sparse 17-row AVX-512 lookup per token!)
    std::vector<uint16_t> pred_codebook_bf16_; // [vocab_size, 256]
    std::vector<uint16_t> succ_codebook_bf16_; // [vocab_size, 256]

    // Permanent GPU scratch buffers (sized for MAX_DFLASH_B = 8 + 256-row prefill context batching -> ~2.6 MiB total!)
    static constexpr int CTX_BATCH_CAP = 256;
    DFlashGraphParams* h_params_       = nullptr;
    DFlashGraphParams* d_params_       = nullptr;
    float*             h_pin_tok_emb_  = nullptr; // [MAX_DFLASH_B, 2048] fallback if tok_embd unmapped
    TopKLogitPair*     h_pin_topk_     = nullptr; // [MAX_DFLASH_B * K_TOPK_FAST]
    float*             h_pin_sel_h_    = nullptr; // [MAX_DFLASH_B * 256]

    float*         d_ctx_h_        = nullptr; // [CTX_BATCH_CAP, 2048]
    float*         d_ctx_kv_       = nullptr; // [CTX_BATCH_CAP, 512]
    float*         d_res_          = nullptr; // [MAX_DFLASH_B, 2048]
    float*         d_norm_         = nullptr; // [MAX_DFLASH_B, 2048]
    float*         d_conv_coeff_   = nullptr; // [MAX_DFLASH_B, 512]
    float*         d_conv_mid_     = nullptr; // [MAX_DFLASH_B, 2048]
    float*         d_qkv_          = nullptr; // [MAX_DFLASH_B, 2560]
    float*         d_q_            = nullptr; // [MAX_DFLASH_B, 2048]
    float*         d_attn_out_     = nullptr; // [MAX_DFLASH_B, 2048]
    float*         d_proj_out_     = nullptr; // [MAX_DFLASH_B, 2048]
    float*         d_mlp_g_        = nullptr; // [MAX_DFLASH_B, 6144]
    float*         d_mlp_u_        = nullptr; // [MAX_DFLASH_B, 6144]
    float*         d_part_m_       = nullptr; // [DFLASH_SPLITS * 16 * MAX_DFLASH_B]
    float*         d_part_l_       = nullptr; // [DFLASH_SPLITS * 16 * MAX_DFLASH_B]
    float*         d_part_o_       = nullptr; // [DFLASH_SPLITS * 16 * MAX_DFLASH_B * 128]
    float*         d_draft_logits_ = nullptr; // [MAX_DFLASH_B, shortlist_k_ or vocab_size]
    size_t         draft_logits_elems_ = 0;
    TopKLogitPair* d_draft_topk_   = nullptr; // [MAX_DFLASH_B * K_TOPK_FAST]
    float*         d_sel_h_        = nullptr; // [MAX_DFLASH_B * 256]

    // Pre-allocated DFlashQ8_1 activation buffers (fused directly into producer kernels inside CUDA Graph!)
    DFlashQ8_1*    d_q8_taps_      = nullptr; // [MAX_DFLASH_B, 320] (10240 / 32)
    DFlashQ8_1*    d_q8_act_       = nullptr; // [MAX_DFLASH_B, 64]  (2048 / 32)
    DFlashQ8_1*    d_q8_mlp_       = nullptr; // [MAX_DFLASH_B, 192] (6144 / 32)

    // Q4_0 Top-K Multilingual + Dynamic Context Ring Vocab Shortlist
    int            shortlist_k_          = 0;
    int            shortlist_static_k_   = 0;
    int            shortlist_dyn_cap_    = 0;
    int            shortlist_dyn_cursor_ = 0;
    int            shortlist_n_vocab_    = 0;
    const void*    shortlist_src_lm_     = nullptr;
    DType          shortlist_src_dt_     = DType::F32;
    size_t         shortlist_vram_bytes_ = 0;
    BlockQ4_0*     d_short_lm_head_q4_   = nullptr; // [shortlist_k_ * 64]
    int32_t*       d_short_ids_          = nullptr; // [shortlist_k_]
    TopKLogitPair* d_short_topk_cand_    = nullptr; // [MAX_DFLASH_B * 32 * K_TOPK_FAST]
    std::vector<uint8_t> shortlist_state_;          // [n_vocab] 0=out, 1=static, 2=dynamic
    std::vector<int32_t> shortlist_dyn_toks_;       // [shortlist_dyn_cap_]

    // Per-block-size CUDA Graphs (B = 2..8)
    cudaGraphExec_t graphs_[MAX_DFLASH_B + 1]{};
    const float*    graph_taps_ptr_[MAX_DFLASH_B + 1]{};
    uint64_t        graph_gen_ = 0;

    void free_shortlist();

    void enqueue_propose_body(
        int B,
        const float* d_pending_taps,
        const void* d_tok_embd_mapped,
        DType tok_embd_dt,
        int n_vocab,
        int pad_token_id,
        const void* d_lm_head,
        DType lm_head_dt,
        cudaStream_t stream);
};

} // namespace q4e
