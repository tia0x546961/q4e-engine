#pragma once

#include "q4e/cpu_moe.hpp"
#include "q4e/cuda_kernels.cuh"
#include "q4e/dflash2.hpp"
#include "q4e/pack_format.hpp"
#include "q4e/ple_store.hpp"
#include "q4e/sam_lookup.hpp"
#include "q4e/tokenizer.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4e {

struct EngineOptions {
    std::string pack_dir;
    std::string profile_path;      // optional expert-profile-40x256.bin or custom heat map
    std::string lora_gguf_path;    // optional dynamic LoRA GGUF (dense layers)
    std::string cvec_gguf_path;    // optional dynamic control vector GGUF
    float       lora_scale = 1.0f;
    float       cvec_scale = 1.0f;

    int    max_ctx         = 32768; // total max context (up to 262144 with RAM KV spill!)
    int    vram_kv_cap     = 32768; // tokens kept in VRAM KV before spilling to pinned RAM
    int    kv_quant        = 1;     // KV cache format: 0=FP16, 1=Q8_0 (53% VRAM), 2=Q4_0 (28% VRAM!)
    int    hot_vram_mb     = 5600;  // target VRAM budget reserved for Exclusive Hot Experts (auto-clamped to safe VRAM floor)
    int    ple_cache_mb    = 256;   // RAM LRU cache for PLE rows
    int    cpu_threads     = 8;     // ALL 8 physical Zen 4 cores (caller on core 0 + 7 pinned workers on cores 1..7)
    bool   enable_mtp      = true;  // load blk.40 MTP speculative layer if present (100% VRAM!)
    int    mtp_draft_k     = 2;     // max MTP speculative draft tokens per round (0=off, 1..4)
    float  mtp_min_p       = 0.55f; // confidence early-exit threshold for chained MTP drafts (0=disabled)
    std::string dflash_dir;         // optional DFlash 2 block-diffusion speculative drafter dir (replaces blk.40 MTP!)
    int    dflash_block    = 5;     // DFlash 2 block size B in [2..8] (1 anchor + B-1 parallel draft tokens)
    float  dflash_min_p    = 0.0f;  // lossless cumulative confidence early-truncation threshold for DFlash 2 (0=off)
    bool   dflash_adaptive = true;  // 10-round sliding-window adaptive DFlash 2 block size B
    int    dflash_shortlist = 40960;// DFlash 2 Q4_0 draft vocab shortlist size (0 or >=n_vocab = full lm_head)
    float  cold_skip_min_w = 0.0f;  // cache-aware cold expert router skip threshold for rank k>=1 (0=off)
    int    lookup_max_t    = 12;    // max verify tokens (1+drafts) for prompt/history suffix lookup & hybrid relay (0=off)
    bool   enable_dynamic_hot = true;  // Live zero-stall ADAPT_FETCH read-only VRAM cache promotion
    bool   use_cold_q3k    = false; // P1 (opt-in via --cold-q3k): load experts_cold_q3k.q4e, saves ~5.7 GiB DDR5 but fails KL gate (meanKL 0.169 vs 0.041)
    bool   use_mapped_sync = true;  // M2: zero-copy pinned mapped buffers for GPU<->CPU MoE
    bool   force_gpu_moe   = false; // Debug: force all experts onto GPU staging for exact parity A/B
};

struct SamplingParams {
    float   temperature    = 0.0f;  // 0 = greedy argmax
    float   top_p          = 0.95f;
    int     top_k          = 20;
    float   min_p          = 0.0f;
    float   repeat_penalty = 1.0f;
    int     max_tokens     = 256;
    int     thinking_budget = 0;    // >0: cap thinking tokens before forcing think_close_tokens
    int32_t think_end_token_id = -1;
    uint64_t seed          = 42;
    std::vector<int32_t> stop_token_ids;
    std::vector<int32_t> think_close_tokens;
};

struct StepTiming {
    double prefill_ms = 0.0;
    double decode_ms  = 0.0;
    int    prefill_tokens = 0;
    int    decode_tokens  = 0;
    bool   thinking_budget_hit = false;
    uint64_t gpu_expert_hits  = 0;
    uint64_t cpu_expert_hits  = 0;
    uint64_t cold_skipped     = 0;
    uint64_t mtp_drafts       = 0;
    uint64_t mtp_accepted     = 0;
    uint64_t lookup_drafts    = 0;
    uint64_t lookup_accepted  = 0;
    uint64_t b_hist[9]{};
};

// Prefix state snapshot (DeltaNet SSM + conv + PLE conv + KV pos) for instant multi-turn Claude Code cache hit!
struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    int pos = 0;
    int mtp_pos = 0;
    std::vector<uint8_t> ssm_states_ram;   // 30 x 1 MB = ~30 MB (BF16)
    std::vector<uint8_t> conv_states_ram;  // 30 x 98 KB + PLE 295 KB = ~3.2 MB
    std::vector<uint8_t> kv_k_ram;         // saved KV prefix up to `pos`
    std::vector<uint8_t> kv_v_ram;
    std::vector<uint8_t> idx_raw_ram;
    std::vector<uint8_t> idx_pooled_ram;
    std::vector<uint8_t> mtp_kv_k_ram;     // optional blk.40 MTP KV prefix up to `mtp_pos`
    std::vector<uint8_t> mtp_kv_v_ram;
    std::vector<uint8_t> mtp_idx_raw_ram;
    std::vector<uint8_t> mtp_idx_pooled_ram;
    std::vector<uint8_t> h_last_ram;       // [8192] FP32 trunk residual of last token (for MTP!)
    std::vector<uint8_t> dflash_kv_k_ram;  // optional DFlash 2 sliding-window KV ring
    std::vector<uint8_t> dflash_kv_v_ram;
};

class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    void load(const EngineOptions& opts);
    void unload();

    // Reset sequence state (pos = 0, zero SSM/conv/KV)
    void reset_state();

    // Evaluate a sequence of tokens [n_tokens] starting at current `pos_`.
    // Populates `out_logits` (if non-null, size cfg.n_vocab) with logits of the LAST token!
    // Optional `on_chunk(done, total)` returns false to abort prefill cleanly between chunks.
    // Optional `ckpt_offsets` (sorted strictly increasing offsets in (0, n_tokens)) trigger `on_ckpt(off)` at exact boundaries.
    // Returns true if completed all tokens, false if aborted early.
    bool forward_tokens(const int32_t* tokens, int n_tokens, float* out_logits, bool capture_h_nextn = false,
                        std::function<bool(int, int)> on_chunk = nullptr,
                        const std::vector<int>* ckpt_offsets = nullptr,
                        std::function<void(int)> on_ckpt = nullptr,
                        int32_t* out_greedy_id = nullptr,
                        TopKLogitPair* out_topk32 = nullptr);

    // Single-token decode step (optimized M2 fast path!)
    void decode_one(int32_t token, float* out_logits);

    // Sample next token from logits
    int32_t sample_token(const float* logits, const SamplingParams& sp, const std::vector<int32_t>& recent_tokens);

    // Full generation with streaming token callback (returns false to abort early)
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_tokens,
                                  const SamplingParams& sp,
                                  StepTiming* stats = nullptr,
                                  std::function<bool(int32_t)> on_token = nullptr,
                                  std::function<void()> on_prefill_done = nullptr,
                                  std::function<bool(int, int)> on_prefill_chunk = nullptr,
                                  const std::vector<int>* ckpt_offsets = nullptr,
                                  std::function<void(int)> on_ckpt = nullptr);

    // Prefix snapshot save/restore (M3)
    PrefixSnapshot save_snapshot() const;
    void restore_snapshot(const PrefixSnapshot& snap);

    // Expert profiling / stats
    const EngineOptions& options() const { return opts_; }
    const ModelConfig& config() const { return idx_.cfg; }
    const Qwen4Tokenizer& tokenizer() const { return tokenizer_; }
    const PackIndex& pack_index() const { return idx_; }
    int current_pos() const { return pos_; }
    size_t hot_experts_vram_bytes() const { return hot_experts_bytes_; }
    size_t cold_experts_ram_bytes() const { return cold_experts_bytes_; }
    int num_hot_experts() const {
        int n = 0;
        for (const auto& r : residency_) if (r.in_vram) ++n;
        return n;
    }
    void save_expert_heat_profile(const std::string& path) const;
    void reset_expert_hits() { std::fill(expert_hits_.begin(), expert_hits_.end(), 0); }
    int  rebalance_hot_experts(int max_swaps = 16); // M4: hysteretic exclusive VRAM<->RAM hot swap
    bool has_mtp() const { return has_mtp_; }
    bool has_dflash2() const { return dflash2_.is_loaded(); }
    void set_xlayer_pf_runtime(bool on) { xlayer_pf_runtime_ = on; }
    bool xlayer_pf_runtime() const { return xlayer_pf_runtime_; }

    // Diagnostic dump of per-layer hidden norm / top-5 logits for parity checks
    void set_debug_layer_norms(bool on) { debug_layers_ = on; }

private:
    struct LayerWeightsGPU {
        // Hyper-Connections
        const void* hc_attn_norm = nullptr;        DType hc_attn_norm_dt{};
        const void* hc_attn_down_inject = nullptr; DType hc_attn_down_inject_dt{};
        const void* hc_attn_up = nullptr;          DType hc_attn_up_dt{};
        const void* hc_ffn_norm = nullptr;         DType hc_ffn_norm_dt{};
        const void* hc_ffn_down_inject = nullptr;  DType hc_ffn_down_inject_dt{};
        const void* hc_ffn_up = nullptr;           DType hc_ffn_up_dt{};

        // DeltaNet SSM (if is_recurrent)
        const void* wqkv_z = nullptr;         DType wqkv_z_dt{};
        const void* ssm_conv1d = nullptr;     DType ssm_conv1d_dt{};
        const void* ssm_dt = nullptr;         DType ssm_dt_dt{};
        const void* ssm_a = nullptr;          DType ssm_a_dt{};
        const void* ssm_beta_alpha = nullptr; DType ssm_beta_alpha_dt{};
        const void* ssm_norm = nullptr;       DType ssm_norm_dt{};
        const void* ssm_out = nullptr;        DType ssm_out_dt{};

        // Full Attention + QSA Indexer (if !is_recurrent)
        const void* attn_q = nullptr;         DType attn_q_dt{};
        const void* attn_k = nullptr;         DType attn_k_dt{};
        const void* attn_v = nullptr;         DType attn_v_dt{};
        const void* attn_o = nullptr;         DType attn_o_dt{};
        const void* attn_q_norm = nullptr;    DType attn_q_norm_dt{};
        const void* attn_k_norm = nullptr;    DType attn_k_norm_dt{};
        const void* idx_q_proj = nullptr;     DType idx_q_proj_dt{};
        const void* idx_k_proj = nullptr;     DType idx_k_proj_dt{};
        const void* idx_q_norm = nullptr;     DType idx_q_norm_dt{};
        const void* idx_k_norm = nullptr;     DType idx_k_norm_dt{};

        // PLE (only blk.1)
        const void* ple_key = nullptr;        DType ple_key_dt{};
        const void* ple_value = nullptr;      DType ple_value_dt{};
        const void* ple_norm_key = nullptr;   DType ple_norm_key_dt{};
        const void* ple_norm_query = nullptr; DType ple_norm_query_dt{};
        const void* ple_norm_conv = nullptr;  DType ple_norm_conv_dt{};
        const void* ple_conv1d = nullptr;     DType ple_conv1d_dt{};

        // MoE Router + Shared Expert
        const void* ffn_gate_inp = nullptr;       DType ffn_gate_inp_dt{};
        const void* ffn_gate_inp_q8 = nullptr;    // P0: Q8_0 shadow copy of ffn_gate_inp for ~3.5x faster DP4A xlayer hint!
        const void* ffn_gate_inp_shexp = nullptr; DType ffn_gate_inp_shexp_dt{};
        const void* ffn_gate_shexp = nullptr;     DType ffn_gate_shexp_dt{};
        const void* ffn_up_shexp = nullptr;       DType ffn_up_shexp_dt{};
        const void* ffn_down_shexp = nullptr;     DType ffn_down_shexp_dt{};

        // Optional dynamic LoRA (A: [in, r], B: [r, out]; supports F32/F16/BF16 + 3D MoE experts!) & cvec
        const void* lora_ssm_out_a = nullptr; const void* lora_ssm_out_b = nullptr; DType lora_ssm_dt = DType::F32;   int lora_ssm_r = 0;   float lora_ssm_scale = 0.0f;
        const void* lora_attn_o_a = nullptr;  const void* lora_attn_o_b = nullptr;  DType lora_attn_dt = DType::F32;  int lora_attn_r = 0;  float lora_attn_scale = 0.0f;
        const void* lora_shexp_d_a = nullptr; const void* lora_shexp_d_b = nullptr; DType lora_shexp_dt = DType::F32; int lora_shexp_r = 0; float lora_shexp_scale = 0.0f;
        const void* lora_exps_d_a_gpu = nullptr; const void* lora_exps_d_b_gpu = nullptr;
        const void* lora_exps_d_a_ram = nullptr; const void* lora_exps_d_b_ram = nullptr;
        DType       lora_exps_dt = DType::F16;
        int         lora_exps_r = 0;
        float       lora_exps_scale = 0.0f;
        size_t      lora_exps_a_stride = 0; // bytes per expert in lora_a
        size_t      lora_exps_b_stride = 0; // bytes per expert in lora_b
        const float* cvec = nullptr;
    };

    // Read-Only VRAM Dynamic Expert Cache + Full-RAM Canonical Mirror (zero D2H eviction!)
    struct ExpertSlot {
        uint8_t* ram_ptr    = nullptr; // immutable canonical blob in all_experts_ram_ (16.25 GiB)
        uint8_t* vram_ptr   = nullptr; // non-null iff currently cached in hot_experts_vram_
        bool     in_vram    = false;
        int32_t  cache_slot = -1;      // index in layer_cache_[l].slots, or -1
    };
    struct VramCacheSlot {
        uint8_t* vram_ptr     = nullptr;
        int32_t  exp_id       = -1;    // [0..n_expert-1], or -1 if empty
        bool     tier_b       = false; // true if in borrowable prefill scratch tail
        bool     borrowed     = false; // true while temporarily lent to M>16 prefill or growing KV
        bool     is_kv_borrow = false; // true if Tier-C slot borrowed from elastic VRAM KV chunks
    };
    struct LayerCache {
        std::vector<VramCacheSlot> slots;
        int n_tier_a = 0;
        int n_tier_b = 0;
        int n_tier_c = 0;
    };

    EngineOptions opts_{};
    PackIndex idx_{};
    Qwen4Tokenizer tokenizer_;
    PleStore ple_store_;
    SamLookup sam_lookup_;
    CpuMoePool cpu_moe_;

    bool    ple_prefetched_valid_ = false;
    int     ple_prefetched_pos_   = -1;
    int     ple_prefetched_m_     = 0;
    int32_t ple_prefetched_toks_[MAX_DEC_M]{};

    cudaStream_t stream_comp_ = nullptr;
    cudaStream_t stream_copy_ = nullptr;
    cudaStream_t stream_pcie_ = nullptr;
    cudaEvent_t  ev_dma_[4]{};
    cudaEvent_t  ev_comp_[4]{};
    cudaEvent_t  ev_h2d_[4]{};
    cudaEvent_t  ev_adapt_[32]{};
    cudaEvent_t  adapt_last_ev_ = nullptr;
    bool         adapt_pending_ = false;
    int          adapt_slot_    = 0;
    uint64_t     stat_adapt_promos_ = 0;
    const uint8_t** h_pin_ptr_stage_ = nullptr; // [32 * 2] pinned staging pairs for async d_hot_ptrs_ updates

    // Zero-Copy Decode PCIe-Share Scratch (~336 KB VRAM, 100% isolated from stream_comp_!)
    cudaEvent_t     ev_pcie_         = nullptr;
    float*          d_pcie_out_      = nullptr; // unused placeholder (kept nullptr)
    float*          d_pcie_inter_    = nullptr; // [MAX_HOT_SLOTS * n_ff_exp]
    void*           d_pcie_q8_inter_ = nullptr; // [MAX_HOT_SLOTS * (n_ff_exp / 32)] DevQ8_1
    float*          d_moe_lora_h_    = nullptr; // [MAX_HOT_SLOTS * 2] rank-2 MoE LoRA intermediate (768 B)
    GpuHotDispatch* h_pin_pcie_disp_ = nullptr;
    GpuHotDispatch* d_pcie_disp_     = nullptr; // [n_layers] in VRAM (L2-cached, zero PCIe polling!)
    uint8_t         layer_had_pcie_[64]{};
    const uint8_t** h_pin_pcie_ptr_stage_ = nullptr; // [4 * 2] pinned pairs for coalesced PCIe-share promotion!

    // Host weights
    std::vector<uint8_t> tok_embd_ram_; // fallback host vector if mmap/pin unused
    uint8_t* tok_embd_ptr_         = nullptr; // 4KB-aligned mmap zero-copy pinned token embedding table (~333 MiB)
    size_t   tok_embd_alloc_bytes_ = 0;
    bool     tok_embd_registered_  = false;
    void*    d_tok_embd_mapped_    = nullptr; // GPU zero-copy mapped pointer to tok_embd_ptr_
    uint8_t* cold_experts_ram_ = nullptr; // RAM mirror of cold experts (default Full 16.25 GiB 4-bit, opt-in Tier-A dedup ~12.6 GiB, or ~10.6 GiB P1 Q3_K)
    size_t   cold_experts_bytes_ = 0;
    size_t   cold_experts_alloc_bytes_ = 0;
    bool     cold_experts_registered_ = false;
    bool     cold_q3k_active_ = false;               // P1: true when CPU cold experts use Planar Q3_K SOA + 4-bit NVMe pread promotions
    bool     tier_a_dedup_ = false;                  // Opt-in (Q4E_TIER_A_DEDUP=1) 4-bit Tier-A dedup: Tier-A permanent in VRAM (ram_ptr=nullptr), saves ~3.6 GiB DDR5
    int      experts_4bit_fd_ = -1;                  // Persistent O_RDONLY fd to 4-bit experts.q4e for lossless VRAM loads/promotions
    std::vector<ExpertLayerLayout> cold_expert_layouts_; // P1: per-layer layout matching cold_experts_ram_ (Q3_K or original 4-bit)
    uint8_t* h_pin_adapt_stage_[8]{};                // P1: 8-slot pinned staging ring for 4-bit NVMe->VRAM ADAPT_FETCH promotions

    // GPU weights
    uint8_t* dense_vram_ = nullptr;       // ~2.0 GiB (minus output.weight when Q4E_HEAD_HOST=1)
    uint8_t* lm_head_host_ = nullptr;     // Mapped pinned host RAM for output.weight when Q4E_HEAD_HOST=1
    size_t   lm_head_host_bytes_ = 0;
    void*    vhead_proxy_ = nullptr;      // 76.7 MiB VRAM 1-bit vproxy (wq + FP8 E4M3 scales + row_scales)
    void*    vhead_scratch_ = nullptr;    // 1.58 MiB VRAM two-stage vhead scratch (tile_max + hist + cands)
    bool     vhead_enabled_ = false;      // Q4E_VHEAD_1BIT (default 1)
    bool     vhead_full_logits_ = false;  // Q4E_VHEAD_FULL_LOGITS (default 0 -> exact scan for full-logits callers)
    uint8_t* xlayer_router_q8_vram_ = nullptr; // P0: optional 20.75 MiB Q8_0 shadow router pool (allocated only if Q4E_XLAYER_PF=1)
    uint8_t* hot_experts_vram_ = nullptr; // ~3.5-3.9 GiB read-only VRAM cache (Tier A + borrowable Tier B)
    size_t   hot_experts_bytes_ = 0;
    uint8_t* borrow_pool_vram_  = nullptr; // contiguous Tier B tail inside hot_experts_vram_ (for M=2048 prefill!)
    size_t   borrow_pool_bytes_ = 0;
    bool     tier_b_borrowed_   = false;

    // Dynamic LoRA + cvec GPU/RAM buffers
    uint8_t* lora_vram_ = nullptr;
    std::vector<uint8_t> lora_exps_ram_;
    uint8_t* cvec_vram_ = nullptr;

    // Optional MTP (blk.40) weights — 100% resident in GPU VRAM (528 MiB, ZERO CPU/PCIe!)
    uint8_t*        mtp_dense_vram_   = nullptr;
    uint8_t*        mtp_experts_vram_ = nullptr;
    size_t          mtp_experts_bytes_ = 0;
    const uint8_t** d_mtp_exp_ptrs_   = nullptr; // [256] VRAM pointers to all blk.40 experts
    GpuHotDispatch* d_mtp_disp_       = nullptr; // GPU dispatch struct for blk.40 MTP
    LayerWeightsGPU mtp_layer_{};
    const void* mtp_eh_proj_ = nullptr;      DType mtp_eh_proj_dt_{};
    const void* mtp_enorm_ = nullptr;
    const void* mtp_hnorm_ = nullptr;
    const void* mtp_hc_head_norm_ = nullptr;
    const void* mtp_hc_head_down_ = nullptr; DType mtp_hc_head_down_dt_{};
    const void* mtp_hc_head_up_ = nullptr;   DType mtp_hc_head_up_dt_{};
    bool has_mtp_ = false;

    // Optional DFlash 2 Parallel Block-Diffusion Drafter (~310 MiB VRAM + 254 MiB Host-RAM codebooks!)
    DFlash2Drafter dflash2_;
    int    dflash_tap_slot_[64]{};
    float* d_dflash_taps_       = nullptr;
    int    dflash_taps_cap_     = 16;
    bool   capture_dflash_taps_ = false;

    // Per-layer weight pointers + output head
    std::vector<LayerWeightsGPU> layers_;
    const void* out_hc_norm_ = nullptr;
    const void* out_hc_down_ = nullptr; DType out_hc_down_dt_{};
    const void* out_hc_up_   = nullptr; DType out_hc_up_dt_{};
    const void* lm_head_     = nullptr; DType lm_head_dt_{};

    // Read-only VRAM cache residency table [n_layers * n_expert] + LRFU recency/frequency tracking
    std::vector<ExpertSlot> residency_;
    std::vector<LayerCache> layer_cache_;
    std::vector<uint64_t>   expert_hits_;
    std::vector<uint64_t>   expert_hits_prev_;
    std::vector<float>      expert_ewma_;
    std::vector<float>      expert_prior_;
    std::vector<float>      expert_score_;
    std::vector<uint64_t>   expert_last_step_;
    std::vector<float>      layer_crit_us_;      // HybriMoE per-layer EMA (us) of CPU cold-expert exposure (n_cold_jobs >= 2)
    float                   crit_ref_us_      = 0.0f;
    bool                    crit_active_      = false;
    bool                    crit_hot_enabled_ = true; // Q4E_CRIT_HOT (default 1)
    int                     pcie_min_m_       = 7;    // Q4E_PCIE_MIN_M (default 7)
    int                     pcie_min_cold_    = 6;    // Q4E_PCIE_MIN_COLD (default 6 when pcie_min_m_>=7, 5 otherwise)
    uint32_t                dflash_b_warmed_mask_ = 0; // tracks B widths with captured graphs to avoid capture-spike EMA bias
    float                   decay_lut_[128]{};
    const int32_t*          next_ple_tokens_ = nullptr;
    int                     next_ple_count_  = 0;
    uint64_t                decode_step_ = 0;
    uint64_t                decode_start_step_ = 0;
    int                     step_promos_ = 0;
    std::vector<int>        full_attn_idx_; // layer -> [0..9] or -1
    std::vector<int>        recr_idx_;      // layer -> [0..29] or -1
    int n_full_attn_ = 0;
    int n_recr_ = 0;

    // Sequence states (VRAM + optional RAM KV spill for > vram_kv_cap up to 256K)
    int pos_ = 0;
    int mtp_pos_ = 0;
    bool has_h_last_ = false;
    std::vector<int32_t> history_tokens_;

    // Contiguous pools for instant single-call D2D MTP rollback (0.12 ms!) or Deferred Commit (~0.19 ms, -80 MB VRAM!)
    uint16_t* ssm_pool_       = nullptr;   // [30 * 1 MB] = 30 MB BF16
    float*    conv_pool_      = nullptr;   // [30 * 98 KB] = 3 MB
    uint16_t* ssm_ckpt_pool_  = nullptr;   // [K * 30 * 1 MB] BF16 (legacy Q4E_DEFERRED_COMMIT=0 only)
    float*    conv_ckpt_pool_ = nullptr;   // [K * 30 * 98 KB] (legacy Q4E_DEFERRED_COMMIT=0 only)
    float*    ple_ckpt_pool_  = nullptr;   // [K * 295 KB]
    // Deferred DeltaNet/Conv verify replay tape (20.7 MB total vs 104 MB 3-slot ckpts; covers M=1..12 with 0 replays!)
    bool      deferred_commit_ = false;
    float*    d_commit_k_      = nullptr;  // [n_recr, MAX_DEC_M, H_k * S]
    float*    d_commit_v_      = nullptr;  // [n_recr, MAX_DEC_M, H_v * S]
    float*    d_commit_g_      = nullptr;  // [n_recr, MAX_DEC_M, H_v]
    float*    d_commit_beta_   = nullptr;  // [n_recr, MAX_DEC_M, H_v]
    float*    d_commit_conv_   = nullptr;  // [n_recr, MAX_DEC_M, conv_dim]
    int       ckpt_slots_     = 0;
    size_t    ssm_one_elems_  = 0;
    size_t    conv_one_elems_ = 0;
    size_t    ple_one_elems_  = 0;
    std::vector<uint16_t*> ssm_states_;    // [30] views into ssm_pool_
    std::vector<float*>    conv_states_;   // [30] views into conv_pool_
    float* ple_conv_state_ = nullptr;      // [9, 8192] FP32 (295 KB)

    static constexpr int kKVChunkTokens = 4096;
    uint8_t* kv_pool_vram_        = nullptr; // Single contiguous elastic KV pool [kv_n_chunks_ * kv_chunk_stride_]
    size_t   kv_layer_chunk_bytes_= 0;       // Aligned bytes for 4096 tokens of 1 layer's K or V
    size_t   kv_chunk_stride_     = 0;       // Bytes per 4096-token KV chunk across all full-attn layers K+V (0 = disabled)
    int      kv_n_chunks_         = 0;
    int      kv_chunks_owned_     = 0;       // Chunks [0 .. kv_chunks_owned_-1] owned by KV; rest borrowed by Tier-C!

    std::vector<void*> kv_k_vram_;         // [10] up to vram_kv_cap tokens (constant chunk-0 base ptrs!)
    std::vector<void*> kv_v_vram_;
    std::vector<void*> kv_k_spill_ram_;    // optional pinned mapped RAM for pos >= vram_kv_cap
    std::vector<void*> kv_v_spill_ram_;
    std::vector<float*>    idx_raw_k_vram_;    // [10] [512, 128] ring buffer
    std::vector<uint16_t*> idx_pooled_k_vram_; // [10] [max_ctx/4, 128] FP16

    // MTP blk.40 own KV + Indexer cache (1 full-attn layer)
    void*     mtp_kv_k_vram_ = nullptr;
    void*     mtp_kv_v_vram_ = nullptr;
    void*     mtp_kv_k_spill_ram_ = nullptr;
    void*     mtp_kv_v_spill_ram_ = nullptr;
    float*    mtp_idx_raw_k_ = nullptr;
    uint16_t* mtp_idx_pooled_k_ = nullptr;
    float*    d_h_nextn_ = nullptr; // [max_chunk, 8192] saved trunk residual before final hc_head
    float*    d_h_last_  = nullptr; // [8192] trunk residual of last processed token
    float*    d_h_mtp_tmp_ = nullptr; // [8192] chained MTP residual for K>=2 drafting
    float*    d_mtp_batch_h_ = nullptr; // [4, 8192] packed h_in for fused MTP refresh+draft

    // Prefill 4-Slot Pipelined Pinned-Staging Async DMA Expert Buffers (4 x 1.7 MB = ~6.8 MB)
    uint8_t* d_exp_stage_[4]{};
    uint8_t* h_pin_exp_stage_[4]{};

    // Permanent decode scratch (sized for M_DEC_CAP = 16 -> saves ~180 MiB VRAM for +110 MORE cache slots!)
    // During prefill (n_tokens > 16), temporarily rebinds these pointers into stage-aliased Tier B borrow_pool_vram_ (up to M = 4096)!
    static constexpr int M_DEC_CAP = 16;
    static constexpr int M_PF_MAX  = 4096;
    int max_chunk_ = M_DEC_CAP;
    struct ScratchArenaPtrs {
        float*   d_tok_embd = nullptr;
        float*   d_res_hc = nullptr;
        float*   d_xn = nullptr;
        float*   d_lo_inj = nullptr;
        float*   d_lo_silu = nullptr;
        float*   d_inject = nullptr;
        float*   d_gate_hc = nullptr;
        float*   d_mixed = nullptr;
        float*   d_block_out = nullptr;
        float*   d_ple_emb = nullptr;
        float*   d_ple_key = nullptr;
        float*   d_ple_val = nullptr;
        float*   d_ple_scr = nullptr;
        float*   d_qkvz = nullptr;
        float*   d_ba = nullptr;
        float*   d_q = nullptr;
        float*   d_k = nullptr;
        float*   d_v = nullptr;
        float*   d_g = nullptr;
        float*   d_beta = nullptr;
        float*   d_attn_out = nullptr;
        float*   d_attn_gate = nullptr;
        float*   d_idx_q = nullptr;
        float*   d_idx_k = nullptr;
        float*   d_idx_scr = nullptr;
        int32_t* d_sel_pos = nullptr;
        int32_t* d_sel_cnt = nullptr;
        float*   d_router_logits = nullptr;
        int32_t* d_top_ids = nullptr;
        float*   d_top_w = nullptr;
        float*   d_moe_out = nullptr;
        float*   d_shexp_g = nullptr;
        float*   d_shexp_u = nullptr;
        float*   d_shexp_out = nullptr;
        float*   d_shexp_logit = nullptr;
        float*   d_exp_inter = nullptr;
        float*   d_lora_tmp = nullptr;
        float*   d_h_nextn = nullptr;
        int32_t* d_bkt_tok = nullptr;
        float*   d_bkt_w = nullptr;
        float*   d_dflash_taps = nullptr;
    };
    ScratchArenaPtrs dec_scratch_{};
    float* d_tok_embd_ = nullptr;
    float* d_res_hc_   = nullptr;
    float* d_xn_       = nullptr;
    float* d_lo_inj_   = nullptr;
    float* d_lo_silu_  = nullptr;
    float* d_inject_   = nullptr;
    float* d_gate_hc_  = nullptr;
    float* d_mixed_    = nullptr;
    float* d_block_out_= nullptr;
    float* d_ple_emb_  = nullptr;
    float* d_ple_key_  = nullptr;
    float* d_ple_val_  = nullptr;
    float* d_ple_scr_  = nullptr;

    float* d_qkvz_     = nullptr;
    float* d_ba_       = nullptr;
    float* d_q_        = nullptr;
    float* d_k_        = nullptr;
    float* d_v_        = nullptr;
    float* d_g_        = nullptr;
    float* d_beta_     = nullptr;
    float* d_attn_out_ = nullptr;
    float* d_attn_gate_= nullptr;
    float* d_idx_q_    = nullptr;
    float* d_idx_k_    = nullptr;
    float* d_idx_scr_  = nullptr;
    int32_t* d_sel_pos_= nullptr;
    int32_t* d_sel_cnt_= nullptr;

    float* d_router_logits_ = nullptr;
    float* d_xlayer_logits_ = nullptr; // [MAX_DEC_M, n_expert] cross-layer prefetch predictor (P0)
    int32_t* d_top_ids_     = nullptr;
    float* d_top_w_         = nullptr;
    float* d_moe_out_       = nullptr;
    float* d_shexp_g_       = nullptr;
    float* d_shexp_u_       = nullptr;
    float* d_shexp_out_     = nullptr;
    float* d_shexp_logit_   = nullptr;
    float* d_exp_inter_     = nullptr;
    float* d_lora_tmp_      = nullptr;
    float* d_logits_        = nullptr;

    // Pinned host transfer buffers for zero-stall GPU <-> CPU MoE exchange
    float*   h_pin_mixed_    = nullptr; // [max_chunk, 2048]
    float*   h_pin_cpu_moe_  = nullptr; // [max_chunk, 2048]
    int32_t* h_pin_top_ids_  = nullptr; // [max_chunk, 8]
    float*   h_pin_top_w_    = nullptr; // [max_chunk, 8]
    float*   h_pin_tok_embd_ = nullptr; // [max_chunk, 2048]
    float*   h_pin_ple_emb_  = nullptr; // [max_chunk, 2048]
    float*   h_pin_logits_   = nullptr; // [n_vocab]
    int32_t* h_pin_bkt_tok_  = nullptr; // [max_chunk * 8] packed bucket token indices for tiled prefill
    float*   h_pin_bkt_w_    = nullptr; // [max_chunk * 8] packed bucket weights for tiled prefill
    int32_t* d_bkt_tok_      = nullptr;
    float*   d_bkt_w_        = nullptr;
    uint16_t* d_kv_fp16_tmp_ = nullptr; // Stage-3 aliased pre-dequantized FP16 K/V buffer during prefill (0 permanent VRAM!)
    int       kv_fp16_cap_   = 0;
    void*     d_pf_q8_x_           = nullptr; // Borrowed prefill DevQ8_1 scratch (0 permanent VRAM, 0 graph recapture!)
    uint8_t*  d_pf_cold_ring_      = nullptr; // Stage-4 aliased 4-bank cold expert ring in borrowed Tier-B VRAM
    int       pf_cold_ring_slots_  = 0;
    size_t    pf_cold_slot_stride_ = 0;
    size_t    max_exp_stride_      = 0;
    GroupedMoeTile*   h_pin_moe_tiles_ = nullptr; // [4096] pinned tile descriptors for Grouped Hot+Cold MoE
    GroupedMoeTile*   d_moe_tiles_     = nullptr; // [4096] device tile descriptors (~144 KB)
    ArgmaxProbResult* h_pin_ag_res_    = nullptr; // 8-byte pinned result for GPU MTP greedy argmax+prob
    ArgmaxProbResult* d_ag_res_        = nullptr; // 8-byte device result
    int32_t*          h_pin_ver_ag_    = nullptr; // [MAX_DEC_M] pinned greedy verify argmax IDs (skips 5MB D2H!)
    int32_t*          d_ver_ag_        = nullptr; // [MAX_DEC_M] device greedy verify argmax IDs
    TopKLogitPair*    h_pin_topk_      = nullptr; // [MAX_DEC_M * K_TOPK_FAST] pinned Top-32 logits (256B/tok vs 1MB/tok!)
    TopKLogitPair*    d_topk_          = nullptr; // [MAX_DEC_M * K_TOPK_FAST] device Top-32 logits
    int32_t*          h_pin_pf_toks_   = nullptr; // [M_PF_MAX] pinned token IDs for GPU zero-copy tok_embd gather
    int32_t*          d_pf_toks_       = nullptr; // [M_PF_MAX] device token IDs for GPU zero-copy tok_embd gather

    // M2-C Zero-Copy Mapped Mailbox (40 per-layer slots, ZERO cudaStreamSynchronize!)
    const uint8_t** d_hot_ptrs_ = nullptr; // [n_layers * n_expert] VRAM ptr or nullptr
    GpuHotDispatch* d_hot_disp_ = nullptr; // [n_layers] GPU-side hot dispatch structs
    MoeMailboxSlot* h_mailbox_  = nullptr; // [n_layers] pinned mapped host mailbox
    MoeMailboxSlot* d_mailbox_  = nullptr; // device-mapped pointer to h_mailbox_
    uint32_t        mailbox_seq_ = 0;

    // M2-C+ CUDA Graphs for M=1 Decode & M=2..12 Per-Width Verify Cache (zero recapture thrashing!)
    struct VerifyGraphPair {
        cudaGraphExec_t l0   = nullptr;
        cudaGraphExec_t rest = nullptr;
        uint64_t        gen  = 0;
    };
    DecodeGraphParams* h_decode_params_ = nullptr;
    DecodeGraphParams* d_decode_params_ = nullptr;
    cudaGraphExec_t    graph_dec_l0_    = nullptr;
    cudaGraphExec_t    graph_dec_rest_  = nullptr;
    bool               graph_dec_ready_ = false;
    uint64_t           graph_dec_gen_   = 0;
    VerifyGraphPair    graph_ver_[MAX_DEC_M + 1]{};
    VerifyGraphPair    graph_ver_greedy_[MAX_DEC_M + 1]{}; // Greedy verify graphs (15us GPU argmax + 48B D2H instead of 5MB!)
    VerifyGraphPair    graph_ver_topk_[MAX_DEC_M + 1]{};   // Top-32 non-greedy verify graphs (20us GPU top-32 + 256B/tok D2H!)

    // CUDA Graphs for blk.40 MTP (eliminates ~35 ungraphed kernel launches per draft!)
    DecodeGraphParams* h_mtp_params_ = nullptr;
    DecodeGraphParams* d_mtp_params_ = nullptr;
    cudaGraphExec_t    graph_mtp_refresh_[MAX_DEC_M + 1]{};
    cudaGraphExec_t    graph_mtp_init_g_[MAX_DEC_M + 1]{};
    cudaGraphExec_t    graph_mtp_init_tk_[MAX_DEC_M + 1]{};
    cudaGraphExec_t    graph_mtp_init_l_[MAX_DEC_M + 1]{};
    cudaGraphExec_t    graph_mtp_chain_g_  = nullptr;
    cudaGraphExec_t    graph_mtp_chain_tk_ = nullptr;
    cudaGraphExec_t    graph_mtp_chain_l_  = nullptr;
    uint64_t           graph_mtp_gen_      = 0;

    uint64_t stat_gpu_hits_     = 0;
    uint64_t stat_cpu_hits_     = 0;
    uint64_t stat_cold_skipped_ = 0;
    bool     debug_layers_      = false;

    void load_experts_exclusive();
    void sync_hot_ptrs_to_gpu();
    void wait_adapt_copies();
    float live_expert_score(size_t gid, uint64_t now) const;
    void  update_crit_ref();
    float layer_crit_ratio(int l) const;
    void  layer_promo_thresholds(int l, float& min_cold_score, float& active_margin) const;
    void maybe_promote_cold_expert(int l, int best_cold_e, float best_cold_score, const uint64_t active_mask[4]);
    void refill_empty_cache_slots();
    size_t compute_prefill_arena_bytes(int M, int kv_fp16_cap = 0) const;
    int  enter_prefill_borrow(int want_M);
    void exit_prefill_borrow();
    void ensure_kv_capacity(int needed_tokens);
    void reclaim_kv_chunks(int keep_chunks = 1);
    void load_optional_adapters();
    void alloc_spec_checkpoints(int want_slots);
    void load_mtp();
    void alloc_states_and_scratch();

    void run_hc_mix(int M, const void* w_norm, const void* w_down_inj, DType di_dt,
                    const void* w_up, DType up_dt, float* mixed_out, float* inject_out);
    void enqueue_trunk_layer(int l, int M, bool use_mailbox, uint32_t mb_seq,
                             bool graph_mode = false, bool save_ckpts = false);
    void enqueue_final_head(int M, float* out_logits, bool capture_h_nextn, bool all_logits = false,
                            bool greedy_argmax_only = false, bool topk32_only = false);
    void capture_decode_graphs();
    void capture_verify_graphs(int M_ver, int mode = 0);
    void destroy_decode_graphs();
    void enqueue_mtp_body(const float* d_h_in, int M, int mtp_pos, const int32_t* d_pos_ptr,
                          float* d_h_out, bool want_logits, bool want_greedy, bool want_topk32 = false);
    void process_mailbox_layer(int l, int M, uint32_t seq,
                               const int* pf_eids = nullptr, int n_pf_eids = 0);
    void run_moe_layer_hybrid(int l, int M);
    void run_moe_layer_prefill_dma(int l, int M);
    void run_moe_cold_dma_gpu(const uint8_t* const* cold_ptrs, const int32_t* cold_offsets,
                              const int32_t* cold_counts, const int32_t* cold_exp_ids, int n_cold,
                              const ExpertLayerLayout& L, const LayerWeightsGPU* W_lora,
                              int n_embd, int n_ff, bool src_pinned);
    void run_single_chunk(const int32_t* tokens, int M, float* out_logits, bool capture_h_nextn,
                          bool all_logits = false, bool save_ckpts = false,
                          int32_t* out_greedy_ids = nullptr, TopKLogitPair* out_topk32 = nullptr);
    void prefetch_ple_for_step(const int32_t* tokens, int M);

    // MTP speculative step helpers (M4)
    void run_mtp_step(const int32_t* tokens, const float* d_h_in, int M, int mtp_pos,
                      float* d_h_out, float* out_logits,
                      int32_t* out_greedy_id = nullptr, float* out_greedy_prob = nullptr,
                      TopKLogitPair* out_topk32 = nullptr);
    void rollback_recurrent_to_ckpt(int ckpt_idx);
    void commit_deferred_recurrent(int accepted, int cur_k);
    bool xlayer_pf_runtime_ = true;
};

} // namespace q4e
