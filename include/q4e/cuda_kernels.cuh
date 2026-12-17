#pragma once

#include "q4e/ggml_quants.hpp"
#include "q4e/pack_format.hpp"

#include <cuda_runtime.h>
#include <cstdint>

#define Q4E_HAS_FUSED_HC 1

namespace q4e {

// Pre-allocate internal DevQ8_1 scratch buffers (required before CUDA Graph capture!)
void gpu_prealloc_scratch();
// Monotonic counter incremented if any internal scratch buffer is reallocated (for CUDA Graph invalidation)
uint64_t gpu_scratch_generation();

struct DecodeGraphParams {
    int32_t  pos;
    uint32_t base_seq;
    int32_t  tokens[16];
};

// Zero-Copy Mapped Host Token Embedding Gather + Dequant (+ optional fused mHC init -> 0 CPU loop, 0 32MB H2D!)
void gpu_tok_embd_gather(
    const void* d_tok_table_mapped, DType dt, const int32_t* d_tokens,
    float* d_tok_out, float* d_res_hc_out,
    int M, int n_vocab, int pad_id, int n_embd, int hc, cudaStream_t stream);

// Pre-allocated DevQ8_1 activation slots (written directly by producer kernels -> ZERO quantize_q8_1 launches!)
enum Q8Slot : int {
    Q8_SLOT_XN       = 0, // written by hc_grouped_rms_norm & hc_combine_and_norm
    Q8_SLOT_LO       = 1, // written by hc_scale_silu_split & hc_scale_silu
    Q8_SLOT_MIXED    = 2, // written by hc_gate_collapse
    Q8_SLOT_ATTN_OUT = 3, // written by deltanet_gated_norm & qsa_sparse_attn_gated
};

// Quantized activation block for hardware __dp4a / INT8 TC GEMV (32 elems: 32 int8 + float d + float sum)
struct DevQ8_1 {
    float  d;
    float  s;
    int8_t qs[32];
};
static_assert(sizeof(DevQ8_1) == 40);

const DevQ8_1* gpu_get_q8_slot_or_quantize(const float* X, int q8_slot, int M, int K, cudaStream_t stream);

// Quantized / Dense linear projection: Y[M, N] = X[M, K] @ W[N, K]^T
void gpu_linear(const void* W, DType dt, const float* X, float* Y,
                int M, int N, int K, cudaStream_t stream);

// Same projection reading pre-quantized DevQ8_1 directly from Q8Slot (falls back to X_fp32 for F32/F16/BF16!)
void gpu_linear_q8(const void* W, DType dt, const float* X_fp32, int q8_slot, float* Y,
                   int M, int N, int K, cudaStream_t stream);

// Accumulating linear projection: Y[M, N] += scale * (X[M, K] @ W[N, K]^T)
void gpu_linear_accum(const void* W, DType dt, const float* X, float* Y,
                      int M, int N, int K, float scale, cudaStream_t stream);

// SOA-packed expert kernels (gate+up fused interleaved SwiGLU, down accumulating)
void gpu_expert_gate_up_swiglu_soa(const uint8_t* expert_blob, const ExpertLayerLayout& L,
                                   const float* X, float* inter,
                                   int n_ff, int n_embd, cudaStream_t stream);

void gpu_expert_down_accum_soa(const uint8_t* expert_blob, const ExpertLayerLayout& L,
                               const float* inter, float* Y_accum, float router_w,
                               int n_embd, int n_ff, cudaStream_t stream);

// Batch-M (M >= 1) SOA expert helper for GPU-hit experts (host pointers, small M)
void gpu_expert_forward_batch_soa(const uint8_t* expert_blob, const ExpertLayerLayout& L,
                                  const float* X_all, const int* token_indices, const float* weights,
                                  int n_hit, float* inter_scratch, float* Y_accum_all,
                                  int n_embd, int n_ff, cudaStream_t stream);

// M3 High-Throughput BM=8 Tiled Multi-Token SOA Expert Kernel (reads expert weights ONCE per 8 tokens!)
// Requires X_all already quantized into Q8_SLOT_MIXED (or falls back if q8_slot < 0).
void gpu_expert_forward_batch_soa_dev(const uint8_t* expert_blob, const ExpertLayerLayout& L,
                                      const float* X_all, int q8_slot,
                                      const int32_t* d_token_indices, const float* d_weights,
                                      int n_hit, float* inter_scratch, float* Y_accum_all,
                                      int n_embd, int n_ff, cudaStream_t stream);

// Hyper-Connections (mHC, k=4)
void gpu_hc_init(const float* tok_embd, float* res_hc, int M, int n_embd, int hc, cudaStream_t stream);

void gpu_hc_grouped_rms_norm(const float* x, const float* w_norm, float* xn,
                             int M, int hc, int n_embd, float eps, cudaStream_t stream);

void gpu_hc_scale_silu_split(const float* lo_inject, float* lo_silu, float* inject,
                             int M, int hc_lr, int hc, cudaStream_t stream);

void gpu_hc_scale_silu(const float* lo_in, float* lo_silu, int M, int hc_lr, int hc, cudaStream_t stream);

void gpu_hc_gate_collapse(const float* xn, const float* gate, float* mixed,
                          int M, int hc, int n_embd, cudaStream_t stream);

void gpu_hc_combine(float* res_hc, const float* block_out, const float* inject,
                    int M, int hc, int n_embd, cudaStream_t stream);

// Fused Post-Attn HC Combine + Next Pre-FFN HC Grouped RMSNorm (+ writes Q8_SLOT_XN!)
void gpu_hc_combine_and_norm(float* res_hc, const float* block_out, const float* inject,
                             const float* next_w_norm, float* xn_out,
                             int M, int hc, int n_embd, float eps, cudaStream_t stream);

// Fused Single-CTA HC scale+SiLU+split + direct Q8_1 quantization into lo_q8_slot
void gpu_hc_scale_silu_split_q8(const float* lo_inject, float* lo_silu, int lo_q8_slot,
                                float* inject, int M, int hc_lr, int hc, cudaStream_t stream);

// Fused HC up-projection (Q6_K) + sigmoid gate collapse + direct Q8_1 quantization into mixed_q8_slot
void gpu_hc_up_gate_collapse_q8(const void* w_up, DType up_dt, const float* lo_silu, int lo_q8_slot,
                                const float* d_xn, float* d_mixed_out, int mixed_q8_slot,
                                float* d_gate_tmp, int M, int hc, int n_embd, int hc_lr,
                                cudaStream_t stream);

// Layer-1 PLE (Per-Layer N-gram Embedding)
// conv_w is [kern, hc_dim] in F16 or BF16; conv_state is [hist, hc_dim] FP32 (hist = (kern-1)*dil = 9)
void gpu_ple_apply(float* res_hc,
                   const float* key, const float* value,
                   const float* norm_key, const float* norm_query, const float* norm_conv,
                   const void* conv_w, DType conv_w_dt,
                   float* conv_state,
                   float* scratch_norm_gated, // [M, hc_dim]
                   int M, int hc, int n_embd, int kern, int dil, float eps,
                   cudaStream_t stream,
                   float* ckpt_base = nullptr, size_t ckpt_stride_elems = 0, int max_ckpts = 0);

// Gated DeltaNet SSM (30 layers)
void gpu_deltanet_conv_silu_l2_gate(
    const float* qkvz,       // [M, conv_dim + val_dim]
    const float* ba,         // [M, 2 * H_v]
    const float* conv_w,     // [conv_dim, kern] (GGUF [kern, conv_dim])
    const float* ssm_dt,     // [H_v]
    const float* ssm_a,      // [H_v]
    float* conv_state,       // [kern - 1, conv_dim]
    float* q_out,            // [M, H_k, S]
    float* k_out,            // [M, H_k, S]
    float* v_out,            // [M, H_v, S]
    float* g_out,            // [M, H_v]
    float* beta_out,         // [M, H_v]
    int M, int H_k, int H_v, int S, int kern, float eps,
    cudaStream_t stream,
    float* ckpt_base = nullptr, size_t ckpt_stride_elems = 0, int max_ckpts = 0,
    float* commit_conv_out = nullptr);

void gpu_deltanet_recurrence_gated_norm(
    const float* q,          // [M, H_k, S]
    const float* k,          // [M, H_k, S]
    const float* v,          // [M, H_v, S]
    const float* g,          // [M, H_v]
    const float* beta,       // [M, H_v]
    const float* qkvz,       // [M, conv_dim + val_dim] (z starts at offset conv_dim)
    const float* ssm_norm,   // [S]
    uint16_t* ssm_state,     // [H_v, S, S] BF16 transposed M[col][i] = S[i][col]
    float* out,              // [M, H_v * S]
    int M, int H_k, int H_v, int S, int conv_dim, float eps,
    cudaStream_t stream,
    uint16_t* ckpt_base = nullptr, size_t ckpt_stride_elems = 0, int max_ckpts = 0,
    bool read_only_state = false);

// Deferred All-Layer DeltaNet + Conv Commit (0.19 ms flat for any n_commit in 1..MAX_DEC_M; zero 40-layer replays!)
void gpu_deltanet_commit_deferred(
    uint16_t* ssm_pool, float* conv_pool,
    const float* commit_k, const float* commit_v,
    const float* commit_g, const float* commit_beta,
    const float* commit_conv,
    int n_recr, int n_commit, int max_m,
    int H_k, int H_v, int S, int conv_dim,
    cudaStream_t stream);

// Full Attention + QSA Lightning Indexer (10 layers + optional blk.40 MTP)
void gpu_qsa_qkv_norm_imrope_kv_store(
    const float* q_full,     // [M, n_head * 2 * head_dim] interleaved [Q|Gate] per head
    const float* k_in,       // [M, n_head_kv * head_dim]
    const float* v_in,       // [M, n_head_kv * head_dim]
    const float* q_norm_w,   // [head_dim]
    const float* k_norm_w,   // [head_dim]
    float* q_out,            // [M, n_head, head_dim]
    float* gate_out,         // [M, n_head * head_dim]
    void* k_cache,           // [vram_kv_cap, n_head_kv, head_dim] FP16 or Q8_0 (34B per 32)
    void* v_cache,           // [vram_kv_cap, n_head_kv, head_dim] FP16 or Q8_0
    void* k_spill,           // Optional pinned RAM spill KV cache (for pos >= vram_kv_cap)
    void* v_spill,
    int vram_kv_cap,
    int kv_quant, // 0=FP16, 1=Q8_0, 2=Q4_0
    int start_pos, int M,
    int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_freq_base, float eps,
    cudaStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    size_t kv_chunk_stride = 0);

// QSA Lightning Indexer: updates raw_k cache, pools newly completed kpool=4 blocks,
// computes QSA top-k block indices + incomplete tail for each token m in [0..M-1].
void gpu_qsa_indexer_update_and_select(
    const float* idx_q_raw,  // [M, n_idx_h * idx_dim]
    const float* idx_k_raw,  // [M, idx_dim]
    const float* idx_q_norm, // [idx_dim]
    const float* idx_k_norm, // [idx_dim]
    float* raw_k_cache,      // [max_ctx, idx_dim] FP32 (or ring buffer [kpool, idx_dim] in M3!)
    uint16_t* pooled_k_cache,// [max_ctx / kpool, idx_dim] FP16 (only 64B/tok/layer!)
    float* scores_scratch,   // [M, max_pools]
    int32_t* sel_pos_out,    // [M, max_sel] (selected KV token positions)
    int32_t* sel_cnt_out,    // [M] (exact count of selected KV positions per token)
    int start_pos, int M,
    int n_idx_h, int idx_dim, int kpool, int top_k, int rope_dim,
    float rope_freq_base, float eps,
    cudaStream_t stream,
    const int32_t* d_pos_ptr = nullptr);

// Sparse/Dense GQA FlashDecoding over selected KV positions + sigmoid(gate) multiply!
void gpu_qsa_sparse_attn_gated(
    const float* q,          // [M, n_head, head_dim]
    const float* gate,       // [M, n_head * head_dim]
    const void* k_cache,     // VRAM KV cache (up to vram_kv_cap tokens)
    const void* v_cache,
    const void* k_spill,     // Optional pinned RAM spilled KV cache (for pos >= vram_kv_cap)
    const void* v_spill,
    int vram_kv_cap,
    int kv_quant, // 0=FP16, 1=Q8_0, 2=Q4_0
    const int32_t* sel_pos,  // [M, max_sel] (or nullptr to attend all 0..start_pos+m)
    const int32_t* sel_cnt,  // [M]
    int max_sel,
    float* out,              // [M, n_head * head_dim]
    int start_pos, int M,
    int n_head, int n_head_kv, int head_dim,
    cudaStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    uint16_t* kv_fp16_tmp = nullptr,
    int kv_fp16_cap = 0,
    size_t kv_chunk_stride = 0);

// MoE Router (Softmax over 256 logits + Top-8 + Renormalize)
void gpu_moe_router_topk(const float* logits, int32_t* top_ids, float* top_weights,
                         int M, int n_exp, int top_k, cudaStream_t stream);

// ============================================================================
// M2-C Zero-Copy Mapped Mailbox + Fused Multi-Hot-Expert + Wait/Combine (M <= 12)
// ============================================================================
static constexpr int MAX_DEC_M     = 12;
static constexpr int MAX_HOT_SLOTS = MAX_DEC_M * 8; // 96
static constexpr int MAX_PF_COLD   = 5;             // L3 prefetch cap per layer (5 x 1.625 MiB < 13.5 MiB safe L3)

struct alignas(64) MoeMailboxSlot {
    alignas(64) uint32_t gpu_seq;       // GPU stores seq (st.release.sys) after filling inputs
    alignas(64) uint32_t cpu_seq;       // CPU stores seq (atomic release) after filling cpu_out & has_pcie
    alignas(64) uint32_t pcie_seq;      // GPU stream_pcie_ stores seq (st.release.sys) after filling d_pcie_out_
    alignas(64) int32_t  has_pcie;      // CPU sets 1 before releasing cpu_seq if stream_pcie_ computed peeled cold experts
    int32_t  layer;
    int32_t  M;
    int32_t  has_cold;                  // 1 if any routed expert is cold (CPU), 0 if ALL hot (GPU)
    int32_t  n_hot_jobs;
    int32_t  top_ids[MAX_DEC_M * 8];    // [M, 8] (M <= 12 for MTP K=4 & 12-tok suffix lookup!)
    float    top_w[MAX_DEC_M * 8];      // [M, 8]
    alignas(64) float mixed_x[MAX_DEC_M * 2048];// [M, 2048]
    alignas(64) float cpu_out[MAX_DEC_M * 2048];// [M, 2048]
    // ---- P0 cross-layer L3 prefetch hint (written by GPU one layer ahead) ----
    alignas(64) uint32_t prefetch_seq;          // GPU stores seq (st.release.sys) after hint is valid
    int32_t  n_prefetch_cold;                   // 0 .. MAX_PF_COLD
    int32_t  prefetch_eids[MAX_PF_COLD];        // predicted cold expert ids (hot experts already filtered)
};

struct alignas(64) GpuHotDispatch {
    int32_t        n_jobs;              // 0..96 UNIQUE hot experts in VRAM (deduplicated across M=1..12!)
    int32_t        total_slots;         // sum(n_tok[0..n_jobs-1]) <= 96
    int32_t        has_cold;            // 0 or 1
    int32_t        exp_ids[MAX_HOT_SLOTS];         // expert index [0..255] per unique hot job (for MoE LoRA!)
    int32_t        n_tok[MAX_HOT_SLOTS];           // 1..12 tokens hitting this hot expert
    int32_t        slot_off[MAX_HOT_SLOTS];        // prefix sum into inter_all [0..95]
    int32_t        token_idx[MAX_HOT_SLOTS][MAX_DEC_M];    // batch token index [0..M-1]
    float          weight[MAX_HOT_SLOTS][MAX_DEC_M];       // router weight per hitting token
    const uint8_t* blobs[MAX_HOT_SLOTS];
};

// Pure-GPU Router Top-8 -> GpuHotDispatch (100% VRAM path for blk.40 MTP — ZERO host roundtrip!)
void gpu_moe_router_dispatch_all_gpu(
    const float* logits,
    const uint8_t* const* d_exp_ptrs_layer, // [n_exp] all non-null VRAM pointers
    GpuHotDispatch* d_disp,
    int M, int n_exp, int top_k, cudaStream_t stream);

// Fused Router Top-8 + VRAM Residency Split + Zero-Copy Mailbox Publish (ZERO cudaStreamSynchronize!)
void gpu_moe_router_publish_mailbox(
    const float* logits, const float* mixed_x,
    const uint8_t* const* d_hot_ptrs_layer, // [n_exp] VRAM pointers or nullptr
    GpuHotDispatch* d_disp,
    MoeMailboxSlot* d_mb_mapped,
    int layer, int M, int n_exp, int top_k, int n_embd, uint32_t seq,
    cudaStream_t stream,
    const uint32_t* d_base_seq_ptr = nullptr,
    float cold_skip_min_w = 0.0f);

// P0: cross-layer prefetch hint. Predicts the COLD experts a FUTURE layer `layer`
// is likely to route to, using `logits[M, n_exp]` produced one layer earlier.
// Writes MB[(layer)].prefetch_eids / n_prefetch_cold, then releases prefetch_seq.
// Hot experts (d_hot_ptrs_layer[eid] != nullptr) and predicted softmax w < min_w
// are excluded, so the CPU only prefetches blobs it will actually read.
void gpu_xlayer_prefetch_hint(
    const float* logits, const uint8_t* const* d_hot_ptrs_layer,
    MoeMailboxSlot* d_mb_mapped,
    int layer, int M, int n_exp, uint32_t seq,
    cudaStream_t stream,
    const uint32_t* d_base_seq_ptr = nullptr,
    int n_pf = 5, float min_w = 0.05f);

// Fused Shared Expert gate+up+silu when both are Q8_0 (single launch, reuses Q8_SLOT_MIXED!)
void gpu_shexp_gate_up_silu(const void* W_gate, DType g_dt, const void* W_up, DType u_dt,
                            const float* X, float* inter_out, float* tmp_up,
                            int M, int n_ff_sh, int n_embd, cudaStream_t stream,
                            int q8_slot = -1);

// Fused Multi-Hot-Expert Forward (reads GpuHotDispatch directly on GPU — ZERO host roundtrip!)
// Optional fused rank==2 MoE LoRA down-projection (eliminates separate atomicAdd LoRA kernel on all LoRA layers!)
void gpu_expert_multi_forward_soa(
    const GpuHotDispatch* d_disp, const ExpertLayerLayout& L,
    const float* X_all, float* d_inter_all, float* d_moe_out,
    int M, int n_embd, int n_ff, int max_hot_slots, cudaStream_t stream,
    int q8_slot = -1,
    const void* lora_a_all = nullptr, const void* lora_b_all = nullptr,
    DType lora_dt = DType::F16, int lora_rank = 0, float lora_scale = 0.0f,
    float* d_lora_h = nullptr);

// 3D MoE Routed Expert Down-Projection LoRA accumulators (F16 / BF16 / F32, rank <= 64)
void gpu_expert_multi_lora_down_accum(
    const GpuHotDispatch* d_disp,
    const void* lora_a_all, const void* lora_b_all, DType lora_dt, int rank, float lora_scale,
    const float* d_inter_all, float* d_moe_out,
    int M, int n_embd, int n_ff, int max_hot_slots, cudaStream_t stream);

void gpu_expert_batch_lora_down_accum(
    const void* lora_a_e, const void* lora_b_e, DType lora_dt, int rank, float lora_scale,
    const float* d_inter, const int32_t* d_tok_ids, const float* d_weights, int n_hit,
    float* d_moe_out, int n_embd, int n_ff, cudaStream_t stream);

// In-Graph Post-Wait PCIe-Share Cold Expert Accumulator (100% VRAM L2-cached dispatch — ZERO host mapped reads!)
void gpu_expert_pcie_accum_in_graph(
    const GpuHotDispatch* d_pcie_disp_layer,
    const ExpertLayerLayout& L,
    float* d_pcie_inter, void* d_pcie_q8_inter, float* d_moe_out_accum,
    const void* lora_a_all, const void* lora_b_all, DType lora_dt, int lora_r, float lora_scale,
    int M, int n_embd, int n_ff, int max_pcie_slots, cudaStream_t stream,
    int q8_slot = -1);

// Fused Wait-on-CPU-Mailbox + MoE/SharedExp Sum + HC Combine + Optional cvec
void gpu_moe_wait_cpu_only(
    const GpuHotDispatch* d_disp, const MoeMailboxSlot* d_mb_mapped,
    int layer, uint32_t seq, cudaStream_t stream,
    const uint32_t* d_base_seq_ptr = nullptr);

void gpu_moe_hc_combine_only(
    float* res_hc, const float* moe_gpu, const float* shexp_out, const float* shexp_logit,
    const float* inject, const float* cvec, float cvec_scale,
    const GpuHotDispatch* d_disp, const MoeMailboxSlot* d_mb_mapped,
    int M, int hc, int n_embd, cudaStream_t stream);

void gpu_moe_wait_cpu_and_hc_combine(
    float* res_hc, const float* moe_gpu, const float* shexp_out, const float* shexp_logit,
    const float* inject, const float* cvec, float cvec_scale,
    const GpuHotDispatch* d_disp, const MoeMailboxSlot* d_mb_mapped,
    int layer, int M, int hc, int n_embd, uint32_t seq, cudaStream_t stream,
    const uint32_t* d_base_seq_ptr = nullptr,
    const float* next_hc_attn_norm = nullptr, float* d_xn_out = nullptr, int xn_q8_slot = -1,
    float eps = 1e-6f);

// Borrowed Prefill Q8_1 Activation Scratch (eliminates permanent VRAM allocs & CUDA Graph recaptures!)
void gpu_set_prefill_q8_scratch(void* d_buf, size_t n_blocks, size_t mixed_blocks = 0);
bool gpu_pf_mixed_q8_valid();
void gpu_quantize_q8_1_ext(const float* X, void* d_q8_dst, int n_blocks, cudaStream_t stream);

// Batched Prefill Grouped-Expert SOA TC GEMM (ALL VRAM-resident or staged experts in 2 launches!)
struct GroupedMoeTile {
    const uint8_t* blob;
    const int32_t* tok_ids;
    const float*   weights;
    int32_t        inter_off;
    int32_t        h0;
    int32_t        n_hit;
};

void gpu_expert_grouped_forward_soa_dev(
    const GroupedMoeTile* d_tiles, int n_tiles,
    const ExpertLayerLayout& L,
    const float* X_all, float* inter_all, float* Y_accum_all,
    int n_embd, int n_ff, cudaStream_t stream,
    const void* d_pre_x_q8 = nullptr,
    void* d_inter_q8_scratch = nullptr,
    int inter_row_start = 0,
    int inter_row_count = 0);

// Fast GPU-side Online-Softmax Greedy Argmax + Top-1 Probability (8-byte result, skips 1MB D2H for MTP!)
struct ArgmaxProbResult {
    int32_t id;
    float   prob;
};

static constexpr int K_TOPK_FAST = 32;
struct TopKLogitPair {
    float   val;
    int32_t id;
};

void gpu_argmax_and_prob(const float* d_logits, int V, ArgmaxProbResult* d_out, cudaStream_t stream);
void gpu_argmax_batch(const float* d_logits, int M, int V, int32_t* d_out_ids, cudaStream_t stream);
void gpu_topk32_batch(const float* d_logits, int M, int V, TopKLogitPair* d_out, cudaStream_t stream);

// Stage 3: Blackwell INT8 Tensor Core decode linear (M=2..16, Q6_K m16n8k16 + Q5_K/Q8_0 m16n8k32 + PDL)
template <bool ACCUM>
bool gpu_dec_tc_linear_dispatch(const void* W, DType dt, const DevQ8_1* xq, float* Y,
                                int M, int N, int K, float scale, cudaStream_t stream);

// Stage 4: Blackwell FP16 Tensor Core NVFP4 decode linear + fused gate/up/SiLU (M=2..15, native E2M1/E4M3->F16x2 + m16n8k16)
template <bool ACCUM>
bool gpu_dec_tc_nvfp4_dispatch(const void* W, const float* X, float* Y,
                               int M, int N, int K, float scale, cudaStream_t stream);
bool gpu_dec_tc_nvfp4_gate_up_silu(const void* W_gate, const void* W_up,
                                   const float* X, float* inter_out,
                                   int M, int N, int K, cudaStream_t stream);

// Stage 1: Blackwell 1-bit vproxy two-stage LM head (INT8 TC screen + deduplicated exact NVFP4/Q6_K rescore)
bool   gpu_vhead_supported(DType lm_head_dt, int n_embd, int n_vocab);
size_t gpu_vhead_proxy_bytes(int n_vocab);
size_t gpu_vhead_scratch_bytes();
void   gpu_vhead_pack_1bit(const void* d_lm_head, DType lm_head_dt, int n_vocab,
                           void* d_vproxy, cudaStream_t stream);
// mode: 0 = full logits into d_logits, 1 = greedy argmax into d_out_ag, 2 = topk32 into d_out_topk
void   gpu_vhead_forward(const void* d_vproxy, const void* d_lm_head, DType lm_head_dt,
                         const float* d_x_fp32, int q8_slot,
                         float* d_logits, void* d_vscratch,
                         int M, int n_vocab, int n_embd,
                         int mode, int32_t* d_out_ag, TopKLogitPair* d_out_topk,
                         cudaStream_t stream);

// Boot-time in-place Q8_0 / NVFP4 dense LoRA weight fusion (eliminates runtime kernel launches -> 0.000 ms overhead!)
void gpu_fuse_lora_q8_0(void* d_w_q8_0, const void* d_lora_a, const void* d_lora_b,
                        DType lora_dt, int rank, float scale, int N, int K, cudaStream_t stream);
void gpu_fuse_lora_nvfp4(void* d_w_nvfp4, const void* d_lora_a, const void* d_lora_b,
                         DType lora_dt, int rank, float scale, int N, int K, cudaStream_t stream);

// Boot-time dense F32/F16/BF16 -> BlockQ8_0 shadow quantizer (for fast DP4A cross-layer router hint!)
void gpu_quantize_dense_to_q8_0(const void* d_src, DType src_dt, void* d_dst_q8_0,
                                int N, int K, cudaStream_t stream);

// Elementwise / Shared Expert / MTP / cvec helpers
void gpu_silu_mul(const float* gate, const float* up, float* out, int n, cudaStream_t stream);
void gpu_shexp_gate_add(float* dst, const float* moe_out, const float* shexp_out,
                        const float* shexp_gate_logit, int M, int n_embd, cudaStream_t stream);
void gpu_add_inplace(float* dst, const float* src, int n, cudaStream_t stream);
void gpu_add_fp16_inplace(float* dst, const uint16_t* src_f16, int n, cudaStream_t stream);
void gpu_add_cvec(float* res_hc, const float* cvec, float scale, int M, int hc, int n_embd, cudaStream_t stream);
void gpu_rms_norm(const float* x, const float* w, float* y, int M, int N, float eps, cudaStream_t stream);
void gpu_mtp_concat_eh(const float* e_norm, const float* h_norm, float* eh_in,
                       int M, int hc, int n_embd, cudaStream_t stream);

} // namespace q4e
