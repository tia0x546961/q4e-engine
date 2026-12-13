#pragma once

#include "q4e/pack_format.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace q4e {

// Per-32-element activation quantization superblock (8 sub-blocks of 32 elems = 256 elems).
// Matches the exact 32-element sub-block granularity of IQ4_XS, Q4_K, and Q5_K!
// Eliminates SwiGLU outlier dynamic-range collapse across 40 MoE layers with zero DDR5 overhead.
struct alignas(64) BlockQ8_32 {
    int8_t  qs[256];      // offset 0: linear order (for Q3_K & Q5_K!)
    int8_t  qs_iq4[256];  // offset 256: pre-shuffled [h0_lo(64B), h0_hi(64B), h1_lo(64B), h1_hi(64B)] for IQ4_XS!
    int8_t  qs_q4k[256];  // offset 512: pre-shuffled [h0_lo(64B), h0_hi(64B), h1_lo(64B), h1_hi(64B)] for Q4_K!
    float   d[8];         // independent FP32 scale for each 32-elem sub-block
    float   bsum_d[8];    // precomputed bsum32[sb] * d[sb] for Q4_K/Q5_K min term
    int32_t bsum128[8];   // precomputed bsum32[sb] << 7 for IQ4_XS +128 offset correction
    int32_t bsum16_x4[16];// precomputed (sum of each 16-elem int8 chunk) * 4 for 1-cycle Q3_K -4 offset correction!
    int16_t bsum32[8];    // raw sum of each 32-elem sub-block's int8 qs
    int16_t pad_[8];
};

void quantize_row_q8_32(const float* x, BlockQ8_32* y, int k);

// Direct single-row and fused dual-row AVX-512 VNNI dot products on SOA-packed weights
float vec_dot_q3_k_soa_avx512(const uint8_t* qs, const MetaQ3_K* meta, const BlockQ8_32* x, int k);
float vec_dot_iq4_xs_soa_avx512(const uint8_t* qs, const MetaIQ4_XS* meta, const BlockQ8_32* x, int k);
float vec_dot_q4_k_soa_avx512(const uint8_t* qs, const MetaQ4_K* meta, const BlockQ8_32* x, int k);
float vec_dot_q5_k_soa_avx512(const uint8_t* qs, const MetaQ5_K* meta, const BlockQ8_32* x, int k);

void vec_dot_q3_k_pair_avx512(const uint8_t* qs0, const MetaQ3_K* meta0,
                              const uint8_t* qs1, const MetaQ3_K* meta1,
                              const BlockQ8_32* x, int k, float& out0, float& out1);
void vec_dot_iq4_xs_pair_avx512(const uint8_t* qs0, const MetaIQ4_XS* meta0,
                                const uint8_t* qs1, const MetaIQ4_XS* meta1,
                                const BlockQ8_32* x, int k, float& out0, float& out1);
void vec_dot_q4_k_pair_avx512(const uint8_t* qs0, const MetaQ4_K* meta0,
                              const uint8_t* qs1, const MetaQ4_K* meta1,
                              const BlockQ8_32* x, int k, float& out0, float& out1);

// Fused dual-row multi-token (nt = 1..4) AVX-512 VNNI dot products (loads x[0..nt-1] ONCE for 2 rows!)
void vec_dot_iq4_xs_pair_ntok_avx512(const uint8_t* qs0, const MetaIQ4_XS* meta0,
                                     const uint8_t* qs1, const MetaIQ4_XS* meta1,
                                     const BlockQ8_32* const* xs, int nt, int k,
                                     float* out0, float* out1);
void vec_dot_q4_k_pair_ntok_avx512(const uint8_t* qs0, const MetaQ4_K* meta0,
                                   const uint8_t* qs1, const MetaQ4_K* meta1,
                                   const BlockQ8_32* const* xs, int nt, int k,
                                   float* out0, float* out1);

// One cold expert execution task (supports M=1..12 tokens sharing the same expert!)
struct ColdExpertJob {
    const uint8_t* expert_blob;
    const ExpertLayerLayout* layout;
    int            n_tokens;         // 1..12
    int            token_idx[12];    // index into batch [0..M-1]
    float          weight[12];       // router weight for each token hitting this expert
    const void*    lora_a = nullptr; // optional per-expert ffn_down_exps.weight.lora_a [r, n_ff]
    const void*    lora_b = nullptr; // optional per-expert ffn_down_exps.weight.lora_b [n_embd, r]
    DType          lora_dt = DType::F16;
    int            lora_r  = 0;
    float          lora_scale = 0.0f;
};

// Arbitrary-batch cold expert task (for M3 Prefill: up to max_chunk tokens hitting one cold expert!)
struct BatchColdExpertJob {
    const uint8_t*           expert_blob;
    const ExpertLayerLayout* layout;
    const int32_t*           token_ids;
    const float*             weights;
    int                      n_tokens;
    const void*              lora_a = nullptr;
    const void*              lora_b = nullptr;
    DType                    lora_dt = DType::F16;
    int                      lora_r  = 0;
    float                    lora_scale = 0.0f;
};

// High-performance 7-core physical-core pinned AVX-512 VNNI MoE pool.
// Hybrid spin-then-park with zero-syscall wakeup while spinning!
class CpuMoePool {
public:
    CpuMoePool() = default;
    ~CpuMoePool();

    void init(int n_threads = 7, int n_embd = 2048, int n_ff_exp = 512);
    void shutdown();

    void run_experts(const float* x_in, int M,
                     const ColdExpertJob* jobs, int n_jobs,
                     float* y_out);

    // M3 High-Throughput Prefill: computes ALL cold experts in-place in DDR5 (~45 GB/s!)
    // using 4-token register-tiled AVX-512 VNNI while GPU computes Hot+Shared in parallel!
    void run_experts_batch(const float* x_in, int M,
                           const BatchColdExpertJob* jobs, int n_jobs,
                           float* y_out);

    // Async 6-Worker Prefill Cold Peel-Off (leaves core 0 100% free to drive PCIe DMA!)
    // Parallelizes Q8 quant + cold MoE + FP16-packed reduce across worker threads 1..n_threads_-1.
    void submit_experts_batch_async_f16(const float* x_in, int M,
                                        const BatchColdExpertJob* jobs, int n_jobs,
                                        uint16_t* y_out_f16);
    void wait_experts_batch_async();

    // P0: preemptible shared-L3/L2 prefetch of predicted cold-expert blobs.
    // Workers (threads 1..n-1) + caller (thread 0) stream the EXACT sub-shards that
    // exec_gate_up_shard / exec_down_shard will later read on the SAME core, while directly
    // polling `abort_gpu_seq` vs `target_seq` every 4 KiB (~0.15 us preemption!).
    struct PfBlob {
        const uint8_t*           ptr;
        const ExpertLayerLayout* layout;
    };
    void start_l3_prefetch(const PfBlob* blobs, int n_blobs,
                           const uint32_t* abort_gpu_seq, uint32_t target_seq);
    void run_caller_prefetch_shard();
    void finish_l3_prefetch();
    uint64_t pf_bytes_fetched() const { return pf_bytes_fetched_.load(std::memory_order_relaxed); }
    uint64_t pf_aborts() const { return pf_aborts_.load(std::memory_order_relaxed); }

    int num_threads() const { return n_threads_; }

private:
    static constexpr int MAX_M = 12;
    static constexpr int MAX_THREADS = 16;

    int n_threads_ = 8;
    int n_embd_    = 2048;
    int n_ff_exp_  = 512;

    std::vector<int> pinned_cores_;
    std::vector<std::thread> workers_;

    alignas(64) BlockQ8_32 x_q8_[MAX_M][8];       // 2048/256 = 8 blocks
    std::vector<float> inter_buf_;                // [96, MAX_M, n_ff_exp]
    std::vector<BlockQ8_32> inter_q8_;            // [96, MAX_M, n_ff_exp/256]
    std::vector<float> dec_y_tls_;                // [n_threads, MAX_M, n_embd] L2-resident per-thread accum!

    // Prefill batch buffers (allocated lazily on first run_experts_batch)
    std::vector<BlockQ8_32> batch_x_q8_;          // [batch_M, n_embd/256]
    std::vector<float>      batch_y_tls_;         // [n_threads, batch_M, n_embd]
    std::vector<float>      batch_inter_tls_;     // [n_threads, batch_M, n_ff_exp]
    std::vector<BlockQ8_32> batch_iq8_tls_;       // [n_threads, batch_M, n_ff_exp/256]
    int                     batch_cap_M_ = 0;

    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> phase_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    alignas(64) std::atomic<int> batch_next_job_{0};
    alignas(64) std::atomic<int> batch_q_rem_{0};
    alignas(64) std::atomic<int> batch_e_rem_{0};
    std::atomic<bool> stop_{false};
    std::mutex park_mu_;
    std::condition_variable park_cv_;

    const ColdExpertJob* cur_jobs_ = nullptr;
    const BatchColdExpertJob* cur_batch_jobs_ = nullptr;
    const float* cur_x_in_ = nullptr;
    int cur_n_jobs_ = 0;
    int cur_M_ = 0;
    float* cur_y_out_ = nullptr;
    uint16_t* cur_y_out_f16_ = nullptr;
    bool async_active_ = false;
    bool gu_fuse_q8_ = false;
    int  gu_split_[MAX_THREADS + 1] = {};

    static constexpr int PF_MAX_BLOBS = 6;
    const uint8_t*           pf_ptr_[PF_MAX_BLOBS] = {};
    const ExpertLayerLayout* pf_layout_[PF_MAX_BLOBS] = {};
    int                      pf_n_blobs_ = 0;
    const uint32_t*          pf_gpu_seq_ptr_ = nullptr;
    uint32_t                 pf_target_seq_  = 0;
    alignas(64) std::atomic<uint32_t> pf_abort_{0};
    alignas(64) std::atomic<int>      pf_remaining_{0};
    alignas(64) std::atomic<uint64_t> pf_bytes_fetched_{0};
    alignas(64) std::atomic<uint64_t> pf_aborts_{0};

    void dispatch_phase(int ph);
    void exec_prefetch_shard(int tid);
    void worker_main(int tid);
    void exec_gate_up_shard(int tid);
    void exec_down_shard(int tid);
    void exec_fused_decode_shard(int tid);
    void exec_batch_shard(int tid);
    void exec_batch_reduce_shard(int tid);
    void exec_batch_workers_async(int tid);
};

} // namespace q4e
