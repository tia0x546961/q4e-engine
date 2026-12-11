#pragma once

#include "q4e/pack_format.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace q4e {

// Layer-1 PLE (Per-Layer N-gram Embedding) direct-NVMe + RAM LRU Cache store.
// Reads ONLY the 16 hashed rows (16 x 72B = 1.15 KB/token for IQ4_NL) from the original GGUF,
// never loading the 11.52 GB table into RAM. Supports parallel QD=16 async prefetch during blk.0!
class PleStore {
public:
    PleStore() = default;
    ~PleStore();

    void init(const ModelConfig& cfg, size_t ram_cache_mb = 256, int io_threads = 4);
    void shutdown();

    // Compute the 16 hashed row indices for token `tok` given its predecessor tokens.
    // prev_tokens: oldest-first array of up to (ngram_size - 1) predecessor tokens (< 0 if missing).
    void compute_row_indices(int32_t tok, const int32_t* prev_tokens, int n_prev, int32_t* out_rows) const;

    // Synchronous batch lookup: outputs [n_tokens, ple_n_heads * ple_head_dim] FP32
    void lookup_batch(const int32_t* tokens, int n_tokens,
                      const int32_t* history_tail, int history_len,
                      float* out_fp32);

    // Async single/small-batch prefetch (kick off BEFORE blk.0, wait BEFORE blk.1!)
    void prefetch_async(const int32_t* tokens, int n_tokens,
                        const int32_t* history_tail, int history_len,
                        float* dst_fp32);
    // Background RAM cache warm-up for upcoming prefill chunks during Layers 1..39 (dst_fp32 = nullptr)
    void warm_cache_async(const int32_t* tokens, int n_tokens,
                          const int32_t* history_tail, int history_len);
    void wait_prefetch();

    uint64_t cache_hits() const { return hits_.load(std::memory_order_relaxed); }
    uint64_t cache_misses() const { return misses_.load(std::memory_order_relaxed); }

private:
    struct CacheSlot {
        uint64_t key_row = UINT64_MAX; // row index + 1 (0 = empty)
        uint8_t  raw[72];              // 128 elems IQ4_NL = 4 * 18 = 72 bytes
    };
    struct SortedRun {
        int32_t row_idx;
        int32_t start;
        int32_t count;
    };

    ModelConfig cfg_{};
    int fd_ = -1;
    void* ple_mmap_base_ = nullptr;
    size_t ple_mmap_len_ = 0;
    const uint8_t* ple_mmap_ = nullptr;
    size_t row_bytes_ = 72;
    size_t cache_mask_ = 0;
    std::vector<CacheSlot> cache_;
    std::vector<std::atomic_flag> stripe_locks_;

    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};

    // Lightweight I/O worker pool for parallel QD=32 NVMe pread (prefill / fallback)
    std::vector<std::thread> io_pool_;
    std::mutex io_mu_;
    std::condition_variable io_cv_;
    std::condition_variable io_done_cv_;
    bool io_stop_ = false;
    uint64_t io_epoch_ = 0;
    int io_wake_limit_ = 32;
    std::atomic<int> io_active_{0};
    std::atomic<int> io_next_item_{0};

    // Dedicated spin-then-park fast workers for M <= 12 mmap decode/verify (< 40 us, 0 cv wakeup latency)
    std::vector<std::thread> fast_pool_;
    std::mutex fast_mu_;
    std::condition_variable fast_cv_;
    std::atomic<bool> fast_stop_{false};
    std::atomic<uint64_t> fast_epoch_{0};
    std::atomic<int> fast_active_{0};
    std::atomic<int> fast_next_item_{0};
    std::atomic<int> fast_parked_{0};

    // Current async job descriptors
    std::vector<int32_t>   job_rows_;
    std::vector<uint64_t>  job_pairs_;
    std::vector<SortedRun> job_runs_;
    bool   job_use_runs_ = false;
    float* job_dst_ = nullptr;
    int    job_total_rows_ = 0;

    void io_worker_loop(int tid);
    void fast_worker_loop(int tid);
    bool fetch_one_row(int32_t row_idx, float* dst_128);
};

} // namespace q4e
