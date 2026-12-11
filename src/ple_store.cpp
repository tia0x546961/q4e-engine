#include "q4e/ple_store.hpp"

#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace q4e {

PleStore::~PleStore() {
    shutdown();
}

void PleStore::init(const ModelConfig& cfg, size_t ram_cache_mb, int io_threads) {
    shutdown();
    cfg_ = cfg;
    if (cfg_.ple_layer < 0 || cfg_.ple_n_heads == 0) return;

    fd_ = ::open(cfg_.ple_gguf_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("PleStore: cannot open PLE GGUF: " + cfg_.ple_gguf_path);
    }
    // Disable Linux 128 KB page-cache readahead amplification on 72-byte random PLE row lookups!
    (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    row_bytes_ = dtype_row_bytes(cfg_.ple_dtype, cfg_.ple_head_dim);
    if (row_bytes_ > sizeof(CacheSlot::raw)) {
        throw std::runtime_error("PleStore: row_bytes exceeds CacheSlot::raw");
    }

    // Read-only mmap of the GGUF PLE tensor region (page-aligned, MADV_RANDOM, zero anonymous swap commit)
    ple_mmap_base_ = nullptr;
    ple_mmap_ = nullptr;
    ple_mmap_len_ = 0;
    if (cfg_.ple_num_rows > 0) {
        long page_sz = ::sysconf(_SC_PAGESIZE);
        if (page_sz > 0) {
            uint64_t page_mask = (uint64_t)page_sz - 1ULL;
            off_t map_off = (off_t)(cfg_.ple_file_offset & ~page_mask);
            size_t map_pad = (size_t)(cfg_.ple_file_offset - (uint64_t)map_off);
            size_t map_len = map_pad + (size_t)cfg_.ple_num_rows * row_bytes_;
            void* p = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd_, map_off);
            if (p != MAP_FAILED) {
                ple_mmap_base_ = p;
                ple_mmap_len_ = map_len;
                ple_mmap_ = static_cast<const uint8_t*>(p) + map_pad;
                (void)::madvise(p, map_len, MADV_RANDOM);
            }
        }
    }

    // Power-of-two direct-mapped cache (~80B per slot)
    size_t target_slots = (ram_cache_mb * 1024ULL * 1024ULL) / sizeof(CacheSlot);
    size_t pow2 = 1024;
    while (pow2 * 2 <= target_slots) pow2 *= 2;
    cache_.assign(pow2, CacheSlot{0, {}});
    cache_mask_ = pow2 - 1;

    // 4096 spinlock stripes for lock-free-like concurrent cache access
    stripe_locks_ = std::vector<std::atomic_flag>(4096);
    for (auto& f : stripe_locks_) f.clear();

    io_stop_ = false;
    io_epoch_ = 0;
    io_active_ = 0;
    int nt = std::max(1, std::min(io_threads, 32));
    io_wake_limit_ = nt;
    io_pool_.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        io_pool_.emplace_back(&PleStore::io_worker_loop, this, t);
    }

    if (ple_mmap_ != nullptr) {
        fast_stop_.store(false, std::memory_order_relaxed);
        fast_epoch_.store(0, std::memory_order_relaxed);
        fast_active_.store(0, std::memory_order_relaxed);
        fast_parked_.store(0, std::memory_order_relaxed);
        constexpr int kFastWorkers = 2;
        fast_pool_.reserve(kFastWorkers);
        for (int t = 0; t < kFastWorkers; ++t) {
            fast_pool_.emplace_back(&PleStore::fast_worker_loop, this, t);
        }
    }
}

void PleStore::shutdown() {
    if (!fast_pool_.empty()) {
        {
            std::lock_guard<std::mutex> lk(fast_mu_);
            fast_stop_.store(true, std::memory_order_release);
            fast_epoch_.fetch_add(1, std::memory_order_release);
        }
        fast_cv_.notify_all();
        for (auto& th : fast_pool_) {
            if (th.joinable()) th.join();
        }
        fast_pool_.clear();
    }
    if (!io_pool_.empty()) {
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            io_stop_ = true;
            ++io_epoch_;
        }
        io_cv_.notify_all();
        for (auto& th : io_pool_) {
            if (th.joinable()) th.join();
        }
        io_pool_.clear();
    }
    if (ple_mmap_base_ != nullptr) {
        ::munmap(ple_mmap_base_, ple_mmap_len_);
        ple_mmap_base_ = nullptr;
        ple_mmap_ = nullptr;
        ple_mmap_len_ = 0;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

void PleStore::compute_row_indices(int32_t tok, const int32_t* prev_tokens, int n_prev, int32_t* out_rows) const {
    const int n_gram   = (int)cfg_.ple_ngram_size;
    const int per_gram = (int)cfg_.ple_heads_per_ngram;
    const int32_t eos  = (int32_t)cfg_.ple_eos_token;

    int64_t ctx[8];
    ctx[0] = tok;
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        // prev_tokens is oldest-first of length n_prev (at most n_gram - 1)
        int32_t t = -1;
        if (!cut && s <= n_prev) {
            t = prev_tokens[n_prev - s];
        }
        cut = cut || (t < 0) || (t == eos);
        ctx[s] = cut ? eos : t;
    }

    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * cfg_.ple_multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= (uint64_t)ctx[j] * cfg_.ple_multipliers[j];
        }
        int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            int h = base + g;
            out_rows[h] = (int32_t)(mixed % (uint64_t)cfg_.ple_head_vocab_sizes[h] + cfg_.ple_head_offsets[h]);
        }
    }
}

bool PleStore::fetch_one_row(int32_t row_idx, float* dst_128) {
    uint64_t key = (uint64_t)row_idx + 1;
    // SplitMix64 hash for uniform cache distribution
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    size_t slot_idx = (size_t)(h ^ (h >> 27)) & cache_mask_;
    size_t stripe = slot_idx & 4095;

    uint8_t local_raw[256];
    bool hit = false;
    while (stripe_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
    if (cache_[slot_idx].key_row == key) {
        if (dst_128 != nullptr) {
            std::memcpy(local_raw, cache_[slot_idx].raw, row_bytes_);
        }
        hit = true;
    }
    stripe_locks_[stripe].clear(std::memory_order_release);

    if (!hit) {
        if (ple_mmap_ != nullptr) {
            const uint8_t* src = ple_mmap_ + (size_t)row_idx * row_bytes_;
            std::memcpy(local_raw, src, row_bytes_);
        } else {
            uint64_t off = cfg_.ple_file_offset + (uint64_t)row_idx * row_bytes_;
            ssize_t r = ::pread(fd_, local_raw, row_bytes_, (off_t)off);
            if (r != (ssize_t)row_bytes_) {
                throw std::runtime_error("PleStore: pread failed on PLE row " + std::to_string(row_idx));
            }
        }
        while (stripe_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
        cache_[slot_idx].key_row = key;
        std::memcpy(cache_[slot_idx].raw, local_raw, row_bytes_);
        stripe_locks_[stripe].clear(std::memory_order_release);
    }

    if (dst_128 != nullptr) {
        dequant_row(cfg_.ple_dtype, local_raw, dst_128, cfg_.ple_head_dim);
    }
    return hit;
}

void PleStore::io_worker_loop(int tid) {
    uint64_t my_epoch = 0;
    const size_t hd = (size_t)cfg_.ple_head_dim;
    std::vector<float> tmp_row(hd);
    while (true) {
        bool participate = false;
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            io_cv_.wait(lk, [&] { return io_stop_ || io_epoch_ != my_epoch; });
            if (io_stop_) return;
            my_epoch = io_epoch_;
            participate = (tid < io_wake_limit_);
        }
        if (!participate) continue;

        uint64_t local_hits = 0, local_misses = 0;
        if (job_use_runs_) {
            const int n_runs = (int)job_runs_.size();
            while (true) {
                int r0 = io_next_item_.fetch_add(16, std::memory_order_relaxed);
                if (r0 >= n_runs) break;
                int r1 = std::min(n_runs, r0 + 16);
                for (int ri = r0; ri < r1; ++ri) {
                    const auto& run = job_runs_[(size_t)ri];
                    if (job_dst_ != nullptr) {
                        uint32_t first_pos = (uint32_t)job_pairs_[(size_t)run.start];
                        float* first_dst = job_dst_ + (size_t)first_pos * hd;
                        bool hit = fetch_one_row(run.row_idx, first_dst);
                        if (hit) local_hits += (uint64_t)run.count;
                        else { local_misses++; local_hits += (uint64_t)(run.count - 1); }
                        for (int c = 1; c < run.count; ++c) {
                            uint32_t pos = (uint32_t)job_pairs_[(size_t)(run.start + c)];
                            std::memcpy(job_dst_ + (size_t)pos * hd, first_dst, hd * sizeof(float));
                        }
                    } else {
                        bool hit = fetch_one_row(run.row_idx, nullptr);
                        if (hit) local_hits++; else local_misses++;
                    }
                }
            }
        } else {
            const int step = (job_total_rows_ <= 192) ? 1 : 2;
            while (true) {
                int i0 = io_next_item_.fetch_add(step, std::memory_order_relaxed);
                if (i0 >= job_total_rows_) break;
                int i1 = std::min(job_total_rows_, i0 + step);
                for (int idx = i0; idx < i1; ++idx) {
                    float* dst = job_dst_ ? (job_dst_ + (size_t)idx * hd) : nullptr;
                    if (fetch_one_row(job_rows_[(size_t)idx], dst)) local_hits++;
                    else local_misses++;
                }
            }
        }
        if (local_hits)   hits_.fetch_add(local_hits, std::memory_order_relaxed);
        if (local_misses) misses_.fetch_add(local_misses, std::memory_order_relaxed);

        if (io_active_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(io_mu_);
            io_done_cv_.notify_all();
        }
    }
}

void PleStore::fast_worker_loop(int /*tid*/) {
    constexpr int SPIN_ITERS = 60000;
    uint64_t my_epoch = 0;
    const size_t hd = (size_t)cfg_.ple_head_dim;
    while (true) {
        bool ready = false;
        for (int iter = 0; iter < SPIN_ITERS; ++iter) {
            if (fast_stop_.load(std::memory_order_relaxed)) return;
            if (fast_epoch_.load(std::memory_order_acquire) != my_epoch) {
                ready = true;
                break;
            }
            _mm_pause();
        }
        if (!ready) {
            std::unique_lock<std::mutex> lk(fast_mu_);
            fast_parked_.fetch_add(1, std::memory_order_seq_cst);
            fast_cv_.wait(lk, [&] {
                return fast_stop_.load(std::memory_order_relaxed) ||
                       fast_epoch_.load(std::memory_order_seq_cst) != my_epoch;
            });
            fast_parked_.fetch_sub(1, std::memory_order_relaxed);
            if (fast_stop_.load(std::memory_order_relaxed)) return;
        }
        my_epoch = fast_epoch_.load(std::memory_order_acquire);

        uint64_t local_hits = 0, local_misses = 0;
        constexpr int step = 2;
        while (true) {
            int i0 = fast_next_item_.fetch_add(step, std::memory_order_relaxed);
            if (i0 >= job_total_rows_) break;
            int i1 = std::min(job_total_rows_, i0 + step);
            for (int idx = i0; idx < i1; ++idx) {
                float* dst = job_dst_ ? (job_dst_ + (size_t)idx * hd) : nullptr;
                if (fetch_one_row(job_rows_[(size_t)idx], dst)) local_hits++;
                else local_misses++;
            }
        }
        if (local_hits)   hits_.fetch_add(local_hits, std::memory_order_relaxed);
        if (local_misses) misses_.fetch_add(local_misses, std::memory_order_relaxed);

        fast_active_.fetch_sub(1, std::memory_order_release);
    }
}

void PleStore::prefetch_async(const int32_t* tokens, int n_tokens,
                              const int32_t* history_tail, int history_len,
                              float* dst_fp32) {
    if (cfg_.ple_layer < 0 || n_tokens <= 0) return;
    wait_prefetch(); // Cleanly join any background warm_cache_async before mutating job buffers!

    const int n_prev = (int)cfg_.ple_ngram_size - 1;
    const int n_heads = (int)cfg_.ple_n_heads;
    job_total_rows_ = n_tokens * n_heads;
    job_rows_.resize((size_t)job_total_rows_);
    job_dst_ = dst_fp32;

    int32_t prev_buf[8];
    for (int i = 0; i < n_tokens; ++i) {
        int avail = 0;
        for (int s = n_prev; s >= 1; --s) {
            int pos_in_batch = i - s;
            int32_t t = -1;
            if (pos_in_batch >= 0) {
                t = tokens[pos_in_batch];
            } else {
                int h_idx = history_len + pos_in_batch;
                if (h_idx >= 0 && history_tail) t = history_tail[h_idx];
            }
            prev_buf[avail++] = t;
        }
        compute_row_indices(tokens[i], prev_buf, n_prev, job_rows_.data() + (size_t)i * n_heads);
    }

    if (n_tokens >= 64) {
        // Deduplicate & LBA-sort PLE row indices -> eliminates ~40% duplicate preads/dequants + monotonic NVMe order!
        job_pairs_.resize((size_t)job_total_rows_);
        for (int idx = 0; idx < job_total_rows_; ++idx) {
            job_pairs_[(size_t)idx] = ((uint64_t)(uint32_t)job_rows_[(size_t)idx] << 32) | (uint32_t)idx;
        }
        std::sort(job_pairs_.begin(), job_pairs_.end());
        job_runs_.clear();
        job_runs_.reserve((size_t)job_total_rows_);
        int cur = 0;
        while (cur < job_total_rows_) {
            uint32_t r = (uint32_t)(job_pairs_[(size_t)cur] >> 32);
            int nxt = cur + 1;
            while (nxt < job_total_rows_ && (uint32_t)(job_pairs_[(size_t)nxt] >> 32) == r) ++nxt;
            job_runs_.push_back({(int32_t)r, cur, nxt - cur});
            cur = nxt;
        }
        job_use_runs_ = true;
    } else {
        job_use_runs_ = false;
    }

    if (n_tokens <= 12 && ple_mmap_ != nullptr) {
        job_use_runs_ = false;
        bool need_nvme = (dst_fp32 == nullptr);
        if (!need_nvme) {
            const long page_sz = ::sysconf(_SC_PAGESIZE);
            const uintptr_t page_mask = (uintptr_t)page_sz - 1u;
            for (int idx = 0; idx < job_total_rows_; ++idx) {
                int32_t row_idx = job_rows_[(size_t)idx];
                uint64_t key = (uint64_t)row_idx + 1;
                uint64_t h = key * 0x9E3779B97F4A7C15ULL;
                h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
                size_t slot_idx = (size_t)(h ^ (h >> 27)) & cache_mask_;
                if (cache_[slot_idx].key_row == key) continue;
                const uint8_t* addr = ple_mmap_ + (size_t)row_idx * row_bytes_;
                uintptr_t paddr = reinterpret_cast<uintptr_t>(addr) & ~page_mask;
                unsigned char vec = 0;
                if (::mincore(reinterpret_cast<void*>(paddr), (size_t)page_sz, &vec) != 0 || (vec & 1u) == 0u) {
                    need_nvme = true;
                    break;
                }
            }
        }
        if (!need_nvme && !fast_pool_.empty()) {
            fast_next_item_.store(0, std::memory_order_relaxed);
            fast_active_.store((int)fast_pool_.size(), std::memory_order_release);
            fast_epoch_.fetch_add(1, std::memory_order_seq_cst);
            if (fast_parked_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(fast_mu_);
                fast_cv_.notify_all();
            }
            return;
        }
    }

    const int n_pool = (int)io_pool_.size();
    const int wake = job_use_runs_ ? n_pool
        : ((n_tokens <= 12 && ple_mmap_ != nullptr)
               ? std::max(1, std::min({n_pool, 16, job_total_rows_}))
               : std::max(1, std::min(n_pool, (job_total_rows_ <= 32) ? 4 : 8)));
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        io_wake_limit_ = wake;
        io_next_item_.store(0, std::memory_order_relaxed);
        io_active_.store(wake, std::memory_order_release);
        ++io_epoch_;
    }
    io_cv_.notify_all();
}

void PleStore::warm_cache_async(const int32_t* tokens, int n_tokens,
                                const int32_t* history_tail, int history_len) {
    if (cfg_.ple_layer < 0 || n_tokens <= 0) return;
    prefetch_async(tokens, n_tokens, history_tail, history_len, nullptr);
}

void PleStore::wait_prefetch() {
    if (cfg_.ple_layer < 0) return;
    if (!fast_pool_.empty()) {
        while (fast_active_.load(std::memory_order_acquire) != 0) {
            _mm_pause();
        }
    }
    if (io_pool_.empty()) return;
    if (io_active_.load(std::memory_order_acquire) == 0) return;
    std::unique_lock<std::mutex> lk(io_mu_);
    io_done_cv_.wait(lk, [&] { return io_active_.load(std::memory_order_acquire) == 0; });
}

void PleStore::lookup_batch(const int32_t* tokens, int n_tokens,
                            const int32_t* history_tail, int history_len,
                            float* out_fp32) {
    prefetch_async(tokens, n_tokens, history_tail, history_len, out_fp32);
    wait_prefetch();
}

} // namespace q4e
