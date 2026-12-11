#pragma once

#include "q4e/engine.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <vector>

namespace q4e {

// Multi-session Prefix Snapshot Cache (RAM LRU + optional NVMe disk spill).
// Stores exact DeltaNet SSM + conv + PLE + KV + Indexer states so multi-turn
// Claude Code & pi sessions achieve near-instant TTFT on cached system/conversation prefixes!
class PrefixCache {
public:
    PrefixCache(size_t ram_budget_mb = 1024, std::string disk_dir = "", uint64_t model_sig = 0);

    // Find the longest cached snapshot whose tokens are an exact strict prefix of `tokens`.
    // Returns nullptr if no prefix matches (or if matched_len < min_prefix_tokens).
    const PrefixSnapshot* find_best_prefix(const std::vector<int32_t>& tokens, int min_prefix_tokens = 32);

    // Store a snapshot in the cache (evicting LRU entries to disk/drop if over RAM budget).
    // If `also_persist` is true and disk_dir_ is set, also writes a warm .q4snap copy to NVMe.
    void put(PrefixSnapshot snap, bool also_persist = false);

    // Persist up to `max_files` most recently used entries (>= min_tokens) to disk_dir_ for instant restart.
    void persist_to_disk(int min_tokens = 256, int max_files = 4);

    void clear();

    size_t num_entries() const { return entries_.size(); }
    size_t ram_bytes_used() const { return ram_used_; }

private:
    struct Entry {
        uint64_t hash = 0;
        size_t   n_tokens = 0;
        std::vector<int32_t> tokens;
        std::unique_ptr<PrefixSnapshot> snap; // nullptr if spilled to disk
        std::string disk_path;
        size_t   ram_bytes = 0;
        uint64_t last_used = 0;
    };

    size_t ram_budget_bytes_ = 1024ULL * 1024 * 1024;
    std::string disk_dir_;
    uint64_t model_sig_ = 0;
    size_t ram_used_ = 0;
    uint64_t clock_  = 0;
    std::vector<Entry> entries_;

    static uint64_t hash_tokens(const std::vector<int32_t>& toks);
    static size_t snapshot_bytes(const PrefixSnapshot& s);
    void load_index_from_disk();
    void evict_if_needed();
    bool spill_to_disk(Entry& e);
    bool load_from_disk(Entry& e);
};

} // namespace q4e
