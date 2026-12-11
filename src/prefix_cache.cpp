#include "q4e/prefix_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace q4e {

PrefixCache::PrefixCache(size_t ram_budget_mb, std::string disk_dir, uint64_t model_sig)
    : ram_budget_bytes_(ram_budget_mb * 1024ULL * 1024ULL), disk_dir_(std::move(disk_dir)), model_sig_(model_sig) {
    if (!disk_dir_.empty()) {
        std::error_code ec;
        fs::create_directories(disk_dir_, ec);
        load_index_from_disk();
    }
}

void PrefixCache::load_index_from_disk() {
    if (disk_dir_.empty()) return;
    std::error_code ec;
    int loaded = 0;
    for (const auto& de : fs::directory_iterator(disk_dir_, ec)) {
        if (!de.is_regular_file()) continue;
        if (de.path().extension() != ".q4snap") continue;
        std::ifstream f(de.path(), std::ios::binary);
        if (!f) continue;
        char magic[4];
        uint64_t sig = 0;
        int32_t pos = 0, mpos = 0;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&sig), 8);
        f.read(reinterpret_cast<char*>(&pos), 4);
        f.read(reinterpret_cast<char*>(&mpos), 4);
        if (!f || std::memcmp(magic, "Q4S6", 4) != 0 || sig != model_sig_ || pos <= 0) continue;
        uint64_t tok_bytes = 0;
        f.read(reinterpret_cast<char*>(&tok_bytes), 8);
        if (!f || tok_bytes == 0 || tok_bytes > (262144ULL * 4)) continue;
        std::vector<int32_t> toks(tok_bytes / sizeof(int32_t));
        f.read(reinterpret_cast<char*>(toks.data()), (std::streamsize)tok_bytes);
        if (!f) continue;

        Entry e;
        e.hash = hash_tokens(toks);
        e.n_tokens = toks.size();
        e.tokens = std::move(toks);
        e.disk_path = de.path().string();
        e.last_used = ++clock_;
        entries_.push_back(std::move(e));
        ++loaded;
    }
    if (loaded > 0) {
        std::fprintf(stderr, "[q4e] Indexed %d persistent NVMe prefix snapshot(s) from %s\n", loaded, disk_dir_.c_str());
    }
}

uint64_t PrefixCache::hash_tokens(const std::vector<int32_t>& toks) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t t : toks) {
        h ^= (uint64_t)(uint32_t)t;
        h *= 1099511628211ULL;
    }
    return h;
}

size_t PrefixCache::snapshot_bytes(const PrefixSnapshot& s) {
    return s.tokens.size() * sizeof(int32_t) +
           s.ssm_states_ram.size() +
           s.conv_states_ram.size() +
           s.kv_k_ram.size() +
           s.kv_v_ram.size() +
           s.idx_raw_ram.size() +
           s.idx_pooled_ram.size() +
           s.mtp_kv_k_ram.size() +
           s.mtp_kv_v_ram.size() +
           s.mtp_idx_raw_ram.size() +
           s.mtp_idx_pooled_ram.size() +
           s.h_last_ram.size() +
           s.dflash_kv_k_ram.size() +
           s.dflash_kv_v_ram.size();
}

const PrefixSnapshot* PrefixCache::find_best_prefix(const std::vector<int32_t>& tokens, int min_prefix_tokens) {
    int best_idx = -1;
    size_t best_len = 0;

    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        if (e.n_tokens < (size_t)min_prefix_tokens) continue;
        // Must be strictly shorter so at least 1 suffix token runs to produce logits!
        if (e.n_tokens >= tokens.size()) continue;
        if (e.n_tokens <= best_len) continue;
        if (std::memcmp(e.tokens.data(), tokens.data(), e.n_tokens * sizeof(int32_t)) == 0) {
            best_len = e.n_tokens;
            best_idx = (int)i;
        }
    }
    if (best_idx < 0) return nullptr;

    auto& e = entries_[best_idx];
    e.last_used = ++clock_;
    if (!e.snap) {
        if (!load_from_disk(e)) return nullptr;
    }
    // Re-find by hash+len in case evict_if_needed() erased another entry when disk_dir_ is empty
    const PrefixSnapshot* res = nullptr;
    for (const auto& cand : entries_) {
        if (cand.last_used == clock_ && cand.snap) {
            res = cand.snap.get();
            break;
        }
    }
    return res;
}

void PrefixCache::put(PrefixSnapshot snap, bool also_persist) {
    if (snap.tokens.empty()) return;
    uint64_t h = hash_tokens(snap.tokens);

    // Replace existing identical prefix if present
    for (auto& e : entries_) {
        if (e.hash == h && e.n_tokens == snap.tokens.size() && e.tokens == snap.tokens) {
            ram_used_ -= e.ram_bytes;
            e.ram_bytes = snapshot_bytes(snap);
            e.snap = std::make_unique<PrefixSnapshot>(std::move(snap));
            e.last_used = ++clock_;
            ram_used_ += e.ram_bytes;
            if (also_persist && !disk_dir_.empty() && e.disk_path.empty()) spill_to_disk(e);
            evict_if_needed();
            return;
        }
    }

    Entry e;
    e.hash = h;
    e.n_tokens = snap.tokens.size();
    e.tokens = snap.tokens;
    e.ram_bytes = snapshot_bytes(snap);
    e.snap = std::make_unique<PrefixSnapshot>(std::move(snap));
    e.last_used = ++clock_;
    ram_used_ += e.ram_bytes;
    if (also_persist && !disk_dir_.empty()) spill_to_disk(e);
    entries_.push_back(std::move(e));
    evict_if_needed();
}

void PrefixCache::persist_to_disk(int min_tokens, int max_files) {
    if (disk_dir_.empty()) return;
    std::vector<size_t> idxs;
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].snap && (int)entries_[i].n_tokens >= min_tokens) idxs.push_back(i);
    }
    std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
        return entries_[a].last_used > entries_[b].last_used;
    });
    int saved = 0;
    for (size_t i : idxs) {
        if (saved >= max_files) break;
        if (entries_[i].disk_path.empty()) spill_to_disk(entries_[i]);
        ++saved;
    }
}

void PrefixCache::evict_if_needed() {
    while (ram_used_ > ram_budget_bytes_) {
        int victim = -1;
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].snap && entries_[i].last_used < oldest) {
                oldest = entries_[i].last_used;
                victim = (int)i;
            }
        }
        if (victim < 0) break;
        // Keep the most recently inserted entry if it's the only one in RAM
        size_t in_ram = 0;
        for (const auto& x : entries_) if (x.snap) in_ram++;
        if (in_ram <= 1) break;

        auto& ve = entries_[victim];
        ram_used_ -= ve.ram_bytes;
        ve.ram_bytes = 0;
        if (!disk_dir_.empty() && spill_to_disk(ve)) {
            ve.snap.reset();
        } else {
            entries_.erase(entries_.begin() + victim);
        }
    }
}

bool PrefixCache::spill_to_disk(Entry& e) {
    if (!e.snap || disk_dir_.empty()) return false;
    char fname[64];
    std::snprintf(fname, sizeof(fname), "snap_%016llx_%zu.q4snap",
                  (unsigned long long)e.hash, e.n_tokens);
    e.disk_path = (fs::path(disk_dir_) / fname).string();
    std::ofstream f(e.disk_path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    const auto& s = *e.snap;
    auto write_vec = [&](const auto& v) {
        uint64_t sz = v.size() * sizeof(v[0]);
        f.write(reinterpret_cast<const char*>(&sz), 8);
        if (sz > 0) f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)sz);
    };
    int32_t pos = s.pos;
    int32_t mpos = s.mtp_pos;
    f.write("Q4S6", 4);
    f.write(reinterpret_cast<const char*>(&model_sig_), 8);
    f.write(reinterpret_cast<const char*>(&pos), 4);
    f.write(reinterpret_cast<const char*>(&mpos), 4);
    write_vec(s.tokens);
    write_vec(s.ssm_states_ram);
    write_vec(s.conv_states_ram);
    write_vec(s.kv_k_ram);
    write_vec(s.kv_v_ram);
    write_vec(s.idx_raw_ram);
    write_vec(s.idx_pooled_ram);
    write_vec(s.mtp_kv_k_ram);
    write_vec(s.mtp_kv_v_ram);
    write_vec(s.mtp_idx_raw_ram);
    write_vec(s.mtp_idx_pooled_ram);
    write_vec(s.h_last_ram);
    write_vec(s.dflash_kv_k_ram);
    write_vec(s.dflash_kv_v_ram);
    return f.good();
}

bool PrefixCache::load_from_disk(Entry& e) {
    if (e.disk_path.empty() || !fs::exists(e.disk_path)) return false;
    std::ifstream f(e.disk_path, std::ios::binary);
    if (!f) return false;
    char magic[4];
    uint64_t sig = 0;
    int32_t pos = 0, mpos = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&sig), 8);
    f.read(reinterpret_cast<char*>(&pos), 4);
    f.read(reinterpret_cast<char*>(&mpos), 4);
    if (!f || std::memcmp(magic, "Q4S6", 4) != 0 || sig != model_sig_) return false;

    auto s = std::make_unique<PrefixSnapshot>();
    s->pos = pos;
    s->mtp_pos = mpos;
    auto read_vec = [&](auto& v) {
        uint64_t sz = 0;
        f.read(reinterpret_cast<char*>(&sz), 8);
        v.resize(sz / sizeof(v[0]));
        if (sz > 0) f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)sz);
    };
    read_vec(s->tokens);
    read_vec(s->ssm_states_ram);
    read_vec(s->conv_states_ram);
    read_vec(s->kv_k_ram);
    read_vec(s->kv_v_ram);
    read_vec(s->idx_raw_ram);
    read_vec(s->idx_pooled_ram);
    read_vec(s->mtp_kv_k_ram);
    read_vec(s->mtp_kv_v_ram);
    read_vec(s->mtp_idx_raw_ram);
    read_vec(s->mtp_idx_pooled_ram);
    read_vec(s->h_last_ram);
    read_vec(s->dflash_kv_k_ram);
    read_vec(s->dflash_kv_v_ram);
    if (!f) return false;

    e.ram_bytes = snapshot_bytes(*s);
    e.snap = std::move(s);
    ram_used_ += e.ram_bytes;
    evict_if_needed();
    return true;
}

void PrefixCache::clear() {
    for (const auto& e : entries_) {
        if (!e.disk_path.empty()) {
            std::error_code ec;
            fs::remove(e.disk_path, ec);
        }
    }
    entries_.clear();
    ram_used_ = 0;
}

} // namespace q4e
