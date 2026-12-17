#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

namespace q4e {

// O(1) Incremental Rolling-Hash Suffix / N-gram Lookup Index for speculative drafting.
// Maintains a 65,536-bucket hash chain over the most recent 32,768 tokens with O(1) rollback.
class SamLookup {
public:
    static constexpr int kBuckets  = 65536;
    static constexpr int kWindow   = 32768;
    static constexpr int kWinMask  = kWindow - 1;
    static constexpr int kMaxChain = 32;

    SamLookup() {
        head_.assign(kBuckets, -1);
        prev_pos_.assign(kWindow, -1);
        ring_bucket_.assign(kWindow, 0);
    }

    void reset() {
        std::fill(head_.begin(), head_.end(), -1);
        indexed_len_ = 0;
    }

    void sync(const std::vector<int32_t>& hist) {
        const size_t n = hist.size();
        if (n == indexed_len_) return;

        if (n < indexed_len_) {
            if (n == 0 || (indexed_len_ - n) >= (size_t)kWindow) {
                reset();
                size_t start = (n > (size_t)kWindow) ? (n - (size_t)kWindow) : 0;
                for (size_t p = std::max<size_t>(3, start); p < n; ++p) {
                    push_at(hist, p);
                }
                indexed_len_ = n;
                return;
            }
            for (size_t p = indexed_len_; p > n; --p) {
                size_t pos = p - 1;
                if (pos >= 3) {
                    uint16_t h = ring_bucket_[pos & (size_t)kWinMask];
                    if (head_[h] == (int32_t)pos) {
                        head_[h] = prev_pos_[pos & (size_t)kWinMask];
                    }
                }
            }
            indexed_len_ = n;
            return;
        }

        // Advance forward; if jumping more than kWindow tokens, only index the last kWindow
        if (n - indexed_len_ > (size_t)kWindow) {
            reset();
            indexed_len_ = n - (size_t)kWindow;
        }
        for (size_t p = std::max<size_t>(3, indexed_len_); p < n; ++p) {
            push_at(hist, p);
        }
        indexed_len_ = n;
    }

    int lookup(const std::vector<int32_t>& hist, int32_t cur_tok,
               int max_drafts, int32_t* out_drafts,
               const std::function<bool(int32_t)>& is_stop,
               bool mtp_active,
               int* out_match_len = nullptr,
               bool* out_rep2 = nullptr) {
        sync(hist);
        if (out_match_len) *out_match_len = 0;
        if (out_rep2) *out_rep2 = false;
        const int H = (int)hist.size();
        if (H < 4 || max_drafts < 2) return 0;

        const int lo = std::max(3, H - kWindow);
        const uint16_t h = hash4(hist[H - 3], hist[H - 2], hist[H - 1], cur_tok);

        int best_p   = -1;
        int best_len = 0;

        // Track repeated 4-gram continuations (next1, next2) for high-confidence len >= 4 code lookup
        struct ContEntry { int32_t t1; int32_t t2; int first_p; int count; };
        ContEntry conts[8];
        int n_conts = 0;
        int rep2_p  = -1;

        int steps = 0;
        for (int p = head_[h]; p >= lo && steps < kMaxChain; p = prev_pos_[p & kWinMask], ++steps) {
            if (p > H - 3) continue; // Need at least 2 continuation tokens
            if (hist[p] != cur_tok || hist[p - 1] != hist[H - 1] ||
                hist[p - 2] != hist[H - 2] || hist[p - 3] != hist[H - 3]) {
                continue;
            }
            int k = 4;
            const int max_k = std::min({16, p + 1, H});
            while (k < max_k && hist[p - k] == hist[H - k]) {
                ++k;
            }
            if (k > best_len) {
                best_len = k;
                best_p   = p;
            }

            int32_t t1 = hist[p + 1];
            int32_t t2 = hist[p + 2];
            int found = -1;
            for (int c = 0; c < n_conts; ++c) {
                if (conts[c].t1 == t1 && conts[c].t2 == t2) {
                    found = c;
                    break;
                }
            }
            if (found >= 0) {
                conts[found].count++;
                if (conts[found].count == 2 && rep2_p < 0) {
                    rep2_p = conts[found].first_p;
                }
            } else if (n_conts < 8) {
                conts[n_conts++] = {t1, t2, p, 1};
            }
        }

        int chosen_p = -1;
        if (mtp_active) {
            if (best_len >= 6) {
                chosen_p = best_p;
            } else if (rep2_p >= 0) {
                chosen_p = rep2_p;
            }
        } else {
            if (best_len >= 6 || (best_len >= 5 && rep2_p >= 0)) {
                chosen_p = best_p;
            }
        }
        if (chosen_p < 0) return 0;

        const int avail = std::min(max_drafts, H - (chosen_p + 1));
        if (avail < 2) return 0;

        int cnt = 0;
        for (int i = 0; i < avail; ++i) {
            int32_t dt = hist[chosen_p + 1 + i];
            out_drafts[cnt++] = dt;
            if (is_stop(dt)) break;
        }
        if (cnt < 2) return 0;
        if (out_match_len) *out_match_len = best_len;
        if (out_rep2) *out_rep2 = (rep2_p >= 0);
        return cnt;
    }

    // Gun 2: Hybrid DFlash2 + Suffix Relay Stitching.
    // Matches the tail of virtual sequence (hist || chain[0..chain_len-1]) against hist
    // (where chain[0] = anchor next_tok, chain[1..cur_k] = DFlash2 draft tokens) and copies
    // continuation tokens directly onto the end of the DFlash2 draft in O(1) (~0.5 us)!
    int lookup_relay(const std::vector<int32_t>& hist,
                     const int32_t* chain, int chain_len,
                     int max_ext, int32_t* out_ext,
                     const std::function<bool(int32_t)>& is_stop,
                     int min_match = 6,
                     int* out_match_len = nullptr,
                     bool* out_rep2 = nullptr) {
        sync(hist);
        if (out_match_len) *out_match_len = 0;
        if (out_rep2) *out_rep2 = false;
        const int H = (int)hist.size();
        const int L = H + chain_len;
        if (H < 4 || chain_len < 2 || L < 4 || max_ext < 2) return 0;

        auto tok_at = [&](int idx) -> int32_t {
            return (idx < H) ? hist[idx] : chain[idx - H];
        };

        const int32_t a0 = tok_at(L - 4);
        const int32_t a1 = tok_at(L - 3);
        const int32_t a2 = tok_at(L - 2);
        const int32_t a3 = tok_at(L - 1);
        const uint16_t h = hash4(a0, a1, a2, a3);
        const int lo = std::max(3, H - kWindow);

        int best_p   = -1;
        int best_len = 0;

        struct ContEntry { int32_t t1; int32_t t2; int first_p; int count; };
        ContEntry conts[8];
        int n_conts = 0;
        int rep2_p  = -1;

        int steps = 0;
        for (int p = head_[h]; p >= lo && steps < kMaxChain; p = prev_pos_[p & kWinMask], ++steps) {
            if (p + 2 >= L) continue;
            if (hist[p] != a3 || hist[p - 1] != a2 || hist[p - 2] != a1 || hist[p - 3] != a0) {
                continue;
            }
            int k = 4;
            const int max_k = std::min({16, p + 1, L});
            while (k < max_k && hist[p - k] == tok_at(L - 1 - k)) {
                ++k;
            }
            if (k > best_len) {
                best_len = k;
                best_p   = p;
            }

            const int32_t t1 = tok_at(p + 1);
            const int32_t t2 = tok_at(p + 2);
            int found = -1;
            for (int c = 0; c < n_conts; ++c) {
                if (conts[c].t1 == t1 && conts[c].t2 == t2) {
                    found = c;
                    break;
                }
            }
            if (found >= 0) {
                conts[found].count++;
                if (conts[found].count == 2 && rep2_p < 0) {
                    rep2_p = conts[found].first_p;
                }
            } else if (n_conts < 8) {
                conts[n_conts++] = {t1, t2, p, 1};
            }
        }

        // Buckwell-strict high-confidence gate: require exact >= min_match (default 6-gram) match!
        // Prevents 4/5-gram prose/ZH false positives that waste cold experts.
        int chosen_p = -1;
        if (best_len >= min_match) {
            chosen_p = best_p;
        } else if (min_match <= 5 && best_len >= 5 && rep2_p >= 0) {
            chosen_p = best_p;
        }
        if (chosen_p < 0) return 0;

        const int avail = std::min(max_ext, L - (chosen_p + 1));
        if (avail < 2) return 0;

        int cnt = 0;
        for (int i = 0; i < avail; ++i) {
            int32_t dt = tok_at(chosen_p + 1 + i);
            out_ext[cnt++] = dt;
            if (is_stop(dt)) break;
        }
        if (cnt < 2) return 0;
        if (out_match_len) *out_match_len = best_len;
        if (out_rep2) *out_rep2 = (rep2_p >= 0);
        return cnt;
    }

private:
    static inline uint16_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t x = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL;
        x = (x ^ (uint64_t)(uint32_t)b) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (uint64_t)(uint32_t)c) * 0x94D049BB133111EBULL;
        x = (x ^ (uint64_t)(uint32_t)d) * 0x9E3779B97F4A7C15ULL;
        x ^= (x >> 32);
        return (uint16_t)(x & (uint64_t)(kBuckets - 1));
    }

    inline void push_at(const std::vector<int32_t>& hist, size_t pos) {
        uint16_t h = hash4(hist[pos - 3], hist[pos - 2], hist[pos - 1], hist[pos]);
        prev_pos_[pos & (size_t)kWinMask] = head_[h];
        ring_bucket_[pos & (size_t)kWinMask] = h;
        head_[h] = (int32_t)pos;
    }

    std::vector<int32_t>  head_;
    std::vector<int32_t>  prev_pos_;
    std::vector<uint16_t> ring_bucket_;
    size_t                indexed_len_ = 0;
};

} // namespace q4e
