#include "q4e/tokenizer.hpp"
#include "q4e/pack_format.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace q4e {

namespace {

template <typename T>
T read_pod(std::istream& is) {
    T v{};
    is.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!is) throw std::runtime_error("Unexpected EOF in tokenizer.q4e");
    return v;
}

std::string read_str(std::istream& is) {
    uint32_t len = read_pod<uint32_t>(is);
    std::string s(len, '\0');
    if (len) is.read(s.data(), len);
    return s;
}

std::string cp_to_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return out;
}

// Decode one UTF-8 codepoint at s[pos], returning length in bytes
inline size_t next_utf8(const std::string& s, size_t pos, uint32_t& cp) {
    unsigned char c = (unsigned char)s[pos];
    if (c < 0x80) { cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        cp = ((c & 0x1Fu) << 6) | ((unsigned char)s[pos + 1] & 0x3Fu);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        cp = ((c & 0x0Fu) << 12) | (((unsigned char)s[pos + 1] & 0x3Fu) << 6) |
             ((unsigned char)s[pos + 2] & 0x3Fu);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        cp = ((c & 0x07u) << 18) | (((unsigned char)s[pos + 1] & 0x3Fu) << 12) |
             (((unsigned char)s[pos + 2] & 0x3Fu) << 6) | ((unsigned char)s[pos + 3] & 0x3Fu);
        return 4;
    }
    cp = c;
    return 1;
}

// Compact Unicode category checks matching Qwen3.5 / Qwen4 regex classes:
// \p{L}, \p{M}, \p{N}, \s
inline bool is_unicode_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    return false;
}

inline bool is_unicode_digit(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    if (cp >= 0x00B2 && cp <= 0x00B3) return true;
    if (cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE)) return true;
    if (cp >= 0x2150 && cp <= 0x2189) return true;
    return false;
}

inline bool is_unicode_mark(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F) ||
           (cp >= 0x1AB0 && cp <= 0x1AFF) ||
           (cp >= 0x1DC0 && cp <= 0x1DFF) ||
           (cp >= 0x20D0 && cp <= 0x20FF) ||
           (cp >= 0xFE00 && cp <= 0xFE0F) ||
           (cp >= 0xFE20 && cp <= 0xFE2F);
}

inline bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (is_unicode_space(cp) || is_unicode_digit(cp) || is_unicode_mark(cp)) return false;
    // Latin Extended, Greek, Cyrillic, Arabic, Hebrew, Devanagari, Thai, Hangul, Kana, CJK Unified/Ext
    if ((cp >= 0x00C0 && cp <= 0x02AF && cp != 0x00D7 && cp != 0x00F7) ||
        (cp >= 0x0370 && cp <= 0x052F) ||
        (cp >= 0x0530 && cp <= 0x06FF) ||
        (cp >= 0x0900 && cp <= 0x1FFF) ||
        (cp >= 0x3040 && cp <= 0x30FF) ||
        (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7AF) ||
        (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0xFF21 && cp <= 0xFF3A) ||
        (cp >= 0xFF41 && cp <= 0xFF5A) ||
        (cp >= 0x20000 && cp <= 0x2FA1F)) return true;
    return false;
}

inline bool is_letter_or_mark(uint32_t cp) {
    return is_unicode_letter(cp) || is_unicode_mark(cp);
}

// Exact Qwen3.5 / Qwen4 regex splitter implemented directly without regex library overhead:
// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
// |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
// |\p{N}
// | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
// |\s*[\r\n]+
// |\s+(?!\S)
// |\s+
std::vector<std::string> qwen4_pretokenize(const std::string& text) {
    struct CpSpan { uint32_t cp; size_t off; size_t len; };
    std::vector<CpSpan> cps;
    cps.reserve(text.size());
    for (size_t i = 0; i < text.size(); ) {
        uint32_t cp = 0;
        size_t l = next_utf8(text, i, cp);
        cps.push_back({cp, i, l});
        i += l;
    }

    auto emit = [&](size_t a, size_t b, std::vector<std::string>& out) {
        size_t start = cps[a].off;
        size_t end   = cps[b - 1].off + cps[b - 1].len;
        out.emplace_back(text.data() + start, end - start);
    };

    std::vector<std::string> out;
    size_t n = cps.size();
    size_t i = 0;

    while (i < n) {
        uint32_t c0 = cps[i].cp;

        // Arm 1: English contractions (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
        if (c0 == '\'' && i + 1 < n) {
            uint32_t c1 = (cps[i + 1].cp < 128) ? (uint32_t)std::tolower((int)cps[i + 1].cp) : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                emit(i, i + 2, out); i += 2; continue;
            }
            if (i + 2 < n) {
                uint32_t c2 = (cps[i + 2].cp < 128) ? (uint32_t)std::tolower((int)cps[i + 2].cp) : 0;
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    emit(i, i + 3, out); i += 3; continue;
                }
            }
        }

        // Arm 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_letter_or_mark(c0)) {
            size_t j = i + 1;
            while (j < n && is_letter_or_mark(cps[j].cp)) ++j;
            emit(i, j, out); i = j; continue;
        }
        if (c0 != '\r' && c0 != '\n' && !is_unicode_letter(c0) && !is_unicode_digit(c0) &&
            i + 1 < n && is_letter_or_mark(cps[i + 1].cp)) {
            size_t j = i + 2;
            while (j < n && is_letter_or_mark(cps[j].cp)) ++j;
            emit(i, j, out); i = j; continue;
        }

        // Arm 3: \p{N} (single digit!)
        if (is_unicode_digit(c0)) {
            emit(i, i + 1, out); i += 1; continue;
        }

        // Arm 4: " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        auto is_punct = [](uint32_t cp) {
            return !is_unicode_space(cp) && !is_letter_or_mark(cp) && !is_unicode_digit(cp);
        };
        if (is_punct(c0) || (c0 == ' ' && i + 1 < n && is_punct(cps[i + 1].cp))) {
            size_t j = (c0 == ' ') ? i + 2 : i + 1;
            while (j < n && is_punct(cps[j].cp)) ++j;
            while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
            emit(i, j, out); i = j; continue;
        }

        // Arm 5, 6, 7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if (is_unicode_space(c0)) {
            // Check Arm 5: \s*[\r\n]+ (greedy up to the LAST \r/\n in the contiguous whitespace run!)
            size_t j = i;
            size_t last_nl = n;
            while (j < n && is_unicode_space(cps[j].cp)) {
                if (cps[j].cp == '\r' || cps[j].cp == '\n') last_nl = j + 1;
                ++j;
            }
            if (last_nl != n) {
                emit(i, last_nl, out); i = last_nl; continue;
            }
            // No newline in whitespace run [i, j):
            // Arm 6: \s+(?!\S) -> if followed by non-space and run length > 1, consume j-1 leaving 1 space!
            if (j < n && j - i > 1) {
                emit(i, j - 1, out); i = j - 1; continue;
            }
            // Arm 7: \s+
            emit(i, j, out); i = j; continue;
        }

        // Fallback single codepoint
        emit(i, i + 1, out); i += 1;
    }
    return out;
}

} // namespace

void Qwen4Tokenizer::init_byte_tables() {
    std::vector<int> bs;
    for (int b = 0x21; b <= 0x7E; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n++);
        }
    }
    cp_to_byte_.clear();
    for (size_t i = 0; i < 256; ++i) {
        byte_to_utf8_[bs[i]] = cp_to_utf8((uint32_t)cs[i]);
        cp_to_byte_[(uint32_t)cs[i]] = (uint8_t)bs[i];
    }
}

void Qwen4Tokenizer::load(const std::string& path) {
    init_byte_tables();
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("Cannot open tokenizer.q4e: " + path);

    uint32_t magic = read_pod<uint32_t>(is);
    uint32_t ver   = read_pod<uint32_t>(is);
    if (magic != Q4E_MAGIC || ver != Q4E_VERSION) {
        throw std::runtime_error("Invalid tokenizer.q4e magic/version");
    }

    pre_type_      = read_str(is);
    chat_template_ = read_str(is);
    eos_id_        = read_pod<int32_t>(is);
    pad_id_        = read_pod<int32_t>(is);
    ignore_merges_ = (pre_type_ == "qwen4");

    uint32_t n_tok = read_pod<uint32_t>(is);
    id_to_token_.resize(n_tok);
    token_types_.resize(n_tok);
    token_to_id_.clear();
    token_to_id_.reserve(n_tok * 2);
    special_tokens_.clear();

    for (uint32_t i = 0; i < n_tok; ++i) {
        id_to_token_[i] = read_str(is);
        token_types_[i] = read_pod<int32_t>(is);
        token_to_id_[id_to_token_[i]] = (int32_t)i;
        if (token_types_[i] == 3 || token_types_[i] == 4) { // CONTROL or USER_DEFINED
            if (!id_to_token_[i].empty()) {
                special_tokens_.emplace_back(id_to_token_[i], (int32_t)i);
            }
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    uint32_t n_merges = read_pod<uint32_t>(is);
    bpe_ranks_.clear();
    bpe_ranks_.reserve(n_merges * 2);
    for (uint32_t i = 0; i < n_merges; ++i) {
        std::string m = read_str(is);
        bpe_ranks_[std::move(m)] = (int32_t)i;
    }
}

int32_t Qwen4Tokenizer::token_to_id(const std::string& tok) const {
    auto it = token_to_id_.find(tok);
    return (it == token_to_id_.end()) ? -1 : it->second;
}

bool Qwen4Tokenizer::is_special(int32_t id) const {
    if (id < 0 || id >= (int32_t)token_types_.size()) return false;
    return token_types_[id] == 3 || token_types_[id] == 4;
}

void Qwen4Tokenizer::encode_piece(const std::string& raw_piece, std::vector<int32_t>& out) const {
    if (raw_piece.empty()) return;

    // Byte-encode into GPT-2 printable UTF-8 alphabet
    std::string encoded;
    encoded.reserve(raw_piece.size() * 2);
    for (unsigned char b : raw_piece) encoded += byte_to_utf8_[b];

    // Qwen4 ignore_merges=true: if the whole piece is directly in vocab, return immediately!
    if (ignore_merges_) {
        auto it = token_to_id_.find(encoded);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    // Split into initial single-byte symbols
    std::vector<std::string> syms;
    syms.reserve(raw_piece.size());
    for (unsigned char b : raw_piece) syms.push_back(byte_to_utf8_[b]);

    // Standard BPE merge loop (piece lengths are tiny, typically 1-16 bytes)
    while (syms.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = std::string::npos;
        std::string key;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            key.clear();
            key.reserve(syms[i].size() + 1 + syms[i + 1].size());
            key += syms[i];
            key.push_back(' ');
            key += syms[i + 1];
            auto it = bpe_ranks_.find(key);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == std::string::npos) break;
        // Merge all occurrences of best pair left-to-right
        std::string a = syms[best_idx];
        std::string b = syms[best_idx + 1];
        std::string merged = a + b;
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size(); ) {
            if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                next.push_back(merged);
                i += 2;
            } else {
                next.push_back(std::move(syms[i]));
                ++i;
            }
        }
        syms = std::move(next);
    }

    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) out.push_back(it->second);
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> ids;
    if (text.empty()) return ids;

    if (!parse_special || special_tokens_.empty()) {
        for (const auto& piece : qwen4_pretokenize(text)) encode_piece(piece, ids);
        return ids;
    }

    // Partition text around control/special tokens
    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        bool matched = false;
        // Fast precheck: Qwen4 special tokens start with '<'
        if (text[pos] == '<') {
            for (const auto& [st, sid] : special_tokens_) {
                if (pos + st.size() <= text.size() &&
                    std::memcmp(text.data() + pos, st.data(), st.size()) == 0) {
                    if (pos > plain_start) {
                        for (const auto& piece : qwen4_pretokenize(text.substr(plain_start, pos - plain_start))) {
                            encode_piece(piece, ids);
                        }
                    }
                    ids.push_back(sid);
                    pos += st.size();
                    plain_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++pos;
    }
    if (plain_start < text.size()) {
        for (const auto& piece : qwen4_pretokenize(text.substr(plain_start))) {
            encode_piece(piece, ids);
        }
    }
    return ids;
}

std::string Qwen4Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= (int32_t)id_to_token_.size()) return "";
    if (is_special(id)) return id_to_token_[id];
    const std::string& s = id_to_token_[id];
    std::string bytes;
    bytes.reserve(s.size());
    for (size_t i = 0; i < s.size(); ) {
        uint32_t cp = 0;
        size_t l = next_utf8(s, i, cp);
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) bytes.push_back((char)it->second);
        else bytes.append(s.data() + i, l);
        i += l;
    }
    return bytes;
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (skip_special && is_special(id)) continue;
        out += decode_token(id);
    }
    return out;
}

} // namespace q4e
