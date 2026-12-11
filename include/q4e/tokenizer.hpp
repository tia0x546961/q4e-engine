#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4e {

class Qwen4Tokenizer {
public:
    void load(const std::string& tokenizer_q4e_path);

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t vocab_size() const { return (int32_t)id_to_token_.size(); }
    int32_t token_to_id(const std::string& tok) const;
    bool is_special(int32_t id) const;
    const std::string& chat_template() const { return chat_template_; }

private:
    std::string pre_type_;
    std::string chat_template_;
    int32_t eos_id_ = 248046;
    int32_t pad_id_ = 248044;
    bool ignore_merges_ = true;

    std::vector<std::string> id_to_token_;
    std::vector<int32_t>     token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> bpe_ranks_; // "a b" -> merge rank

    // Special / control tokens sorted by descending length for greedy leftmost-longest match
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    // GPT-2 byte <-> UTF-8 encoded unicode codepoint string
    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    void init_byte_tables();
    void encode_piece(const std::string& raw_piece, std::vector<int32_t>& out) const;
};

} // namespace q4e
