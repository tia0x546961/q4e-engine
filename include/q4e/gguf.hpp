#pragma once

#include "q4e/ggml_quants.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace q4e {

using GgufScalar = std::variant<
    uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t,
    float, bool, std::string, uint64_t, int64_t, double,
    std::vector<int32_t>, std::vector<uint32_t>,
    std::vector<uint64_t>, std::vector<bool>,
    std::vector<std::string>
>;

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // GGUF order: dims[0] is fastest-varying (cols / in_features)
    DType dtype;
    uint32_t shard_idx;
    uint64_t file_offset;       // absolute byte offset in shard file
    uint64_t nbytes;
};

class GgufArchive {
public:
    // Accepts a directory containing shards, any single shard file, or single gguf file.
    void open(const std::string& path);

    const std::vector<std::string>& shard_paths() const { return shard_paths_; }
    const std::unordered_map<std::string, GgufScalar>& kv() const { return kv_; }
    const std::unordered_map<std::string, GgufTensorInfo>& tensors() const { return tensors_; }
    const std::vector<std::string>& tensor_order() const { return tensor_order_; }

    bool has_kv(const std::string& key) const { return kv_.contains(key); }
    bool has_tensor(const std::string& name) const { return tensors_.contains(name); }
    const GgufTensorInfo& tensor(const std::string& name) const;

    uint32_t get_u32(const std::string& key, uint32_t def = 0) const;
    int32_t  get_i32(const std::string& key, int32_t def = 0) const;
    float    get_f32(const std::string& key, float def = 0.0f) const;
    bool     get_bool(const std::string& key, bool def = false) const;
    std::string get_str(const std::string& key, const std::string& def = "") const;

    std::vector<int32_t>     get_i32_arr(const std::string& key) const;
    std::vector<uint64_t>    get_u64_arr(const std::string& key) const;
    std::vector<bool>        get_bool_arr(const std::string& key) const;
    std::vector<std::string> get_str_arr(const std::string& key) const;

    // Read raw slice from any tensor using pread (thread-safe!)
    void read_tensor_bytes(const GgufTensorInfo& t, uint64_t rel_offset, void* dst, size_t nbytes) const;

    ~GgufArchive();

private:
    std::vector<std::string> shard_paths_;
    std::vector<int> shard_fds_;
    std::unordered_map<std::string, GgufScalar> kv_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
    std::vector<std::string> tensor_order_;

    void parse_shard(uint32_t shard_idx, const std::string& path);
};

} // namespace q4e
