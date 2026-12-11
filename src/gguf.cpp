#include "q4e/gguf.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <regex>
#include <stdexcept>

namespace fs = std::filesystem;

namespace q4e {

namespace {

class BufferedReader {
public:
    explicit BufferedReader(int fd) : fd_(fd), pos_(0), buf_pos_(0), buf_len_(0) {
        buf_.resize(1 << 20); // 1 MB read buffer
    }

    void read_exact(void* dst, size_t n) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (buf_pos_ == buf_len_) refill();
            size_t avail = buf_len_ - buf_pos_;
            size_t take = std::min(n, avail);
            std::memcpy(out, buf_.data() + buf_pos_, take);
            buf_pos_ += take;
            out += take;
            pos_ += take;
            n -= take;
        }
    }

    template <typename T>
    T read_pod() {
        T v;
        read_exact(&v, sizeof(T));
        return v;
    }

    std::string read_string() {
        uint64_t len = read_pod<uint64_t>();
        std::string s(len, '\0');
        if (len > 0) read_exact(s.data(), len);
        return s;
    }

    void skip(uint64_t n) {
        if (n <= (buf_len_ - buf_pos_)) {
            buf_pos_ += n;
            pos_ += n;
        } else {
            pos_ += n;
            buf_pos_ = buf_len_ = 0;
            if (lseek(fd_, (off_t)pos_, SEEK_SET) < 0) {
                throw std::runtime_error("GGUF lseek failed");
            }
        }
    }

    uint64_t tell() const { return pos_; }

private:
    void refill() {
        ssize_t r = ::read(fd_, buf_.data(), buf_.size());
        if (r <= 0) throw std::runtime_error("Unexpected EOF while parsing GGUF header");
        buf_pos_ = 0;
        buf_len_ = (size_t)r;
    }

    int fd_;
    uint64_t pos_;
    size_t buf_pos_, buf_len_;
    std::vector<uint8_t> buf_;
};

static size_t gguf_vtype_size(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3:         return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static GgufScalar read_kv_value(BufferedReader& r, uint32_t vt) {
    switch (vt) {
        case 0:  return r.read_pod<uint8_t>();
        case 1:  return r.read_pod<int8_t>();
        case 2:  return r.read_pod<uint16_t>();
        case 3:  return r.read_pod<int16_t>();
        case 4:  return r.read_pod<uint32_t>();
        case 5:  return r.read_pod<int32_t>();
        case 6:  return r.read_pod<float>();
        case 7:  return (bool)(r.read_pod<uint8_t>() != 0);
        case 8:  return r.read_string();
        case 10: return r.read_pod<uint64_t>();
        case 11: return r.read_pod<int64_t>();
        case 12: return r.read_pod<double>();
        case 9: {
            uint32_t et = r.read_pod<uint32_t>();
            uint64_t cnt = r.read_pod<uint64_t>();
            if (et == 5) {
                std::vector<int32_t> v(cnt);
                if (cnt) r.read_exact(v.data(), cnt * 4);
                return v;
            } else if (et == 4) {
                std::vector<uint32_t> v(cnt);
                if (cnt) r.read_exact(v.data(), cnt * 4);
                return v;
            } else if (et == 10) {
                std::vector<uint64_t> v(cnt);
                if (cnt) r.read_exact(v.data(), cnt * 8);
                return v;
            } else if (et == 7) {
                std::vector<uint8_t> raw(cnt);
                if (cnt) r.read_exact(raw.data(), cnt);
                std::vector<bool> v(cnt);
                for (uint64_t i = 0; i < cnt; ++i) v[i] = raw[i] != 0;
                return v;
            } else if (et == 8) {
                std::vector<std::string> v;
                v.reserve(cnt);
                for (uint64_t i = 0; i < cnt; ++i) v.push_back(r.read_string());
                return v;
            } else {
                size_t esz = gguf_vtype_size(et);
                if (esz > 0) {
                    r.skip(cnt * esz);
                } else {
                    for (uint64_t i = 0; i < cnt; ++i) read_kv_value(r, et);
                }
                return uint64_t(cnt);
            }
        }
        default:
            throw std::runtime_error("Unknown GGUF value type: " + std::to_string(vt));
    }
}

static std::vector<std::string> discover_shards(const std::string& input) {
    fs::path p(input);
    std::regex shard_re(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
    std::vector<std::string> out;

    if (fs::is_directory(p)) {
        for (const auto& entry : fs::directory_iterator(p)) {
            if (!entry.is_regular_file()) continue;
            auto name = entry.path().filename().string();
            if (std::regex_match(name, shard_re)) {
                out.push_back(entry.path().string());
            }
        }
        if (out.empty()) {
            for (const auto& entry : fs::directory_iterator(p)) {
                if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
                    out.push_back(entry.path().string());
                }
            }
        }
        std::sort(out.begin(), out.end());
        if (out.empty()) throw std::runtime_error("No .gguf files found in " + input);
        return out;
    }

    auto fname = p.filename().string();
    std::smatch m;
    if (std::regex_match(fname, m, shard_re)) {
        std::string stem = m[1].str();
        std::string total = m[3].str();
        int n_total = std::stoi(total);
        for (int i = 1; i <= n_total; ++i) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "-%05d-of-%s.gguf", i, total.c_str());
            fs::path sib = p.parent_path() / (stem + buf);
            if (!fs::exists(sib)) {
                throw std::runtime_error("Missing GGUF shard: " + sib.string());
            }
            out.push_back(sib.string());
        }
        return out;
    }

    if (!fs::exists(p)) throw std::runtime_error("GGUF path does not exist: " + input);
    return {p.string()};
}

} // namespace

GgufArchive::~GgufArchive() {
    for (int fd : shard_fds_) {
        if (fd >= 0) ::close(fd);
    }
}

void GgufArchive::open(const std::string& path) {
    shard_paths_ = discover_shards(path);
    shard_fds_.resize(shard_paths_.size(), -1);
    for (uint32_t i = 0; i < shard_paths_.size(); ++i) {
        parse_shard(i, shard_paths_[i]);
    }
}

void GgufArchive::parse_shard(uint32_t shard_idx, const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open GGUF: " + path);
    shard_fds_[shard_idx] = fd;

    BufferedReader r(fd);
    char magic[4];
    r.read_exact(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("Invalid GGUF magic in " + path);
    }
    uint32_t version = r.read_pod<uint32_t>();
    if (version < 2 || version > 3) {
        throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version));
    }
    uint64_t n_tensors = r.read_pod<uint64_t>();
    uint64_t n_kv      = r.read_pod<uint64_t>();

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.read_string();
        uint32_t vt = r.read_pod<uint32_t>();
        auto val = read_kv_value(r, vt);
        if (key == "general.alignment") {
            if (auto* p = std::get_if<uint32_t>(&val)) alignment = *p;
            else if (auto* p64 = std::get_if<uint64_t>(&val)) alignment = *p64;
        }
        if (shard_idx == 0 || !kv_.contains(key)) {
            kv_[key] = std::move(val);
        }
    }

    std::vector<GgufTensorInfo> local_tensors;
    local_tensors.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo ti;
        ti.name = r.read_string();
        uint32_t ndim = r.read_pod<uint32_t>();
        ti.dims.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) ti.dims[d] = r.read_pod<uint64_t>();
        ti.dtype = static_cast<DType>(r.read_pod<uint32_t>());
        ti.file_offset = r.read_pod<uint64_t>();
        ti.shard_idx = shard_idx;

        uint64_t nelem = 1;
        for (auto d : ti.dims) nelem *= d;
        auto geom = dtype_geom(ti.dtype);
        if (geom.elems == 0) {
            throw std::runtime_error("Unsupported GGML dtype " + std::to_string((uint32_t)ti.dtype) + " on tensor " + ti.name);
        }
        ti.nbytes = (nelem / geom.elems) * geom.bytes;
        local_tensors.push_back(std::move(ti));
    }

    uint64_t hdr_end = r.tell();
    uint64_t data_start = (hdr_end + alignment - 1) / alignment * alignment;

    for (auto& ti : local_tensors) {
        ti.file_offset += data_start;
        tensor_order_.push_back(ti.name);
        tensors_[ti.name] = std::move(ti);
    }
}

const GgufTensorInfo& GgufArchive::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor in GGUF: " + name);
    return it->second;
}

uint32_t GgufArchive::get_u32(const std::string& key, uint32_t def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* p = std::get_if<uint32_t>(&it->second)) return *p;
    if (auto* p = std::get_if<int32_t>(&it->second))  return (uint32_t)*p;
    if (auto* p = std::get_if<uint64_t>(&it->second)) return (uint32_t)*p;
    return def;
}

int32_t GgufArchive::get_i32(const std::string& key, int32_t def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* p = std::get_if<int32_t>(&it->second))  return *p;
    if (auto* p = std::get_if<uint32_t>(&it->second)) return (int32_t)*p;
    if (auto* p = std::get_if<int64_t>(&it->second))  return (int32_t)*p;
    return def;
}

float GgufArchive::get_f32(const std::string& key, float def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* p = std::get_if<float>(&it->second))  return *p;
    if (auto* p = std::get_if<double>(&it->second)) return (float)*p;
    return def;
}

bool GgufArchive::get_bool(const std::string& key, bool def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* p = std::get_if<bool>(&it->second)) return *p;
    return def;
}

std::string GgufArchive::get_str(const std::string& key, const std::string& def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* p = std::get_if<std::string>(&it->second)) return *p;
    return def;
}

std::vector<int32_t> GgufArchive::get_i32_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* p = std::get_if<std::vector<int32_t>>(&it->second)) return *p;
    if (auto* p = std::get_if<std::vector<uint32_t>>(&it->second)) {
        std::vector<int32_t> out(p->size());
        for (size_t i = 0; i < p->size(); ++i) out[i] = (int32_t)(*p)[i];
        return out;
    }
    return {};
}

std::vector<uint64_t> GgufArchive::get_u64_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* p = std::get_if<std::vector<uint64_t>>(&it->second)) return *p;
    return {};
}

std::vector<bool> GgufArchive::get_bool_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* p = std::get_if<std::vector<bool>>(&it->second)) return *p;
    return {};
}

std::vector<std::string> GgufArchive::get_str_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* p = std::get_if<std::vector<std::string>>(&it->second)) return *p;
    return {};
}

void GgufArchive::read_tensor_bytes(const GgufTensorInfo& t, uint64_t rel_offset, void* dst, size_t nbytes) const {
    int fd = shard_fds_[t.shard_idx];
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t off = t.file_offset + rel_offset;
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t r = ::pread(fd, out, rem, (off_t)off);
        if (r <= 0) throw std::runtime_error("pread failed on tensor " + t.name);
        out += r;
        off += (uint64_t)r;
        rem -= (size_t)r;
    }
}

} // namespace q4e
