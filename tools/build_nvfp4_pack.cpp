#include "q4e/ggml_quants.hpp"
#include "q4e/gguf.hpp"
#include "q4e/json.hpp"
#include "q4e/pack_format.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

template <typename T>
void write_pod(std::ostream& os, const T& v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

void write_str(std::ostream& os, const std::string& s) {
    uint32_t len = (uint32_t)s.size();
    write_pod(os, len);
    if (len) os.write(s.data(), len);
}

void write_tensor_desc(std::ostream& os, const q4e::PackedTensorDesc& d) {
    write_str(os, d.name);
    write_pod(os, (uint32_t)d.dtype);
    write_pod(os, d.ndim);
    os.write(reinterpret_cast<const char*>(d.dims), sizeof(d.dims));
    write_pod(os, d.offset);
    write_pod(os, d.nbytes);
}

void pread_exact(int fd, void* buf, size_t nbytes, uint64_t offset) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t r = ::pread(fd, p, rem, (off_t)offset);
        if (r <= 0) throw std::runtime_error("pread failed");
        p += r;
        offset += (uint64_t)r;
        rem -= (size_t)r;
    }
}

void pwrite_exact(int fd, const void* buf, size_t nbytes, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t w = ::pwrite(fd, p, rem, (off_t)offset);
        if (w <= 0) throw std::runtime_error("pwrite failed");
        p += w;
        offset += (uint64_t)w;
        rem -= (size_t)w;
    }
}

enum class PackMode { Full, Sweetspot, SweetspotHead, Head, HeadShexp, MixedQ5, MixedQ6, HybridLowKurt, HybridLowKurtHC, HybridShexp, HybridShexpHC };

bool is_mixed_mode(PackMode mode) {
    return mode == PackMode::MixedQ5 || mode == PackMode::MixedQ6 ||
           mode == PackMode::HybridLowKurt || mode == PackMode::HybridLowKurtHC ||
           mode == PackMode::HybridShexp || mode == PackMode::HybridShexpHC;
}

std::string_view block_suffix(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return {};
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return {};
    return std::string_view(name).substr(dot + 1);
}

bool is_dense_lora_target(const std::string& name) {
    std::string_view sfx = block_suffix(name);
    return sfx == "ssm_out.weight" ||
           sfx == "attn_output.weight" ||
           sfx == "ffn_down_shexp.weight";
}

// Determine target dtype and raw-passthrough policy for mixed-q5 / mixed-q6 / hybrid-lowkurt(-hc) modes:
//   - mixed-q6:          output -> NVFP4; ssm_out/attn_q/o/shexp/hc_down/k/v/ple -> Q6_K; routers F32
//   - hybrid-lowkurt:    HIGH-KURTOSIS DeltaNet (attn_qkv_gate Q5_K, ssm_out Q6_K) + HC + PLE stay Q5_K/Q6_K;
//                        LOW-KURTOSIS QSA (attn_q/k/v/output) + SharedExp (ffn_*_shexp) + output -> 1st-gen NVFP4!
//   - hybrid-lowkurt-hc: same as hybrid-lowkurt + hc_*_down_inject -> 1st-gen NVFP4 (hc_*_up stays Q6_K for fused kernel!)
//   - router_q8=true:    ffn_gate_inp (40 routers) -> 1st-gen Q8_0 (-58.75 MiB VRAM reclaimed!)
q4e::DType choose_mixed_target_dtype(const std::string& name, const q4e::PackedTensorDesc& d,
                                     PackMode mode, bool router_q8, bool& out_passthrough) {
    std::string_view sfx = block_suffix(name);
    if (router_q8 && sfx == "ffn_gate_inp.weight" && d.ndim >= 2 && (d.dims[0] % 32) == 0) {
        out_passthrough = false;
        return q4e::DType::Q8_0;
    }
    if (d.ndim >= 2 && (d.dims[0] % 256) == 0) {
        if (name == "output.weight") {
            out_passthrough = false;
            return q4e::DType::NVFP4;
        }
        if (mode == PackMode::HybridShexp || mode == PackMode::HybridShexpHC) {
            if (sfx == "ffn_gate_shexp.weight" ||
                sfx == "ffn_up_shexp.weight" ||
                sfx == "ffn_down_shexp.weight") {
                out_passthrough = false;
                return q4e::DType::NVFP4;
            }
            if (sfx == "hc_attn_down_inject.weight" ||
                sfx == "hc_ffn_down_inject.weight") {
                out_passthrough = false;
                return (mode == PackMode::HybridShexpHC) ? q4e::DType::NVFP4 : q4e::DType::Q6_K;
            }
            if (sfx == "ssm_out.weight" ||
                sfx == "attn_q.weight" ||
                sfx == "attn_k.weight" ||
                sfx == "attn_v.weight" ||
                sfx == "attn_output.weight" ||
                sfx == "ple_key.weight" ||
                sfx == "ple_value.weight") {
                out_passthrough = false;
                return q4e::DType::Q6_K;
            }
            out_passthrough = true;
            return d.dtype;
        }
        if (mode == PackMode::HybridLowKurt || mode == PackMode::HybridLowKurtHC) {
            if (sfx == "attn_q.weight" ||
                sfx == "attn_k.weight" ||
                sfx == "attn_v.weight" ||
                sfx == "attn_output.weight" ||
                sfx == "ffn_gate_shexp.weight" ||
                sfx == "ffn_up_shexp.weight" ||
                sfx == "ffn_down_shexp.weight") {
                out_passthrough = false;
                return q4e::DType::NVFP4;
            }
            if (sfx == "hc_attn_down_inject.weight" ||
                sfx == "hc_ffn_down_inject.weight") {
                out_passthrough = false;
                return (mode == PackMode::HybridLowKurtHC) ? q4e::DType::NVFP4 : q4e::DType::Q6_K;
            }
            if (sfx == "ssm_out.weight" ||
                sfx == "ple_key.weight" ||
                sfx == "ple_value.weight") {
                out_passthrough = false;
                return q4e::DType::Q6_K;
            }
            out_passthrough = true;
            return d.dtype;
        }
        if (sfx == "ssm_out.weight" ||
            sfx == "attn_q.weight" ||
            sfx == "attn_output.weight" ||
            sfx == "ffn_gate_shexp.weight" ||
            sfx == "ffn_up_shexp.weight" ||
            sfx == "ffn_down_shexp.weight") {
            out_passthrough = false;
            return (mode == PackMode::MixedQ5) ? q4e::DType::Q5_K : q4e::DType::Q6_K;
        }
        if (sfx == "hc_attn_down_inject.weight" ||
            sfx == "hc_ffn_down_inject.weight" ||
            sfx == "attn_k.weight" ||
            sfx == "attn_v.weight" ||
            sfx == "ple_key.weight" ||
            sfx == "ple_value.weight") {
            out_passthrough = false;
            return q4e::DType::Q6_K;
        }
    }
    out_passthrough = true;
    return d.dtype;
}

// Heavy projections converted to NVFP4 in Sweetspot mode (saves ~530 MB VRAM while keeping
// sensitive Hyper-Connection low-rank gates, router, ssm_beta_alpha, and lm_head in 1st-gen Q8_0/F32!)
bool should_convert_to_nvfp4(const std::string& name, const q4e::PackedTensorDesc& d, PackMode mode) {
    if (d.ndim < 2) return false;
    if ((d.dims[0] % 256) != 0) return false;
    if (mode == PackMode::Head) {
        return name == "output.weight";
    }
    if (mode == PackMode::HeadShexp) {
        if (name == "output.weight") return true;
        if (name.rfind("blk.", 0) != 0) return false;
        size_t dot = name.find('.', 4);
        if (dot == std::string::npos) return false;
        std::string sfx = name.substr(dot + 1);
        return sfx == "ffn_gate_shexp.weight" ||
               sfx == "ffn_up_shexp.weight" ||
               sfx == "ffn_down_shexp.weight";
    }
    if (mode == PackMode::Sweetspot || mode == PackMode::SweetspotHead) {
        if (mode == PackMode::SweetspotHead && name == "output.weight") return true;
        if (name.rfind("blk.", 0) != 0) return false;
        size_t dot = name.find('.', 4);
        if (dot == std::string::npos) return false;
        std::string sfx = name.substr(dot + 1);
        return sfx == "attn_qkv_gate.weight" ||
               sfx == "ssm_out.weight" ||
               sfx == "attn_q.weight" ||
               sfx == "attn_k.weight" ||
               sfx == "attn_v.weight" ||
               sfx == "attn_output.weight" ||
               sfx == "ffn_gate_shexp.weight" ||
               sfx == "ffn_up_shexp.weight" ||
               sfx == "ffn_down_shexp.weight" ||
               sfx == "ple_key.weight" ||
               sfx == "ple_value.weight";
    }
    // PackMode::Full
    if (name == "output.weight") return true;
    if (name.rfind("blk.", 0) != 0) return false;
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return false;
    std::string sfx = name.substr(dot + 1);
    return sfx == "attn_qkv_gate.weight" ||
           sfx == "ssm_out.weight" ||
           sfx == "attn_q.weight" ||
           sfx == "attn_k.weight" ||
           sfx == "attn_v.weight" ||
           sfx == "attn_output.weight" ||
           sfx == "hc_attn_down_inject.weight" ||
           sfx == "hc_attn_up.weight" ||
           sfx == "hc_ffn_down_inject.weight" ||
           sfx == "hc_ffn_up.weight" ||
           sfx == "ffn_gate_shexp.weight" ||
           sfx == "ffn_up_shexp.weight" ||
           sfx == "ffn_down_shexp.weight" ||
           sfx == "ple_key.weight" ||
           sfx == "ple_value.weight";
}

// When --hf-bf16 is active and a tensor is NOT converted to NVFP4, upgrade previously Q5_K/Q6_K
// matrices (like hc_*_up.weight and output.weight) directly from native BF16 to 1st-gen Q8_0!
q4e::DType choose_non_nvfp4_dtype_from_bf16(const std::string& name, q4e::DType orig_dt, bool upgrade_head_q8) {
    if (name == "output.weight") {
        return upgrade_head_q8 ? q4e::DType::Q8_0 : orig_dt; // keep Q6_K unless --head-q8 requested (saves 19 MB VRAM vs Q8_0)
    }
    if (orig_dt == q4e::DType::Q5_K || orig_dt == q4e::DType::Q6_K || orig_dt == q4e::DType::Q8_0) {
        return q4e::DType::Q8_0;
    }
    return orig_dt; // F32 / F16 / BF16 preserved bit-exact from native BF16!
}

void link_or_copy(const fs::path& src, const fs::path& dst) {
    if (!fs::exists(src)) return;
    if (fs::exists(dst)) fs::remove(dst);
    std::error_code ec;
    fs::create_hard_link(src, dst, ec);
    if (ec) {
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
    }
}

// ============================================================================
// Memory-mapped HuggingFace BF16 Safetensors Reader + Exact GGUF/q4e Permuter
// ============================================================================
struct STView {
    std::string          dtype;
    std::vector<int64_t> shape;
    const uint8_t*       data   = nullptr;
    size_t               nbytes = 0;

    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= (size_t)d;
        return n;
    }
};

class HfSafetensorsStore {
public:
    ~HfSafetensorsStore() { close(); }

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open HF safetensors: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 16) {
            close();
            throw std::runtime_error("Invalid safetensors file: " + path);
        }
        file_sz_ = (size_t)st.st_size;
        void* p = ::mmap(nullptr, file_sz_, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            close();
            throw std::runtime_error("mmap failed for " + path);
        }
        base_ = static_cast<const uint8_t*>(p);

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base_, 8);
        if (8 + hdr_len > file_sz_) throw std::runtime_error("Corrupt safetensors header length");

        q4e::Json jhdr;
        std::string jerr;
        if (!q4e::Json::parse(std::string_view(reinterpret_cast<const char*>(base_ + 8), (size_t)hdr_len), jhdr, &jerr)) {
            throw std::runtime_error("JSON header parse error: " + jerr);
        }
        const uint8_t* dbase = base_ + 8 + hdr_len;
        const size_t dcap = file_sz_ - (8 + (size_t)hdr_len);

        for (const auto& kv : jhdr.oval) {
            if (kv.first == "__metadata__") continue;
            const auto& m = kv.second;
            const auto* dt = m.find("dtype");
            const auto* sh = m.find("shape");
            const auto* of = m.find("data_offsets");
            if (!dt || !sh || !of || !sh->is_array() || !of->is_array() || of->aval.size() != 2) continue;
            STView v;
            v.dtype = dt->as_string();
            for (const auto& x : sh->aval) v.shape.push_back(x.as_int());
            size_t o0 = (size_t)of->aval[0].as_int();
            size_t o1 = (size_t)of->aval[1].as_int();
            if (o1 < o0 || o1 > dcap) throw std::runtime_error("Offset out of bounds for " + kv.first);
            v.data = dbase + o0;
            v.nbytes = o1 - o0;
            map_[kv.first] = std::move(v);
        }
    }

    void close() {
        if (base_) { ::munmap(const_cast<uint8_t*>(base_), file_sz_); base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        file_sz_ = 0;
        map_.clear();
    }

    bool is_open() const { return base_ != nullptr; }

    const STView& get(const std::string& key) const {
        auto it = map_.find(key);
        if (it == map_.end()) throw std::runtime_error("Missing HF BF16 tensor: " + key);
        return it->second;
    }

    static void decode_to_f32(const STView& v, float* dst, size_t offset_elems, size_t count) {
        if (offset_elems + count > v.numel()) throw std::runtime_error("STView read out of bounds");
        if (v.dtype == "BF16") {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(v.data) + offset_elems;
            for (size_t i = 0; i < count; ++i) dst[i] = q4e::bf16_to_fp32(s[i]);
        } else if (v.dtype == "F16") {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(v.data) + offset_elems;
            for (size_t i = 0; i < count; ++i) dst[i] = q4e::fp16_to_fp32(s[i]);
        } else if (v.dtype == "F32") {
            std::memcpy(dst, reinterpret_cast<const float*>(v.data) + offset_elems, count * sizeof(float));
        } else {
            throw std::runtime_error("Unsupported safetensors dtype: " + v.dtype);
        }
    }

    // Reconstruct exact GGUF/q4e FP32 tensor layout from native HF BF16 tensors!
    // (Includes GQA DeltaNet H_v=32 (16,2)->(2,16) head permutation, -exp(A_log), and 1.0+w_hf RMSNorms)
    bool extract_q4e_fp32(const std::string& name, std::vector<float>& out, size_t expected_elems) const {
        out.resize(expected_elems);
        auto load_all = [&](const std::string& hfk, float* dst, size_t want) {
            const auto& v = get(hfk);
            if (v.numel() != want) {
                throw std::runtime_error("HF numel mismatch on " + hfk + " (got " +
                                         std::to_string(v.numel()) + ", expected " + std::to_string(want) + ")");
            }
            decode_to_f32(v, dst, 0, want);
        };
        auto add_one = [&](float* p, size_t n) {
            for (size_t i = 0; i < n; ++i) p[i] += 1.0f;
        };
        // Permute 32-head axis: HF [g in 0..15, sub in 0..1] -> GGUF [sub in 0..1, g in 0..15]
        auto perm_hv32_rows = [](const float* src, float* dst, size_t inner_stride) {
            for (size_t g = 0; g < 16; ++g) {
                for (size_t sub = 0; sub < 2; ++sub) {
                    size_t src_h = g * 2 + sub;
                    size_t dst_h = sub * 16 + g;
                    std::memcpy(dst + dst_h * inner_stride, src + src_h * inner_stride, inner_stride * sizeof(float));
                }
            }
        };

        if (name == "output.weight") {
            load_all("lm_head.weight", out.data(), expected_elems);
            return true;
        }
        if (name == "output_hc_norm.weight") {
            load_all("model.language_model.hyper_connection_mixer.hc_norm.weight", out.data(), expected_elems);
            add_one(out.data(), expected_elems);
            return true;
        }
        if (name == "output_hc_down.weight") {
            load_all("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", out.data(), expected_elems);
            return true;
        }
        if (name == "output_hc_up.weight") {
            load_all("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", out.data(), expected_elems);
            return true;
        }

        if (name.rfind("blk.", 0) != 0) return false;
        size_t dot = name.find('.', 4);
        if (dot == std::string::npos) return false;
        int l = std::atoi(name.substr(4, dot - 4).c_str());
        std::string sfx = name.substr(dot + 1);
        std::string p = "model.language_model.layers." + std::to_string(l) + ".";

        // Hyper-Connections
        if (sfx == "hc_attn_norm.weight") {
            load_all(p + "attn_hyper_connection.hc_norm.weight", out.data(), expected_elems);
            add_one(out.data(), expected_elems);
            return true;
        }
        if (sfx == "hc_attn_up.weight") {
            load_all(p + "attn_hyper_connection.input_mix_weight_up.weight", out.data(), expected_elems);
            return true;
        }
        if (sfx == "hc_attn_down_inject.weight") {
            // [256, 8192] down + [4, 8192] inject = [260, 8192]
            const size_t n_dn = 256ULL * 8192ULL, n_inj = 4ULL * 8192ULL;
            if (expected_elems != n_dn + n_inj) throw std::runtime_error("Unexpected hc_attn_down_inject size");
            load_all(p + "attn_hyper_connection.input_mix_weight_down.weight", out.data(), n_dn);
            load_all(p + "attn_hyper_connection.block_inject_weight.weight", out.data() + n_dn, n_inj);
            return true;
        }
        if (sfx == "hc_ffn_norm.weight") {
            load_all(p + "mlp_hyper_connection.hc_norm.weight", out.data(), expected_elems);
            add_one(out.data(), expected_elems);
            return true;
        }
        if (sfx == "hc_ffn_up.weight") {
            load_all(p + "mlp_hyper_connection.input_mix_weight_up.weight", out.data(), expected_elems);
            return true;
        }
        if (sfx == "hc_ffn_down_inject.weight") {
            const size_t n_dn = 256ULL * 8192ULL, n_inj = 4ULL * 8192ULL;
            if (expected_elems != n_dn + n_inj) throw std::runtime_error("Unexpected hc_ffn_down_inject size");
            load_all(p + "mlp_hyper_connection.input_mix_weight_down.weight", out.data(), n_dn);
            load_all(p + "mlp_hyper_connection.block_inject_weight.weight", out.data() + n_dn, n_inj);
            return true;
        }

        // MoE Router + Shared Expert
        if (sfx == "ffn_gate_inp.weight") {
            load_all(p + "mlp.gate.weight", out.data(), expected_elems);
            return true;
        }
        if (sfx == "ffn_gate_inp_shexp.weight") {
            load_all(p + "mlp.shared_expert_gate.weight", out.data(), expected_elems);
            return true;
        }
        if (sfx == "ffn_gate_shexp.weight") {
            load_all(p + "mlp.shared_expert.gate_proj.weight", out.data(), expected_elems);
            return true;
        }
        if (sfx == "ffn_up_shexp.weight") {
            load_all(p + "mlp.shared_expert.up_proj.weight", out.data(), expected_elems);
            return true;
        }
        if (sfx == "ffn_down_shexp.weight") {
            load_all(p + "mlp.shared_expert.down_proj.weight", out.data(), expected_elems);
            return true;
        }

        // Gated DeltaNet Recurrent SSM
        if (sfx == "ssm_a") {
            std::vector<float> tmp(32);
            load_all(p + "linear_attn.A_log", tmp.data(), 32);
            perm_hv32_rows(tmp.data(), out.data(), 1);
            for (size_t i = 0; i < 32; ++i) out[i] = -std::exp(out[i]);
            return true;
        }
        if (sfx == "ssm_dt.bias") {
            std::vector<float> tmp(32);
            load_all(p + "linear_attn.dt_bias", tmp.data(), 32);
            perm_hv32_rows(tmp.data(), out.data(), 1);
            return true;
        }
        if (sfx == "ssm_norm.weight") {
            // Note: ssm_norm is standard RMSNorm (NOT 1+w!)
            load_all(p + "linear_attn.norm.weight", out.data(), expected_elems);
            return true;
        }
        if (sfx == "ssm_conv1d.weight") {
            // [8192, 4] = QK [4096, 4] (unpermuted) + V [32, 128, 4] (permuted along 32)
            std::vector<float> tmp(8192 * 4);
            load_all(p + "linear_attn.conv1d.weight", tmp.data(), tmp.size());
            std::memcpy(out.data(), tmp.data(), 4096ULL * 4ULL * sizeof(float));
            perm_hv32_rows(tmp.data() + 4096ULL * 4ULL, out.data() + 4096ULL * 4ULL, 128ULL * 4ULL);
            return true;
        }
        if (sfx == "ssm_beta_alpha.weight") {
            std::vector<float> tb(32 * 2048), ta(32 * 2048);
            load_all(p + "linear_attn.in_proj_b.weight", tb.data(), tb.size());
            load_all(p + "linear_attn.in_proj_a.weight", ta.data(), ta.size());
            perm_hv32_rows(tb.data(), out.data(), 2048);
            perm_hv32_rows(ta.data(), out.data() + 32ULL * 2048ULL, 2048);
            return true;
        }
        if (sfx == "attn_qkv_gate.weight") {
            std::vector<float> tqkv(8192ULL * 2048ULL), tz(4096ULL * 2048ULL);
            load_all(p + "linear_attn.in_proj_qkv.weight", tqkv.data(), tqkv.size());
            load_all(p + "linear_attn.in_proj_z.weight",   tz.data(),   tz.size());
            // QK [4096, 2048] unpermuted; V [32, 128, 2048] and Z [32, 128, 2048] permuted along H_v=32!
            std::memcpy(out.data(), tqkv.data(), 4096ULL * 2048ULL * sizeof(float));
            perm_hv32_rows(tqkv.data() + 4096ULL * 2048ULL, out.data() + 4096ULL * 2048ULL, 128ULL * 2048ULL);
            perm_hv32_rows(tz.data(),                       out.data() + 8192ULL * 2048ULL, 128ULL * 2048ULL);
            return true;
        }
        if (sfx == "ssm_out.weight") {
            // [2048, 4096] -> permute column blocks [2048, 32, 128] along axis 1 (32)!
            std::vector<float> to(2048ULL * 4096ULL);
            load_all(p + "linear_attn.out_proj.weight", to.data(), to.size());
            for (size_t r = 0; r < 2048; ++r) {
                perm_hv32_rows(to.data() + r * 4096ULL, out.data() + r * 4096ULL, 128ULL);
            }
            return true;
        }

        // Full Attention + QSA Lightning Indexer
        if (sfx == "attn_q.weight")      { load_all(p + "self_attn.q_proj.weight", out.data(), expected_elems); return true; }
        if (sfx == "attn_k.weight")      { load_all(p + "self_attn.k_proj.weight", out.data(), expected_elems); return true; }
        if (sfx == "attn_v.weight")      { load_all(p + "self_attn.v_proj.weight", out.data(), expected_elems); return true; }
        if (sfx == "attn_output.weight") { load_all(p + "self_attn.o_proj.weight", out.data(), expected_elems); return true; }
        if (sfx == "attn_q_norm.weight") { load_all(p + "self_attn.q_norm.weight", out.data(), expected_elems); add_one(out.data(), expected_elems); return true; }
        if (sfx == "attn_k_norm.weight") { load_all(p + "self_attn.k_norm.weight", out.data(), expected_elems); add_one(out.data(), expected_elems); return true; }
        if (sfx == "indexer.q_norm.weight") { load_all(p + "self_attn.indexer.q_layernorm.weight", out.data(), expected_elems); add_one(out.data(), expected_elems); return true; }
        if (sfx == "indexer.k_norm.weight") { load_all(p + "self_attn.indexer.k_layernorm.weight", out.data(), expected_elems); add_one(out.data(), expected_elems); return true; }
        if (sfx == "indexer.q_proj.weight") {
            const auto& v = get(p + "self_attn.indexer.index_qk_proj.weight");
            decode_to_f32(v, out.data(), 0, expected_elems);
            return true;
        }
        if (sfx == "indexer.k_proj.weight") {
            const auto& v = get(p + "self_attn.indexer.index_qk_proj.weight");
            decode_to_f32(v, out.data(), 512ULL * 2048ULL, expected_elems);
            return true;
        }

        // PLE (Layer 1)
        if (sfx == "ple_key.weight")        { load_all(p + "ple.key_proj.weight",   out.data(), expected_elems); return true; }
        if (sfx == "ple_value.weight")      { load_all(p + "ple.value_proj.weight", out.data(), expected_elems); return true; }
        if (sfx == "ple_conv1d.weight")     { load_all(p + "ple.conv1d.weight",     out.data(), expected_elems); return true; }
        if (sfx == "ple_norm_key.weight")   { load_all(p + "ple.norm_key.weight",   out.data(), expected_elems); add_one(out.data(), expected_elems); return true; }
        if (sfx == "ple_norm_query.weight") { load_all(p + "ple.norm_query.weight", out.data(), expected_elems); add_one(out.data(), expected_elems); return true; }
        if (sfx == "ple_norm_conv.weight")  { load_all(p + "ple.norm_conv.weight",  out.data(), expected_elems); add_one(out.data(), expected_elems); return true; }

        return false;
    }

private:
    int            fd_      = -1;
    const uint8_t* base_    = nullptr;
    size_t         file_sz_ = 0;
    std::unordered_map<std::string, STView> map_;
};

double compute_cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double va = (double)a[i];
        double vb = (double)b[i];
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

void apply_fp32_lora(const q4e::GgufArchive& lora_gguf, float lora_alpha, float lora_scale,
                     const std::string& weight_name, float* w_fp32, uint64_t rows, uint64_t cols,
                     int n_threads) {
    const auto& ta = lora_gguf.tensor(weight_name + ".lora_a");
    const auto& tb = lora_gguf.tensor(weight_name + ".lora_b");
    if (ta.dims.size() != 2 || tb.dims.size() != 2) {
        throw std::runtime_error("LoRA tensor ndim != 2 for " + weight_name);
    }
    // GGUF dims order matches fuse_lora_q8_0_kernel:
    //   lora_a: dims=[K, rank] -> row-major [rank, K], A[r * K + col]
    //   lora_b: dims=[rank, N] -> row-major [N, rank], B[row * rank + r]
    if (ta.dims[0] != cols || tb.dims[1] != rows || ta.dims[1] != tb.dims[0]) {
        throw std::runtime_error(
            "LoRA dim mismatch for " + weight_name +
            ": W=[" + std::to_string(cols) + "," + std::to_string(rows) + "]" +
            " A=[" + std::to_string(ta.dims[0]) + "," + std::to_string(ta.dims[1]) + "]" +
            " B=[" + std::to_string(tb.dims[0]) + "," + std::to_string(tb.dims[1]) + "]");
    }
    auto check_float_dt = [&](q4e::DType dt, const std::string& tname) {
        if (dt != q4e::DType::F32 && dt != q4e::DType::F16 && dt != q4e::DType::BF16) {
            throw std::runtime_error("Unsupported LoRA dtype " + std::string(q4e::dtype_name(dt)) + " for " + tname);
        }
    };
    check_float_dt(ta.dtype, ta.name);
    check_float_dt(tb.dtype, tb.name);

    const uint64_t rank = ta.dims[1];
    if (rank == 0 || lora_scale == 0.0f) return;

    const float alpha_factor = (lora_alpha > 0.0f) ? (lora_alpha / (float)rank) : 1.0f;
    const float eff_scale    = lora_scale * alpha_factor;

    std::vector<uint8_t> raw_a(ta.nbytes), raw_b(tb.nbytes);
    lora_gguf.read_tensor_bytes(ta, 0, raw_a.data(), ta.nbytes);
    lora_gguf.read_tensor_bytes(tb, 0, raw_b.data(), tb.nbytes);

    std::vector<float> A((size_t)rank * (size_t)cols);
    std::vector<float> B((size_t)rows * (size_t)rank);
    q4e::dequant_row(ta.dtype, raw_a.data(), A.data(), A.size());
    q4e::dequant_row(tb.dtype, raw_b.data(), B.data(), B.size());

    int nt = std::max(1, std::min<int>(n_threads, (int)rows));
    std::vector<std::thread> ths;
    uint64_t per = (rows + (uint64_t)nt - 1) / (uint64_t)nt;
    for (int t = 0; t < nt; ++t) {
        uint64_t r0 = (uint64_t)t * per;
        uint64_t r1 = std::min(rows, r0 + per);
        if (r0 >= r1) continue;
        ths.emplace_back([&, r0, r1]() {
            for (uint64_t row = r0; row < r1; ++row) {
                float* wrow = w_fp32 + row * cols;
                for (uint64_t r = 0; r < rank; ++r) {
                    const float bv = eff_scale * B[row * rank + r];
                    const float* arow = A.data() + r * cols;
                    for (uint64_t col = 0; col < cols; ++col) {
                        wrow[col] += bv * arow[col];
                    }
                }
            }
        });
    }
    for (auto& th : ths) th.join();
}

void encode_fp32_rows(q4e::DType dst_dt, const float* src_fp32, uint8_t* dst_bytes,
                      uint64_t rows, uint64_t cols, int n_threads,
                      double& out_sq_err, double& out_sq_ref) {
    const size_t dst_row_b = q4e::dtype_row_bytes(dst_dt, cols);
    int nt = std::max(1, std::min<int>(n_threads, (int)rows));
    std::vector<double> thr_err(nt, 0.0), thr_ref(nt, 0.0);
    std::vector<std::thread> threads;
    uint64_t per = (rows + (uint64_t)nt - 1) / (uint64_t)nt;
    const bool track_rmse = (dst_dt == q4e::DType::NVFP4 ||
                             dst_dt == q4e::DType::Q5_K  ||
                             dst_dt == q4e::DType::Q6_K);

    for (int t = 0; t < nt; ++t) {
        uint64_t r0 = (uint64_t)t * per;
        uint64_t r1 = std::min(rows, r0 + per);
        if (r0 >= r1) continue;
        threads.emplace_back([&, t, r0, r1]() {
            std::vector<float> rec(track_rmse ? cols : 0);
            double le = 0.0, lr = 0.0;
            for (uint64_t r = r0; r < r1; ++r) {
                const float* srow = src_fp32 + r * cols;
                uint8_t* drow = dst_bytes + r * dst_row_b;
                if (dst_dt == q4e::DType::NVFP4) {
                    q4e::quantize_row_nvfp4(srow, drow, (int64_t)cols);
                    q4e::dequant_row_nvfp4(drow, rec.data(), (int64_t)cols);
                } else if (dst_dt == q4e::DType::Q5_K) {
                    q4e::quantize_row_q5_k(srow, drow, (int64_t)cols);
                    q4e::dequant_row_q5_k(drow, rec.data(), cols);
                } else if (dst_dt == q4e::DType::Q6_K) {
                    q4e::quantize_row_q6_k(srow, drow, (int64_t)cols);
                    q4e::dequant_row_q6_k(drow, rec.data(), cols);
                } else if (dst_dt == q4e::DType::Q8_0) {
                    q4e::quantize_row_q8_0(srow, drow, (int64_t)cols);
                } else if (dst_dt == q4e::DType::F32) {
                    std::memcpy(drow, srow, cols * sizeof(float));
                } else if (dst_dt == q4e::DType::BF16) {
                    uint16_t* u = reinterpret_cast<uint16_t*>(drow);
                    for (uint64_t c = 0; c < cols; ++c) {
                        u[c] = q4e::fp32_to_bf16(srow[c]);
                    }
                } else if (dst_dt == q4e::DType::F16) {
                    uint16_t* u = reinterpret_cast<uint16_t*>(drow);
                    for (uint64_t c = 0; c < cols; ++c) {
                        u[c] = q4e::fp32_to_fp16(srow[c]);
                    }
                } else {
                    throw std::runtime_error("Unsupported target encode dtype: " + std::string(q4e::dtype_name(dst_dt)));
                }
                if (track_rmse) {
                    for (uint64_t c = 0; c < cols; ++c) {
                        double diff = (double)srow[c] - (double)rec[c];
                        le += diff * diff;
                        lr += (double)srow[c] * (double)srow[c];
                    }
                }
            }
            thr_err[t] = le;
            thr_ref[t] = lr;
        });
    }
    for (auto& th : threads) th.join();
    for (int t = 0; t < nt; ++t) {
        out_sq_err += thr_err[t];
        out_sq_ref += thr_ref[t];
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "Usage: %s <src_pack_dir> <dst_pack_dir> [--threads N] "
                     "[--mode sweetspot|sweetspot-head|full|head|head-shexp|mixed-q5|mixed-q6|hybrid-lowkurt|hybrid-lowkurt-hc] "
                     "[--hf-bf16 <bf16_dense_only.safetensors>] [--head-q8] [--router-q8] "
                     "[--fuse-lora <lora.gguf>] [--lora-scale <float>]\n",
                     argv[0]);
        return 1;
    }
    std::string src_dir = argv[1];
    std::string dst_dir = argv[2];
    int n_threads = 8;
    PackMode mode = PackMode::Sweetspot;
    std::string hf_bf16_path;
    bool upgrade_head_q8 = false;
    bool router_q8 = false;
    std::string fuse_lora_path;
    float lora_scale = 1.0f;

    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
            n_threads = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "full") mode = PackMode::Full;
            else if (m == "sweetspot") mode = PackMode::Sweetspot;
            else if (m == "sweetspot-head") mode = PackMode::SweetspotHead;
            else if (m == "head") mode = PackMode::Head;
            else if (m == "head-shexp") mode = PackMode::HeadShexp;
            else if (m == "mixed-q5") mode = PackMode::MixedQ5;
            else if (m == "mixed-q6") mode = PackMode::MixedQ6;
            else if (m == "hybrid-lowkurt") mode = PackMode::HybridLowKurt;
            else if (m == "hybrid-lowkurt-hc") mode = PackMode::HybridLowKurtHC;
            else if (m == "hybrid-shexp") mode = PackMode::HybridShexp;
            else if (m == "hybrid-shexp-hc") mode = PackMode::HybridShexpHC;
            else {
                std::fprintf(stderr,
                             "Unknown --mode '%s' (expected sweetspot|sweetspot-head|full|head|head-shexp|mixed-q5|mixed-q6|hybrid-lowkurt|hybrid-lowkurt-hc)\n",
                             m.c_str());
                return 1;
            }
        } else if (arg == "--hf-bf16" && i + 1 < argc) {
            hf_bf16_path = argv[++i];
        } else if (arg == "--head-q8") {
            upgrade_head_q8 = true;
        } else if (arg == "--router-q8") {
            router_q8 = true;
        } else if (arg == "--fuse-lora" && i + 1 < argc) {
            fuse_lora_path = argv[++i];
        } else if (arg == "--lora-scale" && i + 1 < argc) {
            lora_scale = std::strtof(argv[++i], nullptr);
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    try {
        q4e::PackIndex idx = q4e::load_pack_index(src_dir);
        HfSafetensorsStore hf;
        if (!hf_bf16_path.empty()) {
            std::printf("[nvfp4-pack] Mapping 1st-generation native BF16 source: %s\n", hf_bf16_path.c_str());
            hf.open(hf_bf16_path);
        }
        q4e::GgufArchive lora_gguf;
        bool has_lora_file = false;
        float lora_alpha = -1.0f;
        if (!fuse_lora_path.empty()) {
            lora_gguf.open(fuse_lora_path);
            lora_alpha = lora_gguf.get_f32("adapter.lora.alpha", -1.0f);
            has_lora_file = true;
            std::printf("[nvfp4-pack] FP32 pre-quant LoRA merge enabled: %s (alpha=%.2f, scale=%.4f)\n",
                        fuse_lora_path.c_str(), lora_alpha, lora_scale);
        }

        fs::create_directories(dst_dir);
        for (const char* fname : {"experts.q4e", "experts_cold_q3k.q4e", "tok_embd.q4e", "tokenizer.q4e",
                                  "expert_heat.q4e", "mtp_dense.q4e", "mtp_experts.q4e"}) {
            link_or_copy(fs::path(src_dir) / fname, fs::path(dst_dir) / fname);
        }

        int fd_src = ::open((fs::path(src_dir) / "dense.q4e").c_str(), O_RDONLY);
        if (fd_src < 0) throw std::runtime_error("Cannot open source dense.q4e");
        int fd_dst = ::open((fs::path(dst_dir) / "dense.q4e").c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (fd_dst < 0) { ::close(fd_src); throw std::runtime_error("Cannot create dest dense.q4e"); }

        std::vector<q4e::PackedTensorDesc> new_dense = idx.dense_tensors;
        uint64_t src_bytes = 0, dst_bytes = 0;
        int n_nvfp4 = 0, n_q5k = 0, n_q6k = 0, n_hf_upgraded = 0, n_passthrough = 0, n_lora_fused = 0;
        int n_cos_checked = 0;
        double sq_err_nvfp4 = 0.0, sq_ref_nvfp4 = 0.0;
        double sq_err_q5k   = 0.0, sq_ref_q5k   = 0.0;
        double sq_err_q6k   = 0.0, sq_ref_q6k   = 0.0;
        double min_cos = 1.0;
        std::string min_cos_name;

        uint64_t out_off = 0;
        std::vector<float> hf_fp32, ref_fp32;

        for (size_t i = 0; i < new_dense.size(); ++i) {
            auto& d = new_dense[i];
            src_bytes += d.nbytes;
            std::vector<uint8_t> src_buf(d.nbytes);
            pread_exact(fd_src, src_buf.data(), d.nbytes, d.offset);

            uint64_t cols = d.dims[0];
            uint64_t rows = 1;
            for (uint32_t k = 1; k < d.ndim; ++k) rows *= d.dims[k];
            const size_t total_elems = (size_t)rows * (size_t)cols;

            const bool has_lora = has_lora_file && is_dense_lora_target(d.name) &&
                                  lora_gguf.has_tensor(d.name + ".lora_a") &&
                                  lora_gguf.has_tensor(d.name + ".lora_b");

            q4e::DType target_dt = d.dtype;
            bool raw_passthrough = false;
            bool to_nvfp4 = false;

            if (is_mixed_mode(mode)) {
                target_dt = choose_mixed_target_dtype(d.name, d, mode, router_q8, raw_passthrough);
                if (has_lora) raw_passthrough = false;
                to_nvfp4 = (target_dt == q4e::DType::NVFP4);
            } else {
                to_nvfp4 = should_convert_to_nvfp4(d.name, d, mode);
                target_dt = to_nvfp4
                    ? q4e::DType::NVFP4
                    : (hf.is_open() ? choose_non_nvfp4_dtype_from_bf16(d.name, d.dtype, upgrade_head_q8) : d.dtype);
                raw_passthrough = (!hf.is_open() && !to_nvfp4 && !has_lora);
            }

            out_off = q4e::align_up(out_off);

            // Fast raw passthrough when neither re-encoding nor fusing LoRA
            if (raw_passthrough) {
                d.offset = out_off;
                pwrite_exact(fd_dst, src_buf.data(), d.nbytes, out_off);
                out_off += d.nbytes;
                dst_bytes += d.nbytes;
                n_passthrough++;
                continue;
            }
            if (!is_mixed_mode(mode) && hf.is_open() && !to_nvfp4 && !has_lora &&
                d.name == "output.weight" && target_dt == d.dtype) {
                // Verify lm_head cosine similarity on first 512 rows, then keep lossless Q6_K if not converting head
                hf.extract_q4e_fp32(d.name, hf_fp32, total_elems);
                const size_t chk_rows = std::min<size_t>(rows, 512);
                ref_fp32.resize(chk_rows * cols);
                size_t srb = q4e::dtype_row_bytes(d.dtype, cols);
                for (size_t r = 0; r < chk_rows; ++r) {
                    q4e::dequant_row(d.dtype, src_buf.data() + r * srb, ref_fp32.data() + r * cols, cols);
                }
                double c = compute_cosine_sim(hf_fp32.data(), ref_fp32.data(), chk_rows * cols);
                if (c < 0.995) {
                    throw std::runtime_error("Cosine guard FAILED on " + d.name + ": cos=" + std::to_string(c));
                }
                if (c < min_cos) { min_cos = c; min_cos_name = d.name; }
                n_cos_checked++;
                d.offset = out_off;
                pwrite_exact(fd_dst, src_buf.data(), d.nbytes, out_off);
                out_off += d.nbytes;
                dst_bytes += d.nbytes;
                n_passthrough++;
                continue;
            }

            if (hf.is_open()) {
                if (!hf.extract_q4e_fp32(d.name, hf_fp32, total_elems)) {
                    throw std::runtime_error("No HF BF16 mapping rule for dense tensor: " + d.name);
                }
                // Mandatory cosine similarity guard (> 0.995) BEFORE adding LoRA delta so mapping bugs are always caught!
                const size_t chk_rows = (d.name == "output.weight") ? std::min<size_t>(rows, 1024) : (size_t)rows;
                ref_fp32.resize(chk_rows * cols);
                size_t srb = q4e::dtype_row_bytes(d.dtype, cols);
                int nt = std::max(1, std::min<int>(n_threads, (int)chk_rows));
                std::vector<std::thread> ths;
                size_t per = (chk_rows + (size_t)nt - 1) / (size_t)nt;
                for (int t = 0; t < nt; ++t) {
                    size_t r0 = (size_t)t * per, r1 = std::min(chk_rows, r0 + per);
                    if (r0 >= r1) continue;
                    ths.emplace_back([&, r0, r1]() {
                        for (size_t r = r0; r < r1; ++r) {
                            q4e::dequant_row(d.dtype, src_buf.data() + r * srb, ref_fp32.data() + r * cols, cols);
                        }
                    });
                }
                for (auto& th : ths) th.join();

                double c = compute_cosine_sim(hf_fp32.data(), ref_fp32.data(), chk_rows * cols);
                if (c < 0.995) {
                    throw std::runtime_error("FATAL Cosine Guard (<0.995) on " + d.name + ": cos=" + std::to_string(c));
                }
                if (c < min_cos) { min_cos = c; min_cos_name = d.name; }
                n_cos_checked++;
            } else {
                hf_fp32.resize(total_elems);
                size_t srb = q4e::dtype_row_bytes(d.dtype, cols);
                for (uint64_t r = 0; r < rows; ++r) {
                    q4e::dequant_row(d.dtype, src_buf.data() + r * srb, hf_fp32.data() + r * cols, cols);
                }
            }

            // Merge dense LoRA delta (eff_scale * B @ A) in FP32 BEFORE quantization!
            if (has_lora) {
                apply_fp32_lora(lora_gguf, lora_alpha, lora_scale, d.name, hf_fp32.data(), rows, cols, n_threads);
                n_lora_fused++;
            }

            size_t dst_row_b = q4e::dtype_row_bytes(target_dt, cols);
            std::vector<uint8_t> dst_buf(rows * dst_row_b);
            double t_err = 0.0, t_ref = 0.0;
            encode_fp32_rows(target_dt, hf_fp32.data(), dst_buf.data(), rows, cols, n_threads, t_err, t_ref);
            if (target_dt == q4e::DType::NVFP4) {
                sq_err_nvfp4 += t_err; sq_ref_nvfp4 += t_ref;
                n_nvfp4++;
            } else if (target_dt == q4e::DType::Q5_K) {
                sq_err_q5k += t_err; sq_ref_q5k += t_ref;
                n_q5k++;
            } else if (target_dt == q4e::DType::Q6_K) {
                sq_err_q6k += t_err; sq_ref_q6k += t_ref;
                n_q6k++;
            } else if (hf.is_open() || has_lora) {
                n_hf_upgraded++;
            }

            d.dtype  = target_dt;
            d.offset = out_off;
            d.nbytes = dst_buf.size();
            pwrite_exact(fd_dst, dst_buf.data(), dst_buf.size(), out_off);
            out_off += d.nbytes;
            dst_bytes += d.nbytes;
        }

        ::close(fd_src);
        ::close(fd_dst);

        // Write (or clear) dense_lora_fused.txt contract for Qwen4Engine auto-skip
        fs::path lora_marker = fs::path(dst_dir) / "dense_lora_fused.txt";
        if (n_lora_fused > 0) {
            std::string lora_base = fs::path(fuse_lora_path).filename().string();
            char scale_buf[64];
            std::snprintf(scale_buf, sizeof(scale_buf), "%.6f", lora_scale);
            std::ofstream mf(lora_marker, std::ios::binary | std::ios::trunc);
            if (!mf) throw std::runtime_error("Cannot write " + lora_marker.string());
            mf << lora_base << "\n" << scale_buf << "\n";
        } else if (fs::exists(lora_marker)) {
            fs::remove(lora_marker);
        }

        // Write index.q4e (identical schema to src/packer.cpp)
        {
            const auto& cfg = idx.cfg;
            std::ofstream os(fs::path(dst_dir) / "index.q4e", std::ios::binary);
            write_pod(os, q4e::Q4E_MAGIC);
            write_pod(os, q4e::Q4E_VERSION);
            write_pod(os, cfg.n_layers);
            write_pod(os, cfg.n_mtp_layers);
            write_pod(os, cfg.n_embd);
            write_pod(os, cfg.n_vocab);
            write_pod(os, cfg.context_length);
            write_pod(os, cfg.hc_count);
            write_pod(os, cfg.hc_low_rank);
            write_pod(os, cfg.n_head);
            write_pod(os, cfg.n_head_kv);
            write_pod(os, cfg.head_dim);
            write_pod(os, cfg.rope_dim);
            write_pod(os, cfg.rope_freq_base);
            write_pod(os, cfg.rms_eps);
            write_pod(os, cfg.indexer_n_head);
            write_pod(os, cfg.indexer_dim);
            write_pod(os, cfg.indexer_top_k);
            write_pod(os, cfg.indexer_kpool);
            write_pod(os, cfg.ssm_conv_kernel);
            write_pod(os, cfg.ssm_state_size);
            write_pod(os, cfg.ssm_group_count);
            write_pod(os, cfg.ssm_dt_rank);
            write_pod(os, cfg.ssm_inner_size);
            write_pod(os, cfg.n_expert);
            write_pod(os, cfg.n_expert_used);
            write_pod(os, cfg.n_ff_exp);
            write_pod(os, cfg.n_ff_shexp);

            write_pod(os, cfg.ple_layer);
            write_pod(os, cfg.ple_ngram_size);
            write_pod(os, cfg.ple_heads_per_ngram);
            write_pod(os, cfg.ple_n_heads);
            write_pod(os, cfg.ple_head_dim);
            write_pod(os, cfg.ple_conv_kernel);
            write_pod(os, cfg.ple_eos_token);
            write_pod(os, cfg.ple_img_token);
            write_pod(os, cfg.ple_num_rows);
            write_pod(os, (uint32_t)cfg.ple_dtype);
            write_pod(os, cfg.ple_file_offset);
            write_str(os, cfg.ple_gguf_path);
            os.write(reinterpret_cast<const char*>(cfg.ple_multipliers.data()), sizeof(cfg.ple_multipliers));
            os.write(reinterpret_cast<const char*>(cfg.ple_head_offsets.data()), sizeof(cfg.ple_head_offsets));
            os.write(reinterpret_cast<const char*>(cfg.ple_head_vocab_sizes.data()), sizeof(cfg.ple_head_vocab_sizes));
            os.write(reinterpret_cast<const char*>(cfg.is_recurrent.data()), sizeof(cfg.is_recurrent));
            os.write(reinterpret_cast<const char*>(cfg.compress_ratio.data()), sizeof(cfg.compress_ratio));

            write_pod(os, cfg.eos_token_id);
            write_pod(os, cfg.pad_token_id);
            write_pod(os, cfg.default_temp);
            write_pod(os, cfg.default_top_p);
            write_pod(os, cfg.default_top_k);

            write_tensor_desc(os, idx.tok_embd_desc);

            write_pod(os, (uint32_t)new_dense.size());
            for (const auto& d : new_dense) write_tensor_desc(os, d);

            write_pod(os, (uint32_t)idx.expert_layers.size());
            for (const auto& L : idx.expert_layers) write_pod(os, L);

            write_pod(os, (uint32_t)idx.mtp_dense_tensors.size());
            for (const auto& d : idx.mtp_dense_tensors) write_tensor_desc(os, d);
            write_pod(os, idx.mtp_expert_layer);
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double rel_nvfp4 = (sq_ref_nvfp4 > 0.0) ? std::sqrt(sq_err_nvfp4 / sq_ref_nvfp4) : 0.0;
        double rel_q5k   = (sq_ref_q5k   > 0.0) ? std::sqrt(sq_err_q5k   / sq_ref_q5k)   : 0.0;
        double rel_q6k   = (sq_ref_q6k   > 0.0) ? std::sqrt(sq_err_q6k   / sq_ref_q6k)   : 0.0;
        std::printf("[nvfp4-pack] Converted %d NVFP4 + %d Q5_K + %d Q6_K + %d Q8/F32 + %d passthrough (out of %zu) in %.2f s\n",
                    n_nvfp4, n_q5k, n_q6k, n_hf_upgraded, n_passthrough, new_dense.size(),
                    std::chrono::duration<double>(t1 - t0).count());
        if (n_lora_fused > 0) {
            std::printf("[nvfp4-pack] Pre-fused %d dense LoRA tensors in FP32 -> wrote %s\n",
                        n_lora_fused, lora_marker.c_str());
        }
        if (hf.is_open() && n_cos_checked > 0) {
            std::printf("[nvfp4-pack] All %d re-encoded tensors passed cos_sim > 0.995 guard! Min cos_sim = %.6f (%s)\n",
                        n_cos_checked, min_cos, min_cos_name.c_str());
        }
        std::printf("[nvfp4-pack] dense.q4e: %.2f MB -> %.2f MB (saved %.2f MB)",
                    src_bytes / 1e6, dst_bytes / 1e6, (double)((int64_t)src_bytes - (int64_t)dst_bytes) / 1e6);
        if (n_nvfp4 > 0) std::printf(" | NVFP4 RelRMSE=%.4f%%", 100.0 * rel_nvfp4);
        if (n_q5k   > 0) std::printf(" | Q5_K RelRMSE=%.4f%%",  100.0 * rel_q5k);
        if (n_q6k   > 0) std::printf(" | Q6_K RelRMSE=%.4f%%",  100.0 * rel_q6k);
        std::printf("\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
