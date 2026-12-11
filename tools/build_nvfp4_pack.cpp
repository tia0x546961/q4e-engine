#include "q4e/pack_format.hpp"
#include "q4e/ggml_quants.hpp"

#include <fcntl.h>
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
#include <thread>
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

enum class PackMode { Full, Head, HeadShexp };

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

void link_or_copy(const fs::path& src, const fs::path& dst) {
    if (!fs::exists(src)) return;
    if (fs::exists(dst)) fs::remove(dst);
    std::error_code ec;
    fs::create_hard_link(src, dst, ec);
    if (ec) {
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <src_pack_dir> <dst_pack_dir> [--threads N] [--mode full|head|head-shexp]\n", argv[0]);
        return 1;
    }
    std::string src_dir = argv[1];
    std::string dst_dir = argv[2];
    int n_threads = 8;
    PackMode mode = PackMode::Full;
    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
            n_threads = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "full") mode = PackMode::Full;
            else if (m == "head") mode = PackMode::Head;
            else if (m == "head-shexp") mode = PackMode::HeadShexp;
            else {
                std::fprintf(stderr, "Unknown --mode '%s' (expected full|head|head-shexp)\n", m.c_str());
                return 1;
            }
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    try {
        q4e::PackIndex idx = q4e::load_pack_index(src_dir);
        fs::create_directories(dst_dir);

        // Link/copy unchanged pack files (experts.q4e, tok_embd.q4e, tokenizer.q4e, expert_heat.q4e, mtp_*)
        for (const char* fname : {"experts.q4e", "tok_embd.q4e", "tokenizer.q4e",
                                  "expert_heat.q4e", "mtp_dense.q4e", "mtp_experts.q4e"}) {
            link_or_copy(fs::path(src_dir) / fname, fs::path(dst_dir) / fname);
        }

        int fd_src = ::open((fs::path(src_dir) / "dense.q4e").c_str(), O_RDONLY);
        if (fd_src < 0) throw std::runtime_error("Cannot open source dense.q4e");
        int fd_dst = ::open((fs::path(dst_dir) / "dense.q4e").c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (fd_dst < 0) { ::close(fd_src); throw std::runtime_error("Cannot create dest dense.q4e"); }

        std::vector<q4e::PackedTensorDesc> new_dense = idx.dense_tensors;
        std::vector<bool> convert_flag(new_dense.size(), false);
        for (size_t i = 0; i < new_dense.size(); ++i) {
            convert_flag[i] = should_convert_to_nvfp4(new_dense[i].name, new_dense[i], mode);
        }

        uint64_t src_bytes = 0, dst_bytes = 0;
        int n_conv = 0;
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;

        uint64_t out_off = 0;
        for (size_t i = 0; i < new_dense.size(); ++i) {
            auto& d = new_dense[i];
            src_bytes += d.nbytes;
            std::vector<uint8_t> src_buf(d.nbytes);
            pread_exact(fd_src, src_buf.data(), d.nbytes, d.offset);

            out_off = q4e::align_up(out_off);
            if (!convert_flag[i]) {
                d.offset = out_off;
                pwrite_exact(fd_dst, src_buf.data(), d.nbytes, out_off);
                out_off += d.nbytes;
                dst_bytes += d.nbytes;
                continue;
            }

            uint64_t cols = d.dims[0];
            uint64_t rows = 1;
            for (uint32_t k = 1; k < d.ndim; ++k) rows *= d.dims[k];
            size_t src_row_b = q4e::dtype_row_bytes(d.dtype, cols);
            size_t dst_row_b = q4e::dtype_row_bytes(q4e::DType::NVFP4, cols);
            if (src_row_b * rows != d.nbytes) {
                throw std::runtime_error("Unexpected tensor byte size for " + d.name);
            }

            std::vector<uint8_t> dst_buf(rows * dst_row_b);
            std::vector<double> thr_err(n_threads, 0.0), thr_ref(n_threads, 0.0);
            int nt = std::min<int>(n_threads, (int)rows);
            std::vector<std::thread> threads;
            uint64_t per = (rows + nt - 1) / nt;

            for (int t = 0; t < nt; ++t) {
                uint64_t r0 = (uint64_t)t * per;
                uint64_t r1 = std::min(rows, r0 + per);
                if (r0 >= r1) continue;
                threads.emplace_back([&, t, r0, r1]() {
                    std::vector<float> fp32(cols), rec(cols);
                    double le = 0.0, lr = 0.0;
                    for (uint64_t r = r0; r < r1; ++r) {
                        q4e::dequant_row(d.dtype, src_buf.data() + r * src_row_b, fp32.data(), cols);
                        q4e::quantize_row_nvfp4(fp32.data(), dst_buf.data() + r * dst_row_b, (int64_t)cols);
                        q4e::dequant_row_nvfp4(dst_buf.data() + r * dst_row_b, rec.data(), (int64_t)cols);
                        for (uint64_t c = 0; c < cols; ++c) {
                            double diff = (double)fp32[c] - (double)rec[c];
                            le += diff * diff;
                            lr += (double)fp32[c] * (double)fp32[c];
                        }
                    }
                    thr_err[t] = le;
                    thr_ref[t] = lr;
                });
            }
            for (auto& th : threads) th.join();
            for (int t = 0; t < nt; ++t) {
                sum_sq_err += thr_err[t];
                sum_sq_ref += thr_ref[t];
            }

            d.dtype  = q4e::DType::NVFP4;
            d.offset = out_off;
            d.nbytes = dst_buf.size();
            pwrite_exact(fd_dst, dst_buf.data(), dst_buf.size(), out_off);
            out_off += d.nbytes;
            dst_bytes += d.nbytes;
            n_conv++;
        }

        ::close(fd_src);
        ::close(fd_dst);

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
        double rel_rmse = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
        std::printf("[nvfp4-pack] Converted %d/%zu dense tensors to NVFP4 in %.2f s\n",
                    n_conv, new_dense.size(), std::chrono::duration<double>(t1 - t0).count());
        std::printf("[nvfp4-pack] dense.q4e: %.2f MB -> %.2f MB (saved %.2f MB) | RelRMSE = %.4f%%\n",
                    src_bytes / 1e6, dst_bytes / 1e6, (src_bytes - dst_bytes) / 1e6, 100.0 * rel_rmse);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
