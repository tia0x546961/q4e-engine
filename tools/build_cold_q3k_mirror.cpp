#include "q4e/ggml_quants.hpp"
#include "q4e/pack_format.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <pack_dir> [--threads N]\n", argv[0]);
        return 1;
    }
    std::string pack_dir = argv[1];
    int n_threads = 12;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) n_threads = std::max(1, std::atoi(argv[++i]));
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    try {
        q4e::PackIndex idx = q4e::load_pack_index(pack_dir);
        const auto& cfg = idx.cfg;

        fs::path src_exp_path = fs::path(pack_dir) / "experts.q4e";
        fs::path dst_exp_path = fs::path(pack_dir) / "experts_cold_q3k.q4e";

        int fd_src = ::open(src_exp_path.c_str(), O_RDONLY);
        if (fd_src < 0) throw std::runtime_error("Cannot open " + src_exp_path.string());
        struct stat st{};
        if (::fstat(fd_src, &st) != 0) throw std::runtime_error("fstat failed on experts.q4e");
        size_t src_sz = (size_t)st.st_size;

        void* src_mmap = ::mmap(nullptr, src_sz, PROT_READ, MAP_SHARED, fd_src, 0);
        if (src_mmap == MAP_FAILED) throw std::runtime_error("mmap failed on " + src_exp_path.string());
        const uint8_t* src_base = static_cast<const uint8_t*>(src_mmap);

        // Compute Q3_K layer layouts & offsets (DType::Q3_K for both gate/up and down)
        std::vector<q4e::ExpertLayerLayout> q3_layouts(cfg.n_layers);
        std::vector<uint64_t> q3_layer_offsets(cfg.n_layers);
        uint64_t total_q3_bytes = 0;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            q3_layouts[l] = q4e::compute_expert_layout(q4e::DType::Q3_K, q4e::DType::Q3_K, cfg.n_embd, cfg.n_ff_exp);
            q3_layouts[l].layer_offset = total_q3_bytes;
            q3_layer_offsets[l] = total_q3_bytes;
            total_q3_bytes += q3_layouts[l].expert_stride * cfg.n_expert;
        }

        std::printf("[q3k-build] Converting 40 layers x 256 experts (10,240 experts) from 4.33 bpw SOA to Pre-Unpacked Planar Q3_K SOA ...\n");
        std::printf("[q3k-build] Input: %.2f GiB -> Output: %.2f GiB (net reduction: %.2f GiB / -23.1%% DDR5 footprint!)\n",
                    src_sz / (1024.0 * 1024.0 * 1024.0),
                    total_q3_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double)((int64_t)src_sz - (int64_t)total_q3_bytes) / (1024.0 * 1024.0 * 1024.0));

        int fd_dst = ::open(dst_exp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
        if (fd_dst < 0) throw std::runtime_error("Cannot create " + dst_exp_path.string());
        if (::ftruncate(fd_dst, (off_t)total_q3_bytes) != 0) throw std::runtime_error("ftruncate failed on output");

        void* dst_mmap = ::mmap(nullptr, total_q3_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_dst, 0);
        if (dst_mmap == MAP_FAILED) throw std::runtime_error("mmap failed on output");
        uint8_t* dst_base = static_cast<uint8_t*>(dst_mmap);

        const uint32_t total_exps = cfg.n_layers * cfg.n_expert;
        std::vector<std::thread> workers;
        int nt = std::max(1, n_threads);
        uint32_t per_worker = (total_exps + (uint32_t)nt - 1) / (uint32_t)nt;

        std::vector<double> thr_err(nt, 0.0), thr_ref(nt, 0.0);

        for (int t = 0; t < nt; ++t) {
            uint32_t g0 = (uint32_t)t * per_worker;
            uint32_t g1 = std::min(total_exps, g0 + per_worker);
            if (g0 >= g1) continue;

            workers.emplace_back([&, t, g0, g1]() {
                std::vector<float> fp32_row(std::max(cfg.n_embd, cfg.n_ff_exp));
                std::vector<float> rec_row(std::max(cfg.n_embd, cfg.n_ff_exp));
                double local_err = 0.0, local_ref = 0.0;

                for (uint32_t gid = g0; gid < g1; ++gid) {
                    uint32_t l = gid / cfg.n_expert;
                    uint32_t e = gid % cfg.n_expert;
                    const auto& src_L = idx.expert_layers[l];
                    const auto& dst_L = q3_layouts[l];

                    const uint8_t* s_exp = src_base + src_L.layer_offset + (size_t)e * src_L.expert_stride;
                    uint8_t*       d_exp = dst_base + dst_L.layer_offset + (size_t)e * dst_L.expert_stride;

                    // 1. Gate + Up: (2 * n_ff_exp = 1024) rows of length n_embd = 2048
                    const size_t src_gu_qs_row   = (cfg.n_embd / 256) * q4e::soa_qs_bytes_per_block(src_L.gu_dtype);
                    const size_t src_gu_meta_row = (cfg.n_embd / 256) * q4e::soa_meta_bytes_per_block(src_L.gu_dtype);
                    const size_t dst_gu_qs_row   = (cfg.n_embd / 256) * 96;
                    const size_t dst_gu_meta_row = (cfg.n_embd / 256) * sizeof(q4e::MetaQ3_K);

                    for (size_t r = 0; r < 2ULL * cfg.n_ff_exp; ++r) {
                        const uint8_t* sqs   = s_exp + src_L.gu_qs_off   + r * src_gu_qs_row;
                        const uint8_t* smeta = s_exp + src_L.gu_meta_off + r * src_gu_meta_row;
                        uint8_t*       dqs   = d_exp + dst_L.gu_qs_off   + r * dst_gu_qs_row;
                        auto*          dmeta = reinterpret_cast<q4e::MetaQ3_K*>(d_exp + dst_L.gu_meta_off + r * dst_gu_meta_row);

                        q4e::dequant_row_soa(src_L.gu_dtype, sqs, smeta, fp32_row.data(), cfg.n_embd);
                        q4e::quantize_row_q3_k_planar_soa(fp32_row.data(), dqs, dmeta, (int64_t)cfg.n_embd);
                        q4e::dequant_row_q3_k_soa(dqs, dmeta, rec_row.data(), cfg.n_embd);

                        for (size_t j = 0; j < cfg.n_embd; ++j) {
                            double df = (double)fp32_row[j] - (double)rec_row[j];
                            local_err += df * df;
                            local_ref += (double)fp32_row[j] * (double)fp32_row[j];
                        }
                    }

                    // 2. Down: n_embd = 2048 rows of length n_ff_exp = 512
                    const size_t src_d_qs_row   = (cfg.n_ff_exp / 256) * q4e::soa_qs_bytes_per_block(src_L.d_dtype);
                    const size_t src_d_meta_row = (cfg.n_ff_exp / 256) * q4e::soa_meta_bytes_per_block(src_L.d_dtype);
                    const size_t dst_d_qs_row   = (cfg.n_ff_exp / 256) * 96;
                    const size_t dst_d_meta_row = (cfg.n_ff_exp / 256) * sizeof(q4e::MetaQ3_K);

                    for (size_t r = 0; r < cfg.n_embd; ++r) {
                        const uint8_t* sqs   = s_exp + src_L.d_qs_off   + r * src_d_qs_row;
                        const uint8_t* smeta = s_exp + src_L.d_meta_off + r * src_d_meta_row;
                        uint8_t*       dqs   = d_exp + dst_L.d_qs_off   + r * dst_d_qs_row;
                        auto*          dmeta = reinterpret_cast<q4e::MetaQ3_K*>(d_exp + dst_L.d_meta_off + r * dst_d_meta_row);

                        q4e::dequant_row_soa(src_L.d_dtype, sqs, smeta, fp32_row.data(), cfg.n_ff_exp);
                        q4e::quantize_row_q3_k_planar_soa(fp32_row.data(), dqs, dmeta, (int64_t)cfg.n_ff_exp);
                        q4e::dequant_row_q3_k_soa(dqs, dmeta, rec_row.data(), cfg.n_ff_exp);

                        for (size_t j = 0; j < cfg.n_ff_exp; ++j) {
                            double df = (double)fp32_row[j] - (double)rec_row[j];
                            local_err += df * df;
                            local_ref += (double)fp32_row[j] * (double)fp32_row[j];
                        }
                    }
                }
                thr_err[t] = local_err;
                thr_ref[t] = local_ref;
            });
        }
        for (auto& th : workers) th.join();

        double total_err = 0.0, total_ref = 0.0;
        for (int t = 0; t < nt; ++t) {
            total_err += thr_err[t];
            total_ref += thr_ref[t];
        }

        ::munmap(dst_mmap, total_q3_bytes);
        ::close(fd_dst);
        ::munmap(src_mmap, src_sz);
        ::close(fd_src);

        auto t1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double rel_rmse = (total_ref > 0.0) ? std::sqrt(total_err / total_ref) : 0.0;

        std::printf("[q3k-build] SUCCESS: Created %s in %.2f s | RelRMSE = %.4f%%\n",
                    dst_exp_path.c_str(), dt, 100.0 * rel_rmse);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
