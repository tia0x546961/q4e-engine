#include "q4e/pack_format.hpp"
#include "q4e/gguf.hpp"
#include "q4e/tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void verify_bit_exact_soa(const std::string& gguf_path, const std::string& pack_dir) {
    printf("[verify] Running bit-exact lossless SOA verification against original GGUF...\n");
    q4e::GgufArchive gguf;
    gguf.open(gguf_path);
    auto idx = q4e::load_pack_index(pack_dir);

    FILE* fexp = fopen((fs::path(pack_dir) / "experts.q4e").c_str(), "rb");
    if (!fexp) throw std::runtime_error("Cannot open experts.q4e");

    double max_err = 0.0;
    int checked = 0;
    for (int l : {0, 1, 3, 19, 39}) {
        if (l >= (int)idx.cfg.n_layers) continue;
        const auto& L = idx.expert_layers[l];
        const auto& tg = gguf.tensor("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
        const auto& tu = gguf.tensor("blk." + std::to_string(l) + ".ffn_up_exps.weight");
        const auto& td = gguf.tensor("blk." + std::to_string(l) + ".ffn_down_exps.weight");

        const size_t gu_row_b = q4e::dtype_row_bytes(tg.dtype, idx.cfg.n_embd);
        const size_t d_row_b  = q4e::dtype_row_bytes(td.dtype, idx.cfg.n_ff_exp);
        const size_t gu_qs_r  = (idx.cfg.n_embd / 256) * q4e::soa_qs_bytes_per_block(L.gu_dtype);
        const size_t gu_m_r   = (idx.cfg.n_embd / 256) * q4e::soa_meta_bytes_per_block(L.gu_dtype);
        const size_t d_qs_r   = (idx.cfg.n_ff_exp / 256) * q4e::soa_qs_bytes_per_block(L.d_dtype);
        const size_t d_m_r    = (idx.cfg.n_ff_exp / 256) * q4e::soa_meta_bytes_per_block(L.d_dtype);

        for (int e : {0, 17, 128, 255}) {
            std::vector<uint8_t> blob(L.expert_stride);
            fseeko(fexp, (off_t)(L.layer_offset + (uint64_t)e * L.expert_stride), SEEK_SET);
            if (fread(blob.data(), 1, blob.size(), fexp) != blob.size()) throw std::runtime_error("fread failed");

            // Check gate row 0 & 511, up row 0 & 511, down row 0 & 2047
            std::vector<uint8_t> raw_g(gu_row_b), raw_u(gu_row_b), raw_d(d_row_b);
            std::vector<float> ref(idx.cfg.n_embd), got(idx.cfg.n_embd);
            for (int r : {0, 123, 511}) {
                gguf.read_tensor_bytes(tg, (uint64_t)(e * idx.cfg.n_ff_exp + r) * gu_row_b, raw_g.data(), gu_row_b);
                q4e::dequant_row(tg.dtype, raw_g.data(), ref.data(), idx.cfg.n_embd);
                q4e::dequant_row_soa(L.gu_dtype,
                                     blob.data() + L.gu_qs_off + (size_t)(2 * r) * gu_qs_r,
                                     blob.data() + L.gu_meta_off + (size_t)(2 * r) * gu_m_r,
                                     got.data(), idx.cfg.n_embd);
                for (uint32_t k = 0; k < idx.cfg.n_embd; ++k) max_err = std::max(max_err, (double)std::fabs(ref[k] - got[k]));

                gguf.read_tensor_bytes(tu, (uint64_t)(e * idx.cfg.n_ff_exp + r) * gu_row_b, raw_u.data(), gu_row_b);
                q4e::dequant_row(tu.dtype, raw_u.data(), ref.data(), idx.cfg.n_embd);
                q4e::dequant_row_soa(L.gu_dtype,
                                     blob.data() + L.gu_qs_off + (size_t)(2 * r + 1) * gu_qs_r,
                                     blob.data() + L.gu_meta_off + (size_t)(2 * r + 1) * gu_m_r,
                                     got.data(), idx.cfg.n_embd);
                for (uint32_t k = 0; k < idx.cfg.n_embd; ++k) max_err = std::max(max_err, (double)std::fabs(ref[k] - got[k]));
                checked += 2;
            }
            for (int r : {0, 1024, 2047}) {
                gguf.read_tensor_bytes(td, (uint64_t)(e * idx.cfg.n_embd + r) * d_row_b, raw_d.data(), d_row_b);
                q4e::dequant_row(td.dtype, raw_d.data(), ref.data(), idx.cfg.n_ff_exp);
                q4e::dequant_row_soa(L.d_dtype,
                                     blob.data() + L.d_qs_off + (size_t)r * d_qs_r,
                                     blob.data() + L.d_meta_off + (size_t)r * d_m_r,
                                     got.data(), idx.cfg.n_ff_exp);
                for (uint32_t k = 0; k < idx.cfg.n_ff_exp; ++k) max_err = std::max(max_err, (double)std::fabs(ref[k] - got[k]));
                checked++;
            }
        }
    }
    fclose(fexp);
    printf("[verify] Checked %d expert rows across layers/experts -> max_abs_err = %.9g (%s)\n",
           checked, max_err, max_err == 0.0 ? "BIT-EXACT PASS" : "FAIL");
    if (max_err != 0.0) exit(2);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <gguf_dir_or_file> <out_pack_dir> [--verify] [--threads N]\n", argv[0]);
        return 1;
    }
    std::string src = argv[1];
    std::string dst = argv[2];
    bool do_verify = false;
    int threads = 8;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--verify") do_verify = true;
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
    }
    try {
        q4e::pack_gguf_to_q4e(src, dst, threads);
        if (do_verify) verify_bit_exact_soa(src, dst);
        // Quick tokenizer smoke test
        q4e::Qwen4Tokenizer tok;
        tok.load((fs::path(dst) / "tokenizer.q4e").string());
        std::string sample = "<|im_start|>user\n写一个CUDA核函数，测试 12345 和 it's working!<|im_end|>\n<|im_start|>assistant\n";
        auto ids = tok.encode(sample, true);
        std::string rt = tok.decode(ids, false);
        printf("[tokenizer] vocab=%d, encoded %zu tokens, roundtrip=%s\n",
               tok.vocab_size(), ids.size(), (rt == sample) ? "EXACT PASS" : "MISMATCH");
        if (rt != sample) {
            fprintf(stderr, "Expected: %s\nGot:      %s\n", sample.c_str(), rt.c_str());
            return 3;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
