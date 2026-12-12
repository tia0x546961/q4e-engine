#include "q4e/pack_format.hpp"
#include "q4e/gguf.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;

namespace q4e {

namespace {

template <typename T>
void write_pod(std::ostream& os, const T& v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
T read_pod(std::istream& is) {
    T v{};
    is.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!is) throw std::runtime_error("Unexpected EOF reading .q4e index");
    return v;
}

void write_str(std::ostream& os, const std::string& s) {
    uint32_t len = (uint32_t)s.size();
    write_pod(os, len);
    if (len) os.write(s.data(), len);
}

std::string read_str(std::istream& is) {
    uint32_t len = read_pod<uint32_t>(is);
    std::string s(len, '\0');
    if (len) is.read(s.data(), len);
    if (!is) throw std::runtime_error("Unexpected EOF reading string from .q4e");
    return s;
}

void write_tensor_desc(std::ostream& os, const PackedTensorDesc& d) {
    write_str(os, d.name);
    write_pod(os, (uint32_t)d.dtype);
    write_pod(os, d.ndim);
    os.write(reinterpret_cast<const char*>(d.dims), sizeof(d.dims));
    write_pod(os, d.offset);
    write_pod(os, d.nbytes);
}

PackedTensorDesc read_tensor_desc(std::istream& is) {
    PackedTensorDesc d{};
    d.name = read_str(is);
    d.dtype = (DType)read_pod<uint32_t>(is);
    d.ndim = read_pod<uint32_t>(is);
    is.read(reinterpret_cast<char*>(d.dims), sizeof(d.dims));
    d.offset = read_pod<uint64_t>(is);
    d.nbytes = read_pod<uint64_t>(is);
    return d;
}

void pwrite_exact(int fd, const void* buf, size_t nbytes, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t w = ::pwrite(fd, p, rem, (off_t)offset);
        if (w <= 0) throw std::runtime_error("pwrite failed during packing");
        p += w;
        offset += (uint64_t)w;
        rem -= (size_t)w;
    }
}

void pack_experts_for_layer(
    const GgufArchive& gguf,
    int layer_idx,
    const ModelConfig& cfg,
    const ExpertLayerLayout& layout,
    int out_fd,
    int n_threads)
{
    std::string pfx = "blk." + std::to_string(layer_idx) + ".";
    const auto& t_gate = gguf.tensor(pfx + "ffn_gate_exps.weight");
    const auto& t_up   = gguf.tensor(pfx + "ffn_up_exps.weight");
    const auto& t_down = gguf.tensor(pfx + "ffn_down_exps.weight");

    if (t_gate.dtype != t_up.dtype) {
        throw std::runtime_error("gate and up expert dtypes differ at layer " + std::to_string(layer_idx));
    }

    const uint32_t n_exp = cfg.n_expert;
    const uint32_t n_embd = cfg.n_embd;
    const uint32_t n_ff = cfg.n_ff_exp;

    const size_t gu_row_ggml = dtype_row_bytes(t_gate.dtype, n_embd);
    const size_t d_row_ggml  = dtype_row_bytes(t_down.dtype, n_ff);
    const size_t gate_exp_bytes = (size_t)n_ff * gu_row_ggml;
    const size_t down_exp_bytes = (size_t)n_embd * d_row_ggml;

    const size_t gu_qs_row   = (n_embd / 256) * soa_qs_bytes_per_block(t_gate.dtype);
    const size_t gu_meta_row = (n_embd / 256) * soa_meta_bytes_per_block(t_gate.dtype);
    const size_t d_qs_row    = (n_ff / 256) * soa_qs_bytes_per_block(t_down.dtype);
    const size_t d_meta_row  = (n_ff / 256) * soa_meta_bytes_per_block(t_down.dtype);

    auto worker = [&](uint32_t e_begin, uint32_t e_end) {
        std::vector<uint8_t> g_buf(gate_exp_bytes);
        std::vector<uint8_t> u_buf(gate_exp_bytes);
        std::vector<uint8_t> d_buf(down_exp_bytes);
        std::vector<uint8_t> out_blob(layout.expert_stride, 0);

        for (uint32_t e = e_begin; e < e_end; ++e) {
            gguf.read_tensor_bytes(t_gate, (uint64_t)e * gate_exp_bytes, g_buf.data(), gate_exp_bytes);
            gguf.read_tensor_bytes(t_up,   (uint64_t)e * gate_exp_bytes, u_buf.data(), gate_exp_bytes);
            gguf.read_tensor_bytes(t_down, (uint64_t)e * down_exp_bytes, d_buf.data(), down_exp_bytes);

            uint8_t* gu_qs   = out_blob.data() + layout.gu_qs_off;
            uint8_t* gu_meta = out_blob.data() + layout.gu_meta_off;
            uint8_t* d_qs    = out_blob.data() + layout.d_qs_off;
            uint8_t* d_meta  = out_blob.data() + layout.d_meta_off;

            // Interleave gate_row[r] and up_row[r] for fused SwiGLU!
            for (uint32_t r = 0; r < n_ff; ++r) {
                split_row_to_soa(t_gate.dtype, g_buf.data() + r * gu_row_ggml, n_embd,
                                 gu_qs   + (size_t)(2 * r)     * gu_qs_row,
                                 gu_meta + (size_t)(2 * r)     * gu_meta_row);
                split_row_to_soa(t_up.dtype,   u_buf.data() + r * gu_row_ggml, n_embd,
                                 gu_qs   + (size_t)(2 * r + 1) * gu_qs_row,
                                 gu_meta + (size_t)(2 * r + 1) * gu_meta_row);
            }
            for (uint32_t r = 0; r < n_embd; ++r) {
                split_row_to_soa(t_down.dtype, d_buf.data() + r * d_row_ggml, n_ff,
                                 d_qs   + (size_t)r * d_qs_row,
                                 d_meta + (size_t)r * d_meta_row);
            }

            uint64_t dst_off = layout.layer_offset + (uint64_t)e * layout.expert_stride;
            pwrite_exact(out_fd, out_blob.data(), out_blob.size(), dst_off);
        }
    };

    int nt = std::max(1, std::min(n_threads, (int)n_exp));
    std::vector<std::thread> threads;
    uint32_t per = (n_exp + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        uint32_t s = t * per;
        uint32_t e = std::min(n_exp, s + per);
        if (s < e) threads.emplace_back(worker, s, e);
    }
    for (auto& th : threads) th.join();
}

} // namespace

ExpertLayerLayout compute_expert_layout(DType gu_dt, DType d_dt, uint32_t n_embd, uint32_t n_ff_exp) {
    ExpertLayerLayout L{};
    L.gu_dtype = gu_dt;
    L.d_dtype = d_dt;

    uint64_t gu_nb = n_embd / 256;
    uint64_t d_nb  = n_ff_exp / 256;

    uint64_t gu_qs_bytes   = (uint64_t)(2 * n_ff_exp) * gu_nb * soa_qs_bytes_per_block(gu_dt);
    uint64_t gu_meta_bytes = (uint64_t)(2 * n_ff_exp) * gu_nb * soa_meta_bytes_per_block(gu_dt);
    uint64_t d_qs_bytes    = (uint64_t)n_embd * d_nb * soa_qs_bytes_per_block(d_dt);
    uint64_t d_meta_bytes  = (uint64_t)n_embd * d_nb * soa_meta_bytes_per_block(d_dt);

    uint64_t off = 0;
    L.gu_qs_off = off; off = align_up(off + gu_qs_bytes);
    L.gu_meta_off = off; off = align_up(off + gu_meta_bytes);
    L.d_qs_off = off; off = align_up(off + d_qs_bytes);
    L.d_meta_off = off; off = align_up(off + d_meta_bytes);
    L.expert_stride = off;
    return L;
}

const PackedTensorDesc& PackIndex::dense(const std::string& name) const {
    auto it = dense_map.find(name);
    if (it == dense_map.end()) throw std::runtime_error("Missing dense tensor in pack: " + name);
    return dense_tensors[it->second];
}

const PackedTensorDesc& PackIndex::mtp_dense(const std::string& name) const {
    auto it = mtp_dense_map.find(name);
    if (it == mtp_dense_map.end()) throw std::runtime_error("Missing MTP dense tensor in pack: " + name);
    return mtp_dense_tensors[it->second];
}

void pack_gguf_to_q4e(const std::string& gguf_path, const std::string& out_dir, int n_threads) {
    auto t_start = std::chrono::high_resolution_clock::now();
    fs::create_directories(out_dir);

    GgufArchive gguf;
    gguf.open(gguf_path);

    std::string arch = gguf.get_str("general.architecture");
    if (arch != "qwen4exp") {
        throw std::runtime_error("Expected architecture 'qwen4exp', got '" + arch + "'");
    }

    ModelConfig cfg{};
    uint32_t total_blocks = gguf.get_u32("qwen4exp.block_count", 40);
    cfg.n_mtp_layers      = gguf.get_u32("qwen4exp.nextn_predict_layers", 0);
    cfg.n_layers          = total_blocks - cfg.n_mtp_layers;
    cfg.n_embd            = gguf.get_u32("qwen4exp.embedding_length", 2048);
    cfg.context_length    = gguf.get_u32("qwen4exp.context_length", 1048576);
    cfg.hc_count          = gguf.get_u32("qwen4exp.hyper_connection.count", 4);
    cfg.hc_low_rank       = gguf.get_u32("qwen4exp.hyper_connection.low_rank", 256);

    cfg.n_head            = gguf.get_u32("qwen4exp.attention.head_count", 16);
    cfg.n_head_kv         = gguf.get_u32("qwen4exp.attention.head_count_kv", 2);
    cfg.head_dim          = gguf.get_u32("qwen4exp.attention.key_length", 256);
    cfg.rope_dim          = gguf.get_u32("qwen4exp.rope.dimension_count", 64);
    cfg.rope_freq_base    = gguf.get_f32("qwen4exp.rope.freq_base", 10000000.0f);
    cfg.rms_eps           = gguf.get_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.indexer_n_head    = gguf.get_u32("qwen4exp.attention.indexer.head_count", 4);
    cfg.indexer_dim       = gguf.get_u32("qwen4exp.attention.indexer.key_length", 128);
    cfg.indexer_top_k     = gguf.get_u32("qwen4exp.attention.indexer.top_k", 2048);

    cfg.ssm_conv_kernel   = gguf.get_u32("qwen4exp.ssm.conv_kernel", 4);
    cfg.ssm_state_size    = gguf.get_u32("qwen4exp.ssm.state_size", 128);
    cfg.ssm_group_count   = gguf.get_u32("qwen4exp.ssm.group_count", 16);
    cfg.ssm_dt_rank       = gguf.get_u32("qwen4exp.ssm.time_step_rank", 32);
    cfg.ssm_inner_size    = gguf.get_u32("qwen4exp.ssm.inner_size", 4096);

    cfg.n_expert          = gguf.get_u32("qwen4exp.expert_count", 256);
    cfg.n_expert_used     = gguf.get_u32("qwen4exp.expert_used_count", 8);
    cfg.n_ff_exp          = gguf.get_u32("qwen4exp.expert_feed_forward_length", 512);
    cfg.n_ff_shexp        = gguf.get_u32("qwen4exp.expert_shared_feed_forward_length", 512);

    cfg.eos_token_id      = gguf.get_i32("tokenizer.ggml.eos_token_id", 248046);
    cfg.pad_token_id      = gguf.get_i32("tokenizer.ggml.padding_token_id", 248044);
    cfg.default_temp      = gguf.get_f32("general.sampling.temp", 1.0f);
    cfg.default_top_p     = gguf.get_f32("general.sampling.top_p", 0.95f);
    cfg.default_top_k     = gguf.get_i32("general.sampling.top_k", 20);

    auto rec = gguf.get_bool_arr("qwen4exp.attention.recurrent_layers");
    auto cr  = gguf.get_i32_arr("qwen4exp.attention.compress_ratios");
    for (uint32_t i = 0; i < total_blocks && i < 64; ++i) {
        cfg.is_recurrent[i]   = (i < rec.size() && rec[i]) ? 1 : 0;
        cfg.compress_ratio[i] = (i < cr.size()) ? (uint8_t)cr[i] : 0;
        if (cfg.compress_ratio[i] > 0) cfg.indexer_kpool = cfg.compress_ratio[i];
    }

    auto ple_layers = gguf.get_i32_arr("qwen4exp.ple.layers");
    if (!ple_layers.empty()) {
        cfg.ple_layer           = ple_layers[0];
        cfg.ple_ngram_size      = gguf.get_u32("qwen4exp.ple.ngram_size", 3);
        cfg.ple_heads_per_ngram = gguf.get_u32("qwen4exp.ple.heads_per_ngram", 8);
        cfg.ple_n_heads         = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
        cfg.ple_head_dim        = gguf.get_u32("qwen4exp.embedding_length_per_layer_input", 128);
        cfg.ple_conv_kernel     = gguf.get_u32("qwen4exp.ple.conv_kernel", 4);
        cfg.ple_eos_token       = gguf.get_u32("qwen4exp.ple.eos_token_id", 248044);
        cfg.ple_img_token       = gguf.get_u32("qwen4exp.ple.image_token_id", 248056);

        auto mults = gguf.get_u64_arr("qwen4exp.ple.layer_multipliers");
        auto hoffs = gguf.get_u64_arr("qwen4exp.ple.head_offsets");
        auto hvsz  = gguf.get_u64_arr("qwen4exp.ple.head_vocab_sizes");
        for (size_t i = 0; i < mults.size() && i < 4; ++i) cfg.ple_multipliers[i] = mults[i];
        for (size_t i = 0; i < hoffs.size() && i < 32; ++i) cfg.ple_head_offsets[i] = (uint32_t)hoffs[i];
        for (size_t i = 0; i < hvsz.size() && i < 32; ++i) cfg.ple_head_vocab_sizes[i] = (uint32_t)hvsz[i];

        const auto& t_ple = gguf.tensor("per_layer_token_embd.weight");
        cfg.ple_dtype       = t_ple.dtype;
        cfg.ple_num_rows    = t_ple.dims[1];
        cfg.ple_file_offset = t_ple.file_offset;
        cfg.ple_gguf_path   = fs::canonical(gguf.shard_paths()[t_ple.shard_idx]).string();
    }

    const auto& t_tok = gguf.tensor("token_embd.weight");
    cfg.n_vocab = (uint32_t)t_tok.dims[1];

    printf("[q4e-pack] Model: qwen4exp trunk=%u layers + mtp=%u layers, embd=%u, vocab=%u, experts=%ux%u\n",
           cfg.n_layers, cfg.n_mtp_layers, cfg.n_embd, cfg.n_vocab, cfg.n_expert, cfg.n_ff_exp);
    printf("[q4e-pack] PLE table (%s, %llu rows) left IN-PLACE at %s @ offset %llu (zero copy!)\n",
           dtype_name(cfg.ple_dtype), (unsigned long long)cfg.ple_num_rows,
           cfg.ple_gguf_path.c_str(), (unsigned long long)cfg.ple_file_offset);

    // 1. Write tokenizer.q4e
    {
        auto tokens = gguf.get_str_arr("tokenizer.ggml.tokens");
        auto merges = gguf.get_str_arr("tokenizer.ggml.merges");
        auto ttypes = gguf.get_i32_arr("tokenizer.ggml.token_type");
        std::string chat_tpl = gguf.get_str("tokenizer.chat_template");
        std::string pre_type = gguf.get_str("tokenizer.ggml.pre", "qwen4");

        std::ofstream os(fs::path(out_dir) / "tokenizer.q4e", std::ios::binary);
        write_pod(os, Q4E_MAGIC);
        write_pod(os, Q4E_VERSION);
        write_str(os, pre_type);
        write_str(os, chat_tpl);
        write_pod(os, cfg.eos_token_id);
        write_pod(os, cfg.pad_token_id);
        write_pod(os, (uint32_t)tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) {
            write_str(os, tokens[i]);
            int32_t tt = (i < ttypes.size()) ? ttypes[i] : 1;
            write_pod(os, tt);
        }
        write_pod(os, (uint32_t)merges.size());
        for (const auto& m : merges) write_str(os, m);
        printf("[q4e-pack] Wrote tokenizer.q4e (%zu tokens, %zu merges)\n", tokens.size(), merges.size());
    }

    // 2. Write tok_embd.q4e (kept separate so it stays in host RAM, freeing ~0.5GB VRAM!)
    PackedTensorDesc tok_desc{};
    {
        int fd = ::open((fs::path(out_dir) / "tok_embd.q4e").c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (fd < 0) throw std::runtime_error("Cannot create tok_embd.q4e");
        std::vector<uint8_t> buf(t_tok.nbytes);
        gguf.read_tensor_bytes(t_tok, 0, buf.data(), t_tok.nbytes);
        pwrite_exact(fd, buf.data(), buf.size(), 0);
        ::close(fd);
        tok_desc.name = t_tok.name;
        tok_desc.dtype = t_tok.dtype;
        tok_desc.ndim = (uint32_t)t_tok.dims.size();
        for (size_t d = 0; d < t_tok.dims.size() && d < 4; ++d) tok_desc.dims[d] = t_tok.dims[d];
        tok_desc.offset = 0;
        tok_desc.nbytes = t_tok.nbytes;
        printf("[q4e-pack] Wrote tok_embd.q4e (%.1f MB, %s)\n", t_tok.nbytes / 1e6, dtype_name(t_tok.dtype));
    }

    // 3. Write dense.q4e (all non-expert trunk tensors + output.weight) and mtp_dense.q4e (if blk.40 exists)
    std::vector<PackedTensorDesc> dense_descs;
    std::vector<PackedTensorDesc> mtp_dense_descs;
    {
        int fd_dense = ::open((fs::path(out_dir) / "dense.q4e").c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (fd_dense < 0) throw std::runtime_error("Cannot create dense.q4e");
        int fd_mtp = -1;
        if (cfg.n_mtp_layers > 0) {
            fd_mtp = ::open((fs::path(out_dir) / "mtp_dense.q4e").c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
            if (fd_mtp < 0) throw std::runtime_error("Cannot create mtp_dense.q4e");
        }

        uint64_t dense_off = 0, mtp_off = 0;
        std::vector<uint8_t> tmp;
        std::string mtp_prefix = "blk." + std::to_string(cfg.n_layers) + ".";

        for (const auto& name : gguf.tensor_order()) {
            if (name == "per_layer_token_embd.weight" || name == "token_embd.weight") continue;
            if (name.find("_exps.") != std::string::npos) continue;

            const auto& ti = gguf.tensor(name);
            bool is_mtp = (cfg.n_mtp_layers > 0 && name.rfind(mtp_prefix, 0) == 0);

            tmp.resize(ti.nbytes);
            gguf.read_tensor_bytes(ti, 0, tmp.data(), ti.nbytes);

            PackedTensorDesc desc{};
            desc.name = name;
            desc.dtype = ti.dtype;
            desc.ndim = (uint32_t)ti.dims.size();
            for (size_t d = 0; d < ti.dims.size() && d < 4; ++d) desc.dims[d] = ti.dims[d];
            desc.nbytes = ti.nbytes;

            if (is_mtp) {
                mtp_off = align_up(mtp_off);
                desc.offset = mtp_off;
                pwrite_exact(fd_mtp, tmp.data(), tmp.size(), mtp_off);
                mtp_off += ti.nbytes;
                mtp_dense_descs.push_back(std::move(desc));
            } else {
                dense_off = align_up(dense_off);
                desc.offset = dense_off;
                pwrite_exact(fd_dense, tmp.data(), tmp.size(), dense_off);
                dense_off += ti.nbytes;
                dense_descs.push_back(std::move(desc));
            }
        }
        ::close(fd_dense);
        if (fd_mtp >= 0) ::close(fd_mtp);
        printf("[q4e-pack] Wrote dense.q4e (%.2f GB, %zu tensors)", dense_off / 1e9, dense_descs.size());
        if (cfg.n_mtp_layers > 0) printf(" + mtp_dense.q4e (%.1f MB, %zu tensors)", mtp_off / 1e6, mtp_dense_descs.size());
        printf("\n");
    }

    // 4. Write experts.q4e (40 layers x 256 experts, expert-major contiguous SOA + gate/up interleaved!)
    std::vector<ExpertLayerLayout> exp_layouts(cfg.n_layers);
    {
        uint64_t off = 0;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            std::string pfx = "blk." + std::to_string(l) + ".";
            DType gu_dt = gguf.tensor(pfx + "ffn_gate_exps.weight").dtype;
            DType d_dt  = gguf.tensor(pfx + "ffn_down_exps.weight").dtype;
            exp_layouts[l] = compute_expert_layout(gu_dt, d_dt, cfg.n_embd, cfg.n_ff_exp);
            exp_layouts[l].layer_offset = off;
            off += exp_layouts[l].expert_stride * cfg.n_expert;
        }

        int fd_exp = ::open((fs::path(out_dir) / "experts.q4e").c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (fd_exp < 0) throw std::runtime_error("Cannot create experts.q4e");
        if (ftruncate(fd_exp, (off_t)off) != 0) {
            ::close(fd_exp);
            throw std::runtime_error("ftruncate failed for experts.q4e");
        }

        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            pack_experts_for_layer(gguf, (int)l, cfg, exp_layouts[l], fd_exp, n_threads);
            if ((l + 1) % 10 == 0 || l + 1 == cfg.n_layers) {
                printf("[q4e-pack] Packed experts layer %u/%u (gu=%s, down=%s, %.2f MB/exp)\n",
                       l + 1, cfg.n_layers,
                       dtype_name(exp_layouts[l].gu_dtype), dtype_name(exp_layouts[l].d_dtype),
                       exp_layouts[l].expert_stride / 1e6);
                fflush(stdout);
            }
        }
        ::close(fd_exp);
        printf("[q4e-pack] Wrote experts.q4e (%.2f GB total)\n", off / 1e9);
    }

    // 5. Optional MTP experts (blk.40)
    ExpertLayerLayout mtp_exp_layout{};
    if (cfg.n_mtp_layers > 0) {
        std::string pfx = "blk." + std::to_string(cfg.n_layers) + ".";
        DType gu_dt = gguf.tensor(pfx + "ffn_gate_exps.weight").dtype;
        DType d_dt  = gguf.tensor(pfx + "ffn_down_exps.weight").dtype;
        mtp_exp_layout = compute_expert_layout(gu_dt, d_dt, cfg.n_embd, cfg.n_ff_exp);
        mtp_exp_layout.layer_offset = 0;
        uint64_t total_mtp_exp = mtp_exp_layout.expert_stride * cfg.n_expert;

        int fd_mexp = ::open((fs::path(out_dir) / "mtp_experts.q4e").c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (fd_mexp < 0) throw std::runtime_error("Cannot create mtp_experts.q4e");
        if (ftruncate(fd_mexp, (off_t)total_mtp_exp) != 0) throw std::runtime_error("ftruncate mtp_experts.q4e");
        pack_experts_for_layer(gguf, (int)cfg.n_layers, cfg, mtp_exp_layout, fd_mexp, n_threads);
        ::close(fd_mexp);
        printf("[q4e-pack] Wrote mtp_experts.q4e (%.1f MB, gu=%s, down=%s)\n",
               total_mtp_exp / 1e6, dtype_name(gu_dt), dtype_name(d_dt));
    }

    // 6. Write index.q4e
    {
        std::ofstream os(fs::path(out_dir) / "index.q4e", std::ios::binary);
        write_pod(os, Q4E_MAGIC);
        write_pod(os, Q4E_VERSION);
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

        write_tensor_desc(os, tok_desc);

        write_pod(os, (uint32_t)dense_descs.size());
        for (const auto& d : dense_descs) write_tensor_desc(os, d);

        write_pod(os, (uint32_t)exp_layouts.size());
        for (const auto& L : exp_layouts) write_pod(os, L);

        write_pod(os, (uint32_t)mtp_dense_descs.size());
        for (const auto& d : mtp_dense_descs) write_tensor_desc(os, d);
        write_pod(os, mtp_exp_layout);
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t_end - t_start).count();
    printf("[q4e-pack] DONE in %.2f s -> %s\n", sec, out_dir.c_str());
}

PackIndex load_pack_index(const std::string& pack_dir) {
    PackIndex idx{};
    idx.pack_dir = pack_dir;
    std::ifstream is(fs::path(pack_dir) / "index.q4e", std::ios::binary);
    if (!is) throw std::runtime_error("Cannot open index.q4e in " + pack_dir);

    uint32_t magic = read_pod<uint32_t>(is);
    uint32_t ver   = read_pod<uint32_t>(is);
    if (magic != Q4E_MAGIC || ver != Q4E_VERSION) {
        throw std::runtime_error("Invalid index.q4e magic/version");
    }

    auto& cfg = idx.cfg;
    cfg.n_layers            = read_pod<uint32_t>(is);
    cfg.n_mtp_layers        = read_pod<uint32_t>(is);
    cfg.n_embd              = read_pod<uint32_t>(is);
    cfg.n_vocab             = read_pod<uint32_t>(is);
    cfg.context_length      = read_pod<uint32_t>(is);
    cfg.hc_count            = read_pod<uint32_t>(is);
    cfg.hc_low_rank         = read_pod<uint32_t>(is);
    cfg.n_head              = read_pod<uint32_t>(is);
    cfg.n_head_kv           = read_pod<uint32_t>(is);
    cfg.head_dim            = read_pod<uint32_t>(is);
    cfg.rope_dim            = read_pod<uint32_t>(is);
    cfg.rope_freq_base      = read_pod<float>(is);
    cfg.rms_eps             = read_pod<float>(is);
    cfg.indexer_n_head      = read_pod<uint32_t>(is);
    cfg.indexer_dim         = read_pod<uint32_t>(is);
    cfg.indexer_top_k       = read_pod<uint32_t>(is);
    cfg.indexer_kpool       = read_pod<uint32_t>(is);
    cfg.ssm_conv_kernel     = read_pod<uint32_t>(is);
    cfg.ssm_state_size      = read_pod<uint32_t>(is);
    cfg.ssm_group_count     = read_pod<uint32_t>(is);
    cfg.ssm_dt_rank         = read_pod<uint32_t>(is);
    cfg.ssm_inner_size      = read_pod<uint32_t>(is);
    cfg.n_expert            = read_pod<uint32_t>(is);
    cfg.n_expert_used       = read_pod<uint32_t>(is);
    cfg.n_ff_exp            = read_pod<uint32_t>(is);
    cfg.n_ff_shexp          = read_pod<uint32_t>(is);

    cfg.ple_layer           = read_pod<int32_t>(is);
    cfg.ple_ngram_size      = read_pod<uint32_t>(is);
    cfg.ple_heads_per_ngram = read_pod<uint32_t>(is);
    cfg.ple_n_heads         = read_pod<uint32_t>(is);
    cfg.ple_head_dim        = read_pod<uint32_t>(is);
    cfg.ple_conv_kernel     = read_pod<uint32_t>(is);
    cfg.ple_eos_token       = read_pod<uint32_t>(is);
    cfg.ple_img_token       = read_pod<uint32_t>(is);
    cfg.ple_num_rows        = read_pod<uint64_t>(is);
    cfg.ple_dtype           = (DType)read_pod<uint32_t>(is);
    cfg.ple_file_offset     = read_pod<uint64_t>(is);
    cfg.ple_gguf_path       = read_str(is);
    is.read(reinterpret_cast<char*>(cfg.ple_multipliers.data()), sizeof(cfg.ple_multipliers));
    is.read(reinterpret_cast<char*>(cfg.ple_head_offsets.data()), sizeof(cfg.ple_head_offsets));
    is.read(reinterpret_cast<char*>(cfg.ple_head_vocab_sizes.data()), sizeof(cfg.ple_head_vocab_sizes));
    is.read(reinterpret_cast<char*>(cfg.is_recurrent.data()), sizeof(cfg.is_recurrent));
    is.read(reinterpret_cast<char*>(cfg.compress_ratio.data()), sizeof(cfg.compress_ratio));

    cfg.eos_token_id        = read_pod<int32_t>(is);
    cfg.pad_token_id        = read_pod<int32_t>(is);
    cfg.default_temp        = read_pod<float>(is);
    cfg.default_top_p       = read_pod<float>(is);
    cfg.default_top_k       = read_pod<int32_t>(is);

    idx.tok_embd_desc = read_tensor_desc(is);

    uint32_t n_dense = read_pod<uint32_t>(is);
    idx.dense_tensors.resize(n_dense);
    for (uint32_t i = 0; i < n_dense; ++i) {
        idx.dense_tensors[i] = read_tensor_desc(is);
        idx.dense_map[idx.dense_tensors[i].name] = i;
    }

    uint32_t n_el = read_pod<uint32_t>(is);
    idx.expert_layers.resize(n_el);
    for (uint32_t i = 0; i < n_el; ++i) idx.expert_layers[i] = read_pod<ExpertLayerLayout>(is);

    uint32_t n_mtp_d = read_pod<uint32_t>(is);
    idx.mtp_dense_tensors.resize(n_mtp_d);
    for (uint32_t i = 0; i < n_mtp_d; ++i) {
        idx.mtp_dense_tensors[i] = read_tensor_desc(is);
        idx.mtp_dense_map[idx.mtp_dense_tensors[i].name] = i;
    }
    idx.mtp_expert_layer = read_pod<ExpertLayerLayout>(is);

    return idx;
}

} // namespace q4e
