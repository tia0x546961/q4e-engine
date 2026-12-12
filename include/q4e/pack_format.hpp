#pragma once

#include "q4e/ggml_quants.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4e {

static constexpr uint32_t Q4E_MAGIC   = 0x50453451u; // "Q4EP"
static constexpr uint32_t Q4E_VERSION = 1;
static constexpr uint64_t Q4E_ALIGN   = 128;

inline uint64_t align_up(uint64_t v, uint64_t a = Q4E_ALIGN) {
    return (v + a - 1) / a * a;
}

struct ModelConfig {
    uint32_t n_layers        = 40;   // trunk layers (excluding MTP)
    uint32_t n_mtp_layers    = 0;    // 0 or 1 (blk.40)
    uint32_t n_embd          = 2048;
    uint32_t n_vocab         = 248320;
    uint32_t context_length  = 1048576;

    // Hyper-Connections
    uint32_t hc_count        = 4;
    uint32_t hc_low_rank     = 256;

    // Full Attention (QSA)
    uint32_t n_head          = 16;
    uint32_t n_head_kv       = 2;
    uint32_t head_dim        = 256;
    uint32_t rope_dim        = 64;
    float    rope_freq_base  = 10000000.0f;
    float    rms_eps         = 1e-6f;
    uint32_t indexer_n_head  = 4;
    uint32_t indexer_dim     = 128;
    uint32_t indexer_top_k   = 2048;
    uint32_t indexer_kpool   = 4;

    // Gated DeltaNet SSM
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_state_size  = 128;
    uint32_t ssm_group_count = 16;   // H_k
    uint32_t ssm_dt_rank     = 32;   // H_v
    uint32_t ssm_inner_size  = 4096; // H_v * state_size

    // MoE
    uint32_t n_expert        = 256;
    uint32_t n_expert_used   = 8;
    uint32_t n_ff_exp        = 512;
    uint32_t n_ff_shexp      = 512;

    // PLE (Per-Layer N-gram Embedding)
    int32_t  ple_layer       = -1;   // 1 for Qwen4-35B-A3B
    uint32_t ple_ngram_size  = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_n_heads     = 16;   // (ngram_size - 1) * heads_per_ngram
    uint32_t ple_head_dim    = 128;
    uint32_t ple_conv_kernel = 4;
    uint32_t ple_eos_token   = 248044;
    uint32_t ple_img_token   = 248056;
    uint64_t ple_num_rows    = 0;
    DType    ple_dtype       = DType::IQ4_NL;
    uint64_t ple_file_offset = 0;    // byte offset inside ple_gguf_path
    std::string ple_gguf_path;       // direct read from original GGUF, zero copy!

    std::array<uint64_t, 4>  ple_multipliers{};
    std::array<uint32_t, 32> ple_head_offsets{};
    std::array<uint32_t, 32> ple_head_vocab_sizes{};

    // Per-layer flags (up to 64 layers including MTP)
    std::array<uint8_t, 64> is_recurrent{};
    std::array<uint8_t, 64> compress_ratio{};

    // Default sampling & special tokens
    int32_t eos_token_id     = 248046;
    int32_t pad_token_id     = 248044;
    float   default_temp     = 1.0f;
    float   default_top_p    = 0.95f;
    int32_t default_top_k    = 20;
};

struct PackedTensorDesc {
    std::string name;
    DType       dtype;
    uint32_t    ndim;
    uint64_t    dims[4]; // GGUF order: dims[0]=in_features (fastest), dims[1]=out_features
    uint64_t    offset;  // byte offset in dense.q4e / tok_embd.q4e / mtp.q4e
    uint64_t    nbytes;
};

// Descriptor for one expert blob inside experts.q4e (or mtp_experts.q4e).
// Layout of one expert blob (all sub-arrays 128-byte aligned!):
//   [0] gu_qs:   (2 * n_ff_exp) rows interleaved [g0, u0, g1, u1, ...] x (n_embd/256 * 128) bytes
//   [1] gu_meta: (2 * n_ff_exp) rows interleaved [g0, u0, g1, u1, ...] x (n_embd/256 * meta_sz_gu) bytes
//   [2] d_qs:    n_embd rows x (n_ff_exp/256 * 128) bytes
//   [3] d_meta:  n_embd rows x (n_ff_exp/256 * meta_sz_d) bytes
struct ExpertLayerLayout {
    DType    gu_dtype;
    DType    d_dtype;
    uint64_t layer_offset;    // byte offset of expert 0 of this layer in experts.q4e
    uint64_t expert_stride;   // aligned total bytes per single expert
    uint64_t gu_qs_off;
    uint64_t gu_meta_off;
    uint64_t d_qs_off;
    uint64_t d_meta_off;
};

struct PackIndex {
    ModelConfig cfg;
    std::string pack_dir;
    std::vector<PackedTensorDesc> dense_tensors;
    std::unordered_map<std::string, size_t> dense_map;
    PackedTensorDesc tok_embd_desc;

    std::vector<ExpertLayerLayout> expert_layers; // size == cfg.n_layers
    // Optional MTP (blk.40)
    std::vector<PackedTensorDesc> mtp_dense_tensors;
    std::unordered_map<std::string, size_t> mtp_dense_map;
    ExpertLayerLayout mtp_expert_layer{};

    const PackedTensorDesc& dense(const std::string& name) const;
    const PackedTensorDesc& mtp_dense(const std::string& name) const;
};

// Offline lossless GGUF -> .q4e packer
void pack_gguf_to_q4e(const std::string& gguf_path, const std::string& out_dir, int n_threads = 8);

ExpertLayerLayout compute_expert_layout(DType gu_dt, DType d_dt, uint32_t n_embd, uint32_t n_ff_exp);

// Fast loader of pack index (< 5 ms)
PackIndex load_pack_index(const std::string& pack_dir);

} // namespace q4e
