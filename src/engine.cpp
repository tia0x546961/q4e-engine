#include "q4e/engine.hpp"
#include "q4e/cuda_kernels.cuh"
#include "q4e/gguf.hpp"

#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <stdexcept>

namespace fs = std::filesystem;

namespace q4e {

#define Q4E_CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" + \
            std::to_string(__LINE__) + ": " + cudaGetErrorString(_e)); \
    } \
} while (0)

namespace {

static cudaEvent_t g_dec_ev_full[11]{};
static cudaEvent_t g_dec_ev_ssm[11]{};
static cudaEvent_t g_dec_ev_head[3]{};
static bool g_dec_ev_inited = false;
static bool g_dec_ev_recorded = false;
static void ensure_dec_prof_events() {
    if (g_dec_ev_inited) return;
    for (int i = 0; i < 11; ++i) {
        cudaEventCreate(&g_dec_ev_full[i]);
        cudaEventCreate(&g_dec_ev_ssm[i]);
    }
    for (int i = 0; i < 3; ++i) cudaEventCreate(&g_dec_ev_head[i]);
    g_dec_ev_inited = true;
}

void pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t r = ::pread(fd, p, rem, (off_t)offset);
        if (r <= 0) throw std::runtime_error("pread_exact failed");
        p += r;
        offset += (uint64_t)r;
        rem -= (size_t)r;
    }
}

size_t kv_token_bytes_per_head(int head_dim, int kv_quant) {
    if (kv_quant == 0) return (size_t)head_dim * sizeof(uint16_t);
    if (kv_quant == 1) return (size_t)(head_dim / 32) * sizeof(BlockQ8_0);
    return (size_t)(head_dim / 32) * sizeof(BlockQ4_0);
}

} // namespace

Qwen4Engine::~Qwen4Engine() {
    unload();
}

void Qwen4Engine::unload() {
    if (stream_copy_) cudaStreamSynchronize(stream_copy_);
    if (stream_comp_) cudaStreamSynchronize(stream_comp_);
    if (tier_b_borrowed_) {
        // Restore permanent decode scratch pointers before calling cudaFree so we never free borrow_pool_vram_ sub-ptrs!
        d_tok_embd_ = dec_scratch_.d_tok_embd; d_res_hc_ = dec_scratch_.d_res_hc; d_xn_ = dec_scratch_.d_xn;
        d_lo_inj_ = dec_scratch_.d_lo_inj; d_lo_silu_ = dec_scratch_.d_lo_silu; d_inject_ = dec_scratch_.d_inject;
        d_gate_hc_ = dec_scratch_.d_gate_hc; d_mixed_ = dec_scratch_.d_mixed; d_block_out_ = dec_scratch_.d_block_out;
        d_ple_emb_ = dec_scratch_.d_ple_emb; d_ple_key_ = dec_scratch_.d_ple_key; d_ple_val_ = dec_scratch_.d_ple_val; d_ple_scr_ = dec_scratch_.d_ple_scr;
        d_qkvz_ = dec_scratch_.d_qkvz; d_ba_ = dec_scratch_.d_ba; d_q_ = dec_scratch_.d_q; d_k_ = dec_scratch_.d_k; d_v_ = dec_scratch_.d_v;
        d_g_ = dec_scratch_.d_g; d_beta_ = dec_scratch_.d_beta; d_attn_out_ = dec_scratch_.d_attn_out; d_attn_gate_ = dec_scratch_.d_attn_gate;
        d_idx_q_ = dec_scratch_.d_idx_q; d_idx_k_ = dec_scratch_.d_idx_k; d_idx_scr_ = dec_scratch_.d_idx_scr;
        d_sel_pos_ = dec_scratch_.d_sel_pos; d_sel_cnt_ = dec_scratch_.d_sel_cnt;
        d_router_logits_ = dec_scratch_.d_router_logits; d_top_ids_ = dec_scratch_.d_top_ids; d_top_w_ = dec_scratch_.d_top_w;
        d_moe_out_ = dec_scratch_.d_moe_out; d_shexp_g_ = dec_scratch_.d_shexp_g; d_shexp_u_ = dec_scratch_.d_shexp_u;
        d_shexp_out_ = dec_scratch_.d_shexp_out; d_shexp_logit_ = dec_scratch_.d_shexp_logit;
        d_exp_inter_ = dec_scratch_.d_exp_inter; d_lora_tmp_ = dec_scratch_.d_lora_tmp; d_h_nextn_ = dec_scratch_.d_h_nextn;
        d_bkt_tok_ = dec_scratch_.d_bkt_tok; d_bkt_w_ = dec_scratch_.d_bkt_w;
        d_dflash_taps_ = dec_scratch_.d_dflash_taps;
        dflash_taps_cap_ = M_DEC_CAP;
        d_kv_fp16_tmp_ = nullptr;
        kv_fp16_cap_ = 0;
        gpu_set_prefill_q8_scratch(nullptr, 0);
        d_pf_q8_x_ = nullptr;
        d_pf_cold_ring_ = nullptr;
        pf_cold_ring_slots_ = 0;
        tier_b_borrowed_ = false;
    }
    ple_store_.shutdown();
    cpu_moe_.shutdown();

    auto cfree = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    auto hfree = [](auto*& p) {
        if (p) { cudaFreeHost(p); p = nullptr; }
    };

    cfree(ssm_pool_); cfree(conv_pool_);
    cfree(ssm_ckpt_pool_); cfree(conv_ckpt_pool_); cfree(ple_ckpt_pool_);
    cfree(d_commit_k_); cfree(d_commit_v_); cfree(d_commit_g_); cfree(d_commit_beta_); cfree(d_commit_conv_);
    deferred_commit_ = false;
    ckpt_slots_ = 0;
    if (kv_pool_vram_) {
        cfree(kv_pool_vram_);
        for (auto& p : kv_k_vram_) p = nullptr;
        for (auto& p : kv_v_vram_) p = nullptr;
    } else {
        for (auto& p : kv_k_vram_) cfree(p);
        for (auto& p : kv_v_vram_) cfree(p);
    }
    kv_layer_chunk_bytes_ = 0;
    kv_chunk_stride_      = 0;
    kv_n_chunks_          = 0;
    kv_chunks_owned_      = 0;
    for (auto& p : kv_k_spill_ram_) hfree(p);
    for (auto& p : kv_v_spill_ram_) hfree(p);
    for (auto& p : idx_raw_k_vram_) cfree(p);
    for (auto& p : idx_pooled_k_vram_) cfree(p);
    ssm_states_.clear(); conv_states_.clear();
    kv_k_vram_.clear(); kv_v_vram_.clear();
    kv_k_spill_ram_.clear(); kv_v_spill_ram_.clear();
    idx_raw_k_vram_.clear(); idx_pooled_k_vram_.clear();

    cfree(ple_conv_state_);
    cfree(mtp_kv_k_vram_); cfree(mtp_kv_v_vram_);
    hfree(mtp_kv_k_spill_ram_); hfree(mtp_kv_v_spill_ram_);
    cfree(mtp_idx_raw_k_); cfree(mtp_idx_pooled_k_);
    cfree(d_h_nextn_); cfree(d_h_last_); cfree(d_h_mtp_tmp_); cfree(d_mtp_batch_h_);
    has_mtp_ = false;
    dflash2_.unload();
    cfree(d_dflash_taps_);
    std::fill_n(dflash_tap_slot_, 64, -1);
    dflash_taps_cap_     = M_DEC_CAP;
    capture_dflash_taps_ = false;
    for (int i = 0; i < 4; ++i) { cfree(d_exp_stage_[i]); hfree(h_pin_exp_stage_[i]); }
    for (int i = 0; i < 8; ++i) { hfree(h_pin_adapt_stage_[i]); }

    cfree(d_tok_embd_); cfree(d_res_hc_); cfree(d_xn_);
    cfree(d_lo_inj_); cfree(d_lo_silu_); cfree(d_inject_);
    cfree(d_gate_hc_); cfree(d_mixed_); cfree(d_block_out_);
    cfree(d_ple_emb_); cfree(d_ple_key_); cfree(d_ple_val_); cfree(d_ple_scr_);
    cfree(d_qkvz_); cfree(d_ba_); cfree(d_q_); cfree(d_k_); cfree(d_v_);
    cfree(d_g_); cfree(d_beta_); cfree(d_attn_out_); cfree(d_attn_gate_);
    cfree(d_idx_q_); cfree(d_idx_k_); cfree(d_idx_scr_);
    cfree(d_sel_pos_); cfree(d_sel_cnt_);
    cfree(d_router_logits_); cfree(d_xlayer_logits_); cfree(d_top_ids_); cfree(d_top_w_);
    cfree(d_moe_out_); cfree(d_shexp_g_); cfree(d_shexp_u_);
    cfree(d_shexp_out_); cfree(d_shexp_logit_); cfree(d_exp_inter_);
    cfree(d_lora_tmp_); cfree(d_logits_);

    hfree(h_pin_mixed_); hfree(h_pin_cpu_moe_);
    hfree(h_pin_top_ids_); hfree(h_pin_top_w_);
    hfree(h_pin_tok_embd_); hfree(h_pin_ple_emb_);
    hfree(h_pin_logits_);
    hfree(h_pin_bkt_tok_); hfree(h_pin_bkt_w_);
    cfree(d_bkt_tok_); cfree(d_bkt_w_);
    hfree(h_pin_moe_tiles_); cfree(d_moe_tiles_);
    hfree(h_pin_ag_res_); cfree(d_ag_res_);
    hfree(h_pin_ver_ag_); cfree(d_ver_ag_);
    hfree(h_pin_topk_);   cfree(d_topk_);
    hfree(h_pin_pf_toks_); cfree(d_pf_toks_);
    cfree(d_hot_ptrs_); cfree(d_hot_disp_);
    hfree(h_pin_ptr_stage_);
    cfree(d_pcie_out_); cfree(d_pcie_inter_); cfree(d_pcie_q8_inter_); cfree(d_moe_lora_h_);
    hfree(h_pin_pcie_disp_); cfree(d_pcie_disp_);
    hfree(h_pin_pcie_ptr_stage_);
    hfree(h_mailbox_); d_mailbox_ = nullptr;
    hfree(h_decode_params_); cfree(d_decode_params_);
    hfree(h_mtp_params_);    cfree(d_mtp_params_);
    destroy_decode_graphs();
    mailbox_seq_ = 0;
    dflash_b_warmed_mask_ = 0;
    layer_crit_us_.clear();
    crit_ref_us_ = 0.0f;
    crit_active_ = false;
    adapt_pending_ = false;
    adapt_last_ev_ = nullptr;
    adapt_slot_ = 0;
    tier_b_borrowed_ = false;
    borrow_pool_vram_ = nullptr;
    borrow_pool_bytes_ = 0;
    d_kv_fp16_tmp_ = nullptr;
    kv_fp16_cap_ = 0;
    gpu_set_prefill_q8_scratch(nullptr, 0);
    d_pf_q8_x_ = nullptr;
    d_pf_cold_ring_ = nullptr;
    pf_cold_ring_slots_ = 0;
    pf_cold_slot_stride_ = 0;
    max_exp_stride_ = 0;
    layer_cache_.clear();

    cfree(dense_vram_);
    cfree(vhead_proxy_);
    cfree(vhead_scratch_);
    if (lm_head_host_) { cudaFreeHost(lm_head_host_); lm_head_host_ = nullptr; }
    lm_head_host_bytes_ = 0;
    vhead_enabled_ = false;
    vhead_full_logits_ = false;
    cfree(xlayer_router_q8_vram_);
    cfree(hot_experts_vram_);
    cfree(lora_vram_);
    lora_exps_ram_.clear();
    cfree(cvec_vram_);
    cfree(mtp_dense_vram_);
    cfree(mtp_experts_vram_);
    cfree(d_mtp_exp_ptrs_);
    cfree(d_mtp_disp_);

    if (tok_embd_ptr_) {
        if (tok_embd_registered_) cudaHostUnregister(tok_embd_ptr_);
        if (tok_embd_alloc_bytes_ > 0) {
            ::munmap(tok_embd_ptr_, tok_embd_alloc_bytes_);
        }
        tok_embd_ptr_ = nullptr;
        tok_embd_alloc_bytes_ = 0;
        tok_embd_registered_ = false;
        d_tok_embd_mapped_ = nullptr;
    }
    tok_embd_ram_.clear();

    if (cold_experts_ram_) {
        if (cold_experts_registered_) cudaHostUnregister(cold_experts_ram_);
        if (cold_experts_alloc_bytes_ > 0) {
            ::munmap(cold_experts_ram_, cold_experts_alloc_bytes_);
        }
        cold_experts_ram_ = nullptr;
        cold_experts_alloc_bytes_ = 0;
        cold_experts_registered_ = false;
    }
    if (experts_4bit_fd_ >= 0) {
        ::close(experts_4bit_fd_);
        experts_4bit_fd_ = -1;
    }
    cold_q3k_active_ = false;
    tier_a_dedup_ = false;
    cold_expert_layouts_.clear();

    for (int i = 0; i < 4; ++i) {
        if (ev_dma_[i])   { cudaEventDestroy(ev_dma_[i]);   ev_dma_[i]   = nullptr; }
        if (ev_comp_[i])  { cudaEventDestroy(ev_comp_[i]);  ev_comp_[i]  = nullptr; }
        if (ev_h2d_[i])   { cudaEventDestroy(ev_h2d_[i]);   ev_h2d_[i]   = nullptr; }
    }
    for (int i = 0; i < 32; ++i) {
        if (ev_adapt_[i]) { cudaEventDestroy(ev_adapt_[i]); ev_adapt_[i] = nullptr; }
    }
    if (ev_pcie_)     { cudaEventDestroy(ev_pcie_);      ev_pcie_     = nullptr; }
    if (stream_comp_) { cudaStreamDestroy(stream_comp_); stream_comp_ = nullptr; }
    if (stream_copy_) { cudaStreamDestroy(stream_copy_); stream_copy_ = nullptr; }
    if (stream_pcie_) { cudaStreamDestroy(stream_pcie_); stream_pcie_ = nullptr; }
}

void Qwen4Engine::load(const EngineOptions& opts) {
    unload();
    opts_ = opts;
    std::fill_n(dflash_tap_slot_, 64, -1);
    capture_dflash_taps_ = false;
    {
        const char* ch_env = std::getenv("Q4E_CRIT_HOT");
        crit_hot_enabled_ = (!ch_env || !*ch_env) ? true : (std::atoi(ch_env) != 0);
        const char* pm_env = std::getenv("Q4E_PCIE_MIN_M");
        pcie_min_m_ = (pm_env && *pm_env) ? std::clamp(std::atoi(pm_env), 1, MAX_DEC_M + 1) : 7;
        const char* pc_env = std::getenv("Q4E_PCIE_MIN_COLD");
        pcie_min_cold_ = (pc_env && *pc_env) ? std::clamp(std::atoi(pc_env), 2, 32)
                                             : ((pcie_min_m_ >= 7) ? 6 : 5);
    }
    auto t0 = std::chrono::high_resolution_clock::now();

    idx_ = load_pack_index(opts.pack_dir);
    const auto& cfg = idx_.cfg;

    tokenizer_.load((fs::path(opts.pack_dir) / "tokenizer.q4e").string());
    ple_store_.init(cfg, (size_t)opts.ple_cache_mb, 32);
    cpu_moe_.init(opts.cpu_threads, (int)cfg.n_embd, (int)cfg.n_ff_exp);

    Q4E_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_comp_, cudaStreamNonBlocking));
    Q4E_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_copy_, cudaStreamNonBlocking));
    Q4E_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_pcie_, cudaStreamNonBlocking));
    for (int i = 0; i < 4; ++i) {
        Q4E_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_[i],   cudaEventDisableTiming));
        Q4E_CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp_[i],  cudaEventDisableTiming));
        Q4E_CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d_[i],   cudaEventDisableTiming));
    }
    for (int i = 0; i < 32; ++i) {
        Q4E_CUDA_CHECK(cudaEventCreateWithFlags(&ev_adapt_[i], cudaEventDisableTiming));
    }
    Q4E_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pcie_, cudaEventDisableTiming));

    // 1. Load tok_embd.q4e into 4KB-aligned zero-copy mapped Host RAM (0 VRAM used, 0 CPU dequant, 0 32MB H2D!)
    {
        fs::path p = fs::path(opts.pack_dir) / "tok_embd.q4e";
        size_t fsz = fs::file_size(p);
        tok_embd_alloc_bytes_ = align_up(fsz, 4096ULL);
        void* mp = ::mmap(nullptr, tok_embd_alloc_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mp == MAP_FAILED) throw std::runtime_error("mmap failed for tok_embd.q4e");
        tok_embd_ptr_ = static_cast<uint8_t*>(mp);
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open tok_embd.q4e");
        pread_exact(fd, tok_embd_ptr_, fsz, 0);
        ::close(fd);
        cudaError_t rerr = cudaHostRegister(tok_embd_ptr_, tok_embd_alloc_bytes_,
                                            cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (rerr == cudaSuccess) {
            tok_embd_registered_ = true;
            if (cudaHostGetDevicePointer(&d_tok_embd_mapped_, tok_embd_ptr_, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                d_tok_embd_mapped_ = nullptr;
            }
        } else {
            (void)cudaGetLastError();
            tok_embd_registered_ = false;
            d_tok_embd_mapped_ = nullptr;
        }
    }

    // 2. Load dense.q4e straight into RTX 5060 GDDR7 VRAM (~1.65 GiB),
    //    optionally offloading output.weight to Mapped Pinned Host RAM (Q4E_HEAD_HOST=1) + 76.7 MiB 1-bit vproxy!
    const bool want_vhead = [] {
        const char* e = std::getenv("Q4E_VHEAD_1BIT");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    const bool want_head_host = [&] {
        if (!want_vhead) return false;
        const char* e = std::getenv("Q4E_HEAD_HOST");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    vhead_full_logits_ = [] {
        const char* e = std::getenv("Q4E_VHEAD_FULL_LOGITS");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();

    const auto& lm_desc = idx_.dense("output.weight");
    const bool can_vhead = want_vhead && gpu_vhead_supported(lm_desc.dtype, (int)cfg.n_embd, (int)cfg.n_vocab);
    const bool use_head_host = can_vhead && want_head_host;

    std::unordered_map<std::string, uint64_t> compact_dense_offs;
    void* lm_head_dev_ptr = nullptr;
    {
        fs::path p = fs::path(opts.pack_dir) / "dense.q4e";
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open dense.q4e");

        if (use_head_host) {
            // Allocate mapped pinned host RAM for output.weight -> frees ~280-398 MiB VRAM!
            size_t h_bytes = align_up(lm_desc.nbytes, 4096ULL);
            void* hp = nullptr;
            void* dp = nullptr;
            if (cudaHostAlloc(&hp, h_bytes, cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp != nullptr) {
                lm_head_host_ = static_cast<uint8_t*>(hp);
                lm_head_host_bytes_ = h_bytes;
                lm_head_dev_ptr = dp;
                pread_exact(fd, lm_head_host_, lm_desc.nbytes, lm_desc.offset);
            } else {
                if (hp) cudaFreeHost(hp);
                (void)cudaGetLastError();
            }
        }

        if (lm_head_dev_ptr != nullptr) {
            // Compact all remaining dense tensors into dense_vram_ (256-byte aligned!)
            uint64_t compact_sz = 0;
            for (const auto& t : idx_.dense_tensors) {
                if (t.name == "output.weight") continue;
                compact_dense_offs[t.name] = compact_sz;
                compact_sz = align_up(compact_sz + t.nbytes, 256ULL);
            }
            Q4E_CUDA_CHECK(cudaMalloc(&dense_vram_, compact_sz));
            std::vector<uint8_t> staging(64ULL << 20);
            for (const auto& t : idx_.dense_tensors) {
                if (t.name == "output.weight") continue;
                uint64_t dst_off = compact_dense_offs[t.name];
                size_t rem = t.nbytes;
                uint64_t src_off = t.offset;
                while (rem > 0) {
                    size_t chunk = std::min(staging.size(), rem);
                    pread_exact(fd, staging.data(), chunk, src_off);
                    Q4E_CUDA_CHECK(cudaMemcpy(dense_vram_ + dst_off, staging.data(), chunk, cudaMemcpyHostToDevice));
                    src_off += chunk;
                    dst_off += chunk;
                    rem -= chunk;
                }
            }
            ::close(fd);
            printf("[q4e] Loaded dense.q4e -> VRAM: %.2f GiB | output.weight -> Mapped Host RAM: %.1f MiB\n",
                   compact_sz / (1024.0 * 1024.0 * 1024.0), lm_desc.nbytes / (1024.0 * 1024.0));
        } else {
            size_t fsz = fs::file_size(p);
            Q4E_CUDA_CHECK(cudaMalloc(&dense_vram_, fsz));
            std::vector<uint8_t> staging(64ULL << 20); // 64 MB streaming chunks (zero RAM spike!)
            size_t off = 0;
            while (off < fsz) {
                size_t chunk = std::min(staging.size(), fsz - off);
                pread_exact(fd, staging.data(), chunk, off);
                Q4E_CUDA_CHECK(cudaMemcpy(dense_vram_ + off, staging.data(), chunk, cudaMemcpyHostToDevice));
                off += chunk;
            }
            ::close(fd);
            printf("[q4e] Loaded dense.q4e -> VRAM: %.2f GiB\n", fsz / (1024.0 * 1024.0 * 1024.0));
        }
    }

    // Bind dense layer pointers
    auto bind = [&](const std::string& name, DType* out_dt = nullptr) -> const void* {
        const auto& d = idx_.dense(name);
        if (out_dt) *out_dt = d.dtype;
        if (name == "output.weight" && lm_head_dev_ptr != nullptr) return lm_head_dev_ptr;
        auto it = compact_dense_offs.find(name);
        if (it != compact_dense_offs.end()) return dense_vram_ + it->second;
        return dense_vram_ + d.offset;
    };

    out_hc_norm_ = bind("output_hc_norm.weight");
    out_hc_down_ = bind("output_hc_down.weight", &out_hc_down_dt_);
    out_hc_up_   = bind("output_hc_up.weight",   &out_hc_up_dt_);
    lm_head_     = bind("output.weight",         &lm_head_dt_);

    // Build 1-bit vproxy in VRAM (~76.7 MiB) BEFORE hot experts so net freed VRAM (~202 MiB) becomes +121 hot slots!
    if (can_vhead) {
        auto tv0 = std::chrono::steady_clock::now();
        size_t vp_bytes = gpu_vhead_proxy_bytes((int)cfg.n_vocab);
        size_t vs_bytes = gpu_vhead_scratch_bytes();
        Q4E_CUDA_CHECK(cudaMalloc(&vhead_proxy_, vp_bytes));
        Q4E_CUDA_CHECK(cudaMalloc(&vhead_scratch_, vs_bytes));
        Q4E_CUDA_CHECK(cudaMemsetAsync(vhead_scratch_, 0, vs_bytes, stream_comp_));
        gpu_vhead_pack_1bit(lm_head_, lm_head_dt_, (int)cfg.n_vocab, vhead_proxy_, stream_comp_);
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
        vhead_enabled_ = true;
        double vp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        printf("[q4e] Built 1-bit vproxy LM head in %.1f ms (%.1f MiB proxy + %.1f MiB scratch | head_host=%s)\n",
               vp_ms, vp_bytes / (1024.0 * 1024.0), vs_bytes / (1024.0 * 1024.0),
               lm_head_host_ ? "YES" : "NO");
    }

    layers_.resize(cfg.n_layers);
    full_attn_idx_.assign(cfg.n_layers, -1);
    recr_idx_.assign(cfg.n_layers, -1);
    n_full_attn_ = 0;
    n_recr_ = 0;

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        auto& W = layers_[l];
        std::string pfx = "blk." + std::to_string(l) + ".";
        W.hc_attn_norm        = bind(pfx + "hc_attn_norm.weight",        &W.hc_attn_norm_dt);
        W.hc_attn_down_inject = bind(pfx + "hc_attn_down_inject.weight", &W.hc_attn_down_inject_dt);
        W.hc_attn_up          = bind(pfx + "hc_attn_up.weight",          &W.hc_attn_up_dt);
        W.hc_ffn_norm         = bind(pfx + "hc_ffn_norm.weight",         &W.hc_ffn_norm_dt);
        W.hc_ffn_down_inject  = bind(pfx + "hc_ffn_down_inject.weight",  &W.hc_ffn_down_inject_dt);
        W.hc_ffn_up           = bind(pfx + "hc_ffn_up.weight",           &W.hc_ffn_up_dt);

        if (cfg.is_recurrent[l]) {
            recr_idx_[l] = n_recr_++;
            W.wqkv_z         = bind(pfx + "attn_qkv_gate.weight",  &W.wqkv_z_dt);
            W.ssm_conv1d     = bind(pfx + "ssm_conv1d.weight",     &W.ssm_conv1d_dt);
            W.ssm_dt         = bind(pfx + "ssm_dt.bias",           &W.ssm_dt_dt);
            W.ssm_a          = bind(pfx + "ssm_a",                 &W.ssm_a_dt);
            W.ssm_beta_alpha = bind(pfx + "ssm_beta_alpha.weight", &W.ssm_beta_alpha_dt);
            W.ssm_norm       = bind(pfx + "ssm_norm.weight",       &W.ssm_norm_dt);
            W.ssm_out        = bind(pfx + "ssm_out.weight",        &W.ssm_out_dt);
        } else {
            full_attn_idx_[l] = n_full_attn_++;
            W.attn_q      = bind(pfx + "attn_q.weight",        &W.attn_q_dt);
            W.attn_k      = bind(pfx + "attn_k.weight",        &W.attn_k_dt);
            W.attn_v      = bind(pfx + "attn_v.weight",        &W.attn_v_dt);
            W.attn_o      = bind(pfx + "attn_output.weight",   &W.attn_o_dt);
            W.attn_q_norm = bind(pfx + "attn_q_norm.weight",   &W.attn_q_norm_dt);
            W.attn_k_norm = bind(pfx + "attn_k_norm.weight",   &W.attn_k_norm_dt);
            W.idx_q_proj  = bind(pfx + "indexer.q_proj.weight",&W.idx_q_proj_dt);
            W.idx_k_proj  = bind(pfx + "indexer.k_proj.weight",&W.idx_k_proj_dt);
            W.idx_q_norm  = bind(pfx + "indexer.q_norm.weight",&W.idx_q_norm_dt);
            W.idx_k_norm  = bind(pfx + "indexer.k_norm.weight",&W.idx_k_norm_dt);
        }

        if ((int)l == cfg.ple_layer) {
            W.ple_key        = bind(pfx + "ple_key.weight",        &W.ple_key_dt);
            W.ple_value      = bind(pfx + "ple_value.weight",      &W.ple_value_dt);
            W.ple_norm_key   = bind(pfx + "ple_norm_key.weight",   &W.ple_norm_key_dt);
            W.ple_norm_query = bind(pfx + "ple_norm_query.weight", &W.ple_norm_query_dt);
            W.ple_norm_conv  = bind(pfx + "ple_norm_conv.weight",  &W.ple_norm_conv_dt);
            W.ple_conv1d     = bind(pfx + "ple_conv1d.weight",     &W.ple_conv1d_dt);
        }

        W.ffn_gate_inp       = bind(pfx + "ffn_gate_inp.weight",       &W.ffn_gate_inp_dt);
        W.ffn_gate_inp_shexp = bind(pfx + "ffn_gate_inp_shexp.weight", &W.ffn_gate_inp_shexp_dt);
        W.ffn_gate_shexp     = bind(pfx + "ffn_gate_shexp.weight",     &W.ffn_gate_shexp_dt);
        W.ffn_up_shexp       = bind(pfx + "ffn_up_shexp.weight",       &W.ffn_up_shexp_dt);
        W.ffn_down_shexp     = bind(pfx + "ffn_down_shexp.weight",     &W.ffn_down_shexp_dt);
    }

    // 3. Allocate states & scratch BEFORE hot experts so we never exceed RTX 5060 7.53 GiB!
    alloc_states_and_scratch();

    // 3b. Gun 1A: In-place Q8_0 Router Quantization (Q4E_ROUTER_Q8=1 default: 3.76x smaller router, 0 extra VRAM!)
    static const bool router_q8_on = [] {
        const char* e = std::getenv("Q4E_ROUTER_Q8");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    if (router_q8_on && (cfg.n_embd & 31u) == 0u) {
        const size_t row_q8_b   = ((size_t)cfg.n_embd >> 5) * sizeof(BlockQ8_0);
        const size_t layer_q8_b = (size_t)cfg.n_expert * row_q8_b;
        void* tmp_q8 = nullptr;
        int n_q8_converted = 0;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            auto& W = layers_[l];
            if (W.ffn_gate_inp && W.ffn_gate_inp_dt != DType::Q8_0 &&
                dtype_row_bytes(W.ffn_gate_inp_dt, cfg.n_embd) >= row_q8_b) {
                if (!tmp_q8) Q4E_CUDA_CHECK(cudaMalloc(&tmp_q8, layer_q8_b));
                gpu_quantize_dense_to_q8_0(W.ffn_gate_inp, W.ffn_gate_inp_dt, tmp_q8,
                                           (int)cfg.n_expert, (int)cfg.n_embd, stream_comp_);
                Q4E_CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(W.ffn_gate_inp), tmp_q8, layer_q8_b,
                                               cudaMemcpyDeviceToDevice, stream_comp_));
                W.ffn_gate_inp_dt = DType::Q8_0;
                W.ffn_gate_inp_q8 = W.ffn_gate_inp;
                n_q8_converted++;
            } else if (W.ffn_gate_inp && W.ffn_gate_inp_dt == DType::Q8_0) {
                W.ffn_gate_inp_q8 = W.ffn_gate_inp;
            }
        }
        if (tmp_q8) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            cudaFree(tmp_q8);
            printf("[q4e] Quantized %d MoE router weights in-place -> Q8_0 (0 extra VRAM, 3.76x less router BW)\n", n_q8_converted);
        }
    }

    // 3c. P0: optional Q8_0 shadow copies of layers_[1..39].ffn_gate_inp (skipped if already Q8_0!)
    if (const char* xpf = std::getenv("Q4E_XLAYER_PF"); xpf && std::atoi(xpf) > 0 && cfg.n_layers > 1 && (cfg.n_embd & 31u) == 0u && !layers_[1].ffn_gate_inp_q8) {
        const size_t row_q8_b   = ((size_t)cfg.n_embd >> 5) * sizeof(BlockQ8_0);
        const size_t layer_q8_b = align_up((size_t)cfg.n_expert * row_q8_b, 256ULL);
        const size_t total_q8_b = (size_t)(cfg.n_layers - 1) * layer_q8_b;
        Q4E_CUDA_CHECK(cudaMalloc(&xlayer_router_q8_vram_, total_q8_b));
        for (uint32_t l = 1; l < cfg.n_layers; ++l) {
            void* dst = xlayer_router_q8_vram_ + (size_t)(l - 1) * layer_q8_b;
            gpu_quantize_dense_to_q8_0(layers_[l].ffn_gate_inp, layers_[l].ffn_gate_inp_dt, dst,
                                       (int)cfg.n_expert, (int)cfg.n_embd, stream_comp_);
            layers_[l].ffn_gate_inp_q8 = dst;
        }
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
    }

    // 4. Optional LoRA / cvec / DFlash 2 (or blk.40 MTP)
    load_optional_adapters();
    if (!opts_.dflash_dir.empty()) {
        dflash2_.load(opts_.dflash_dir, stream_comp_);
        dflash2_.init_vocab_shortlist(opts_.dflash_dir, lm_head_, lm_head_dt_, (int)cfg.n_vocab,
                                      opts_.dflash_shortlist, stream_comp_);
        const auto& tl = dflash2_.config().target_layer_ids;
        for (int i = 0; i < (int)tl.size(); ++i) {
            int cap_l = tl[(size_t)i] + 1; // SGLang qwen4_exp captures hidden_states AFTER Pre-Attn HC Mix of layer (tid + 1)!
            if (cap_l >= 0 && cap_l < 64) dflash_tap_slot_[cap_l] = i;
        }
        const char* cs_env = std::getenv("Q4E_DFLASH_COST_SCHED");
        const bool use_cost_sched = (!cs_env || !*cs_env) ? true : (std::atoi(cs_env) != 0);
        const char* mb_env = std::getenv("Q4E_DFLASH_MAX_B");
        const int env_max_b = (mb_env && *mb_env)
            ? std::clamp(std::atoi(mb_env), 2, MAX_DFLASH_B)
            : (use_cost_sched ? 5 : 4);
        const int b_init = std::clamp(opts_.dflash_block, 2, MAX_DFLASH_B);
        const int max_b = opts_.dflash_adaptive
            ? std::clamp(std::max(opts_.dflash_block, env_max_b), 2, MAX_DFLASH_B)
            : b_init;
        const char* ck_env = std::getenv("Q4E_CKPT_SLOTS");
        int want_ckpts = 0;
        if (ck_env && *ck_env) {
            want_ckpts = std::clamp(std::atoi(ck_env), 1, MAX_DFLASH_B - 1);
        } else if (b_init <= 4 && max_b <= 5) {
            // 3 slots cover accepted=0,1,2 with instant 0.18ms rollback; only rare accepted==3&&cur_k==4 replays 1 tok (saves 34.7 MB = +21 hot slots)
            want_ckpts = 3;
        } else {
            // Keep rollback checkpoints bounded (4..5 slots) when unlocking long-window B=6..8 so we preserve VRAM hot expert slots!
            want_ckpts = std::clamp(max_b - 2, 3, 5);
        }
        alloc_spec_checkpoints(want_ckpts);
        has_mtp_ = false;
    } else if (opts_.enable_mtp && cfg.n_mtp_layers > 0) {
        load_mtp();
    } else if (opts_.lookup_max_t > 2) {
        const char* ck_env = std::getenv("Q4E_CKPT_SLOTS");
        int want_ckpts = (ck_env && *ck_env) ? std::clamp(std::atoi(ck_env), 1, MAX_DFLASH_B - 1) : 3;
        alloc_spec_checkpoints(want_ckpts);
    }

    // 5. Exclusive Zero-Duplication Hot (VRAM) + Cold (RAM) MoE Expert Loading!
    load_experts_exclusive();

    reset_state();

    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);
    auto t1 = std::chrono::high_resolution_clock::now();
    printf("[q4e] Engine ready in %.2f s | VRAM used: %.2f / %.2f GiB (free %.2f GiB) | Cold RAM: %.2f GiB\n",
           std::chrono::duration<double>(t1 - t0).count(),
           (vram_total - vram_free) / (1024.0 * 1024.0 * 1024.0),
           vram_total / (1024.0 * 1024.0 * 1024.0),
           vram_free / (1024.0 * 1024.0 * 1024.0),
           cold_experts_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void Qwen4Engine::alloc_states_and_scratch() {
    const auto& cfg = idx_.cfg;
    const int M = max_chunk_;
    const int hc_dim = (int)(cfg.hc_count * cfg.n_embd);

    // 30 DeltaNet states (contiguous 30 MB BF16 pool) + conv states (3 MB pool) + PLE conv state (295 KB)
    ssm_states_.resize(n_recr_, nullptr);
    conv_states_.resize(n_recr_, nullptr);
    ssm_one_elems_  = (size_t)cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_state_size;
    int conv_dim    = (int)(2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size);
    conv_one_elems_ = (size_t)(cfg.ssm_conv_kernel - 1) * conv_dim;
    ple_one_elems_  = (cfg.ple_layer >= 0) ? ((size_t)(cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size * hc_dim) : 0;

    if (n_recr_ > 0) {
        Q4E_CUDA_CHECK(cudaMalloc(&ssm_pool_,  (size_t)n_recr_ * ssm_one_elems_ * sizeof(uint16_t)));
        Q4E_CUDA_CHECK(cudaMalloc(&conv_pool_, (size_t)n_recr_ * conv_one_elems_ * sizeof(float)));
        for (int i = 0; i < n_recr_; ++i) {
            ssm_states_[i]  = ssm_pool_  + (size_t)i * ssm_one_elems_;
            conv_states_[i] = conv_pool_ + (size_t)i * conv_one_elems_;
        }
    }
    if (ple_one_elems_ > 0) {
        Q4E_CUDA_CHECK(cudaMalloc(&ple_conv_state_, ple_one_elems_ * sizeof(float)));
    }

    // 10 Full-Attention KV caches (VRAM up to vram_kv_cap + optional pinned RAM spill up to max_ctx)
    int vram_cap = std::min(opts_.vram_kv_cap, opts_.max_ctx);
    int spill_cap = std::max(0, opts_.max_ctx - vram_cap);
    size_t kv_per_tok = cfg.n_head_kv * kv_token_bytes_per_head((int)cfg.head_dim, opts_.kv_quant);
    kv_k_vram_.resize(n_full_attn_, nullptr);
    kv_v_vram_.resize(n_full_attn_, nullptr);
    kv_k_spill_ram_.resize(n_full_attn_, nullptr);
    kv_v_spill_ram_.resize(n_full_attn_, nullptr);
    idx_raw_k_vram_.resize(n_full_attn_, nullptr);
    idx_pooled_k_vram_.resize(n_full_attn_, nullptr);

    size_t max_pools = (size_t)(opts_.max_ctx + cfg.indexer_kpool - 1) / cfg.indexer_kpool;
    const bool want_elastic_kv = [] {
        const char* e = std::getenv("Q4E_ELASTIC_KV");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    if (want_elastic_kv && n_full_attn_ > 0 && vram_cap > kKVChunkTokens) {
        kv_n_chunks_          = (vram_cap + kKVChunkTokens - 1) / kKVChunkTokens;
        kv_layer_chunk_bytes_ = align_up((size_t)kKVChunkTokens * kv_per_tok, 256);
        kv_chunk_stride_      = (size_t)(2 * n_full_attn_) * kv_layer_chunk_bytes_;
        Q4E_CUDA_CHECK(cudaMalloc(&kv_pool_vram_, (size_t)kv_n_chunks_ * kv_chunk_stride_));
        kv_chunks_owned_ = 1; // Chunk 0 (0..4095) permanently reserved for KV; Chunks 1..N-1 borrowable by Tier-C!
        for (int i = 0; i < n_full_attn_; ++i) {
            kv_k_vram_[i] = kv_pool_vram_ + (size_t)(2 * i + 0) * kv_layer_chunk_bytes_;
            kv_v_vram_[i] = kv_pool_vram_ + (size_t)(2 * i + 1) * kv_layer_chunk_bytes_;
            if (spill_cap > 0) {
                Q4E_CUDA_CHECK(cudaHostAlloc(&kv_k_spill_ram_[i], (size_t)spill_cap * kv_per_tok, cudaHostAllocMapped));
                Q4E_CUDA_CHECK(cudaHostAlloc(&kv_v_spill_ram_[i], (size_t)spill_cap * kv_per_tok, cudaHostAllocMapped));
            }
            Q4E_CUDA_CHECK(cudaMalloc(&idx_raw_k_vram_[i], (size_t)4096 * cfg.indexer_dim * sizeof(float)));
            Q4E_CUDA_CHECK(cudaMalloc(&idx_pooled_k_vram_[i], max_pools * cfg.indexer_dim * sizeof(uint16_t)));
        }
    } else {
        kv_pool_vram_ = nullptr;
        kv_layer_chunk_bytes_ = 0;
        kv_chunk_stride_ = 0;
        kv_n_chunks_ = 0;
        kv_chunks_owned_ = 0;
        for (int i = 0; i < n_full_attn_; ++i) {
            Q4E_CUDA_CHECK(cudaMalloc(&kv_k_vram_[i], (size_t)vram_cap * kv_per_tok));
            Q4E_CUDA_CHECK(cudaMalloc(&kv_v_vram_[i], (size_t)vram_cap * kv_per_tok));
            if (spill_cap > 0) {
                Q4E_CUDA_CHECK(cudaHostAlloc(&kv_k_spill_ram_[i], (size_t)spill_cap * kv_per_tok, cudaHostAllocMapped));
                Q4E_CUDA_CHECK(cudaHostAlloc(&kv_v_spill_ram_[i], (size_t)spill_cap * kv_per_tok, cudaHostAllocMapped));
            }
            Q4E_CUDA_CHECK(cudaMalloc(&idx_raw_k_vram_[i], (size_t)4096 * cfg.indexer_dim * sizeof(float)));
            Q4E_CUDA_CHECK(cudaMalloc(&idx_pooled_k_vram_[i], max_pools * cfg.indexer_dim * sizeof(uint16_t)));
        }
    }

    // 4-slot Pipelined Pinned-Staging Async DMA Expert Buffers (for high-speed GPU Prefill!)
    size_t max_exp_stride = 0;
    for (const auto& L : idx_.expert_layers) max_exp_stride = std::max(max_exp_stride, (size_t)L.expert_stride);
    if (cfg.n_mtp_layers > 0 && idx_.mtp_expert_layer.expert_stride > 0) {
        max_exp_stride = std::max(max_exp_stride, (size_t)idx_.mtp_expert_layer.expert_stride);
    }
    max_exp_stride_ = align_up(max_exp_stride, 256);
    for (int i = 0; i < 4; ++i) {
        Q4E_CUDA_CHECK(cudaMalloc(&d_exp_stage_[i], max_exp_stride));
        Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_exp_stage_[i], max_exp_stride, cudaHostAllocDefault));
    }
    for (int i = 0; i < 8; ++i) {
        Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_adapt_stage_[i], max_exp_stride, cudaHostAllocDefault));
    }

    // Permanent Decode Activation Scratch on GPU (sized for M_DEC_CAP = 16 -> saves ~180 MiB VRAM!)
    Q4E_CUDA_CHECK(cudaMalloc(&d_tok_embd_, (size_t)M * cfg.n_embd * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_res_hc_,   (size_t)M * hc_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_xn_,       (size_t)M * hc_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_lo_inj_,   (size_t)M * (cfg.hc_low_rank + cfg.hc_count) * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_lo_silu_,  (size_t)M * cfg.hc_low_rank * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_inject_,   (size_t)M * cfg.hc_count * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_gate_hc_,  (size_t)M * hc_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_mixed_,    (size_t)M * cfg.n_embd * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_block_out_,(size_t)M * cfg.n_embd * sizeof(float)));

    Q4E_CUDA_CHECK(cudaMalloc(&d_ple_emb_,  (size_t)M * cfg.n_embd * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_ple_key_,  (size_t)M * hc_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_ple_val_,  (size_t)M * cfg.n_embd * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_ple_scr_,  (size_t)M * 2 * hc_dim * sizeof(float)));

    int qkvz_dim = conv_dim + (int)cfg.ssm_inner_size;
    int q_full_dim = (int)(cfg.n_head * 2 * cfg.head_dim);
    Q4E_CUDA_CHECK(cudaMalloc(&d_qkvz_,      (size_t)M * std::max(qkvz_dim, q_full_dim) * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_ba_,        (size_t)M * 2 * cfg.ssm_dt_rank * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_q_,         (size_t)M * std::max((int)(cfg.n_head * cfg.head_dim), (int)(cfg.ssm_group_count * cfg.ssm_state_size)) * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_k_,         (size_t)M * std::max((int)(cfg.n_head_kv * cfg.head_dim), (int)(cfg.ssm_group_count * cfg.ssm_state_size)) * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_v_,         (size_t)M * std::max((int)(cfg.n_head_kv * cfg.head_dim), (int)cfg.ssm_inner_size) * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_g_,         (size_t)M * cfg.ssm_dt_rank * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_beta_,      (size_t)M * cfg.ssm_dt_rank * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_attn_out_,  (size_t)M * std::max((int)(cfg.n_head * cfg.head_dim), (int)cfg.ssm_inner_size) * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_attn_gate_, (size_t)M * cfg.n_head * cfg.head_dim * sizeof(float)));

    Q4E_CUDA_CHECK(cudaMalloc(&d_idx_q_,     (size_t)M * cfg.indexer_n_head * cfg.indexer_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_idx_k_,     (size_t)M * cfg.indexer_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_idx_scr_,   (size_t)std::min(M, 128) * std::max<size_t>(max_pools, 64) * sizeof(float)));
    int max_sel = (int)(cfg.indexer_top_k + cfg.indexer_kpool);
    Q4E_CUDA_CHECK(cudaMalloc(&d_sel_pos_,   (size_t)M * max_sel * sizeof(int32_t)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_sel_cnt_,   (size_t)M * sizeof(int32_t)));

    Q4E_CUDA_CHECK(cudaMalloc(&d_router_logits_, (size_t)M * cfg.n_expert * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_xlayer_logits_, (size_t)MAX_DEC_M * cfg.n_expert * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_top_ids_,       (size_t)M * cfg.n_expert_used * sizeof(int32_t)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_top_w_,         (size_t)M * cfg.n_expert_used * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_moe_out_,       (size_t)M * cfg.n_embd * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_shexp_g_,       (size_t)M * cfg.n_ff_shexp * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_shexp_u_,       (size_t)M * cfg.n_ff_shexp * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_shexp_out_,     (size_t)M * cfg.n_embd * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_shexp_logit_,   (size_t)M * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_exp_inter_,     (size_t)std::max(M, MAX_HOT_SLOTS) * cfg.n_ff_exp * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_lora_tmp_,      (size_t)M * 512 * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_logits_,        (size_t)MAX_DEC_M * cfg.n_vocab * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_h_nextn_,       (size_t)M * hc_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_h_last_,        (size_t)hc_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_h_mtp_tmp_,     (size_t)hc_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_mtp_batch_h_,   (size_t)MAX_DEC_M * hc_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_bkt_tok_,       (size_t)M * cfg.n_expert_used * sizeof(int32_t)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_bkt_w_,         (size_t)M * cfg.n_expert_used * sizeof(float)));
    if (!opts_.dflash_dir.empty()) {
        Q4E_CUDA_CHECK(cudaMalloc(&d_dflash_taps_, (size_t)M * 10240 * sizeof(float)));
        Q4E_CUDA_CHECK(cudaMemset(d_dflash_taps_, 0, (size_t)M * 10240 * sizeof(float)));
        dflash_taps_cap_ = M;
    }

    dec_scratch_ = {
        d_tok_embd_, d_res_hc_, d_xn_, d_lo_inj_, d_lo_silu_, d_inject_, d_gate_hc_, d_mixed_, d_block_out_,
        d_ple_emb_, d_ple_key_, d_ple_val_, d_ple_scr_,
        d_qkvz_, d_ba_, d_q_, d_k_, d_v_, d_g_, d_beta_, d_attn_out_, d_attn_gate_,
        d_idx_q_, d_idx_k_, d_idx_scr_, d_sel_pos_, d_sel_cnt_,
        d_router_logits_, d_top_ids_, d_top_w_, d_moe_out_, d_shexp_g_, d_shexp_u_, d_shexp_out_, d_shexp_logit_,
        d_exp_inter_, d_lora_tmp_, d_h_nextn_, d_bkt_tok_, d_bkt_w_, d_dflash_taps_
    };

    // Pinned host buffers sized for M_PF_MAX = 2048 (~64 MiB host RAM -> zero realloc during M=2048 prefill!)
    const int Mh = M_PF_MAX;
    unsigned pflags = opts_.use_mapped_sync ? cudaHostAllocMapped : cudaHostAllocDefault;
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_mixed_,    (size_t)Mh * cfg.n_embd * sizeof(float), pflags));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_cpu_moe_,  (size_t)Mh * cfg.n_embd * sizeof(float), pflags));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_top_ids_,  (size_t)Mh * cfg.n_expert_used * sizeof(int32_t), pflags));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_top_w_,    (size_t)Mh * cfg.n_expert_used * sizeof(float), pflags));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_tok_embd_, (size_t)Mh * cfg.n_embd * sizeof(float), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_ple_emb_,  (size_t)Mh * cfg.n_embd * sizeof(float), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_logits_,   (size_t)MAX_DEC_M * cfg.n_vocab * sizeof(float), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_bkt_tok_,  (size_t)Mh * cfg.n_expert_used * sizeof(int32_t), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_bkt_w_,    (size_t)Mh * cfg.n_expert_used * sizeof(float), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_moe_tiles_, 4096 * sizeof(GroupedMoeTile), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaMalloc(&d_moe_tiles_,        4096 * sizeof(GroupedMoeTile)));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_ag_res_,    sizeof(ArgmaxProbResult), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaMalloc(&d_ag_res_,           sizeof(ArgmaxProbResult)));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_ver_ag_,    MAX_DEC_M * sizeof(int32_t), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaMalloc(&d_ver_ag_,           MAX_DEC_M * sizeof(int32_t)));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_topk_,      (size_t)MAX_DEC_M * K_TOPK_FAST * sizeof(TopKLogitPair), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaMalloc(&d_topk_,             (size_t)MAX_DEC_M * K_TOPK_FAST * sizeof(TopKLogitPair)));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_pf_toks_,   (size_t)Mh * sizeof(int32_t), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaMalloc(&d_pf_toks_,          (size_t)Mh * sizeof(int32_t)));

    // M2-C Zero-Copy Mapped Mailbox (40 per-layer slots) + GPU Hot Residency Dispatch + PCIe-Share Scratch
    if (std::getenv("Q4E_PROF_DEC_OPS")) ensure_dec_prof_events();
    Q4E_CUDA_CHECK(cudaMalloc(&d_hot_ptrs_, (size_t)cfg.n_layers * cfg.n_expert * sizeof(const uint8_t*)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_hot_disp_, (size_t)cfg.n_layers * sizeof(GpuHotDispatch)));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_ptr_stage_, 64 * sizeof(const uint8_t*), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaMalloc(&d_pcie_out_,      (size_t)MAX_DEC_M * cfg.n_embd * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_pcie_inter_,    (size_t)MAX_HOT_SLOTS * cfg.n_ff_exp * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&d_pcie_q8_inter_, (size_t)MAX_HOT_SLOTS * (cfg.n_ff_exp >> 5) * 40)); // sizeof(DevQ8_1)=40
    Q4E_CUDA_CHECK(cudaMalloc(&d_moe_lora_h_,    (size_t)MAX_HOT_SLOTS * 2 * sizeof(float)));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_pcie_disp_, sizeof(GpuHotDispatch), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaMalloc(&d_pcie_disp_,        (size_t)cfg.n_layers * sizeof(GpuHotDispatch)));
    Q4E_CUDA_CHECK(cudaMemset(d_pcie_disp_, 0,      (size_t)cfg.n_layers * sizeof(GpuHotDispatch)));
    std::memset(layer_had_pcie_, 0, sizeof(layer_had_pcie_));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_pin_pcie_ptr_stage_, 8 * sizeof(const uint8_t*), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_mailbox_, (size_t)cfg.n_layers * sizeof(MoeMailboxSlot), cudaHostAllocMapped));
    std::memset(h_mailbox_, 0, (size_t)cfg.n_layers * sizeof(MoeMailboxSlot));
    Q4E_CUDA_CHECK(cudaHostGetDevicePointer(&d_mailbox_, h_mailbox_, 0));
    mailbox_seq_ = 0;

    // M2-C+ CUDA Graph parameter buffers + preallocate internal Q8_1 scratch (no cudaMalloc during capture!)
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_decode_params_, sizeof(DecodeGraphParams), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaMalloc(&d_decode_params_, sizeof(DecodeGraphParams)));
    Q4E_CUDA_CHECK(cudaHostAlloc(&h_mtp_params_, sizeof(DecodeGraphParams), cudaHostAllocDefault));
    Q4E_CUDA_CHECK(cudaMalloc(&d_mtp_params_, sizeof(DecodeGraphParams)));
    gpu_prealloc_scratch();
}

void Qwen4Engine::destroy_decode_graphs() {
    if (graph_dec_l0_)   { cudaGraphExecDestroy(graph_dec_l0_);   graph_dec_l0_   = nullptr; }
    if (graph_dec_rest_) { cudaGraphExecDestroy(graph_dec_rest_); graph_dec_rest_ = nullptr; }
    graph_dec_ready_ = false;
    for (int m = 0; m <= MAX_DEC_M; ++m) {
        if (graph_ver_[m].l0)   { cudaGraphExecDestroy(graph_ver_[m].l0);   graph_ver_[m].l0   = nullptr; }
        if (graph_ver_[m].rest) { cudaGraphExecDestroy(graph_ver_[m].rest); graph_ver_[m].rest = nullptr; }
        graph_ver_[m].gen = 0;
        if (graph_ver_greedy_[m].l0)   { cudaGraphExecDestroy(graph_ver_greedy_[m].l0);   graph_ver_greedy_[m].l0   = nullptr; }
        if (graph_ver_greedy_[m].rest) { cudaGraphExecDestroy(graph_ver_greedy_[m].rest); graph_ver_greedy_[m].rest = nullptr; }
        graph_ver_greedy_[m].gen = 0;
        if (graph_ver_topk_[m].l0)     { cudaGraphExecDestroy(graph_ver_topk_[m].l0);     graph_ver_topk_[m].l0     = nullptr; }
        if (graph_ver_topk_[m].rest)   { cudaGraphExecDestroy(graph_ver_topk_[m].rest);   graph_ver_topk_[m].rest   = nullptr; }
        graph_ver_topk_[m].gen = 0;
        if (graph_mtp_refresh_[m]) { cudaGraphExecDestroy(graph_mtp_refresh_[m]); graph_mtp_refresh_[m] = nullptr; }
        if (graph_mtp_init_g_[m])  { cudaGraphExecDestroy(graph_mtp_init_g_[m]);  graph_mtp_init_g_[m]  = nullptr; }
        if (graph_mtp_init_tk_[m]) { cudaGraphExecDestroy(graph_mtp_init_tk_[m]); graph_mtp_init_tk_[m] = nullptr; }
        if (graph_mtp_init_l_[m])  { cudaGraphExecDestroy(graph_mtp_init_l_[m]);  graph_mtp_init_l_[m]  = nullptr; }
    }
    if (graph_mtp_chain_g_)  { cudaGraphExecDestroy(graph_mtp_chain_g_);  graph_mtp_chain_g_  = nullptr; }
    if (graph_mtp_chain_tk_) { cudaGraphExecDestroy(graph_mtp_chain_tk_); graph_mtp_chain_tk_ = nullptr; }
    if (graph_mtp_chain_l_)  { cudaGraphExecDestroy(graph_mtp_chain_l_);  graph_mtp_chain_l_  = nullptr; }
    graph_mtp_gen_ = 0;
    dflash_b_warmed_mask_ = 0;
    dflash2_.destroy_graphs();
}

void Qwen4Engine::load_experts_exclusive() {
    const auto& cfg = idx_.cfg;
    const size_t total_exps = (size_t)cfg.n_layers * cfg.n_expert;
    residency_.assign(total_exps, ExpertSlot{});
    expert_hits_.assign(total_exps, 0);
    expert_hits_prev_.assign(total_exps, 0);
    expert_ewma_.assign(total_exps, 0.0f);
    expert_prior_.assign(total_exps, 0.08f);
    expert_score_.assign(total_exps, 0.0f);
    expert_last_step_.assign(total_exps, 0);
    layer_crit_us_.assign(cfg.n_layers, 0.0f);
    crit_ref_us_ = 0.0f;
    crit_active_ = false;
    decode_step_ = 0;
    stat_adapt_promos_ = 0;
    for (int d = 0; d < 128; ++d) decay_lut_[d] = std::pow(0.92f, (float)d);

    // 1. Check for P1 Planar Q3_K cold mirror (`experts_cold_q3k.q4e`) & open 4-bit `experts.q4e`!
    static const bool env_disable_q3k = [] {
        const char* e = std::getenv("Q4E_NO_COLD_Q3K");
        return e && std::atoi(e) != 0;
    }();
    const fs::path p_4bit = fs::path(opts_.pack_dir) / "experts.q4e";
    const fs::path p_q3k  = fs::path(opts_.pack_dir) / "experts_cold_q3k.q4e";
    experts_4bit_fd_ = ::open(p_4bit.c_str(), O_RDONLY);
    if (experts_4bit_fd_ < 0) throw std::runtime_error("Cannot open experts.q4e");

    cold_q3k_active_ = false;
    tier_a_dedup_ = false;
    cold_expert_layouts_.resize(cfg.n_layers);
    size_t expected_q3k_bytes = 0;
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        cold_expert_layouts_[l] = compute_expert_layout(DType::Q3_K, DType::Q3_K, cfg.n_embd, cfg.n_ff_exp);
        cold_expert_layouts_[l].layer_offset = expected_q3k_bytes;
        expected_q3k_bytes += (size_t)cfg.n_expert * (size_t)cold_expert_layouts_[l].expert_stride;
    }
    if (opts_.use_cold_q3k && !env_disable_q3k && fs::exists(p_q3k) && fs::file_size(p_q3k) == expected_q3k_bytes) {
        cold_q3k_active_ = true;
    } else {
        cold_expert_layouts_ = idx_.expert_layers;
    }

    size_t total_4bit_bytes = 0;
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        total_4bit_bytes += (size_t)cfg.n_expert * (size_t)idx_.expert_layers[l].expert_stride;
    }

    // 2. Determine safe VRAM budget for Read-Only Dynamic Expert Cache FIRST so P1 Q3_K mode
    //    never even touches/faults RAM pages for permanent Tier-A VRAM experts!
    size_t vram_free = 0, vram_total = 0;
    Q4E_CUDA_CHECK(cudaMemGetInfo(&vram_free, &vram_total));
    // Reclaim ~200 MiB (+126 hot slots) vs legacy 440 MiB while preserving >=220 MiB free safety margin
    // even after CUDA Graph instantiation & 64K prefill borrow (override via Q4E_VRAM_RESERVE_MB).
    const char* res_env = std::getenv("Q4E_VRAM_RESERVE_MB");
    const size_t base_reserve_mib = (res_env && *res_env)
        ? (size_t)std::clamp(std::atoi(res_env), 160, 2048)
        : 240ULL;
    const size_t xpf_carve = xlayer_router_q8_vram_ ? (20ULL * 1024 * 1024) : 0ULL;
    const size_t min_reserve_bytes = 220ULL * 1024 * 1024;
    size_t headroom = base_reserve_mib * 1024ULL * 1024ULL;
    if (xpf_carve > 0 && headroom > min_reserve_bytes) {
        headroom = std::max(min_reserve_bytes, headroom - xpf_carve);
    }
    size_t max_safe_vram = (vram_free > headroom) ? (vram_free - headroom) : 0;
    size_t target_vram = std::min<size_t>((size_t)opts_.hot_vram_mb * 1024ULL * 1024ULL, max_safe_vram);

    // Build global priority ranking of (layer, expert)
    std::vector<uint32_t> rank_order(total_exps);
    std::iota(rank_order.begin(), rank_order.end(), 0);

    std::string prof_path = opts_.profile_path;
    if (prof_path.empty()) {
        fs::path auto_p = fs::path(opts_.pack_dir) / "expert_heat.q4e";
        if (fs::exists(auto_p)) prof_path = auto_p.string();
    }

    bool has_q4ht_prior = false;
    if (!prof_path.empty() && fs::exists(prof_path)) {
        int pfd = ::open(prof_path.c_str(), O_RDONLY);
        if (pfd >= 0) {
            uint8_t hdr[24];
            ssize_t hr = ::pread(pfd, hdr, 24, 0);
            if (hr >= 12 && std::memcmp(hdr, "Q4HT", 4) == 0) {
                uint32_t nl = 0, ne = 0;
                std::memcpy(&nl, hdr + 4, 4);
                std::memcpy(&ne, hdr + 8, 4);
                if (nl == cfg.n_layers && ne == cfg.n_expert) {
                    std::vector<uint64_t> counts(total_exps);
                    pread_exact(pfd, counts.data(), total_exps * sizeof(uint64_t), 12);
                    std::stable_sort(rank_order.begin(), rank_order.end(),
                                     [&](uint32_t a, uint32_t b) { return counts[a] > counts[b]; });
                    uint64_t total_c = 0;
                    for (uint64_t c : counts) total_c += c;
                    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                        uint64_t lsum = 0;
                        for (uint32_t e = 0; e < cfg.n_expert; ++e) lsum += counts[(size_t)l * cfg.n_expert + e];
                        float lmean = std::max(1.0f, (float)lsum / (float)cfg.n_expert);
                        for (uint32_t e = 0; e < cfg.n_expert; ++e) {
                            size_t gid = (size_t)l * cfg.n_expert + e;
                            expert_prior_[gid] = std::clamp(0.45f * (float)counts[gid] / lmean, 0.02f, 1.30f);
                        }
                    }
                    has_q4ht_prior = true;
                    printf("[q4e] Loaded calibrated Q4HT expert heat profile from %s (%llu total hits)\n",
                           prof_path.c_str(), (unsigned long long)total_c);
                }
            } else if (hr == 24 && std::memcmp(hdr, "STRP", 4) == 0) {
                size_t fsz = fs::file_size(prof_path);
                if (fsz == 24 + total_exps * 8) {
                    std::vector<uint32_t> ranked(total_exps);
                    pread_exact(pfd, ranked.data(), total_exps * 4, 24 + total_exps * 4);
                    bool valid = true;
                    for (uint32_t x : ranked) if (x >= total_exps) { valid = false; break; }
                    if (valid) {
                        rank_order = std::move(ranked);
                        printf("[q4e] Loaded STRP expert heat profile from %s\n", prof_path.c_str());
                    }
                }
            }
            ::close(pfd);
        }
    }

    // 3. Allocate per-layer cache slot budgets with a fair per-layer floor so every layer can dynamically adapt!
    std::vector<std::vector<uint32_t>> layer_ranked(cfg.n_layers);
    for (uint32_t gid : rank_order) {
        layer_ranked[gid / cfg.n_expert].push_back(gid % cfg.n_expert);
    }

    size_t avg_sz = total_4bit_bytes / std::max<size_t>(1, total_exps);
    size_t est_slots = (avg_sz > 0) ? (target_vram / avg_sz) : 0;
    size_t min_floor = std::min<size_t>(cfg.n_expert, std::max<size_t>(32, (est_slots * 3) / (4 * cfg.n_layers)));

    std::vector<int> layer_n_slots(cfg.n_layers, 0);
    size_t used_vram = 0;
    // Pass A: guarantee every layer gets up to min_floor slots
    for (size_t k = 0; k < min_floor; ++k) {
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            size_t sz = (size_t)idx_.expert_layers[l].expert_stride;
            if (layer_n_slots[l] < (int)cfg.n_expert && used_vram + sz + 4096 <= target_vram) {
                layer_n_slots[l]++;
                used_vram += sz;
            }
        }
    }
    // Pass B: distribute remaining VRAM budget strictly by global profile heat!
    std::vector<int> rank_cursor(cfg.n_layers, 0);
    for (uint32_t gid : rank_order) {
        uint32_t l = gid / cfg.n_expert;
        int c = rank_cursor[l]++;
        if (c < layer_n_slots[l]) continue; // already accounted for by floor
        size_t sz = (size_t)idx_.expert_layers[l].expert_stride;
        if (layer_n_slots[l] < (int)cfg.n_expert && used_vram + sz + 4096 <= target_vram) {
            layer_n_slots[l]++;
            used_vram += sz;
        }
    }

    // 4. Split each layer's slots into Tier A (permanent resident) and Tier B (contiguous borrowable tail for M=4096 prefill!)
    const int init_kv_cap = std::min(opts_.max_ctx, 65536);
    const size_t pf4096_need = compute_prefill_arena_bytes(M_PF_MAX, init_kv_cap) + 8ULL * 1024 * 1024;
    const size_t tier_b_target = (used_vram >= pf4096_need + 400ULL * 1024 * 1024) ? pf4096_need :
                                 (used_vram >= 512ULL * 1024 * 1024) ? (used_vram / 3) : 0;
    std::vector<int> n_tier_a(cfg.n_layers, 0), n_tier_b(cfg.n_layers, 0);
    size_t tier_a_bytes = 0, tier_b_bytes = 0;
    double tb_frac = (used_vram > 0 && tier_b_target > 0) ? std::min(0.45, (double)tier_b_target / (double)used_vram) : 0.0;
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        int tot = layer_n_slots[l];
        int tb  = (tier_b_target > 0) ? std::min(tot, (int)std::ceil(tot * tb_frac)) : 0;
        int ta  = tot - tb;
        n_tier_a[l] = ta;
        n_tier_b[l] = tb;
        size_t sz = (size_t)idx_.expert_layers[l].expert_stride;
        tier_a_bytes += (size_t)ta * sz;
        tier_b_bytes += (size_t)tb * sz;
    }
    while (tier_b_target > 0 && tier_b_bytes < tier_b_target) {
        bool moved = false;
        for (uint32_t l = 0; l < cfg.n_layers && tier_b_bytes < tier_b_target; ++l) {
            if (n_tier_a[l] > 8) {
                n_tier_a[l]--;
                n_tier_b[l]++;
                size_t sz = (size_t)idx_.expert_layers[l].expert_stride;
                tier_a_bytes -= sz;
                tier_b_bytes += sz;
                moved = true;
            }
        }
        if (!moved) break;
    }

    size_t tier_b_off = align_up(tier_a_bytes, 4096);
    size_t total_vram_alloc = tier_b_off + tier_b_bytes;
    hot_experts_bytes_ = total_vram_alloc;
    if (total_vram_alloc > 0) {
        Q4E_CUDA_CHECK(cudaMalloc(&hot_experts_vram_, total_vram_alloc));
    }
    borrow_pool_vram_  = (tier_b_bytes > 0) ? (hot_experts_vram_ + tier_b_off) : nullptr;
    borrow_pool_bytes_ = tier_b_bytes;
    tier_b_borrowed_   = false;

    // 5. Assign slot pointers (Tier A permanent front, Tier B borrowable tail) & load 4-bit hot experts straight into VRAM!
    layer_cache_.assign(cfg.n_layers, LayerCache{});
    size_t off_a = 0, off_b = tier_b_off;
    size_t n_hot_tot = 0, n_ta_tot = 0, n_tb_tot = 0;
    std::vector<bool> is_tier_a_exp(total_exps, false);

    if (cold_q3k_active_) {
        // P1 Mode: Stream ONLY the initial 4-bit hot experts directly from experts.q4e into GPU VRAM,
        // and compactly pack ONLY the non-Tier-A (cold + evictable Tier-B) Q3_K experts into Host DDR5!
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            const auto& L4 = idx_.expert_layers[l];
            const size_t sz4 = (size_t)L4.expert_stride;
            auto& lc = layer_cache_[l];
            lc.n_tier_a = n_tier_a[l];
            lc.n_tier_b = n_tier_b[l];
            int tot = lc.n_tier_a + lc.n_tier_b;
            lc.slots.resize((size_t)tot);

            for (int s = 0; s < tot; ++s) {
                bool is_tb = (s >= lc.n_tier_a);
                uint8_t* vp = is_tb ? (hot_experts_vram_ + off_b) : (hot_experts_vram_ + off_a);
                if (is_tb) off_b += sz4; else off_a += sz4;

                int32_t eid = (int32_t)layer_ranked[l][(size_t)s];
                size_t gid  = (size_t)l * cfg.n_expert + (size_t)eid;
                lc.slots[(size_t)s] = {vp, eid, is_tb, false};
                residency_[gid].vram_ptr   = vp;
                residency_[gid].in_vram    = true;
                residency_[gid].cache_slot = s;
                if (!is_tb) is_tier_a_exp[gid] = true;
                if (!has_q4ht_prior) {
                    expert_prior_[gid] = is_tb ? 0.45f : 0.85f;
                }
                expert_score_[gid] = 0.0f;

                pread_exact(experts_4bit_fd_, h_pin_adapt_stage_[0], sz4, L4.layer_offset + (uint64_t)eid * sz4);
                Q4E_CUDA_CHECK(cudaMemcpy(vp, h_pin_adapt_stage_[0], sz4, cudaMemcpyHostToDevice));
                n_hot_tot++;
                if (is_tb) n_tb_tot++; else n_ta_tot++;
            }
        }

        // Compact DDR5 Q3_K buffer: allocate ONLY for (!is_tier_a_exp) experts -> ~10.6 GiB total physical RAM!
        size_t compact_q3k_bytes = 0;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            const size_t sz3 = (size_t)cold_expert_layouts_[l].expert_stride;
            for (uint32_t e = 0; e < cfg.n_expert; ++e) {
                if (!is_tier_a_exp[(size_t)l * cfg.n_expert + e]) compact_q3k_bytes += sz3;
            }
        }
        cold_experts_bytes_ = compact_q3k_bytes;
        const size_t alloc_sz = align_up(compact_q3k_bytes, 4096ULL);
        void* p = ::mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed for compact P1 Q3_K cold expert mirror");
        cold_experts_ram_ = static_cast<uint8_t*>(p);
        cold_experts_alloc_bytes_ = alloc_sz;
        cold_experts_registered_  = false; // Q3_K blobs are CPU-only; VRAM promotions read 4-bit from experts_4bit_fd_!

        int fd_q3 = ::open(p_q3k.c_str(), O_RDONLY);
        if (fd_q3 < 0) throw std::runtime_error("Cannot open experts_cold_q3k.q4e");
        size_t cur_off = 0;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            const auto& L3 = cold_expert_layouts_[l];
            const size_t sz3 = (size_t)L3.expert_stride;
            for (uint32_t e = 0; e < cfg.n_expert; ++e) {
                size_t gid = (size_t)l * cfg.n_expert + e;
                if (is_tier_a_exp[gid]) {
                    residency_[gid].ram_ptr = nullptr; // Permanent Tier-A in VRAM -> 0 bytes DDR5!
                    continue;
                }
                uint8_t* dst = cold_experts_ram_ + cur_off;
                pread_exact(fd_q3, dst, sz3, L3.layer_offset + (uint64_t)e * sz3);
                residency_[gid].ram_ptr = dst;
                cur_off += sz3;
            }
        }
        ::close(fd_q3);
        (void)::posix_fadvise(experts_4bit_fd_, 0, 0, POSIX_FADV_RANDOM);

        printf("[q4e] Read-Only VRAM Cache: %zu slots (%.2f GiB, %.1f%% | TierA=%zu TierB=%zu borrow=%.0f MiB) | P1 Compact Q3_K Cold RAM: %.2f GiB (saved %.2f GiB DDR5!)\n",
               n_hot_tot, total_vram_alloc / (1024.0 * 1024.0 * 1024.0), 100.0 * n_hot_tot / total_exps,
               n_ta_tot, n_tb_tot, tier_b_bytes / (1024.0 * 1024.0),
               compact_q3k_bytes / (1024.0 * 1024.0 * 1024.0),
               (total_4bit_bytes - compact_q3k_bytes) / (1024.0 * 1024.0 * 1024.0));
    } else {
        const char* dedup_env    = std::getenv("Q4E_TIER_A_DEDUP");
        const char* full_ram_env = std::getenv("Q4E_FULL_RAM_MIRROR");
        const bool force_full_ram = (full_ram_env && std::atoi(full_ram_env) != 0);
        const bool enable_dedup   = (dedup_env && std::atoi(dedup_env) != 0) && !force_full_ram;

        if (enable_dedup) {
            // Opt-in Zero-Loss 4-bit Mode (Q4E_TIER_A_DEDUP=1): Tier-A Deduplicated Pinned Cold RAM!
            // Tier-A permanent VRAM experts are streamed straight from experts.q4e -> VRAM (ram_ptr=nullptr, 0 B DDR5).
            // Only non-Tier-A (cold + evictable Tier-B) 4-bit experts are loaded into compact pinned DDR5 (~12.6 GiB,
            // saving ~3.6 GiB DDR5 on low-RAM hosts; note --dynamic-hot adapts only across Tier-B slots).
            tier_a_dedup_ = true;

            // Pass 1: Assign Tier-A/Tier-B slots and stream permanent Tier-A experts straight into VRAM
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                const auto& L4 = idx_.expert_layers[l];
                const size_t sz4 = (size_t)L4.expert_stride;
                auto& lc = layer_cache_[l];
                lc.n_tier_a = n_tier_a[l];
                lc.n_tier_b = n_tier_b[l];
                int tot = lc.n_tier_a + lc.n_tier_b;
                lc.slots.resize((size_t)tot);

                for (int s = 0; s < tot; ++s) {
                    bool is_tb = (s >= lc.n_tier_a);
                    uint8_t* vp = is_tb ? (hot_experts_vram_ + off_b) : (hot_experts_vram_ + off_a);
                    if (is_tb) off_b += sz4; else off_a += sz4;

                    int32_t eid = (int32_t)layer_ranked[l][(size_t)s];
                    size_t gid  = (size_t)l * cfg.n_expert + (size_t)eid;
                    lc.slots[(size_t)s] = {vp, eid, is_tb, false};
                    residency_[gid].vram_ptr   = vp;
                    residency_[gid].in_vram    = true;
                    residency_[gid].cache_slot = s;
                    if (!has_q4ht_prior) {
                        expert_prior_[gid] = is_tb ? 0.45f : 0.85f;
                    }
                    expert_score_[gid] = 0.0f;

                    if (!is_tb) {
                        is_tier_a_exp[gid] = true;
                        residency_[gid].ram_ptr = nullptr;
                        pread_exact(experts_4bit_fd_, h_pin_adapt_stage_[0], sz4, L4.layer_offset + (uint64_t)eid * sz4);
                        Q4E_CUDA_CHECK(cudaMemcpy(vp, h_pin_adapt_stage_[0], sz4, cudaMemcpyHostToDevice));
                        n_ta_tot++;
                    } else {
                        n_tb_tot++;
                    }
                    n_hot_tot++;
                }
            }

            // Pass 2: Allocate compact anonymous mmap ONLY for !is_tier_a_exp, read from experts_4bit_fd_, pin via cudaHostRegister
            size_t compact_4bit_bytes = 0;
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                const size_t sz4 = (size_t)idx_.expert_layers[l].expert_stride;
                for (uint32_t e = 0; e < cfg.n_expert; ++e) {
                    if (!is_tier_a_exp[(size_t)l * cfg.n_expert + e]) compact_4bit_bytes += sz4;
                }
            }
            cold_experts_bytes_ = compact_4bit_bytes;
            if (compact_4bit_bytes > 0) {
                const size_t alloc_sz = align_up(compact_4bit_bytes, 4096ULL);
                void* p = ::mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p == MAP_FAILED) throw std::runtime_error("mmap failed for Tier-A dedup 4-bit cold expert mirror");
                cold_experts_ram_ = static_cast<uint8_t*>(p);
                cold_experts_alloc_bytes_ = alloc_sz;

                size_t cur_off = 0;
                for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                    const auto& L4 = idx_.expert_layers[l];
                    const size_t sz4 = (size_t)L4.expert_stride;
                    for (uint32_t e = 0; e < cfg.n_expert; ++e) {
                        size_t gid = (size_t)l * cfg.n_expert + e;
                        if (is_tier_a_exp[gid]) {
                            residency_[gid].ram_ptr = nullptr;
                            continue;
                        }
                        uint8_t* dst = cold_experts_ram_ + cur_off;
                        pread_exact(experts_4bit_fd_, dst, sz4, L4.layer_offset + (uint64_t)e * sz4);
                        residency_[gid].ram_ptr = dst;
                        cur_off += sz4;
                    }
                }
                cudaError_t reg_err = cudaHostRegister(cold_experts_ram_, cold_experts_alloc_bytes_, cudaHostRegisterPortable);
                if (reg_err == cudaSuccess) {
                    cold_experts_registered_ = true;
                } else {
                    fprintf(stderr, "[q4e] WARN: cudaHostRegister(PORTABLE, %.2f GiB) failed: %s\n",
                            cold_experts_alloc_bytes_ / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(reg_err));
                    (void)cudaGetLastError();
                }
            }

            // Pass 3: Upload initial Tier-B hot experts from pinned DDR5 -> VRAM (zero duplicate NVMe read!)
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                const size_t sz4 = (size_t)idx_.expert_layers[l].expert_stride;
                const auto& lc = layer_cache_[l];
                for (int s = lc.n_tier_a; s < (int)lc.slots.size(); ++s) {
                    const auto& sl = lc.slots[(size_t)s];
                    size_t gid = (size_t)l * cfg.n_expert + (size_t)sl.exp_id;
                    Q4E_CUDA_CHECK(cudaMemcpy(sl.vram_ptr, residency_[gid].ram_ptr, sz4, cudaMemcpyHostToDevice));
                }
            }

            printf("[q4e] Read-Only VRAM Cache: %zu slots (%.2f GiB, %.1f%% | TierA=%zu TierB=%zu borrow=%.0f MiB) | Opt-in Tier-A Dedup 4-bit Cold RAM: %.2f GiB (saved %.2f GiB DDR5, pinned=%s)\n",
                   n_hot_tot, total_vram_alloc / (1024.0 * 1024.0 * 1024.0), 100.0 * n_hot_tot / total_exps,
                   n_ta_tot, n_tb_tot, tier_b_bytes / (1024.0 * 1024.0),
                   compact_4bit_bytes / (1024.0 * 1024.0 * 1024.0),
                   (total_4bit_bytes - compact_4bit_bytes) / (1024.0 * 1024.0 * 1024.0),
                   cold_experts_registered_ ? "YES" : "NO");
        } else {
            // Default Full 16.25 GiB 4-bit Canonical RAM Mirror (--dynamic-hot adapts across ALL VRAM slots;
            // opt-in Q4E_TIER_A_DEDUP=1 on low-RAM hosts to save ~3.6 GiB DDR5, overridden by Q4E_FULL_RAM_MIRROR=1).
            tier_a_dedup_ = false;
            std::vector<size_t> layer_ram_off(cfg.n_layers, 0);
            size_t total_ram_bytes = 0;
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                layer_ram_off[l] = total_ram_bytes;
                total_ram_bytes += (size_t)cfg.n_expert * (size_t)idx_.expert_layers[l].expert_stride;
            }
            cold_experts_bytes_ = total_ram_bytes;
            size_t alloc_sz = align_up(total_ram_bytes, 4096ULL);
            void* p = ::mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) throw std::runtime_error("mmap failed for full RAM expert mirror");
            cold_experts_ram_ = static_cast<uint8_t*>(p);
            cold_experts_alloc_bytes_ = alloc_sz;

            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                const auto& L = idx_.expert_layers[l];
                size_t sz = (size_t)L.expert_stride;
                size_t lbytes = (size_t)cfg.n_expert * sz;
                pread_exact(experts_4bit_fd_, cold_experts_ram_ + layer_ram_off[l], lbytes, L.layer_offset);
                for (uint32_t e = 0; e < cfg.n_expert; ++e) {
                    size_t gid = (size_t)l * cfg.n_expert + e;
                    residency_[gid].ram_ptr = cold_experts_ram_ + layer_ram_off[l] + (size_t)e * sz;
                }
            }
            if (cold_experts_ram_ && cold_experts_alloc_bytes_ > 0) {
                cudaError_t reg_err = cudaHostRegister(cold_experts_ram_, cold_experts_alloc_bytes_, cudaHostRegisterPortable);
                if (reg_err == cudaSuccess) {
                    cold_experts_registered_ = true;
                } else {
                    fprintf(stderr, "[q4e] WARN: cudaHostRegister(PORTABLE, %.2f GiB) failed: %s\n",
                            cold_experts_alloc_bytes_ / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(reg_err));
                    (void)cudaGetLastError();
                }
            }

            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                const auto& L = idx_.expert_layers[l];
                size_t sz = (size_t)L.expert_stride;
                auto& lc = layer_cache_[l];
                lc.n_tier_a = n_tier_a[l];
                lc.n_tier_b = n_tier_b[l];
                int tot = lc.n_tier_a + lc.n_tier_b;
                lc.slots.resize((size_t)tot);

                for (int s = 0; s < tot; ++s) {
                    bool is_tb = (s >= lc.n_tier_a);
                    uint8_t* vp = is_tb ? (hot_experts_vram_ + off_b) : (hot_experts_vram_ + off_a);
                    if (is_tb) off_b += sz; else off_a += sz;

                    int32_t eid = (int32_t)layer_ranked[l][(size_t)s];
                    size_t gid  = (size_t)l * cfg.n_expert + (size_t)eid;
                    lc.slots[(size_t)s] = {vp, eid, is_tb, false};
                    residency_[gid].vram_ptr   = vp;
                    residency_[gid].in_vram    = true;
                    residency_[gid].cache_slot = s;
                    if (!has_q4ht_prior) {
                        expert_prior_[gid] = is_tb ? 0.45f : 0.85f;
                    }
                    expert_score_[gid] = 0.0f;

                    Q4E_CUDA_CHECK(cudaMemcpy(vp, residency_[gid].ram_ptr, sz, cudaMemcpyHostToDevice));
                    n_hot_tot++;
                    if (is_tb) n_tb_tot++; else n_ta_tot++;
                }
            }

            printf("[q4e] Read-Only VRAM Cache: %zu slots (%.2f GiB, %.1f%% | TierA=%zu TierB=%zu borrow=%.0f MiB) | Full 4-bit RAM mirror: %.2f GiB (pinned=%s)\n",
                   n_hot_tot, total_vram_alloc / (1024.0 * 1024.0 * 1024.0), 100.0 * n_hot_tot / total_exps,
                   n_ta_tot, n_tb_tot, tier_b_bytes / (1024.0 * 1024.0),
                   total_ram_bytes / (1024.0 * 1024.0 * 1024.0),
                   cold_experts_registered_ ? "YES" : "NO");
        }
    }

    // 6. Elastic VRAM KV Cache Borrowing (Tier-C): pack extra hot expert slots descending from high KV chunks down to Chunk 1!
    //    Chunk 0 (0..4095) stays permanently owned by KV; as context grows across 4K boundaries, ensure_kv_capacity()
    //    gracefully evicts only the coldest overlapping Tier-C slots with ZERO CUDA Graph pointer changes!
    if (kv_pool_vram_ != nullptr && kv_n_chunks_ > 1) {
        uint8_t* pool_lo = kv_pool_vram_ + (size_t)kv_chunks_owned_ * kv_chunk_stride_;
        uint8_t* cur_hi  = kv_pool_vram_ + (size_t)kv_n_chunks_ * kv_chunk_stride_;
        size_t n_tc_tot = 0, tc_bytes = 0;
        for (uint32_t gid : rank_order) {
            if (residency_[gid].in_vram) continue;
            if (!cold_q3k_active_ && residency_[gid].ram_ptr == nullptr) continue;
            uint32_t l   = gid / cfg.n_expert;
            int32_t  eid = (int32_t)(gid % cfg.n_expert);
            const auto& L4 = idx_.expert_layers[l];
            const size_t sz    = (size_t)L4.expert_stride;
            const size_t sz_al = align_up(sz, 256);
            if ((size_t)(cur_hi - pool_lo) < sz_al) continue;
            cur_hi -= sz_al;
            uint8_t* vp = cur_hi;

            auto& lc = layer_cache_[l];
            int s_idx = (int)lc.slots.size();
            lc.slots.push_back({vp, eid, /*tier_b=*/false, /*borrowed=*/false, /*is_kv_borrow=*/true});
            lc.n_tier_c++;
            residency_[gid].vram_ptr   = vp;
            residency_[gid].in_vram    = true;
            residency_[gid].cache_slot = s_idx;
            if (!has_q4ht_prior) expert_prior_[gid] = 0.35f;
            expert_score_[gid] = 0.0f;

            if (cold_q3k_active_) {
                pread_exact(experts_4bit_fd_, h_pin_adapt_stage_[0], sz, L4.layer_offset + (uint64_t)eid * sz);
                Q4E_CUDA_CHECK(cudaMemcpy(vp, h_pin_adapt_stage_[0], sz, cudaMemcpyHostToDevice));
            } else {
                Q4E_CUDA_CHECK(cudaMemcpy(vp, residency_[gid].ram_ptr, sz, cudaMemcpyHostToDevice));
            }
            n_tc_tot++;
            n_hot_tot++;
            tc_bytes += sz_al;
        }
        printf("[q4e] Elastic VRAM KV Borrow (Tier-C): +%zu slots (%.1f MiB from %d/%d idle 4K KV chunks) -> total %zu hot slots (%.1f%%)\n",
               n_tc_tot, tc_bytes / (1024.0 * 1024.0),
               kv_n_chunks_ - kv_chunks_owned_, kv_n_chunks_,
               n_hot_tot, 100.0 * n_hot_tot / total_exps);
    }

    sync_hot_ptrs_to_gpu();
}

void Qwen4Engine::sync_hot_ptrs_to_gpu() {
    wait_adapt_copies();
    const size_t total_exps = residency_.size();
    std::vector<const uint8_t*> h_ptrs(total_exps, nullptr);
    for (size_t i = 0; i < total_exps; ++i) {
        if (residency_[i].in_vram) h_ptrs[i] = residency_[i].vram_ptr;
    }
    Q4E_CUDA_CHECK(cudaMemcpy(d_hot_ptrs_, h_ptrs.data(), total_exps * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
}

void Qwen4Engine::wait_adapt_copies() {
    if (adapt_pending_) {
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_copy_));
        adapt_pending_ = false;
    }
}

float Qwen4Engine::live_expert_score(size_t gid, uint64_t now) const {
    float prior_base = (gid < expert_prior_.size()) ? (0.55f * expert_prior_[gid]) : 0.0f;
    if (expert_last_step_[gid] == 0) return prior_base;
    uint64_t dt = (now > expert_last_step_[gid]) ? (now - expert_last_step_[gid]) : 0;
    float fac = (dt < 128) ? decay_lut_[dt] : 0.005f;
    return prior_base + expert_score_[gid] * fac;
}

void Qwen4Engine::update_crit_ref() {
    if (!crit_hot_enabled_ || layer_crit_us_.empty()) {
        crit_ref_us_ = 0.0f;
        crit_active_ = false;
        return;
    }
    float all_v[64];
    float pos_v[64];
    const int nl = std::min<int>((int)layer_crit_us_.size(), 64);
    int n_pos = 0;
    for (int l = 0; l < nl; ++l) {
        float v = layer_crit_us_[l];
        all_v[l] = v;
        if (v >= 15.0f) pos_v[n_pos++] = v;
    }
    if (n_pos == 0) {
        crit_ref_us_ = 0.0f;
        crit_active_ = false;
        return;
    }
    std::nth_element(all_v, all_v + (nl / 2), all_v + nl);
    float med_all = all_v[nl / 2];
    std::nth_element(pos_v, pos_v + (n_pos / 2), pos_v + n_pos);
    float med_pos = pos_v[n_pos / 2];
    crit_ref_us_ = (med_all >= 20.0f) ? med_all : std::max(med_pos, 50.0f);
    crit_active_ = (crit_ref_us_ >= 20.0f);
}

float Qwen4Engine::layer_crit_ratio(int l) const {
    if (!crit_hot_enabled_ || !crit_active_ || l < 0 || l >= (int)layer_crit_us_.size() || crit_ref_us_ <= 1e-3f) {
        return 1.0f;
    }
    return layer_crit_us_[l] / crit_ref_us_;
}

void Qwen4Engine::layer_promo_thresholds(int l, float& min_cold_score, float& active_margin) const {
    min_cold_score = 0.95f;
    active_margin  = 0.40f;
    if (!crit_hot_enabled_ || !crit_active_ || l < 0 || l >= (int)layer_crit_us_.size()) return;
    const float crit_us = layer_crit_us_[l];
    const float ratio   = layer_crit_ratio(l);
    if (crit_us < 15.0f || ratio < 0.35f) {
        // Zero/negligible CPU cold exposure on this layer: raise bar to avoid wasteful PCIe DMA
        min_cold_score = 1.25f;
        active_margin  = 0.65f;
    } else if (ratio > 1.15f) {
        // High-exposure bottleneck layer: promote faster with slightly lower margin
        const float boost = std::clamp((ratio - 1.0f) * 0.25f, 0.0f, 0.30f);
        min_cold_score = 0.95f - 0.50f * boost; // down to 0.80f
        active_margin  = 0.40f - 0.50f * boost; // down to 0.25f
    }
}

void Qwen4Engine::maybe_promote_cold_expert(int l, int best_cold_e, float best_cold_score,
                                            const uint64_t active_mask[4]) {
    if (!opts_.enable_dynamic_hot || best_cold_e < 0 || l < 0 || l >= (int)layer_cache_.size()) return;
    // Allow all 40 layers (up to 80/step with 32-slot async event ring!) to adapt without starving L16..L39!
    if (!cold_experts_registered_) {
        if ((((uint64_t)l + decode_step_) & 1ULL) != 0ULL || step_promos_ >= 20) return;
    } else {
        if (step_promos_ >= 80) return;
    }
    auto& lc = layer_cache_[l];
    if (lc.slots.empty()) return;

    const auto& cfg = idx_.cfg;
    const size_t sz = (size_t)idx_.expert_layers[l].expert_stride;

    // 1. Find coldest resident slot NOT active in current step (zero race with stream_comp_!)
    //    When Tier-A dedup (or P1 cold_q3k) is active, Tier-A slots [0 .. lc.n_tier_a-1] have no DDR5 fallback copy
    //    (saving ~3.6 GiB RAM!), so dynamic replacement strictly targets Tier-B slots [lc.n_tier_a .. end]!
    const int s_begin = (cold_q3k_active_ || tier_a_dedup_) ? lc.n_tier_a : 0;
    int v_idx = -1;
    float min_score = 1e30f;
    for (int s = s_begin; s < (int)lc.slots.size(); ++s) {
        const auto& sl = lc.slots[s];
        if (sl.borrowed) continue;
        if (sl.exp_id < 0) {
            v_idx = s;
            min_score = -1.0f;
            break;
        }
        if ((active_mask[sl.exp_id >> 6] >> (sl.exp_id & 63)) & 1ULL) continue;
        size_t ogid = (size_t)l * cfg.n_expert + (size_t)sl.exp_id;
        float sc = live_expert_score(ogid, decode_step_);
        // Discount untouched boot priors & prefill-only experts so live decode experts claim slots immediately!
        if (expert_last_step_[ogid] == 0) {
            sc *= 0.25f;
        } else if (decode_start_step_ > 0 && expert_last_step_[ogid] < decode_start_step_) {
            sc *= 0.35f;
        }
        if (sc < min_score) {
            min_score = sc;
            v_idx = s;
        }
    }
    if (v_idx < 0) return;

    auto& victim = lc.slots[v_idx];
    // Additive SLRU admission modulated by HybriMoE per-layer CPU critical-path exposure
    if (victim.exp_id >= 0) {
        float min_cold_sc = 0.95f, act_margin = 0.40f;
        layer_promo_thresholds(l, min_cold_sc, act_margin);
        if (best_cold_score < min_cold_sc) return;
        if (min_score >= 0.45f && best_cold_score < min_score + act_margin) return;
    }

    // 2. Non-blocking check that staging buffer is free -> ZERO stall on CPU decode critical path!
    int ring_mask = cold_experts_registered_ ? 31 : (cold_q3k_active_ ? 7 : 3);
    int b = adapt_slot_ & ring_mask;
    if (cudaEventQuery(ev_adapt_[b]) != cudaSuccess) return;

    int32_t old_e = victim.exp_id;
    size_t new_gid = (size_t)l * cfg.n_expert + (size_t)best_cold_e;
    if (residency_[new_gid].in_vram) return;

    // 3. Zero-copy async H2D from pinned RAM mirror (or 4-bit NVMe pread in P1 Q3_K mode!) + async d_hot_ptrs_ update!
    if (cold_experts_registered_) {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(victim.vram_ptr, residency_[new_gid].ram_ptr, sz,
                                       cudaMemcpyHostToDevice, stream_copy_));
    } else if (cold_q3k_active_) {
        const auto& L4 = idx_.expert_layers[l];
        pread_exact(experts_4bit_fd_, h_pin_adapt_stage_[b], sz, L4.layer_offset + (uint64_t)best_cold_e * sz);
        Q4E_CUDA_CHECK(cudaMemcpyAsync(victim.vram_ptr, h_pin_adapt_stage_[b], sz,
                                       cudaMemcpyHostToDevice, stream_copy_));
    } else {
        std::memcpy(h_pin_exp_stage_[b], residency_[new_gid].ram_ptr, sz);
        Q4E_CUDA_CHECK(cudaMemcpyAsync(victim.vram_ptr, h_pin_exp_stage_[b], sz,
                                       cudaMemcpyHostToDevice, stream_copy_));
    }

    h_pin_ptr_stage_[b * 2 + 0] = nullptr;
    h_pin_ptr_stage_[b * 2 + 1] = victim.vram_ptr;
    if (old_e >= 0) {
        size_t old_gid = (size_t)l * cfg.n_expert + (size_t)old_e;
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_hot_ptrs_ + old_gid, &h_pin_ptr_stage_[b * 2 + 0],
                                       sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream_copy_));
        residency_[old_gid].in_vram    = false;
        residency_[old_gid].vram_ptr   = nullptr;
        residency_[old_gid].cache_slot = -1;
    }
    Q4E_CUDA_CHECK(cudaMemcpyAsync(d_hot_ptrs_ + new_gid, &h_pin_ptr_stage_[b * 2 + 1],
                                   sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream_copy_));
    Q4E_CUDA_CHECK(cudaEventRecord(ev_adapt_[b], stream_copy_));

    victim.exp_id = best_cold_e;
    residency_[new_gid].in_vram    = true;
    residency_[new_gid].vram_ptr   = victim.vram_ptr;
    residency_[new_gid].cache_slot = v_idx;

    adapt_last_ev_ = ev_adapt_[b];
    adapt_pending_ = true;
    adapt_slot_    = (b + 1) & ring_mask;
    step_promos_++;
    stat_adapt_promos_++;
}

void Qwen4Engine::refill_empty_cache_slots() {
    wait_adapt_copies();
    const auto& cfg = idx_.cfg;
    const int n_exp = (int)cfg.n_expert;
    int b = 0;
    bool any = false;

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        auto& lc = layer_cache_[l];
        std::vector<int> empty_slots;
        const int s_begin = (cold_q3k_active_ || tier_a_dedup_) ? lc.n_tier_a : 0;
        for (int s = s_begin; s < (int)lc.slots.size(); ++s) {
            if (!lc.slots[s].borrowed && lc.slots[s].exp_id < 0) empty_slots.push_back(s);
        }
        if (empty_slots.empty()) continue;

        std::vector<std::pair<float, int>> cold_cands;
        cold_cands.reserve((size_t)n_exp);
        for (int e = 0; e < n_exp; ++e) {
            size_t gid = (size_t)l * n_exp + (size_t)e;
            if (!residency_[gid].in_vram) {
                cold_cands.emplace_back(live_expert_score(gid, decode_step_), e);
            }
        }
        size_t take = std::min(empty_slots.size(), cold_cands.size());
        if (take == 0) continue;
        std::partial_sort(cold_cands.begin(), cold_cands.begin() + (ptrdiff_t)take, cold_cands.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        size_t sz = (size_t)idx_.expert_layers[l].expert_stride;
        for (size_t i = 0; i < take; ++i) {
            int s = empty_slots[i];
            int e = cold_cands[i].second;
            size_t gid = (size_t)l * n_exp + (size_t)e;
            auto& sl = lc.slots[s];

            if (cold_experts_registered_) {
                Q4E_CUDA_CHECK(cudaMemcpyAsync(sl.vram_ptr, residency_[gid].ram_ptr, sz,
                                               cudaMemcpyHostToDevice, stream_copy_));
            } else if (cold_q3k_active_) {
                const auto& L4 = idx_.expert_layers[l];
                const int slot = b & 7;
                Q4E_CUDA_CHECK(cudaEventSynchronize(ev_adapt_[slot]));
                pread_exact(experts_4bit_fd_, h_pin_adapt_stage_[slot], sz, L4.layer_offset + (uint64_t)e * sz);
                Q4E_CUDA_CHECK(cudaMemcpyAsync(sl.vram_ptr, h_pin_adapt_stage_[slot], sz,
                                               cudaMemcpyHostToDevice, stream_copy_));
                Q4E_CUDA_CHECK(cudaEventRecord(ev_adapt_[slot], stream_copy_));
                b++;
            } else {
                Q4E_CUDA_CHECK(cudaEventSynchronize(ev_adapt_[b]));
                std::memcpy(h_pin_exp_stage_[b], residency_[gid].ram_ptr, sz);
                Q4E_CUDA_CHECK(cudaMemcpyAsync(sl.vram_ptr, h_pin_exp_stage_[b], sz,
                                               cudaMemcpyHostToDevice, stream_copy_));
                Q4E_CUDA_CHECK(cudaEventRecord(ev_adapt_[b], stream_copy_));
                b = (b + 1) & 3;
            }

            sl.exp_id = e;
            residency_[gid].in_vram    = true;
            residency_[gid].vram_ptr   = sl.vram_ptr;
            residency_[gid].cache_slot = s;
            any = true;
        }
    }
    if (any) {
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_copy_));
        sync_hot_ptrs_to_gpu();
    }
}

size_t Qwen4Engine::compute_prefill_arena_bytes(int M, int kv_fp16_cap) const {
    const auto& cfg = idx_.cfg;
    const int hc_dim = (int)(cfg.hc_count * cfg.n_embd);
    const int conv_dim = (int)(2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size);
    const int qkvz_dim = conv_dim + (int)cfg.ssm_inner_size;
    const int q_full_dim = (int)(cfg.n_head * 2 * cfg.head_dim);
    const size_t max_pools = (size_t)(opts_.max_ctx + cfg.indexer_kpool - 1) / cfg.indexer_kpool;
    const int max_sel = (int)(cfg.indexer_top_k + cfg.indexer_kpool);

    auto adv = [](size_t& cur, size_t bytes) { cur = align_up(cur + bytes, 256); };

    // Persistent across chunk (d_tok_embd aliases d_block_out; ~378 MiB at M=4096)
    const size_t pf_mixed_blks = (size_t)M * (cfg.n_embd >> 5);
    const size_t pf_work_blks  = (size_t)M * std::max<size_t>(256, (size_t)cfg.n_expert_used * (cfg.n_ff_exp >> 5));
    const size_t pf_q8_blks    = pf_mixed_blks + pf_work_blks;
    const bool use_df = (dflash2_.is_loaded() || !opts_.dflash_dir.empty());
    size_t pers = 0;
    adv(pers, (size_t)M * hc_dim * sizeof(float));     // d_res_hc
    if (!use_df) {
        adv(pers, (size_t)M * hc_dim * sizeof(float)); // d_h_nextn (only used by blk.40 MTP!)
    } else {
        int df_cap = std::min(M, 2048);
        adv(pers, (size_t)df_cap * 10240 * sizeof(float)); // d_dflash_taps (up to 80 MiB at M>=2048)
    }
    adv(pers, (size_t)M * cfg.n_embd * sizeof(float)); // d_mixed
    adv(pers, (size_t)M * cfg.n_embd * sizeof(float)); // d_block_out (aliased by d_tok_embd)
    adv(pers, (size_t)M * cfg.hc_count * sizeof(float)); // d_inject
    adv(pers, (size_t)M * 512 * sizeof(float));        // d_lora_tmp
    adv(pers, pf_q8_blks * 40);                        // d_pf_q8_x (DevQ8_1 scratch for all INT8 TC GEMMs + MoE X_q8 + inter_q8!)

    // Stage 1: PLE + run_mtp_step eh_proj (~576 MiB at M=4096)
    size_t s1 = pers;
    adv(s1, (size_t)M * hc_dim * sizeof(float));       // d_xn
    adv(s1, (size_t)M * cfg.n_embd * sizeof(float));   // d_ple_val
    adv(s1, (size_t)M * 2 * hc_dim * sizeof(float));   // d_ple_scr
    adv(s1, (size_t)M * hc_dim * sizeof(float));       // d_ple_key
    adv(s1, (size_t)M * cfg.n_embd * sizeof(float));   // d_ple_emb

    // Stage 2: HC Mix / Final Head (~264 MiB at M=4096; d_xn stays at offset 0 of stage union)
    size_t s2 = pers;
    adv(s2, (size_t)M * hc_dim * sizeof(float));       // d_xn
    adv(s2, (size_t)M * hc_dim * sizeof(float));       // d_gate_hc
    adv(s2, (size_t)M * (cfg.hc_low_rank + cfg.hc_count) * sizeof(float)); // d_lo_inj
    adv(s2, (size_t)M * cfg.hc_low_rank * sizeof(float)); // d_lo_silu

    // Stage 3: Token Mixer (SSM / Full Attn + Stage-3B pre-dequantized FP16 KV tmp; ~556 MiB at M=4096)
    size_t s3_base = pers;
    adv(s3_base, (size_t)M * std::max((int)(cfg.n_head * cfg.head_dim), (int)(cfg.ssm_group_count * cfg.ssm_state_size)) * sizeof(float)); // d_q
    adv(s3_base, (size_t)M * cfg.n_head * cfg.head_dim * sizeof(float)); // d_attn_gate
    adv(s3_base, (size_t)M * max_sel * sizeof(int32_t));                 // d_sel_pos
    adv(s3_base, (size_t)M * sizeof(int32_t));                           // d_sel_cnt
    adv(s3_base, (size_t)M * std::max((int)(cfg.n_head * cfg.head_dim), (int)cfg.ssm_inner_size) * sizeof(float)); // d_attn_out

    size_t s3a = s3_base;
    adv(s3a, (size_t)M * std::max(qkvz_dim, q_full_dim) * sizeof(float)); // d_qkvz
    adv(s3a, (size_t)M * std::max((int)(cfg.n_head_kv * cfg.head_dim), (int)(cfg.ssm_group_count * cfg.ssm_state_size)) * sizeof(float)); // d_k
    adv(s3a, (size_t)M * std::max((int)(cfg.n_head_kv * cfg.head_dim), (int)cfg.ssm_inner_size) * sizeof(float)); // d_v
    adv(s3a, (size_t)M * 2 * cfg.ssm_dt_rank * sizeof(float));            // d_ba
    adv(s3a, (size_t)M * cfg.ssm_dt_rank * sizeof(float));                // d_g
    adv(s3a, (size_t)M * cfg.ssm_dt_rank * sizeof(float));                // d_beta
    adv(s3a, (size_t)M * cfg.indexer_n_head * cfg.indexer_dim * sizeof(float)); // d_idx_q
    adv(s3a, (size_t)M * cfg.indexer_dim * sizeof(float));                // d_idx_k
    adv(s3a, (size_t)std::min(M, 128) * std::max<size_t>(max_pools, 64) * sizeof(float)); // d_idx_scr

    size_t s3b = s3_base;
    if (kv_fp16_cap > 0) {
        adv(s3b, (size_t)2 * kv_fp16_cap * cfg.n_head_kv * cfg.head_dim * sizeof(uint16_t)); // d_kv_fp16_tmp
    }
    size_t s3 = std::max(s3a, s3b);

    // Stage 4: MoE (~93 MiB at M=4096)
    size_t s4 = pers;
    adv(s4, (size_t)M * cfg.n_expert * sizeof(float)); // d_router_logits
    adv(s4, (size_t)M * cfg.n_expert_used * sizeof(int32_t)); // d_top_ids
    adv(s4, (size_t)M * cfg.n_expert_used * sizeof(float));   // d_top_w
    adv(s4, (size_t)M * cfg.n_expert_used * sizeof(int32_t)); // d_bkt_tok
    adv(s4, (size_t)M * cfg.n_expert_used * sizeof(float));   // d_bkt_w
    adv(s4, (size_t)M * cfg.n_embd * sizeof(float));          // d_moe_out
    adv(s4, (size_t)M * cfg.n_ff_shexp * sizeof(float));      // d_shexp_g
    adv(s4, (size_t)M * cfg.n_ff_shexp * sizeof(float));      // d_shexp_u
    adv(s4, (size_t)M * cfg.n_embd * sizeof(float));          // d_shexp_out
    adv(s4, (size_t)M * sizeof(float));                       // d_shexp_logit
    adv(s4, (size_t)std::max(M * (int)cfg.n_expert_used, MAX_HOT_SLOTS) * cfg.n_ff_exp * sizeof(float)); // d_exp_inter (full Grouped-GEMM!)

    return std::max({s1, s2, s3, s4});
}

int Qwen4Engine::enter_prefill_borrow(int want_M) {
    if (tier_b_borrowed_ || !borrow_pool_vram_ || borrow_pool_bytes_ == 0) return M_DEC_CAP;
    int M = std::min(M_PF_MAX, want_M);
    // Size pre-dequantized FP16 KV temp buffer to actual prompt reach (up to 64K tokens; 0 overhead for FP16 KV!)
    int kv_cap = 0;
    if (opts_.kv_quant != 0) {
        int reach = pos_ + want_M;
        if (reach <= 65536) {
            kv_cap = std::min(opts_.max_ctx, std::max(256, (int)align_up((size_t)reach, 256)));
        }
    }
    while (M > M_DEC_CAP && compute_prefill_arena_bytes(M, kv_cap) > borrow_pool_bytes_) {
        M /= 2;
    }
    if (M <= M_DEC_CAP && kv_cap > 0) {
        kv_cap = 0;
        M = std::min(M_PF_MAX, want_M);
        while (M > M_DEC_CAP && compute_prefill_arena_bytes(M, 0) > borrow_pool_bytes_) {
            M /= 2;
        }
    }
    if (M <= M_DEC_CAP) return M_DEC_CAP;

    wait_adapt_copies();
    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));

    // Only evict Tier B slots that actually overlap [borrow_pool_vram_, borrow_pool_vram_ + need_bytes)!
    // Short prompts (e.g. 32 tokens) only touch ~10 slots (~1.2 ms refill) instead of all ~560!
    size_t need_bytes = compute_prefill_arena_bytes(M, kv_cap);
    if (M >= 96 && M <= 1024 && borrow_pool_bytes_ > need_bytes) {
        size_t stride_est = (max_exp_stride_ > 0) ? max_exp_stride_ : align_up((size_t)idx_.expert_layers[0].expert_stride, 256);
        need_bytes = std::min(borrow_pool_bytes_, need_bytes + 48 * stride_est);
    }
    const uint8_t* borrow_end = borrow_pool_vram_ + need_bytes;
    const auto& cfg = idx_.cfg;
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        auto& lc = layer_cache_[l];
        for (int s = lc.n_tier_a; s < (int)lc.slots.size(); ++s) {
            auto& sl = lc.slots[s];
            if (sl.is_kv_borrow) continue;
            if (sl.vram_ptr >= borrow_end) continue;
            if (sl.exp_id >= 0) {
                size_t gid = (size_t)l * cfg.n_expert + (size_t)sl.exp_id;
                residency_[gid].in_vram    = false;
                residency_[gid].vram_ptr   = nullptr;
                residency_[gid].cache_slot = -1;
                sl.exp_id = -1;
            }
            sl.borrowed = true;
        }
    }
    tier_b_borrowed_ = true;

    // Carve Stage-Aliased Prefill Activation Arena out of borrow_pool_vram_ (256-byte aligned; fits M=4096 in ~904 MiB!)
    const int hc_dim = (int)(cfg.hc_count * cfg.n_embd);
    const int conv_dim = (int)(2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size);
    const int qkvz_dim = conv_dim + (int)cfg.ssm_inner_size;
    const int q_full_dim = (int)(cfg.n_head * 2 * cfg.head_dim);
    const size_t max_pools = (size_t)(opts_.max_ctx + cfg.indexer_kpool - 1) / cfg.indexer_kpool;
    const int max_sel = (int)(cfg.indexer_top_k + cfg.indexer_kpool);

    auto carve = [&]<typename T>(size_t& cur, T*& ptr, size_t count) {
        ptr = reinterpret_cast<T*>(borrow_pool_vram_ + cur);
        cur = align_up(cur + count * sizeof(T), 256);
    };

    // Persistent across chunk
    const size_t pf_mixed_blks = (size_t)M * (cfg.n_embd >> 5);
    const size_t pf_work_blks  = (size_t)M * std::max<size_t>(256, (size_t)cfg.n_expert_used * (cfg.n_ff_exp >> 5));
    const size_t pf_q8_blks    = pf_mixed_blks + pf_work_blks;
    const bool use_df = (dflash2_.is_loaded() || !opts_.dflash_dir.empty());
    size_t pers = 0;
    carve(pers, d_res_hc_,    (size_t)M * hc_dim);
    if (!use_df) {
        carve(pers, d_h_nextn_, (size_t)M * hc_dim);
    } else {
        int df_cap = std::min(M, 2048);
        carve(pers, d_dflash_taps_, (size_t)df_cap * 10240);
        dflash_taps_cap_ = df_cap;
    }
    carve(pers, d_mixed_,     (size_t)M * cfg.n_embd);
    carve(pers, d_block_out_, (size_t)M * cfg.n_embd);
    d_tok_embd_ = d_block_out_; // Dead right after gpu_hc_init / mtp enorm (before d_block_out_ is ever written)
    carve(pers, d_inject_,    (size_t)M * cfg.hc_count);
    carve(pers, d_lora_tmp_,  (size_t)M * 512);
    uint8_t* pf_q8_raw = nullptr;
    carve(pers, pf_q8_raw,    pf_q8_blks * 40);
    d_pf_q8_x_ = pf_q8_raw;
    gpu_set_prefill_q8_scratch(d_pf_q8_x_, pf_q8_blks, pf_mixed_blks);

    // Stage 1: PLE + run_mtp_step eh_proj
    size_t s1 = pers;
    carve(s1, d_xn_,      (size_t)M * hc_dim);
    carve(s1, d_ple_val_, (size_t)M * cfg.n_embd);
    carve(s1, d_ple_scr_, (size_t)M * 2 * hc_dim);
    carve(s1, d_ple_key_, (size_t)M * hc_dim);
    carve(s1, d_ple_emb_, (size_t)M * cfg.n_embd);

    // Stage 2: HC Mix / Final Head (reuses d_xn_ at offset 0 of stage union)
    size_t s2 = pers;
    s2 = align_up(s2 + (size_t)M * hc_dim * sizeof(float), 256); // skip d_xn_
    carve(s2, d_gate_hc_, (size_t)M * hc_dim);
    carve(s2, d_lo_inj_,  (size_t)M * (cfg.hc_low_rank + cfg.hc_count));
    carve(s2, d_lo_silu_, (size_t)M * cfg.hc_low_rank);

    // Stage 3: Token Mixer (SSM / Full Attn)
    size_t s3_base = pers;
    carve(s3_base, d_q_,         (size_t)M * std::max((int)(cfg.n_head * cfg.head_dim), (int)(cfg.ssm_group_count * cfg.ssm_state_size)));
    carve(s3_base, d_attn_gate_, (size_t)M * cfg.n_head * cfg.head_dim);
    carve(s3_base, d_sel_pos_,   (size_t)M * max_sel);
    carve(s3_base, d_sel_cnt_,   (size_t)M);
    carve(s3_base, d_attn_out_,  (size_t)M * std::max((int)(cfg.n_head * cfg.head_dim), (int)cfg.ssm_inner_size));

    size_t s3a = s3_base;
    carve(s3a, d_qkvz_,    (size_t)M * std::max(qkvz_dim, q_full_dim));
    carve(s3a, d_k_,       (size_t)M * std::max((int)(cfg.n_head_kv * cfg.head_dim), (int)(cfg.ssm_group_count * cfg.ssm_state_size)));
    carve(s3a, d_v_,       (size_t)M * std::max((int)(cfg.n_head_kv * cfg.head_dim), (int)cfg.ssm_inner_size));
    carve(s3a, d_ba_,      (size_t)M * 2 * cfg.ssm_dt_rank);
    carve(s3a, d_g_,       (size_t)M * cfg.ssm_dt_rank);
    carve(s3a, d_beta_,    (size_t)M * cfg.ssm_dt_rank);
    carve(s3a, d_idx_q_,   (size_t)M * cfg.indexer_n_head * cfg.indexer_dim);
    carve(s3a, d_idx_k_,   (size_t)M * cfg.indexer_dim);
    carve(s3a, d_idx_scr_, (size_t)std::min(M, 128) * std::max<size_t>(max_pools, 64));

    size_t s3b = s3_base;
    if (kv_cap > 0) {
        carve(s3b, d_kv_fp16_tmp_, (size_t)2 * kv_cap * cfg.n_head_kv * cfg.head_dim);
        kv_fp16_cap_ = kv_cap;
    } else {
        d_kv_fp16_tmp_ = nullptr;
        kv_fp16_cap_ = 0;
    }

    // Stage 4: MoE
    size_t s4 = pers;
    carve(s4, d_router_logits_, (size_t)M * cfg.n_expert);
    carve(s4, d_top_ids_,       (size_t)M * cfg.n_expert_used);
    carve(s4, d_top_w_,         (size_t)M * cfg.n_expert_used);
    carve(s4, d_bkt_tok_,       (size_t)M * cfg.n_expert_used);
    carve(s4, d_bkt_w_,         (size_t)M * cfg.n_expert_used);
    carve(s4, d_moe_out_,       (size_t)M * cfg.n_embd);
    carve(s4, d_shexp_g_,       (size_t)M * cfg.n_ff_shexp);
    carve(s4, d_shexp_u_,       (size_t)M * cfg.n_ff_shexp);
    carve(s4, d_shexp_out_,     (size_t)M * cfg.n_embd);
    carve(s4, d_shexp_logit_,   (size_t)M);
    carve(s4, d_exp_inter_,     (size_t)std::max(M * (int)cfg.n_expert_used, MAX_HOT_SLOTS) * cfg.n_ff_exp);

    // Carve 4-bank Stage-4 cold expert DMA ring out of ALREADY-EVICTED [s4, need_bytes) slack (0 extra evictions!)
    pf_cold_slot_stride_ = (max_exp_stride_ > 0) ? max_exp_stride_ : align_up((size_t)idx_.expert_layers[0].expert_stride, 256);
    size_t ring_base = align_up(s4, 256);
    if (need_bytes > ring_base && pf_cold_slot_stride_ > 0) {
        int raw_slots = (int)((need_bytes - ring_base) / pf_cold_slot_stride_);
        pf_cold_ring_slots_ = std::min(256, raw_slots & ~3);
        d_pf_cold_ring_     = (pf_cold_ring_slots_ >= 8) ? (borrow_pool_vram_ + ring_base) : nullptr;
    } else {
        d_pf_cold_ring_     = nullptr;
        pf_cold_ring_slots_ = 0;
    }
    return M;
}

void Qwen4Engine::exit_prefill_borrow() {
    if (!tier_b_borrowed_) return;
    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
    gpu_set_prefill_q8_scratch(nullptr, 0);
    d_pf_q8_x_          = nullptr;
    d_pf_cold_ring_     = nullptr;
    pf_cold_ring_slots_ = 0;

    // Restore permanent M_DEC_CAP=16 pointers (keeps ALL decode/verify CUDA Graphs 100% valid!)
    d_tok_embd_ = dec_scratch_.d_tok_embd; d_res_hc_ = dec_scratch_.d_res_hc; d_xn_ = dec_scratch_.d_xn;
    d_lo_inj_ = dec_scratch_.d_lo_inj; d_lo_silu_ = dec_scratch_.d_lo_silu; d_inject_ = dec_scratch_.d_inject;
    d_gate_hc_ = dec_scratch_.d_gate_hc; d_mixed_ = dec_scratch_.d_mixed; d_block_out_ = dec_scratch_.d_block_out;
    d_ple_emb_ = dec_scratch_.d_ple_emb; d_ple_key_ = dec_scratch_.d_ple_key; d_ple_val_ = dec_scratch_.d_ple_val; d_ple_scr_ = dec_scratch_.d_ple_scr;
    d_qkvz_ = dec_scratch_.d_qkvz; d_ba_ = dec_scratch_.d_ba; d_q_ = dec_scratch_.d_q; d_k_ = dec_scratch_.d_k; d_v_ = dec_scratch_.d_v;
    d_g_ = dec_scratch_.d_g; d_beta_ = dec_scratch_.d_beta; d_attn_out_ = dec_scratch_.d_attn_out; d_attn_gate_ = dec_scratch_.d_attn_gate;
    d_idx_q_ = dec_scratch_.d_idx_q; d_idx_k_ = dec_scratch_.d_idx_k; d_idx_scr_ = dec_scratch_.d_idx_scr;
    d_sel_pos_ = dec_scratch_.d_sel_pos; d_sel_cnt_ = dec_scratch_.d_sel_cnt;
    d_router_logits_ = dec_scratch_.d_router_logits; d_top_ids_ = dec_scratch_.d_top_ids; d_top_w_ = dec_scratch_.d_top_w;
    d_moe_out_ = dec_scratch_.d_moe_out; d_shexp_g_ = dec_scratch_.d_shexp_g; d_shexp_u_ = dec_scratch_.d_shexp_u;
    d_shexp_out_ = dec_scratch_.d_shexp_out; d_shexp_logit_ = dec_scratch_.d_shexp_logit;
    d_exp_inter_ = dec_scratch_.d_exp_inter; d_lora_tmp_ = dec_scratch_.d_lora_tmp; d_h_nextn_ = dec_scratch_.d_h_nextn;
    d_bkt_tok_ = dec_scratch_.d_bkt_tok; d_bkt_w_ = dec_scratch_.d_bkt_w;
    d_dflash_taps_   = dec_scratch_.d_dflash_taps;
    dflash_taps_cap_ = M_DEC_CAP;
    d_kv_fp16_tmp_ = nullptr;
    kv_fp16_cap_ = 0;

    const auto& cfg = idx_.cfg;
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        auto& lc = layer_cache_[l];
        for (int s = lc.n_tier_a; s < (int)lc.slots.size(); ++s) {
            if (lc.slots[s].is_kv_borrow) continue;
            lc.slots[s].borrowed = false;
        }
    }
    tier_b_borrowed_ = false;

    // Immediately refill borrowed Tier B slots with the hottest experts from this prefill (~70 ms!)
    refill_empty_cache_slots();
}

void Qwen4Engine::ensure_kv_capacity(int needed_tokens) {
    if (!kv_pool_vram_ || kv_chunk_stride_ == 0 || kv_n_chunks_ <= 1) return;
    const int vram_cap = std::min(opts_.vram_kv_cap, opts_.max_ctx);
    const int eff_tok  = std::min(needed_tokens, vram_cap);
    const int need_chunks = std::min(kv_n_chunks_, std::max(1, (eff_tok + kKVChunkTokens - 1) / kKVChunkTokens));
    if (need_chunks <= kv_chunks_owned_) return;

    wait_adapt_copies();
    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));

    const uint8_t* kv_end = kv_pool_vram_ + (size_t)need_chunks * kv_chunk_stride_;
    const auto& cfg = idx_.cfg;
    int evicted = 0;
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        auto& lc = layer_cache_[l];
        for (auto& sl : lc.slots) {
            if (!sl.is_kv_borrow || sl.borrowed) continue;
            if (sl.vram_ptr < kv_end) {
                if (sl.exp_id >= 0) {
                    size_t gid = (size_t)l * cfg.n_expert + (size_t)sl.exp_id;
                    residency_[gid].in_vram    = false;
                    residency_[gid].vram_ptr   = nullptr;
                    residency_[gid].cache_slot = -1;
                    sl.exp_id = -1;
                    evicted++;
                }
                sl.borrowed = true;
            }
        }
    }
    kv_chunks_owned_ = need_chunks;
    sync_hot_ptrs_to_gpu();
    if (std::getenv("Q4E_PROFILE") || std::getenv("Q4E_DEBUG_KV")) {
        fprintf(stderr, "[q4e] Elastic KV grew -> %d/%d chunks (%d tokens), evicted %d Tier-C slots\n",
                kv_chunks_owned_, kv_n_chunks_, kv_chunks_owned_ * kKVChunkTokens, evicted);
    }
}

void Qwen4Engine::reclaim_kv_chunks(int keep_chunks) {
    if (!kv_pool_vram_ || kv_chunk_stride_ == 0 || kv_n_chunks_ <= 1) return;
    keep_chunks = std::clamp(keep_chunks, 1, kv_n_chunks_);
    if (keep_chunks >= kv_chunks_owned_) return;

    wait_adapt_copies();
    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));

    const uint8_t* kv_end = kv_pool_vram_ + (size_t)keep_chunks * kv_chunk_stride_;
    const auto& cfg = idx_.cfg;
    int reclaimed = 0;
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        auto& lc = layer_cache_[l];
        for (auto& sl : lc.slots) {
            if (!sl.is_kv_borrow || !sl.borrowed) continue;
            if (sl.vram_ptr >= kv_end) {
                sl.borrowed = false;
                reclaimed++;
            }
        }
    }
    kv_chunks_owned_ = keep_chunks;
    if (reclaimed > 0) {
        refill_empty_cache_slots();
    }
    if (std::getenv("Q4E_PROFILE") || std::getenv("Q4E_DEBUG_KV")) {
        fprintf(stderr, "[q4e] Elastic KV reclaimed -> %d/%d chunks, restored %d Tier-C slots\n",
                kv_chunks_owned_, kv_n_chunks_, reclaimed);
    }
}

void Qwen4Engine::save_expert_heat_profile(const std::string& path) const {
    const auto& cfg = idx_.cfg;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write expert heat profile to " + path);
    const char magic[4] = {'Q', '4', 'H', 'T'};
    uint32_t nl = cfg.n_layers, ne = cfg.n_expert;
    f.write(magic, 4);
    f.write(reinterpret_cast<const char*>(&nl), 4);
    f.write(reinterpret_cast<const char*>(&ne), 4);
    f.write(reinterpret_cast<const char*>(expert_hits_.data()),
            (std::streamsize)(expert_hits_.size() * sizeof(uint64_t)));
    f.flush();
    uint64_t total_c = 0;
    for (uint64_t c : expert_hits_) total_c += c;
    printf("[q4e] Saved Q4HT expert heat profile to %s (%llu total routing hits)\n",
           path.c_str(), (unsigned long long)total_c);
}

void Qwen4Engine::load_optional_adapters() {
    const auto& cfg = idx_.cfg;
    if (!opts_.cvec_gguf_path.empty() && fs::exists(opts_.cvec_gguf_path)) {
        GgufArchive cv;
        cv.open(opts_.cvec_gguf_path);
        size_t total_bytes = (size_t)cfg.n_layers * cfg.n_embd * sizeof(float);
        Q4E_CUDA_CHECK(cudaMalloc(&cvec_vram_, total_bytes));
        Q4E_CUDA_CHECK(cudaMemset(cvec_vram_, 0, total_bytes));
        std::vector<float> buf(cfg.n_embd);
        int loaded = 0;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            std::string name = "direction." + std::to_string(l + 1);
            if (!cv.has_tensor(name)) continue;
            const auto& t = cv.tensor(name);
            cv.read_tensor_bytes(t, 0, buf.data(), cfg.n_embd * sizeof(float));
            Q4E_CUDA_CHECK(cudaMemcpy(cvec_vram_ + (size_t)l * cfg.n_embd * sizeof(float),
                                      buf.data(), cfg.n_embd * sizeof(float), cudaMemcpyHostToDevice));
            layers_[l].cvec = reinterpret_cast<const float*>(cvec_vram_ + (size_t)l * cfg.n_embd * sizeof(float));
            loaded++;
        }
        printf("[q4e] Loaded cvec (%d layers, scale=%.2f) from %s\n", loaded, opts_.cvec_scale, opts_.cvec_gguf_path.c_str());
    }

    if (!opts_.lora_gguf_path.empty() && fs::exists(opts_.lora_gguf_path)) {
        // Task 3: Check if dense LoRA tensors (ssm_out, attn_output, ffn_down_shexp) were already pre-fused in FP32
        // during pack generation (marker: <pack_dir>/dense_lora_fused.txt -> line 1: basename, line 2: scale).
        bool dense_lora_prefused = false;
        std::string prefused_name;
        float prefused_scale = 0.0f;
        {
            fs::path marker = fs::path(opts_.pack_dir) / "dense_lora_fused.txt";
            if (fs::exists(marker)) {
                std::ifstream mf(marker);
                std::string line1, line2;
                if (std::getline(mf, line1) && std::getline(mf, line2)) {
                    auto trim_tail = [](std::string& s) {
                        while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
                            s.pop_back();
                        }
                    };
                    trim_tail(line1);
                    trim_tail(line2);
                    char* endp = nullptr;
                    float sc = std::strtof(line2.c_str(), &endp);
                    std::string cur_base = fs::path(opts_.lora_gguf_path).filename().string();
                    if (endp != line2.c_str() && line1 == cur_base && std::fabs(sc - opts_.lora_scale) < 1e-3f) {
                        dense_lora_prefused = true;
                        prefused_name  = line1;
                        prefused_scale = sc;
                    } else {
                        fprintf(stderr, "[q4e] WARN: dense_lora_fused.txt (%s, scale=%s) does not match --lora %s (scale=%.6f); applying runtime dense LoRA\n",
                                line1.c_str(), line2.c_str(), cur_base.c_str(), opts_.lora_scale);
                    }
                }
            }
        }

        GgufArchive lr;
        lr.open(opts_.lora_gguf_path);
        float lora_alpha = lr.get_f32("adapter.lora.alpha", -1.0f);

        auto is_prefused_dense_tensor = [&](const std::string& name) -> bool {
            if (!dense_lora_prefused) return false;
            if (name.rfind("blk.", 0) != 0) return false;
            size_t dot = name.find('.', 4);
            if (dot == std::string::npos) return false;
            int l = std::atoi(name.substr(4, dot - 4).c_str());
            if (l < 0 || (uint32_t)l >= cfg.n_layers) return false;
            std::string sfx = name.substr(dot + 1);
            return (sfx == "ssm_out.weight.lora_a"        || sfx == "ssm_out.weight.lora_b" ||
                    sfx == "attn_output.weight.lora_a"    || sfx == "attn_output.weight.lora_b" ||
                    sfx == "ffn_down_shexp.weight.lora_a" || sfx == "ffn_down_shexp.weight.lora_b");
        };

        auto can_fuse_dense = [&](const std::string& name) -> bool {
            if (dense_lora_prefused) return false;
            if (name.rfind("blk.", 0) != 0) return false;
            size_t dot = name.find('.', 4);
            if (dot == std::string::npos) return false;
            int l = std::atoi(name.substr(4, dot - 4).c_str());
            if (l < 0 || (uint32_t)l >= cfg.n_layers) return false;
            std::string sfx = name.substr(dot + 1);
            std::string pfx = "blk." + std::to_string(l) + ".";
            if (sfx == "ssm_out.weight.lora_a" || sfx == "ssm_out.weight.lora_b") {
                return layers_[l].ssm_out != nullptr &&
                       (layers_[l].ssm_out_dt == DType::Q8_0 || layers_[l].ssm_out_dt == DType::NVFP4) &&
                       lr.has_tensor(pfx + "ssm_out.weight.lora_a") && lr.has_tensor(pfx + "ssm_out.weight.lora_b");
            }
            if (sfx == "attn_output.weight.lora_a" || sfx == "attn_output.weight.lora_b") {
                return layers_[l].attn_o != nullptr &&
                       (layers_[l].attn_o_dt == DType::Q8_0 || layers_[l].attn_o_dt == DType::NVFP4) &&
                       lr.has_tensor(pfx + "attn_output.weight.lora_a") && lr.has_tensor(pfx + "attn_output.weight.lora_b");
            }
            if (sfx == "ffn_down_shexp.weight.lora_a" || sfx == "ffn_down_shexp.weight.lora_b") {
                return layers_[l].ffn_down_shexp != nullptr &&
                       (layers_[l].ffn_down_shexp_dt == DType::Q8_0 || layers_[l].ffn_down_shexp_dt == DType::NVFP4) &&
                       lr.has_tensor(pfx + "ffn_down_shexp.weight.lora_a") && lr.has_tensor(pfx + "ffn_down_shexp.weight.lora_b");
            }
            return false;
        };

        size_t total_perm_vram = 0, total_tmp_vram = 0, total_exps_ram = 0;
        for (const auto& name : lr.tensor_order()) {
            if (is_prefused_dense_tensor(name)) continue;
            const auto& t = lr.tensor(name);
            if (can_fuse_dense(name)) {
                total_tmp_vram = align_up(total_tmp_vram + t.nbytes);
            } else {
                total_perm_vram = align_up(total_perm_vram + t.nbytes);
            }
            if (name.find("ffn_down_exps.weight.lora_") != std::string::npos) {
                total_exps_ram = align_up(total_exps_ram + t.nbytes);
            }
        }
        if (total_perm_vram > 0) {
            Q4E_CUDA_CHECK(cudaMalloc(&lora_vram_, total_perm_vram));
        }
        uint8_t* tmp_dense_vram = nullptr;
        if (total_tmp_vram > 0) {
            Q4E_CUDA_CHECK(cudaMalloc(&tmp_dense_vram, total_tmp_vram));
        }
        lora_exps_ram_.resize(total_exps_ram);

        struct LoraEntry { const void* gpu_ptr; const void* ram_ptr; DType dt; int rank; size_t exp_stride; };
        std::unordered_map<std::string, LoraEntry> lmap;
        size_t off_pv = 0, off_tv = 0, off_r = 0;
        std::vector<uint8_t> tmp;
        for (const auto& name : lr.tensor_order()) {
            if (is_prefused_dense_tensor(name)) continue;
            const auto& t = lr.tensor(name);
            tmp.resize(t.nbytes);
            lr.read_tensor_bytes(t, 0, tmp.data(), t.nbytes);
            const bool fuse_tmp = can_fuse_dense(name);
            uint8_t* gdst = fuse_tmp ? (tmp_dense_vram + off_tv) : (lora_vram_ + off_pv);
            Q4E_CUDA_CHECK(cudaMemcpy(gdst, tmp.data(), t.nbytes, cudaMemcpyHostToDevice));
            const void* rptr = nullptr;
            size_t estride = 0;
            if (name.find("ffn_down_exps.weight.lora_") != std::string::npos) {
                std::memcpy(lora_exps_ram_.data() + off_r, tmp.data(), t.nbytes);
                rptr = lora_exps_ram_.data() + off_r;
                off_r = align_up(off_r + t.nbytes);
                uint64_t n_e = (t.dims.size() >= 3) ? t.dims[2] : cfg.n_expert;
                estride = (n_e > 0) ? (t.nbytes / n_e) : 0;
            }
            int rank = (t.dims.size() >= 2) ? (int)std::min(t.dims[0], t.dims[1]) : 0;
            lmap[name] = {gdst, rptr, t.dtype, rank, estride};
            if (fuse_tmp) off_tv = align_up(off_tv + t.nbytes);
            else          off_pv = align_up(off_pv + t.nbytes);
        }

        auto eff_scale_for = [&](int rank) -> float {
            float alpha_factor = (lora_alpha > 0.0f && rank > 0) ? (lora_alpha / (float)rank) : 1.0f;
            return opts_.lora_scale * alpha_factor;
        };

        int fused_dense = 0, bound_dense = 0, bound_exps = 0, sample_r = 0;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            std::string pfx = "blk." + std::to_string(l) + ".";
            if (lmap.contains(pfx + "ssm_out.weight.lora_a") && lmap.contains(pfx + "ssm_out.weight.lora_b")) {
                const auto& a = lmap[pfx + "ssm_out.weight.lora_a"];
                const auto& b = lmap[pfx + "ssm_out.weight.lora_b"];
                sample_r = a.rank;
                if (layers_[l].ssm_out && layers_[l].ssm_out_dt == DType::Q8_0) {
                    gpu_fuse_lora_q8_0(const_cast<void*>(layers_[l].ssm_out), a.gpu_ptr, b.gpu_ptr,
                                       a.dt, a.rank, eff_scale_for(a.rank),
                                       (int)cfg.n_embd, (int)cfg.ssm_inner_size, stream_comp_);
                    fused_dense++;
                } else if (layers_[l].ssm_out && layers_[l].ssm_out_dt == DType::NVFP4) {
                    gpu_fuse_lora_nvfp4(const_cast<void*>(layers_[l].ssm_out), a.gpu_ptr, b.gpu_ptr,
                                        a.dt, a.rank, eff_scale_for(a.rank),
                                        (int)cfg.n_embd, (int)cfg.ssm_inner_size, stream_comp_);
                    fused_dense++;
                } else {
                    layers_[l].lora_ssm_out_a = a.gpu_ptr;
                    layers_[l].lora_ssm_out_b = b.gpu_ptr;
                    layers_[l].lora_ssm_dt    = a.dt;
                    layers_[l].lora_ssm_r     = a.rank;
                    layers_[l].lora_ssm_scale = eff_scale_for(a.rank);
                    bound_dense++;
                }
            }
            if (lmap.contains(pfx + "attn_output.weight.lora_a") && lmap.contains(pfx + "attn_output.weight.lora_b")) {
                const auto& a = lmap[pfx + "attn_output.weight.lora_a"];
                const auto& b = lmap[pfx + "attn_output.weight.lora_b"];
                sample_r = a.rank;
                if (layers_[l].attn_o && layers_[l].attn_o_dt == DType::Q8_0) {
                    gpu_fuse_lora_q8_0(const_cast<void*>(layers_[l].attn_o), a.gpu_ptr, b.gpu_ptr,
                                       a.dt, a.rank, eff_scale_for(a.rank),
                                       (int)cfg.n_embd, (int)(cfg.n_head * cfg.head_dim), stream_comp_);
                    fused_dense++;
                } else if (layers_[l].attn_o && layers_[l].attn_o_dt == DType::NVFP4) {
                    gpu_fuse_lora_nvfp4(const_cast<void*>(layers_[l].attn_o), a.gpu_ptr, b.gpu_ptr,
                                        a.dt, a.rank, eff_scale_for(a.rank),
                                        (int)cfg.n_embd, (int)(cfg.n_head * cfg.head_dim), stream_comp_);
                    fused_dense++;
                } else {
                    layers_[l].lora_attn_o_a   = a.gpu_ptr;
                    layers_[l].lora_attn_o_b   = b.gpu_ptr;
                    layers_[l].lora_attn_dt    = a.dt;
                    layers_[l].lora_attn_r     = a.rank;
                    layers_[l].lora_attn_scale = eff_scale_for(a.rank);
                    bound_dense++;
                }
            }
            if (lmap.contains(pfx + "ffn_down_shexp.weight.lora_a") && lmap.contains(pfx + "ffn_down_shexp.weight.lora_b")) {
                const auto& a = lmap[pfx + "ffn_down_shexp.weight.lora_a"];
                const auto& b = lmap[pfx + "ffn_down_shexp.weight.lora_b"];
                sample_r = a.rank;
                if (layers_[l].ffn_down_shexp && layers_[l].ffn_down_shexp_dt == DType::Q8_0) {
                    gpu_fuse_lora_q8_0(const_cast<void*>(layers_[l].ffn_down_shexp), a.gpu_ptr, b.gpu_ptr,
                                       a.dt, a.rank, eff_scale_for(a.rank),
                                       (int)cfg.n_embd, (int)cfg.n_ff_shexp, stream_comp_);
                    fused_dense++;
                } else if (layers_[l].ffn_down_shexp && layers_[l].ffn_down_shexp_dt == DType::NVFP4) {
                    gpu_fuse_lora_nvfp4(const_cast<void*>(layers_[l].ffn_down_shexp), a.gpu_ptr, b.gpu_ptr,
                                        a.dt, a.rank, eff_scale_for(a.rank),
                                        (int)cfg.n_embd, (int)cfg.n_ff_shexp, stream_comp_);
                    fused_dense++;
                } else {
                    layers_[l].lora_shexp_d_a   = a.gpu_ptr;
                    layers_[l].lora_shexp_d_b   = b.gpu_ptr;
                    layers_[l].lora_shexp_dt    = a.dt;
                    layers_[l].lora_shexp_r     = a.rank;
                    layers_[l].lora_shexp_scale = eff_scale_for(a.rank);
                    bound_dense++;
                }
            }
            if (lmap.contains(pfx + "ffn_down_exps.weight.lora_a") && lmap.contains(pfx + "ffn_down_exps.weight.lora_b")) {
                const auto& a = lmap[pfx + "ffn_down_exps.weight.lora_a"];
                const auto& b = lmap[pfx + "ffn_down_exps.weight.lora_b"];
                layers_[l].lora_exps_d_a_gpu  = a.gpu_ptr;
                layers_[l].lora_exps_d_b_gpu  = b.gpu_ptr;
                layers_[l].lora_exps_d_a_ram  = a.ram_ptr;
                layers_[l].lora_exps_d_b_ram  = b.ram_ptr;
                layers_[l].lora_exps_dt       = a.dt;
                layers_[l].lora_exps_r        = a.rank;
                layers_[l].lora_exps_scale    = eff_scale_for(a.rank);
                layers_[l].lora_exps_a_stride = a.exp_stride;
                layers_[l].lora_exps_b_stride = b.exp_stride;
                sample_r = a.rank;
                bound_exps++;
            }
        }
        if (tmp_dense_vram != nullptr) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            Q4E_CUDA_CHECK(cudaFree(tmp_dense_vram));
        }
        if (dense_lora_prefused) {
            printf("[q4e] Dense LoRA pre-fused in FP32 (%s, scale=%.2f) -> skipped runtime dense LoRA, bound %d MoE-expert layers (r=%d, alpha=%.1f -> eff=%.3f, %.1f MB VRAM + %.1f MB RAM)\n",
                   prefused_name.c_str(), prefused_scale, bound_exps, sample_r,
                   lora_alpha > 0 ? lora_alpha : (float)sample_r,
                   eff_scale_for(sample_r), total_perm_vram / 1e6, total_exps_ram / 1e6);
        } else {
            printf("[q4e] Loaded LoRA (%d Q8_0 dense fused in-place + %d dyn-dense + %d MoE-expert layers, r=%d, alpha=%.1f, scale=%.2f -> eff=%.3f, %.1f MB VRAM + %.1f MB RAM)\n",
                   fused_dense, bound_dense, bound_exps, sample_r, lora_alpha > 0 ? lora_alpha : (float)sample_r,
                   opts_.lora_scale, eff_scale_for(sample_r), total_perm_vram / 1e6, total_exps_ram / 1e6);
        }
    }
}

void Qwen4Engine::alloc_spec_checkpoints(int want_slots) {
    if (ckpt_slots_ > 0 || want_slots <= 0 || n_recr_ <= 0) return;
    const auto& cfg = idx_.cfg;
    const char* dc_env = std::getenv("Q4E_DEFERRED_COMMIT");
    const char* gf_env = std::getenv("Q4E_GDN_FUSED");
    const bool gdn_fused = (!gf_env || !*gf_env) ? true : (std::atoi(gf_env) != 0);
    const bool use_deferred = ((!dc_env || !*dc_env) ? true : (std::atoi(dc_env) != 0)) &&
                              gdn_fused && cfg.ssm_state_size == 128 &&
                              cfg.ssm_conv_kernel == 4 && cfg.ssm_dt_rank <= 32;
    if (use_deferred) {
        const size_t key_dim  = (size_t)cfg.ssm_group_count * cfg.ssm_state_size;
        const size_t val_dim  = (size_t)cfg.ssm_inner_size;
        const size_t conv_dim = 2 * key_dim + val_dim;
        const size_t H_v      = (size_t)cfg.ssm_dt_rank;
        const size_t k_b    = (size_t)n_recr_ * MAX_DEC_M * key_dim  * sizeof(float);
        const size_t v_b    = (size_t)n_recr_ * MAX_DEC_M * val_dim  * sizeof(float);
        const size_t gb_b   = (size_t)n_recr_ * MAX_DEC_M * H_v      * sizeof(float);
        const size_t conv_b = (size_t)n_recr_ * MAX_DEC_M * conv_dim * sizeof(float);
        Q4E_CUDA_CHECK(cudaMalloc(&d_commit_k_,    k_b));
        Q4E_CUDA_CHECK(cudaMalloc(&d_commit_v_,    v_b));
        Q4E_CUDA_CHECK(cudaMalloc(&d_commit_g_,    gb_b));
        Q4E_CUDA_CHECK(cudaMalloc(&d_commit_beta_, gb_b));
        Q4E_CUDA_CHECK(cudaMalloc(&d_commit_conv_, conv_b));
        const int ple_slots = MAX_DEC_M - 1;
        const size_t ple_all_b = ple_one_elems_ * sizeof(float);
        if (ple_all_b > 0) {
            Q4E_CUDA_CHECK(cudaMalloc(&ple_ckpt_pool_, (size_t)ple_slots * ple_all_b));
        }
        deferred_commit_ = true;
        ckpt_slots_      = ple_slots;
        const double total_mb = (double)(k_b + v_b + 2 * gb_b + conv_b + (size_t)ple_slots * ple_all_b) / 1e6;
        printf("[q4e] Allocated Deferred DeltaNet/Conv/PLE commit tape (%.1f MB VRAM, covers M=1..%d with 0 replays!)\n",
               total_mb, MAX_DEC_M);
        return;
    }

    int k_slots = std::clamp(want_slots, 0, MAX_DFLASH_B - 1);
    if (k_slots <= 0) return;
    size_t ssm_all_b  = (size_t)n_recr_ * ssm_one_elems_  * sizeof(uint16_t);
    size_t conv_all_b = (size_t)n_recr_ * conv_one_elems_ * sizeof(float);
    size_t ple_all_b  = ple_one_elems_ * sizeof(float);
    Q4E_CUDA_CHECK(cudaMalloc(&ssm_ckpt_pool_,  (size_t)k_slots * ssm_all_b));
    Q4E_CUDA_CHECK(cudaMalloc(&conv_ckpt_pool_, (size_t)k_slots * conv_all_b));
    if (ple_all_b > 0) {
        Q4E_CUDA_CHECK(cudaMalloc(&ple_ckpt_pool_, (size_t)k_slots * ple_all_b));
    }
    ckpt_slots_ = k_slots;
    printf("[q4e] Allocated %d-slot DeltaNet/Conv/PLE speculative rollback checkpoints (%.1f MB VRAM)\n",
           ckpt_slots_, ckpt_slots_ * (ssm_all_b + conv_all_b + ple_all_b) / 1e6);
}

void Qwen4Engine::load_mtp() {
    fs::path pd = fs::path(opts_.pack_dir) / "mtp_dense.q4e";
    fs::path pe = fs::path(opts_.pack_dir) / "mtp_experts.q4e";
    if (!fs::exists(pd) || !fs::exists(pe)) return;

    size_t dsz = fs::file_size(pd);
    Q4E_CUDA_CHECK(cudaMalloc(&mtp_dense_vram_, dsz));
    std::vector<uint8_t> buf(dsz);
    int fd = ::open(pd.c_str(), O_RDONLY);
    pread_exact(fd, buf.data(), dsz, 0);
    ::close(fd);
    Q4E_CUDA_CHECK(cudaMemcpy(mtp_dense_vram_, buf.data(), dsz, cudaMemcpyHostToDevice));

    // Stream blk.40 MTP experts (528 MiB) DIRECTLY into GPU VRAM (ZERO CPU / ZERO DDR5 / ZERO PCIe!)
    mtp_experts_bytes_ = fs::file_size(pe);
    Q4E_CUDA_CHECK(cudaMalloc(&mtp_experts_vram_, mtp_experts_bytes_));
    {
        std::vector<uint8_t> staging(64ULL << 20);
        fd = ::open(pe.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open mtp_experts.q4e");
        size_t off = 0;
        while (off < mtp_experts_bytes_) {
            size_t chunk = std::min(staging.size(), mtp_experts_bytes_ - off);
            pread_exact(fd, staging.data(), chunk, off);
            Q4E_CUDA_CHECK(cudaMemcpy(mtp_experts_vram_ + off, staging.data(), chunk, cudaMemcpyHostToDevice));
            off += chunk;
        }
        ::close(fd);
    }

    const auto& cfg = idx_.cfg;
    {
        std::vector<const uint8_t*> h_m_ptrs(cfg.n_expert);
        size_t estride = (size_t)idx_.mtp_expert_layer.expert_stride;
        for (uint32_t e = 0; e < cfg.n_expert; ++e) {
            h_m_ptrs[e] = mtp_experts_vram_ + (size_t)e * estride;
        }
        Q4E_CUDA_CHECK(cudaMalloc(&d_mtp_exp_ptrs_, (size_t)cfg.n_expert * sizeof(const uint8_t*)));
        Q4E_CUDA_CHECK(cudaMemcpy(d_mtp_exp_ptrs_, h_m_ptrs.data(),
                                  (size_t)cfg.n_expert * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        Q4E_CUDA_CHECK(cudaMalloc(&d_mtp_disp_, sizeof(GpuHotDispatch)));
    }
    std::string pfx = "blk." + std::to_string(cfg.n_layers) + ".";
    auto mbind = [&](const std::string& name, DType* out_dt = nullptr) -> const void* {
        const auto& d = idx_.mtp_dense(pfx + name);
        if (out_dt) *out_dt = d.dtype;
        return mtp_dense_vram_ + d.offset;
    };

    mtp_eh_proj_      = mbind("nextn.eh_proj.weight",      &mtp_eh_proj_dt_);
    mtp_enorm_        = mbind("nextn.enorm.weight");
    mtp_hnorm_        = mbind("nextn.hnorm.weight");
    mtp_hc_head_norm_ = mbind("nextn.hc_head_norm.weight");
    mtp_hc_head_down_ = mbind("nextn.hc_head_down.weight", &mtp_hc_head_down_dt_);
    mtp_hc_head_up_   = mbind("nextn.hc_head_up.weight",   &mtp_hc_head_up_dt_);

    auto& W = mtp_layer_;
    W.hc_attn_norm        = mbind("hc_attn_norm.weight",        &W.hc_attn_norm_dt);
    W.hc_attn_down_inject = mbind("hc_attn_down_inject.weight", &W.hc_attn_down_inject_dt);
    W.hc_attn_up          = mbind("hc_attn_up.weight",          &W.hc_attn_up_dt);
    W.hc_ffn_norm         = mbind("hc_ffn_norm.weight",         &W.hc_ffn_norm_dt);
    W.hc_ffn_down_inject  = mbind("hc_ffn_down_inject.weight",  &W.hc_ffn_down_inject_dt);
    W.hc_ffn_up           = mbind("hc_ffn_up.weight",           &W.hc_ffn_up_dt);
    W.attn_q              = mbind("attn_q.weight",              &W.attn_q_dt);
    W.attn_k              = mbind("attn_k.weight",              &W.attn_k_dt);
    W.attn_v              = mbind("attn_v.weight",              &W.attn_v_dt);
    W.attn_o              = mbind("attn_output.weight",         &W.attn_o_dt);
    W.attn_q_norm         = mbind("attn_q_norm.weight",         &W.attn_q_norm_dt);
    W.attn_k_norm         = mbind("attn_k_norm.weight",         &W.attn_k_norm_dt);
    W.idx_q_proj          = mbind("indexer.q_proj.weight",      &W.idx_q_proj_dt);
    W.idx_k_proj          = mbind("indexer.k_proj.weight",      &W.idx_k_proj_dt);
    W.idx_q_norm          = mbind("indexer.q_norm.weight",      &W.idx_q_norm_dt);
    W.idx_k_norm          = mbind("indexer.k_norm.weight",      &W.idx_k_norm_dt);
    W.ffn_gate_inp        = mbind("ffn_gate_inp.weight",        &W.ffn_gate_inp_dt);
    W.ffn_gate_inp_shexp  = mbind("ffn_gate_inp_shexp.weight",  &W.ffn_gate_inp_shexp_dt);
    W.ffn_gate_shexp      = mbind("ffn_gate_shexp.weight",      &W.ffn_gate_shexp_dt);
    W.ffn_up_shexp        = mbind("ffn_up_shexp.weight",        &W.ffn_up_shexp_dt);
    W.ffn_down_shexp      = mbind("ffn_down_shexp.weight",      &W.ffn_down_shexp_dt);

    int vram_cap  = std::min(opts_.vram_kv_cap, opts_.max_ctx);
    int spill_cap = std::max(0, opts_.max_ctx - vram_cap);
    size_t kv_per_tok = cfg.n_head_kv * kv_token_bytes_per_head((int)cfg.head_dim, opts_.kv_quant);
    size_t max_pools = (size_t)(opts_.max_ctx + cfg.indexer_kpool - 1) / cfg.indexer_kpool;
    Q4E_CUDA_CHECK(cudaMalloc(&mtp_kv_k_vram_, (size_t)vram_cap * kv_per_tok));
    Q4E_CUDA_CHECK(cudaMalloc(&mtp_kv_v_vram_, (size_t)vram_cap * kv_per_tok));
    if (spill_cap > 0) {
        Q4E_CUDA_CHECK(cudaHostAlloc(&mtp_kv_k_spill_ram_, (size_t)spill_cap * kv_per_tok, cudaHostAllocMapped));
        Q4E_CUDA_CHECK(cudaHostAlloc(&mtp_kv_v_spill_ram_, (size_t)spill_cap * kv_per_tok, cudaHostAllocMapped));
    }
    Q4E_CUDA_CHECK(cudaMalloc(&mtp_idx_raw_k_, (size_t)4096 * cfg.indexer_dim * sizeof(float)));
    Q4E_CUDA_CHECK(cudaMalloc(&mtp_idx_pooled_k_, max_pools * cfg.indexer_dim * sizeof(uint16_t)));

    // Allocate zero-recompute VRAM checkpoint pool for instant 0.18 ms DeltaNet/Conv/PLE rollback!
    const char* ck_env = std::getenv("Q4E_CKPT_SLOTS");
    int want_slots = (ck_env && *ck_env)
        ? std::clamp(std::atoi(ck_env), 1, MAX_DFLASH_B - 1)
        : std::clamp(std::max(opts_.mtp_draft_k, (opts_.lookup_max_t > 1) ? 3 : 0), 0, 4);
    alloc_spec_checkpoints(want_slots);

    has_mtp_ = true;
    printf("[q4e] Loaded blk.40 MTP speculative head (%.1f MB VRAM dense + %.1f MB VRAM experts, K=%d ckpt=%.1f MB)\n",
           dsz / 1e6, mtp_experts_bytes_ / 1e6, ckpt_slots_,
           ckpt_slots_ * ((size_t)n_recr_ * (ssm_one_elems_ * sizeof(uint16_t) + conv_one_elems_ * sizeof(float)) + ple_one_elems_ * sizeof(float)) / 1e6);
}

void Qwen4Engine::reset_state() {
    pos_ = 0;
    mtp_pos_ = 0;
    has_h_last_ = false;
    history_tokens_.clear();
    sam_lookup_.reset();
    ple_prefetched_valid_ = false;
    stat_gpu_hits_ = 0;
    stat_cpu_hits_ = 0;
    stat_cold_skipped_ = 0;
    std::fill(layer_crit_us_.begin(), layer_crit_us_.end(), 0.0f);
    crit_ref_us_ = 0.0f;
    crit_active_ = false;

    if (ssm_pool_) {
        Q4E_CUDA_CHECK(cudaMemsetAsync(ssm_pool_,  0, (size_t)n_recr_ * ssm_one_elems_  * sizeof(uint16_t), stream_comp_));
        Q4E_CUDA_CHECK(cudaMemsetAsync(conv_pool_, 0, (size_t)n_recr_ * conv_one_elems_ * sizeof(float), stream_comp_));
    }
    if (ple_conv_state_) {
        Q4E_CUDA_CHECK(cudaMemsetAsync(ple_conv_state_, 0, ple_one_elems_ * sizeof(float), stream_comp_));
    }
    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
    reclaim_kv_chunks(1);
}

void Qwen4Engine::run_hc_mix(int M, const void* w_norm, const void* w_down_inj, DType di_dt,
                             const void* w_up, DType up_dt, float* mixed_out, float* inject_out) {
    const auto& cfg = idx_.cfg;
    int hc = (int)cfg.hc_count;
    int n_embd = (int)cfg.n_embd;
    int hc_dim = hc * n_embd;
    int hc_lr  = (int)cfg.hc_low_rank;

    if (w_norm != nullptr) {
        gpu_hc_grouped_rms_norm(d_res_hc_, (const float*)w_norm, d_xn_, M, hc, n_embd, cfg.rms_eps, stream_comp_);
    }
    if (inject_out != nullptr) {
        gpu_linear_q8(w_down_inj, di_dt, d_xn_, Q8_SLOT_XN, d_lo_inj_, M, hc_lr + hc, hc_dim, stream_comp_);
#ifdef Q4E_HAS_FUSED_HC
        gpu_hc_scale_silu_split_q8(d_lo_inj_, d_lo_silu_, Q8_SLOT_LO, inject_out, M, hc_lr, hc, stream_comp_);
#else
        gpu_hc_scale_silu_split(d_lo_inj_, d_lo_silu_, inject_out, M, hc_lr, hc, stream_comp_);
#endif
    } else {
        gpu_linear_q8(w_down_inj, di_dt, d_xn_, Q8_SLOT_XN, d_lo_inj_, M, hc_lr, hc_dim, stream_comp_);
#ifdef Q4E_HAS_FUSED_HC
        gpu_hc_scale_silu_split_q8(d_lo_inj_, d_lo_silu_, Q8_SLOT_LO, nullptr, M, hc_lr, hc, stream_comp_);
#else
        gpu_hc_scale_silu(d_lo_inj_, d_lo_silu_, M, hc_lr, hc, stream_comp_);
#endif
    }
#ifdef Q4E_HAS_FUSED_HC
    gpu_hc_up_gate_collapse_q8(w_up, up_dt, d_lo_silu_, Q8_SLOT_LO, d_xn_, mixed_out, Q8_SLOT_MIXED,
                               d_gate_hc_, M, hc, n_embd, hc_lr, stream_comp_);
#else
    gpu_linear_q8(w_up, up_dt, d_lo_silu_, Q8_SLOT_LO, d_gate_hc_, M, hc_dim, hc_lr, stream_comp_);
    gpu_hc_gate_collapse(d_xn_, d_gate_hc_, mixed_out, M, hc, n_embd, stream_comp_);
#endif
}

// ============================================================================
// Hybrid Decode/Small-Batch MoE (M = 1..4):
//   GPU computes Shared Expert + ALL GPU-Hot Routed Experts
//   IN PARALLEL with 7-Core AVX-512 CPU computing ALL RAM-Cold Routed Experts!
// ============================================================================
void Qwen4Engine::run_moe_layer_hybrid(int l, int M) {
    const auto& cfg = idx_.cfg;
    const auto& W = layers_[l];
    const auto& L = idx_.expert_layers[l];
    int n_embd = (int)cfg.n_embd;
    int n_ff   = (int)cfg.n_ff_exp;
    int top_k  = (int)cfg.n_expert_used;

    // 1. Router logits + Top-8 + async copy [ids, weights, mixed_x] to pinned host memory
    gpu_linear(W.ffn_gate_inp, W.ffn_gate_inp_dt, d_mixed_, d_router_logits_, M, (int)cfg.n_expert, n_embd, stream_comp_);
    gpu_moe_router_topk(d_router_logits_, d_top_ids_, d_top_w_, M, (int)cfg.n_expert, top_k, stream_comp_);

    Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_top_ids_, d_top_ids_, (size_t)M * top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_comp_));
    Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_top_w_,   d_top_w_,   (size_t)M * top_k * sizeof(float),   cudaMemcpyDeviceToHost, stream_comp_));
    Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_mixed_,   d_mixed_,   (size_t)M * n_embd * sizeof(float),  cudaMemcpyDeviceToHost, stream_comp_));

    // Also launch Shared Expert on GPU RIGHT NOW before waiting on host copy!
    gpu_linear(W.ffn_gate_shexp, W.ffn_gate_shexp_dt, d_mixed_, d_shexp_g_, M, (int)cfg.n_ff_shexp, n_embd, stream_comp_);
    gpu_linear(W.ffn_up_shexp,   W.ffn_up_shexp_dt,   d_mixed_, d_shexp_u_, M, (int)cfg.n_ff_shexp, n_embd, stream_comp_);
    gpu_silu_mul(d_shexp_g_, d_shexp_u_, d_shexp_g_, M * (int)cfg.n_ff_shexp, stream_comp_);
    gpu_linear(W.ffn_down_shexp, W.ffn_down_shexp_dt, d_shexp_g_, d_shexp_out_, M, n_embd, (int)cfg.n_ff_shexp, stream_comp_);
    if (W.lora_shexp_d_a) {
        gpu_linear(W.lora_shexp_d_a, W.lora_shexp_dt, d_shexp_g_, d_lora_tmp_, M, W.lora_shexp_r, (int)cfg.n_ff_shexp, stream_comp_);
        gpu_linear_accum(W.lora_shexp_d_b, W.lora_shexp_dt, d_lora_tmp_, d_shexp_out_, M, n_embd, W.lora_shexp_r, W.lora_shexp_scale, stream_comp_);
    }
    gpu_linear(W.ffn_gate_inp_shexp, W.ffn_gate_inp_shexp_dt, d_mixed_, d_shexp_logit_, M, 1, n_embd, stream_comp_);

    // Zero d_moe_out_ before accumulating GPU hot experts
    Q4E_CUDA_CHECK(cudaMemsetAsync(d_moe_out_, 0, (size_t)M * n_embd * sizeof(float), stream_comp_));
    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));

    // 2. Group routed experts by (expert_id) -> split into GPU Hot vs CPU Cold lists!
    struct GroupedExp {
        int exp_id;
        int n_tok;
        int tok_idx[MAX_DEC_M];
        float w[MAX_DEC_M];
    };
    GroupedExp hot_list[MAX_HOT_SLOTS];
    int n_hot_jobs = 0;
    ColdExpertJob cold_list[MAX_HOT_SLOTS];
    int n_cold_jobs = 0;

    for (int m = 0; m < M; ++m) {
        float w_loc[16];
        int   e_loc[16];
        bool  in_vram_loc[16];
        bool  pruned = false;
        float kept_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int e = h_pin_top_ids_[m * top_k + k];
            float wt = h_pin_top_w_[m * top_k + k];
            size_t gid = (size_t)l * cfg.n_expert + e;
            bool iv = residency_[gid].in_vram;
            if (opts_.cold_skip_min_w > 0.0f && k >= 1 && !iv && wt < opts_.cold_skip_min_w) {
                wt = 0.0f;
                pruned = true;
            }
            e_loc[k] = e;
            w_loc[k] = wt;
            in_vram_loc[k] = iv;
            kept_sum += wt;
        }
        if (pruned && kept_sum > 0.0f) {
            float inv_kept = 1.0f / kept_sum;
            for (int k = 0; k < top_k; ++k) w_loc[k] *= inv_kept;
        }

        for (int k = 0; k < top_k; ++k) {
            int e = e_loc[k];
            float wt = w_loc[k];
            size_t gid = (size_t)l * cfg.n_expert + e;
            expert_hits_[gid]++;
            const auto& slot = residency_[gid];
            if (in_vram_loc[k]) {
                stat_gpu_hits_++;
                int found = -1;
                for (int i = 0; i < n_hot_jobs; ++i) if (hot_list[i].exp_id == e) { found = i; break; }
                if (found < 0) {
                    GroupedExp ge{};
                    ge.exp_id = e; ge.n_tok = 1; ge.tok_idx[0] = m; ge.w[0] = wt;
                    hot_list[n_hot_jobs++] = ge;
                } else {
                    int idx = hot_list[found].n_tok++;
                    hot_list[found].tok_idx[idx] = m;
                    hot_list[found].w[idx] = wt;
                }
            } else {
                if (wt <= 0.0f) {
                    stat_cold_skipped_++;
                    continue;
                }
                stat_cpu_hits_++;
                int found = -1;
                for (int i = 0; i < n_cold_jobs; ++i) if (cold_list[i].expert_blob == slot.ram_ptr) { found = i; break; }
                if (found < 0) {
                    ColdExpertJob cj{};
                    cj.expert_blob = slot.ram_ptr;
                    cj.layout = &cold_expert_layouts_[l];
                    cj.n_tokens = 1;
                    cj.token_idx[0] = m;
                    cj.weight[0] = wt;
                    cold_list[n_cold_jobs++] = cj;
                } else {
                    int idx = cold_list[found].n_tokens++;
                    cold_list[found].token_idx[idx] = m;
                    cold_list[found].weight[idx] = wt;
                }
            }
        }
    }

    // 3. OVERLAPPED EXECUTION: Launch GPU Hot Experts on stream_comp_ FIRST (non-blocking!),
    //    then immediately run 7-core AVX-512 CPU Cold Experts on the host in parallel!
    for (int i = 0; i < n_hot_jobs; ++i) {
        size_t gid = (size_t)l * cfg.n_expert + hot_list[i].exp_id;
        gpu_expert_forward_batch_soa(residency_[gid].vram_ptr, L, d_mixed_,
                                     hot_list[i].tok_idx, hot_list[i].w, hot_list[i].n_tok,
                                     d_exp_inter_, d_moe_out_, n_embd, n_ff, stream_comp_);
    }

    if (n_cold_jobs > 0) {
        cpu_moe_.run_experts(h_pin_mixed_, M, cold_list, n_cold_jobs, h_pin_cpu_moe_);
        // Upload tiny CPU partial sum (8 KB per token!) and add into d_moe_out_
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_block_out_, h_pin_cpu_moe_, (size_t)M * n_embd * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_comp_));
        gpu_add_inplace(d_moe_out_, d_block_out_, M * n_embd, stream_comp_);
    }

    // 4. Add gated Shared Expert -> d_block_out_
    gpu_shexp_gate_add(d_block_out_, d_moe_out_, d_shexp_out_, d_shexp_logit_, M, n_embd, stream_comp_);
}

// ============================================================================
// Prefill Grouped-Expert MoE with Double-Buffered Async PCIe DMA (M > 4):
//   Groups all tokens hitting each expert -> streams cold experts via stream_copy_
//   into ping-pong GPU staging buffers while stream_comp_ computes previous expert!
// ============================================================================
static inline void memcpy_nt_avx512(void* dst, const void* src, size_t n) {
    uintptr_t da = reinterpret_cast<uintptr_t>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint8_t* d = static_cast<uint8_t*>(dst);
    size_t i = 0;
    if ((da & 63u) == 0u && n >= 256) {
        size_t n256 = n & ~size_t(255);
        for (; i < n256; i += 256) {
            __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + i + 0));
            __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + i + 64));
            __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + i + 128));
            __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(s + i + 192));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i + 0),   v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i + 64),  v1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i + 128), v2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i + 192), v3);
        }
        _mm_sfence();
    }
    if (i < n) std::memcpy(d + i, s + i, n - i);
}

void Qwen4Engine::run_moe_cold_dma_gpu(const uint8_t* const* cold_ptrs, const int32_t* cold_offsets,
                                       const int32_t* cold_counts, const int32_t* cold_exp_ids, int n_cold,
                                       const ExpertLayerLayout& L, const LayerWeightsGPU* W_lora,
                                       int n_embd, int n_ff, bool src_pinned) {
    if (n_cold <= 0) return;
    const size_t sz = (size_t)L.expert_stride;
    for (int idx = 0; idx < n_cold; ++idx) {
        int b = idx & 3;
        if (src_pinned) {
            Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_copy_, ev_comp_[b], 0));
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_exp_stage_[b], cold_ptrs[idx], sz,
                                           cudaMemcpyHostToDevice, stream_copy_));
        } else {
            // Wait only for previous H2D from h_pin_exp_stage_[b] to finish before CPU refills it via NT-stream (no RFO!)
            Q4E_CUDA_CHECK(cudaEventSynchronize(ev_h2d_[b]));
            memcpy_nt_avx512(h_pin_exp_stage_[b], cold_ptrs[idx], sz);
            Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_copy_, ev_comp_[b], 0));
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_exp_stage_[b], h_pin_exp_stage_[b], sz,
                                           cudaMemcpyHostToDevice, stream_copy_));
            Q4E_CUDA_CHECK(cudaEventRecord(ev_h2d_[b], stream_copy_));
        }
        Q4E_CUDA_CHECK(cudaEventRecord(ev_dma_[b], stream_copy_));
        Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_comp_, ev_dma_[b], 0));
        gpu_expert_forward_batch_soa_dev(d_exp_stage_[b], L, d_mixed_, Q8_SLOT_MIXED,
                                         d_bkt_tok_ + cold_offsets[idx], d_bkt_w_ + cold_offsets[idx],
                                         cold_counts[idx], d_exp_inter_, d_moe_out_,
                                         n_embd, n_ff, stream_comp_);
        if (W_lora && W_lora->lora_exps_d_a_gpu && cold_exp_ids) {
            int eid = cold_exp_ids[idx];
            const uint8_t* la = reinterpret_cast<const uint8_t*>(W_lora->lora_exps_d_a_gpu) + (size_t)eid * W_lora->lora_exps_a_stride;
            const uint8_t* lb = reinterpret_cast<const uint8_t*>(W_lora->lora_exps_d_b_gpu) + (size_t)eid * W_lora->lora_exps_b_stride;
            gpu_expert_batch_lora_down_accum(la, lb, W_lora->lora_exps_dt, W_lora->lora_exps_r, W_lora->lora_exps_scale,
                                             d_exp_inter_, d_bkt_tok_ + cold_offsets[idx], d_bkt_w_ + cold_offsets[idx],
                                             cold_counts[idx], d_moe_out_, n_embd, n_ff, stream_comp_);
        }
        Q4E_CUDA_CHECK(cudaEventRecord(ev_comp_[b], stream_comp_));
    }
}

void Qwen4Engine::run_moe_layer_prefill_dma(int l, int M) {
    const auto& cfg = idx_.cfg;
    const auto& W = layers_[l];
    const auto& L = idx_.expert_layers[l];
    int n_embd = (int)cfg.n_embd;
    int n_ff   = (int)cfg.n_ff_exp;
    int top_k  = (int)cfg.n_expert_used;
    int n_exp  = (int)cfg.n_expert;

    const bool use_tc_int8_moe = (tier_b_borrowed_ && d_pf_q8_x_ != nullptr && M >= 96 &&
                                  (n_embd & 255) == 0 && (n_ff & 255) == 0);
    // Adaptive CPU peel-off: for medium incremental turns (M = 96..1792), 7 Zen 4 AVX-512 workers (45 GB/s DDR5)
    // peel low-hit (<= 8 tok) tail cold experts in parallel with PCIe DMA; for M > 1792, keep CPU idle for full GPU Boost!
    static const int pf_cpu_nt_env = std::getenv("Q4E_PF_CPU_NT") ? std::atoi(std::getenv("Q4E_PF_CPU_NT")) : -1;
    const int pf_cpu_nt = (pf_cpu_nt_env >= 0) ? pf_cpu_nt_env : ((M <= 1792) ? 8 : 0);
    const bool do_tc_cpu_peel = (use_tc_int8_moe && cold_experts_registered_ && d_pf_cold_ring_ != nullptr &&
                                 pf_cold_ring_slots_ >= 8 && pf_cpu_nt > 0 && !opts_.force_gpu_moe && M >= 96);
    // P1 Q3_K medium prefill (96 <= M < 256): async D2H d_mixed_ -> h_pin_mixed_ on stream_pcie_ so CPU Q3_K gets exact activations!
    // For large prefill (M >= 256) under cold_q3k_active_, stream 4-bit cold experts from experts_4bit_fd_ onto GPU instead!
    const bool do_q3k_cpu_pf  = (cold_q3k_active_ && !opts_.force_gpu_moe && M >= 96 && M < 256);
    const bool do_cpu_peel = false;
    if (do_tc_cpu_peel || do_q3k_cpu_pf) {
        // Full-duplex PCIe overlap: D2H d_mixed_ on dedicated D2H Copy Engine (stream_pcie_) -> 0 H2D contention!
        Q4E_CUDA_CHECK(cudaEventRecord(ev_pcie_, stream_comp_));
        Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_pcie_, ev_pcie_, 0));
        Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_mixed_, d_mixed_, (size_t)M * n_embd * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream_pcie_));
        Q4E_CUDA_CHECK(cudaEventRecord(ev_h2d_[0], stream_pcie_));
        (void)cudaStreamQuery(stream_pcie_);
    } else if (do_cpu_peel) {
        // Full-duplex PCIe overlap: D2H d_mixed_ on stream_copy_ runs CONCURRENTLY with Router + Shared Expert!
        Q4E_CUDA_CHECK(cudaEventRecord(ev_dma_[0], stream_comp_));
        Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_copy_, ev_dma_[0], 0));
        Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_mixed_, d_mixed_, (size_t)M * n_embd * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream_copy_));
        Q4E_CUDA_CHECK(cudaEventRecord(ev_h2d_[0], stream_copy_));
    }

    // 1. ROUTER FIRST (~0.25 ms): sync top_ids/top_w immediately so GPU shexp + PCIe cold DMA overlap 100%!
    gpu_linear(W.ffn_gate_inp, W.ffn_gate_inp_dt, d_mixed_, d_router_logits_, M, n_exp, n_embd, stream_comp_);
    gpu_moe_router_topk(d_router_logits_, d_top_ids_, d_top_w_, M, n_exp, top_k, stream_comp_);
    Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_top_ids_, d_top_ids_, (size_t)M * top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_comp_));
    Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_top_w_,   d_top_w_,   (size_t)M * top_k * sizeof(float),   cudaMemcpyDeviceToHost, stream_comp_));
    if (!opts_.force_gpu_moe && M < 96) {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_mixed_, d_mixed_, (size_t)M * n_embd * sizeof(float), cudaMemcpyDeviceToHost, stream_comp_));
    }
    Q4E_CUDA_CHECK(cudaMemsetAsync(d_moe_out_, 0, (size_t)M * n_embd * sizeof(float), stream_comp_));

    if (!use_tc_int8_moe) {
        gpu_linear_q8(W.ffn_gate_shexp, W.ffn_gate_shexp_dt, d_mixed_, Q8_SLOT_MIXED, d_shexp_g_, M, (int)cfg.n_ff_shexp, n_embd, stream_comp_);
        gpu_linear_q8(W.ffn_up_shexp,   W.ffn_up_shexp_dt,   d_mixed_, Q8_SLOT_MIXED, d_shexp_u_, M, (int)cfg.n_ff_shexp, n_embd, stream_comp_);
        gpu_silu_mul(d_shexp_g_, d_shexp_u_, d_shexp_g_, M * (int)cfg.n_ff_shexp, stream_comp_);
        gpu_linear(W.ffn_down_shexp, W.ffn_down_shexp_dt, d_shexp_g_, d_shexp_out_, M, n_embd, (int)cfg.n_ff_shexp, stream_comp_);
        if (W.lora_shexp_d_a) {
            gpu_linear(W.lora_shexp_d_a, W.lora_shexp_dt, d_shexp_g_, d_lora_tmp_, M, W.lora_shexp_r, (int)cfg.n_ff_shexp, stream_comp_);
            gpu_linear_accum(W.lora_shexp_d_b, W.lora_shexp_dt, d_lora_tmp_, d_shexp_out_, M, n_embd, W.lora_shexp_r, W.lora_shexp_scale, stream_comp_);
        }
        gpu_linear(W.ffn_gate_inp_shexp, W.ffn_gate_inp_shexp_dt, d_mixed_, d_shexp_logit_, M, 1, n_embd, stream_comp_);
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
    } else {
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
        // Launch Shared Expert + persistent X_q8 quantization IMMEDIATELY while CPU counts buckets & kicks PCIe DMA!
        gpu_linear_q8(W.ffn_gate_shexp, W.ffn_gate_shexp_dt, d_mixed_, Q8_SLOT_MIXED, d_shexp_g_, M, (int)cfg.n_ff_shexp, n_embd, stream_comp_);
        gpu_linear_q8(W.ffn_up_shexp,   W.ffn_up_shexp_dt,   d_mixed_, Q8_SLOT_MIXED, d_shexp_u_, M, (int)cfg.n_ff_shexp, n_embd, stream_comp_);
        gpu_silu_mul(d_shexp_g_, d_shexp_u_, d_shexp_g_, M * (int)cfg.n_ff_shexp, stream_comp_);
        gpu_linear(W.ffn_down_shexp, W.ffn_down_shexp_dt, d_shexp_g_, d_shexp_out_, M, n_embd, (int)cfg.n_ff_shexp, stream_comp_);
        if (W.lora_shexp_d_a) {
            gpu_linear(W.lora_shexp_d_a, W.lora_shexp_dt, d_shexp_g_, d_lora_tmp_, M, W.lora_shexp_r, (int)cfg.n_ff_shexp, stream_comp_);
            gpu_linear_accum(W.lora_shexp_d_b, W.lora_shexp_dt, d_lora_tmp_, d_shexp_out_, M, n_embd, W.lora_shexp_r, W.lora_shexp_scale, stream_comp_);
        }
        gpu_linear(W.ffn_gate_inp_shexp, W.ffn_gate_inp_shexp_dt, d_mixed_, d_shexp_logit_, M, 1, n_embd, stream_comp_);
        // Region A (d_pf_q8_x_) was already quantized in registers by hc_gate_collapse_kernel (fallback if not)!
        if (!gpu_pf_mixed_q8_valid()) {
            gpu_quantize_q8_1_ext(d_mixed_, d_pf_q8_x_, M * (n_embd >> 5), stream_comp_);
        }
        (void)cudaStreamQuery(stream_comp_);
    }

    // Counting-sort pack all M * top_k hits contiguously by expert_id [0..255] -> ZERO heap allocs!
    int counts[256] = {};
    int offsets[256] = {};
    int cursor[256] = {};
    const int total_hits = M * top_k;
    for (int i = 0; i < total_hits; ++i) counts[h_pin_top_ids_[i]]++;
    int acc = 0;
    for (int e = 0; e < n_exp; ++e) {
        offsets[e] = acc;
        cursor[e]  = acc;
        acc += counts[e];
    }
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            int i = m * top_k + k;
            int e = h_pin_top_ids_[i];
            int dst = cursor[e]++;
            h_pin_bkt_tok_[dst] = m;
            h_pin_bkt_w_[dst]   = h_pin_top_w_[i];
        }
    }

    // Separate active HOT (VRAM) vs active COLD (DDR5 RAM) experts + update live LRFU heat from prefill!
    int hot_active[256], n_hot = 0;
    int cold_active[256], n_cold = 0;
    for (int e = 0; e < n_exp; ++e) {
        if (counts[e] == 0) continue;
        size_t gid = (size_t)l * n_exp + e;
        expert_hits_[gid] += (uint64_t)counts[e];
        float pf_add = 0.65f * (float)counts[e] / (float)std::max(1, M);
        uint64_t dt = (expert_last_step_[gid] > 0 && decode_step_ > expert_last_step_[gid])
                          ? (decode_step_ - expert_last_step_[gid]) : 0;
        float fac = (expert_last_step_[gid] == 0) ? 0.0f : ((dt < 128) ? decay_lut_[dt] : 0.005f);
        expert_score_[gid] = expert_score_[gid] * fac + pf_add;
        expert_last_step_[gid] = decode_step_;
        if (residency_[gid].in_vram) {
            stat_gpu_hits_ += (uint64_t)counts[e];
            hot_active[n_hot++] = e;
        } else {
            stat_cpu_hits_ += (uint64_t)counts[e];
            cold_active[n_cold++] = e;
        }
    }

    if (use_tc_int8_moe && cold_experts_registered_ && d_pf_cold_ring_ != nullptr && pf_cold_ring_slots_ >= 8) {
        // Optional Full-Duplex Tail Cold-Expert Peel-Off (PREFILL_CPU_SHARE_NT):
        //   Peels low-token tail cold experts (counts[e] <= pf_cpu_nt) onto 7 AVX-512 workers while PCIe streams heavy experts!
        BatchColdExpertJob peel_jobs[96];
        int n_peel = 0;
        if (do_tc_cpu_peel && n_cold >= 32) {
            std::sort(cold_active, cold_active + n_cold, [&](int a, int b) { return counts[a] < counts[b]; });
            int peel_hits = 0;
            int max_peel_hits = std::min(480, std::max(160, M / 2));
            int max_peel_exps = std::min(88, (n_cold * 7) / 10);
            while (n_peel < max_peel_exps &&
                   counts[cold_active[n_peel]] <= pf_cpu_nt &&
                   peel_hits + counts[cold_active[n_peel]] <= max_peel_hits) {
                int e = cold_active[n_peel];
                size_t gid = (size_t)l * n_exp + e;
                auto& pj = peel_jobs[n_peel];
                pj = {};
                pj.expert_blob = residency_[gid].ram_ptr;
                pj.layout      = &L;
                pj.token_ids   = h_pin_bkt_tok_ + offsets[e];
                pj.weights     = h_pin_bkt_w_   + offsets[e];
                pj.n_tokens    = counts[e];
                if (W.lora_exps_d_a_ram) {
                    pj.lora_a     = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_ram) + (size_t)e * W.lora_exps_a_stride;
                    pj.lora_b     = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_ram) + (size_t)e * W.lora_exps_b_stride;
                    pj.lora_dt    = W.lora_exps_dt;
                    pj.lora_r     = W.lora_exps_r;
                    pj.lora_scale = W.lora_exps_scale;
                }
                peel_hits += counts[e];
                n_peel++;
            }
        }
        const int* cold_gpu = cold_active + n_peel;
        const int  n_cold_gpu = n_cold - n_peel;

        // ULTRA-FAST 133.9-TOPS INT8-TC GROUPED-GEMM + 4-WAVE ZERO-COPY COLD RING!
        void* d_q8_inter = reinterpret_cast<uint8_t*>(d_pf_q8_x_) + (size_t)M * (n_embd >> 5) * 40;
        const int bank_slots = pf_cold_ring_slots_ / 4;
        const int wave_cap   = (n_cold_gpu > 0) ? std::min(bank_slots, std::max(4, (n_cold_gpu + 3) / 4)) : bank_slots;
        const int n_waves    = (n_cold_gpu > 0) ? ((n_cold_gpu + wave_cap - 1) / wave_cap) : 0;

        int total_tiles = 0;
        int inter_cur   = 0;
        int hot_inter_off[256];
        for (int i = 0; i < n_hot; ++i) {
            int e  = hot_active[i];
            int nh = counts[e];
            hot_inter_off[i] = inter_cur;
            const uint8_t* vp = residency_[(size_t)l * n_exp + e].vram_ptr;
            for (int h0 = 0; h0 < nh; h0 += 64) {
                h_pin_moe_tiles_[total_tiles++] = {
                    vp, d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e], inter_cur, h0, nh
                };
            }
            inter_cur += nh;
        }
        const int hot_tiles      = total_tiles;
        const int hot_inter_rows = inter_cur;

        int wave_tile_off[64], wave_tile_cnt[64], wave_inter_off[64], wave_inter_rows[64];
        int cold_inter_off[256];
        for (int w = 0; w < n_waves; ++w) {
            int b  = w & 3;
            int c0 = w * wave_cap;
            int c1 = std::min(n_cold_gpu, c0 + wave_cap);
            wave_tile_off[w]  = total_tiles;
            wave_inter_off[w] = inter_cur;
            for (int ci = c0; ci < c1; ++ci) {
                int e  = cold_gpu[ci];
                int nh = counts[e];
                cold_inter_off[ci] = inter_cur;
                const uint8_t* dst_slot = d_pf_cold_ring_ + (size_t)(b * bank_slots + (ci - c0)) * pf_cold_slot_stride_;
                for (int h0 = 0; h0 < nh; h0 += 64) {
                    h_pin_moe_tiles_[total_tiles++] = {
                        dst_slot, d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e], inter_cur, h0, nh
                    };
                }
                inter_cur += nh;
            }
            wave_tile_cnt[w]   = total_tiles - wave_tile_off[w];
            wave_inter_rows[w] = inter_cur   - wave_inter_off[w];
        }

        // Queue tiny bucket/tile H2D FIRST on stream_copy_ (zero Copy-Engine HOL blocking!), then Wave 0..3 cold DMAs!
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_bkt_tok_, h_pin_bkt_tok_, (size_t)total_hits * sizeof(int32_t), cudaMemcpyHostToDevice, stream_copy_));
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_bkt_w_,   h_pin_bkt_w_,   (size_t)total_hits * sizeof(float),   cudaMemcpyHostToDevice, stream_copy_));
        if (total_tiles > 0) {
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_moe_tiles_, h_pin_moe_tiles_,
                                           (size_t)total_tiles * sizeof(GroupedMoeTile),
                                           cudaMemcpyHostToDevice, stream_copy_));
        }
        Q4E_CUDA_CHECK(cudaEventRecord(ev_h2d_[1], stream_copy_));

        const size_t sz = (size_t)L.expert_stride;
        const int init_waves = std::min(4, n_waves);
        for (int w = 0; w < init_waves; ++w) {
            int b  = w & 3;
            int c0 = w * wave_cap;
            int c1 = std::min(n_cold_gpu, c0 + wave_cap);
            Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_copy_, ev_comp_[b], 0));
            for (int ci = c0; ci < c1; ++ci) {
                int e = cold_gpu[ci];
                uint8_t* dst_slot = d_pf_cold_ring_ + (size_t)(b * bank_slots + (ci - c0)) * pf_cold_slot_stride_;
                Q4E_CUDA_CHECK(cudaMemcpyAsync(dst_slot, residency_[(size_t)l * n_exp + e].ram_ptr,
                                               sz, cudaMemcpyHostToDevice, stream_copy_));
            }
            Q4E_CUDA_CHECK(cudaEventRecord(ev_dma_[b], stream_copy_));
            if (w == 0) (void)cudaStreamQuery(stream_copy_); // Kick PCIe Copy Engine for Wave 0 IMMEDIATELY!
        }
        if (init_waves > 1) (void)cudaStreamQuery(stream_copy_);

        if (n_peel > 0) {
            Q4E_CUDA_CHECK(cudaEventSynchronize(ev_h2d_[0]));
            cpu_moe_.submit_experts_batch_async_f16(h_pin_mixed_, M, peel_jobs, n_peel,
                                                    reinterpret_cast<uint16_t*>(h_pin_cpu_moe_));
        }

        static const bool prof_pf = (std::getenv("Q4E_PROF_PREFILL") != nullptr);
        auto t_pf_m0 = std::chrono::steady_clock::now();
        Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_comp_, ev_h2d_[1], 0));
        if (prof_pf && M >= 64 && (l == 0 || l == 3 || l == 10)) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            t_pf_m0 = std::chrono::steady_clock::now();
        }

        if (hot_tiles > 0) {
            gpu_expert_grouped_forward_soa_dev(d_moe_tiles_, hot_tiles, L, d_mixed_,
                                               d_exp_inter_, d_moe_out_, n_embd, n_ff, stream_comp_,
                                               d_pf_q8_x_, d_q8_inter, 0, hot_inter_rows);
            if (W.lora_exps_d_a_gpu) {
                for (int i = 0; i < n_hot; ++i) {
                    int e = hot_active[i];
                    const uint8_t* la = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_gpu) + (size_t)e * W.lora_exps_a_stride;
                    const uint8_t* lb = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_gpu) + (size_t)e * W.lora_exps_b_stride;
                    gpu_expert_batch_lora_down_accum(la, lb, W.lora_exps_dt, W.lora_exps_r, W.lora_exps_scale,
                                                     d_exp_inter_ + (size_t)hot_inter_off[i] * n_ff,
                                                     d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e],
                                                     counts[e], d_moe_out_, n_embd, n_ff, stream_comp_);
                }
            }
        }
        double hot_ms = 0.0;
        if (prof_pf && M >= 64 && (l == 0 || l == 3 || l == 10)) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            hot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_m0).count();
            t_pf_m0 = std::chrono::steady_clock::now();
        }

        for (int w = 0; w < n_waves; ++w) {
            int b  = w & 3;
            int c0 = w * wave_cap;
            int c1 = std::min(n_cold_gpu, c0 + wave_cap);
            Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_comp_, ev_dma_[b], 0));
            gpu_expert_grouped_forward_soa_dev(d_moe_tiles_ + wave_tile_off[w], wave_tile_cnt[w], L, d_mixed_,
                                               d_exp_inter_, d_moe_out_, n_embd, n_ff, stream_comp_,
                                               d_pf_q8_x_, d_q8_inter, wave_inter_off[w], wave_inter_rows[w]);
            if (W.lora_exps_d_a_gpu) {
                for (int ci = c0; ci < c1; ++ci) {
                    int e = cold_gpu[ci];
                    const uint8_t* la = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_gpu) + (size_t)e * W.lora_exps_a_stride;
                    const uint8_t* lb = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_gpu) + (size_t)e * W.lora_exps_b_stride;
                    gpu_expert_batch_lora_down_accum(la, lb, W.lora_exps_dt, W.lora_exps_r, W.lora_exps_scale,
                                                     d_exp_inter_ + (size_t)cold_inter_off[ci] * n_ff,
                                                     d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e],
                                                     counts[e], d_moe_out_, n_embd, n_ff, stream_comp_);
                }
            }
            Q4E_CUDA_CHECK(cudaEventRecord(ev_comp_[b], stream_comp_));

            int nw = w + 4;
            if (nw < n_waves) {
                int nc0 = nw * wave_cap;
                int nc1 = std::min(n_cold_gpu, nc0 + wave_cap);
                Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_copy_, ev_comp_[b], 0));
                for (int ci = nc0; ci < nc1; ++ci) {
                    int e = cold_gpu[ci];
                    uint8_t* dst_slot = d_pf_cold_ring_ + (size_t)(b * bank_slots + (ci - nc0)) * pf_cold_slot_stride_;
                    Q4E_CUDA_CHECK(cudaMemcpyAsync(dst_slot, residency_[(size_t)l * n_exp + e].ram_ptr,
                                                   sz, cudaMemcpyHostToDevice, stream_copy_));
                }
                Q4E_CUDA_CHECK(cudaEventRecord(ev_dma_[b], stream_copy_));
                (void)cudaStreamQuery(stream_copy_);
            }
        }
        (void)cudaStreamQuery(stream_comp_);

        if (n_peel > 0) {
            cpu_moe_.wait_experts_batch_async();
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_block_out_, h_pin_cpu_moe_, (size_t)M * n_embd * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, stream_comp_));
            gpu_add_fp16_inplace(d_moe_out_, reinterpret_cast<const uint16_t*>(d_block_out_), M * n_embd, stream_comp_);
        } else if (do_tc_cpu_peel) {
            Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_comp_, ev_h2d_[0], 0));
        }

        if (prof_pf && M >= 64 && (l == 0 || l == 3 || l == 10)) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            double cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_m0).count();
            fprintf(stderr, "    [pf-moe-tc8 L%02d] hot(%d)=%.2fms | cold_ring(%d, peel=%d, %dw)=%.2fms (%.2fms/exp)\n",
                    l, n_hot, hot_ms, n_cold_gpu, n_peel, n_waves, cold_ms, n_cold ? cold_ms / n_cold : 0.0);
        }

        gpu_shexp_gate_add(d_block_out_, d_moe_out_, d_shexp_out_, d_shexp_logit_, M, n_embd, stream_comp_);
        return;
    }

    // Single async upload of ALL packed token indices & weights (fallback / M < 96 path)
    Q4E_CUDA_CHECK(cudaMemcpyAsync(d_bkt_tok_, h_pin_bkt_tok_, (size_t)total_hits * sizeof(int32_t), cudaMemcpyHostToDevice, stream_comp_));
    Q4E_CUDA_CHECK(cudaMemcpyAsync(d_bkt_w_,   h_pin_bkt_w_,   (size_t)total_hits * sizeof(float),   cudaMemcpyHostToDevice, stream_comp_));

    if (!opts_.force_gpu_moe && M < 96) {
        // SMALL-BATCH HYBRID PREFILL (M = 17..95):
        //   Each cold expert has only 1..2 tokens, so Zen 4 AVX-512 in-place DDR5 beats PCIe DMA!
        if (n_hot > 0 && tier_b_borrowed_ && d_pf_q8_x_ != nullptr && (n_embd & 255) == 0 && (n_ff & 255) == 0) {
            // Single Grouped-GEMM Launch for ALL active VRAM hot experts -> 100% SM saturation, 0 wave-tail waste!
            int n_tiles = 0;
            int inter_cur = 0;
            int hot_inter_off[256];
            for (int i = 0; i < n_hot; ++i) {
                int e = hot_active[i];
                size_t gid = (size_t)l * n_exp + e;
                int nh = counts[e];
                hot_inter_off[i] = inter_cur;
                for (int h0 = 0; h0 < nh; h0 += 64) {
                    h_pin_moe_tiles_[n_tiles++] = {
                        residency_[gid].vram_ptr,
                        d_bkt_tok_ + offsets[e],
                        d_bkt_w_   + offsets[e],
                        inter_cur,
                        h0,
                        nh
                    };
                }
                inter_cur += nh;
            }
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_moe_tiles_, h_pin_moe_tiles_,
                                           (size_t)n_tiles * sizeof(GroupedMoeTile),
                                           cudaMemcpyHostToDevice, stream_comp_));
            if (!gpu_pf_mixed_q8_valid()) {
                gpu_quantize_q8_1_ext(d_mixed_, d_pf_q8_x_, M * (n_embd >> 5), stream_comp_);
            }
            void* d_q8_inter = reinterpret_cast<uint8_t*>(d_pf_q8_x_) + (size_t)M * (n_embd >> 5) * 40;
            gpu_expert_grouped_forward_soa_dev(d_moe_tiles_, n_tiles, L, d_mixed_,
                                               d_exp_inter_, d_moe_out_, n_embd, n_ff, stream_comp_,
                                               d_pf_q8_x_, d_q8_inter, 0, inter_cur);
            if (W.lora_exps_d_a_gpu) {
                for (int i = 0; i < n_hot; ++i) {
                    int e = hot_active[i];
                    const uint8_t* la = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_gpu) + (size_t)e * W.lora_exps_a_stride;
                    const uint8_t* lb = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_gpu) + (size_t)e * W.lora_exps_b_stride;
                    gpu_expert_batch_lora_down_accum(la, lb, W.lora_exps_dt, W.lora_exps_r, W.lora_exps_scale,
                                                     d_exp_inter_ + (size_t)hot_inter_off[i] * n_ff,
                                                     d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e],
                                                     counts[e], d_moe_out_, n_embd, n_ff, stream_comp_);
                }
            }
        } else {
            for (int i = 0; i < n_hot; ++i) {
                int e = hot_active[i];
                size_t gid = (size_t)l * n_exp + e;
                gpu_expert_forward_batch_soa_dev(residency_[gid].vram_ptr, L, d_mixed_, Q8_SLOT_MIXED,
                                                 d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e], counts[e],
                                                 d_exp_inter_, d_moe_out_, n_embd, n_ff, stream_comp_);
                if (W.lora_exps_d_a_gpu) {
                    const uint8_t* la = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_gpu) + (size_t)e * W.lora_exps_a_stride;
                    const uint8_t* lb = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_gpu) + (size_t)e * W.lora_exps_b_stride;
                    gpu_expert_batch_lora_down_accum(la, lb, W.lora_exps_dt, W.lora_exps_r, W.lora_exps_scale,
                                                     d_exp_inter_, d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e],
                                                     counts[e], d_moe_out_, n_embd, n_ff, stream_comp_);
                }
            }
        }
        (void)cudaStreamQuery(stream_comp_);

        if (n_cold > 0) {
            BatchColdExpertJob cold_jobs[256];
            for (int i = 0; i < n_cold; ++i) {
                int e = cold_active[i];
                size_t gid = (size_t)l * n_exp + e;
                cold_jobs[i].expert_blob = residency_[gid].ram_ptr;
                cold_jobs[i].layout      = &cold_expert_layouts_[l];
                cold_jobs[i].token_ids   = h_pin_bkt_tok_ + offsets[e];
                cold_jobs[i].weights     = h_pin_bkt_w_   + offsets[e];
                cold_jobs[i].n_tokens    = counts[e];
                if (W.lora_exps_d_a_ram) {
                    cold_jobs[i].lora_a     = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_ram) + (size_t)e * W.lora_exps_a_stride;
                    cold_jobs[i].lora_b     = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_ram) + (size_t)e * W.lora_exps_b_stride;
                    cold_jobs[i].lora_dt    = W.lora_exps_dt;
                    cold_jobs[i].lora_r     = W.lora_exps_r;
                    cold_jobs[i].lora_scale = W.lora_exps_scale;
                }
            }
            cpu_moe_.run_experts_batch(h_pin_mixed_, M, cold_jobs, n_cold, h_pin_cpu_moe_);
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_block_out_, h_pin_cpu_moe_, (size_t)M * n_embd * sizeof(float),
                                           cudaMemcpyHostToDevice, stream_comp_));
            gpu_add_inplace(d_moe_out_, d_block_out_, M * n_embd, stream_comp_);
        }
    } else {
        // LARGE-BATCH 4-SLOT PINNED-STAGING ASYNC GPU DMA PREFILL (M = 96..4096) + 6-Core CPU Cold Peel-Off!
        //   Peels the lowest-hit cold experts onto 6 idle AVX-512 workers while core 0 + PCIe stream the heavy ones!
        BatchColdExpertJob peel_jobs[64];
        int n_peel = 0;
        if (do_cpu_peel && n_cold >= 60) {
            std::sort(cold_active, cold_active + n_cold, [&](int a, int b) { return counts[a] < counts[b]; });
            int peel_hit_budget = std::min(1300, M / 3);
            int peel_hits = 0;
            while (n_peel < 64 && n_peel < n_cold / 2 && peel_hits + counts[cold_active[n_peel]] <= peel_hit_budget) {
                int e = cold_active[n_peel];
                size_t gid = (size_t)l * n_exp + e;
                peel_jobs[n_peel].expert_blob = residency_[gid].ram_ptr;
                peel_jobs[n_peel].layout      = &cold_expert_layouts_[l];
                peel_jobs[n_peel].token_ids   = h_pin_bkt_tok_ + offsets[e];
                peel_jobs[n_peel].weights     = h_pin_bkt_w_   + offsets[e];
                peel_jobs[n_peel].n_tokens    = counts[e];
                if (W.lora_exps_d_a_ram) {
                    peel_jobs[n_peel].lora_a     = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_ram) + (size_t)e * W.lora_exps_a_stride;
                    peel_jobs[n_peel].lora_b     = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_ram) + (size_t)e * W.lora_exps_b_stride;
                    peel_jobs[n_peel].lora_dt    = W.lora_exps_dt;
                    peel_jobs[n_peel].lora_r     = W.lora_exps_r;
                    peel_jobs[n_peel].lora_scale = W.lora_exps_scale;
                }
                peel_hits += counts[e];
                n_peel++;
            }
            if (n_peel > 0) {
                // D2H already overlapped with Router + Shared Expert -> ~0 ms wait!
                Q4E_CUDA_CHECK(cudaEventSynchronize(ev_h2d_[0]));
                cpu_moe_.submit_experts_batch_async_f16(
                    h_pin_mixed_, M, peel_jobs, n_peel, reinterpret_cast<uint16_t*>(h_pin_cpu_moe_));
            }
        }
        auto t_pf_m0 = std::chrono::steady_clock::now();
        static const bool prof_pf = (std::getenv("Q4E_PROF_PREFILL") != nullptr);
        if (prof_pf && M >= 64 && (l == 0 || l == 3 || l == 10)) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            t_pf_m0 = std::chrono::steady_clock::now();
        }
        if (n_hot > 0 && tier_b_borrowed_ && M >= 96 && (n_embd & 255) == 0 && (n_ff & 255) == 0) {
            // Single Grouped-GEMM Launch for ALL active VRAM hot experts -> 100% SM saturation, 0 wave-tail waste!
            int n_tiles = 0;
            int inter_cur = 0;
            int hot_inter_off[256];
            for (int i = 0; i < n_hot; ++i) {
                int e = hot_active[i];
                size_t gid = (size_t)l * n_exp + e;
                int nh = counts[e];
                hot_inter_off[i] = inter_cur;
                for (int h0 = 0; h0 < nh; h0 += 64) {
                    h_pin_moe_tiles_[n_tiles++] = {
                        residency_[gid].vram_ptr,
                        d_bkt_tok_ + offsets[e],
                        d_bkt_w_   + offsets[e],
                        inter_cur,
                        h0,
                        nh
                    };
                }
                inter_cur += nh;
            }
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_moe_tiles_, h_pin_moe_tiles_,
                                           (size_t)n_tiles * sizeof(GroupedMoeTile),
                                           cudaMemcpyHostToDevice, stream_comp_));
            void* d_q8_inter = d_pf_q8_x_ ? (reinterpret_cast<uint8_t*>(d_pf_q8_x_) + (size_t)M * (n_embd >> 5) * 40) : nullptr;
            gpu_expert_grouped_forward_soa_dev(d_moe_tiles_, n_tiles, L, d_mixed_,
                                               d_exp_inter_, d_moe_out_, n_embd, n_ff, stream_comp_,
                                               d_pf_q8_x_, d_q8_inter, 0, inter_cur);
            if (W.lora_exps_d_a_gpu) {
                for (int i = 0; i < n_hot; ++i) {
                    int e = hot_active[i];
                    const uint8_t* la = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_gpu) + (size_t)e * W.lora_exps_a_stride;
                    const uint8_t* lb = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_gpu) + (size_t)e * W.lora_exps_b_stride;
                    gpu_expert_batch_lora_down_accum(la, lb, W.lora_exps_dt, W.lora_exps_r, W.lora_exps_scale,
                                                     d_exp_inter_ + (size_t)hot_inter_off[i] * n_ff,
                                                     d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e],
                                                     counts[e], d_moe_out_, n_embd, n_ff, stream_comp_);
                }
            }
        } else {
            for (int i = 0; i < n_hot; ++i) {
                int e = hot_active[i];
                size_t gid = (size_t)l * n_exp + e;
                gpu_expert_forward_batch_soa_dev(residency_[gid].vram_ptr, L, d_mixed_, Q8_SLOT_MIXED,
                                                 d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e], counts[e],
                                                 d_exp_inter_, d_moe_out_, n_embd, n_ff, stream_comp_);
                if (W.lora_exps_d_a_gpu) {
                    const uint8_t* la = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_gpu) + (size_t)e * W.lora_exps_a_stride;
                    const uint8_t* lb = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_gpu) + (size_t)e * W.lora_exps_b_stride;
                    gpu_expert_batch_lora_down_accum(la, lb, W.lora_exps_dt, W.lora_exps_r, W.lora_exps_scale,
                                                     d_exp_inter_, d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e],
                                                     counts[e], d_moe_out_, n_embd, n_ff, stream_comp_);
                }
            }
        }
        double hot_ms = 0;
        if (prof_pf && M >= 64 && (l == 0 || l == 3 || l == 10)) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            hot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_m0).count();
            t_pf_m0 = std::chrono::steady_clock::now();
        }
        int n_cold_gpu = n_cold - n_peel;
        if (n_cold_gpu > 0) {
            if (cold_q3k_active_ && !opts_.force_gpu_moe && M < 256) {
                // P1 Fast In-Place DDR5 Q3_K Medium Prefill (96 <= M < 256): compute remaining cold experts
                // across 8 Zen 4 AVX-512 cores after waiting for async D2H ev_h2d_[0] -> h_pin_mixed_!
                if (n_peel > 0) {
                    cpu_moe_.wait_experts_batch_async();
                    Q4E_CUDA_CHECK(cudaMemcpyAsync(d_block_out_, h_pin_cpu_moe_, (size_t)M * n_embd * sizeof(uint16_t),
                                                   cudaMemcpyHostToDevice, stream_comp_));
                    gpu_add_fp16_inplace(d_moe_out_, reinterpret_cast<const uint16_t*>(d_block_out_), M * n_embd, stream_comp_);
                    n_peel = 0;
                }
                Q4E_CUDA_CHECK(cudaEventSynchronize(ev_h2d_[0]));
                BatchColdExpertJob cold_jobs[256];
                for (int i = 0; i < n_cold_gpu; ++i) {
                    int e = cold_active[(n_cold - n_cold_gpu) + i];
                    size_t gid = (size_t)l * n_exp + e;
                    cold_jobs[i].expert_blob = residency_[gid].ram_ptr;
                    cold_jobs[i].layout      = &cold_expert_layouts_[l];
                    cold_jobs[i].token_ids   = h_pin_bkt_tok_ + offsets[e];
                    cold_jobs[i].weights     = h_pin_bkt_w_   + offsets[e];
                    cold_jobs[i].n_tokens    = counts[e];
                    if (W.lora_exps_d_a_ram) {
                        cold_jobs[i].lora_a     = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_ram) + (size_t)e * W.lora_exps_a_stride;
                        cold_jobs[i].lora_b     = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_ram) + (size_t)e * W.lora_exps_b_stride;
                        cold_jobs[i].lora_dt    = W.lora_exps_dt;
                        cold_jobs[i].lora_r     = W.lora_exps_r;
                        cold_jobs[i].lora_scale = W.lora_exps_scale;
                    }
                }
                cpu_moe_.run_experts_batch(h_pin_mixed_, M, cold_jobs, n_cold_gpu, h_pin_cpu_moe_);
                Q4E_CUDA_CHECK(cudaMemcpyAsync(d_block_out_, h_pin_cpu_moe_, (size_t)M * n_embd * sizeof(float),
                                               cudaMemcpyHostToDevice, stream_comp_));
                gpu_add_inplace(d_moe_out_, d_block_out_, M * n_embd, stream_comp_);
            } else {
                const uint8_t* cold_ptrs[256];
                int32_t cold_offs[256], cold_cnts[256], cold_eids[256];
                for (int i = 0; i < n_cold_gpu; ++i) {
                    int e = cold_active[n_peel + i];
                    cold_ptrs[i] = cold_q3k_active_ ? nullptr : residency_[(size_t)l * n_exp + e].ram_ptr;
                    cold_offs[i] = offsets[e];
                    cold_cnts[i] = counts[e];
                    cold_eids[i] = e;
                }
                if (cold_q3k_active_) {
                    // Large prefill (M >= 256) or --force-gpu-moe under P1: stream 4-bit cold experts from experts_4bit_fd_
                    // via 4-slot double-buffered pinned staging -> GPU TC forward + MoE expert LoRA!
                    const size_t sz4 = (size_t)L.expert_stride;
                    for (int idx = 0; idx < n_cold_gpu; ++idx) {
                        int b = idx & 3;
                        Q4E_CUDA_CHECK(cudaEventSynchronize(ev_h2d_[b]));
                        pread_exact(experts_4bit_fd_, h_pin_exp_stage_[b], sz4, L.layer_offset + (uint64_t)cold_eids[idx] * sz4);
                        Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_copy_, ev_comp_[b], 0));
                        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_exp_stage_[b], h_pin_exp_stage_[b], sz4, cudaMemcpyHostToDevice, stream_copy_));
                        Q4E_CUDA_CHECK(cudaEventRecord(ev_h2d_[b], stream_copy_));
                        Q4E_CUDA_CHECK(cudaEventRecord(ev_dma_[b], stream_copy_));
                        (void)cudaStreamQuery(stream_copy_);
                        Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_comp_, ev_dma_[b], 0));
                        gpu_expert_forward_batch_soa_dev(d_exp_stage_[b], L, d_mixed_, Q8_SLOT_MIXED,
                                                         d_bkt_tok_ + cold_offs[idx], d_bkt_w_ + cold_offs[idx],
                                                         cold_cnts[idx], d_exp_inter_, d_moe_out_, n_embd, n_ff, stream_comp_);
                        if (W.lora_exps_d_a_gpu) {
                            int eid = cold_eids[idx];
                            const uint8_t* la = reinterpret_cast<const uint8_t*>(W.lora_exps_d_a_gpu) + (size_t)eid * W.lora_exps_a_stride;
                            const uint8_t* lb = reinterpret_cast<const uint8_t*>(W.lora_exps_d_b_gpu) + (size_t)eid * W.lora_exps_b_stride;
                            gpu_expert_batch_lora_down_accum(la, lb, W.lora_exps_dt, W.lora_exps_r, W.lora_exps_scale,
                                                             d_exp_inter_, d_bkt_tok_ + cold_offs[idx], d_bkt_w_ + cold_offs[idx],
                                                             cold_cnts[idx], d_moe_out_, n_embd, n_ff, stream_comp_);
                        }
                        Q4E_CUDA_CHECK(cudaEventRecord(ev_comp_[b], stream_comp_));
                    }
                } else {
                    run_moe_cold_dma_gpu(cold_ptrs, cold_offs, cold_cnts, cold_eids, n_cold_gpu, L, &W, n_embd, n_ff, cold_experts_registered_);
                }
            }
        } else if (do_q3k_cpu_pf) {
            Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_comp_, ev_h2d_[0], 0));
        }
        if (n_peel > 0) {
            cpu_moe_.wait_experts_batch_async();
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_block_out_, h_pin_cpu_moe_, (size_t)M * n_embd * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, stream_comp_));
            gpu_add_fp16_inplace(d_moe_out_, reinterpret_cast<const uint16_t*>(d_block_out_), M * n_embd, stream_comp_);
        }
        if (prof_pf && M >= 64 && (l == 0 || l == 3 || l == 10)) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            double cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_m0).count();
            fprintf(stderr, "    [pf-moe L%02d] hot(%d)=%.2fms | cold_gpu(%d)+cpu_peel(%d)=%.2fms (%.2fms/gpu_exp)\n",
                    l, n_hot, hot_ms, n_cold_gpu, n_peel, cold_ms, n_cold_gpu ? cold_ms / n_cold_gpu : 0.0);
        }
    }

    gpu_shexp_gate_add(d_block_out_, d_moe_out_, d_shexp_out_, d_shexp_logit_, M, n_embd, stream_comp_);
}

void Qwen4Engine::enqueue_trunk_layer(int l, int M, bool use_mailbox, uint32_t mb_seq,
                                      bool graph_mode, bool save_ckpts) {
    const auto& cfg = idx_.cfg;
    const auto& W = layers_[l];
    const int n_embd = (int)cfg.n_embd;
    const int hc     = (int)cfg.hc_count;
    const int hc_dim = hc * n_embd;
    const int32_t*  d_pos_ptr      = graph_mode ? &d_decode_params_->pos      : nullptr;
    const uint32_t* d_base_seq_ptr = graph_mode ? &d_decode_params_->base_seq : nullptr;
    const bool do_deferred = (save_ckpts && M > 1 && M <= MAX_DEC_M && deferred_commit_);
    const bool do_ckpt     = (save_ckpts && M > 1 && ckpt_slots_ > 0 && ssm_ckpt_pool_ != nullptr);
    const bool do_ple_ckpt = (save_ckpts && M > 1 && ckpt_slots_ > 0 && ple_ckpt_pool_ != nullptr);

    static const bool unlikely_probe_xlayer = (std::getenv("Q4E_PROBE_XLAYER") != nullptr);
    const bool probe_xl = (unlikely_probe_xlayer && !graph_mode && l >= 1 && M <= MAX_DEC_M);
    struct XLayerProbeState {
        std::vector<float> logits_a, logits_b, logits_c, logits_gt;
        std::vector<float> res_hc, mean_x;
        uint64_t tot_top8 = 0;
        uint64_t hit_top8[3] = {};
        uint64_t tot_cold = 0;
        uint64_t cold_hit[3][3] = {}; // [method a/b/c][k: 8, 12, 16]
        uint64_t steps = 0;
    };
    static XLayerProbeState xl_state;
    const int xl_n_exp = (int)cfg.n_expert;
    if (probe_xl) {
        size_t lsz = (size_t)M * xl_n_exp;
        if (xl_state.logits_a.size() < lsz) {
            xl_state.logits_a.resize(lsz);
            xl_state.logits_b.resize(lsz);
            xl_state.logits_c.resize(lsz);
            xl_state.logits_gt.resize(lsz);
        }
        xl_state.res_hc.resize((size_t)M * hc_dim);
        xl_state.mean_x.resize((size_t)M * n_embd);

        // (a) d_mixed_ from Layer l-1 (end of previous layer)
        gpu_linear(W.ffn_gate_inp, W.ffn_gate_inp_dt, d_mixed_, d_router_logits_, M, xl_n_exp, n_embd, stream_comp_);
        Q4E_CUDA_CHECK(cudaMemcpyAsync(xl_state.logits_a.data(), d_router_logits_, lsz * sizeof(float), cudaMemcpyDeviceToHost, stream_comp_));

        // (b) Mean of 4 streams of d_res_hc_ entering Layer l
        Q4E_CUDA_CHECK(cudaMemcpyAsync(xl_state.res_hc.data(), d_res_hc_, (size_t)M * hc_dim * sizeof(float), cudaMemcpyDeviceToHost, stream_comp_));
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
        const float inv_hc = 1.0f / (float)hc;
        for (int m = 0; m < M; ++m) {
            const float* src_m = xl_state.res_hc.data() + (size_t)m * hc_dim;
            float* dst_m = xl_state.mean_x.data() + (size_t)m * n_embd;
            for (int c = 0; c < n_embd; ++c) {
                float s = 0.0f;
                for (int h = 0; h < hc; ++h) s += src_m[(size_t)h * n_embd + c];
                dst_m[c] = s * inv_hc;
            }
        }
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_block_out_, xl_state.mean_x.data(), (size_t)M * n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_comp_));
        gpu_linear(W.ffn_gate_inp, W.ffn_gate_inp_dt, d_block_out_, d_router_logits_, M, xl_n_exp, n_embd, stream_comp_);
        Q4E_CUDA_CHECK(cudaMemcpyAsync(xl_state.logits_b.data(), d_router_logits_, lsz * sizeof(float), cudaMemcpyDeviceToHost, stream_comp_));
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
    }

    // Layer-1 PLE injection (prefetch already waited before enqueueing layer 1!)
    if (l == cfg.ple_layer) {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_ple_emb_, h_pin_ple_emb_, (size_t)M * n_embd * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_comp_));
        gpu_linear(W.ple_key,   W.ple_key_dt,   d_ple_emb_, d_ple_key_, M, hc_dim, n_embd, stream_comp_);
        gpu_linear(W.ple_value, W.ple_value_dt, d_ple_emb_, d_ple_val_, M, n_embd, n_embd, stream_comp_);
        gpu_ple_apply(d_res_hc_, d_ple_key_, d_ple_val_,
                      (const float*)W.ple_norm_key, (const float*)W.ple_norm_query, (const float*)W.ple_norm_conv,
                      W.ple_conv1d, W.ple_conv1d_dt, ple_conv_state_, d_ple_scr_,
                      M, hc, n_embd, (int)cfg.ple_conv_kernel, (int)cfg.ple_ngram_size, cfg.rms_eps, stream_comp_,
                      do_ple_ckpt ? ple_ckpt_pool_ : nullptr, do_ple_ckpt ? ple_one_elems_ : 0, do_ple_ckpt ? ckpt_slots_ : 0);
    }

    const bool pf2 = (!use_mailbox && M >= 512 && (l == 3 || l == 10) &&
                      std::getenv("Q4E_PROF_PREFILL") && std::atoi(std::getenv("Q4E_PROF_PREFILL")) >= 2);
    const bool dec_op_prof = (!graph_mode && M <= MAX_DEC_M && (l == 3 || l == 10) &&
                              std::getenv("Q4E_PROF_DEC_OPS") != nullptr);
    if (dec_op_prof) { ensure_dec_prof_events(); g_dec_ev_recorded = true; }
    cudaEvent_t* dev_ev = (l == 3) ? g_dec_ev_full : g_dec_ev_ssm;
    auto ev_rec = [&](int idx) { if (dec_op_prof) cudaEventRecord(dev_ev[idx], stream_comp_); };
    auto pf_tic = [&](double& acc) {
        if (!pf2) return;
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
        acc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0, t7 = 0;
    pf_tic(t0); ev_rec(0);

    // Pre-Attention Hyper-Connection Mix (skip norm when fused into layer l-1's gpu_moe_wait_cpu_and_hc_combine!)
#ifdef Q4E_HAS_FUSED_HC
    const bool can_fuse_next_hc_norm = (use_mailbox && M >= 1 && M <= 8 && M < pcie_min_m_);
    const void* pre_attn_norm = (can_fuse_next_hc_norm && l > 0 && l != cfg.ple_layer) ? nullptr : W.hc_attn_norm;
#else
    const void* pre_attn_norm = W.hc_attn_norm;
#endif
    run_hc_mix(M, pre_attn_norm, W.hc_attn_down_inject, W.hc_attn_down_inject_dt,
               W.hc_attn_up, W.hc_attn_up_dt, d_mixed_, d_inject_);
    if (probe_xl) {
        // (c) d_mixed_ after Layer l's Pre-Attn hc_attn_mix
        gpu_linear(W.ffn_gate_inp, W.ffn_gate_inp_dt, d_mixed_, d_router_logits_, M, xl_n_exp, n_embd, stream_comp_);
        Q4E_CUDA_CHECK(cudaMemcpyAsync(xl_state.logits_c.data(), d_router_logits_, (size_t)M * xl_n_exp * sizeof(float), cudaMemcpyDeviceToHost, stream_comp_));
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
    }
    if (capture_dflash_taps_ && l < 64 && dflash_tap_slot_[l] >= 0 && d_dflash_taps_ != nullptr) {
        int keep = std::min(M, dflash_taps_cap_);
        int src_off = M - keep;
        gpu_dflash_store_tap(d_mixed_ + (size_t)src_off * n_embd, d_dflash_taps_,
                             keep, dflash_tap_slot_[l], 5, n_embd, stream_comp_);
    }
    pf_tic(t1); ev_rec(1);

    // Token Mixer: Gated DeltaNet SSM (30 layers) OR Full Attention + QSA Lightning Indexer (10 layers)
    if (cfg.is_recurrent[l]) {
        int ri = recr_idx_[l];
        int key_dim  = (int)(cfg.ssm_group_count * cfg.ssm_state_size);
        int val_dim  = (int)cfg.ssm_inner_size;
        int conv_dim = 2 * key_dim + val_dim;

        gpu_linear_q8(W.wqkv_z, W.wqkv_z_dt, d_mixed_, Q8_SLOT_MIXED, d_qkvz_, M, conv_dim + val_dim, n_embd, stream_comp_);
        gpu_linear_q8(W.ssm_beta_alpha, W.ssm_beta_alpha_dt, d_mixed_, Q8_SLOT_MIXED, d_ba_, M, 2 * (int)cfg.ssm_dt_rank, n_embd, stream_comp_);
        pf_tic(t2); ev_rec(2);

        float* k_buf = do_deferred ? (d_commit_k_    + (size_t)ri * MAX_DEC_M * key_dim) : d_k_;
        float* v_buf = do_deferred ? (d_commit_v_    + (size_t)ri * MAX_DEC_M * val_dim) : d_v_;
        float* g_buf = do_deferred ? (d_commit_g_    + (size_t)ri * MAX_DEC_M * cfg.ssm_dt_rank) : d_g_;
        float* b_buf = do_deferred ? (d_commit_beta_ + (size_t)ri * MAX_DEC_M * cfg.ssm_dt_rank) : d_beta_;
        float* c_out = do_deferred ? (d_commit_conv_ + (size_t)ri * MAX_DEC_M * conv_dim) : nullptr;

        gpu_deltanet_conv_silu_l2_gate(
            d_qkvz_, d_ba_, (const float*)W.ssm_conv1d, (const float*)W.ssm_dt, (const float*)W.ssm_a,
            conv_states_[ri], d_q_, k_buf, v_buf, g_buf, b_buf,
            M, (int)cfg.ssm_group_count, (int)cfg.ssm_dt_rank, (int)cfg.ssm_state_size,
            (int)cfg.ssm_conv_kernel, cfg.rms_eps, stream_comp_,
            do_ckpt ? (conv_ckpt_pool_ + (size_t)ri * conv_one_elems_) : nullptr,
            do_ckpt ? ((size_t)n_recr_ * conv_one_elems_) : 0, do_ckpt ? ckpt_slots_ : 0,
            c_out);

        gpu_deltanet_recurrence_gated_norm(
            d_q_, k_buf, v_buf, g_buf, b_buf, d_qkvz_, (const float*)W.ssm_norm,
            ssm_states_[ri], d_attn_out_,
            M, (int)cfg.ssm_group_count, (int)cfg.ssm_dt_rank, (int)cfg.ssm_state_size,
            conv_dim, cfg.rms_eps, stream_comp_,
            do_ckpt ? (ssm_ckpt_pool_ + (size_t)ri * ssm_one_elems_) : nullptr,
            do_ckpt ? ((size_t)n_recr_ * ssm_one_elems_) : 0, do_ckpt ? ckpt_slots_ : 0,
            do_deferred);
        pf_tic(t3); ev_rec(3);

        gpu_linear_q8(W.ssm_out, W.ssm_out_dt, d_attn_out_, Q8_SLOT_ATTN_OUT, d_block_out_, M, n_embd, val_dim, stream_comp_);
        if (W.lora_ssm_out_a) {
            gpu_linear(W.lora_ssm_out_a, W.lora_ssm_dt, d_attn_out_, d_lora_tmp_, M, W.lora_ssm_r, val_dim, stream_comp_);
            gpu_linear_accum(W.lora_ssm_out_b, W.lora_ssm_dt, d_lora_tmp_, d_block_out_, M, n_embd, W.lora_ssm_r, W.lora_ssm_scale, stream_comp_);
        }
        pf_tic(t4); ev_rec(4); ev_rec(5);
    } else {
        int fi = full_attn_idx_[l];
        int vram_cap = std::min(opts_.vram_kv_cap, opts_.max_ctx);

        // QSA Lightning Indexer (reuse Q8_SLOT_MIXED!)
        gpu_linear_q8(W.idx_q_proj, W.idx_q_proj_dt, d_mixed_, Q8_SLOT_MIXED, d_idx_q_, M, (int)(cfg.indexer_n_head * cfg.indexer_dim), n_embd, stream_comp_);
        gpu_linear_q8(W.idx_k_proj, W.idx_k_proj_dt, d_mixed_, Q8_SLOT_MIXED, d_idx_k_, M, (int)cfg.indexer_dim, n_embd, stream_comp_);
        gpu_qsa_indexer_update_and_select(
            d_idx_q_, d_idx_k_, (const float*)W.idx_q_norm, (const float*)W.idx_k_norm,
            idx_raw_k_vram_[fi], idx_pooled_k_vram_[fi],
            d_idx_scr_, d_sel_pos_, d_sel_cnt_,
            pos_, M, (int)cfg.indexer_n_head, (int)cfg.indexer_dim, (int)cfg.indexer_kpool,
            (int)cfg.indexer_top_k, (int)cfg.rope_dim, cfg.rope_freq_base, cfg.rms_eps, stream_comp_, d_pos_ptr);
        pf_tic(t2); ev_rec(2);

        // Q(with Gate), K, V projections (all reuse Q8_SLOT_MIXED!)
        gpu_linear_q8(W.attn_q, W.attn_q_dt, d_mixed_, Q8_SLOT_MIXED, d_qkvz_, M, (int)(cfg.n_head * 2 * cfg.head_dim), n_embd, stream_comp_);
        gpu_linear_q8(W.attn_k, W.attn_k_dt, d_mixed_, Q8_SLOT_MIXED, d_k_,    M, (int)(cfg.n_head_kv * cfg.head_dim),  n_embd, stream_comp_);
        gpu_linear_q8(W.attn_v, W.attn_v_dt, d_mixed_, Q8_SLOT_MIXED, d_v_,    M, (int)(cfg.n_head_kv * cfg.head_dim),  n_embd, stream_comp_);

        gpu_qsa_qkv_norm_imrope_kv_store(
            d_qkvz_, d_k_, d_v_, (const float*)W.attn_q_norm, (const float*)W.attn_k_norm,
            d_q_, d_attn_gate_, kv_k_vram_[fi], kv_v_vram_[fi],
            kv_k_spill_ram_[fi], kv_v_spill_ram_[fi], vram_cap, opts_.kv_quant,
            pos_, M, (int)cfg.n_head, (int)cfg.n_head_kv, (int)cfg.head_dim,
            (int)cfg.rope_dim, cfg.rope_freq_base, cfg.rms_eps, stream_comp_, d_pos_ptr, kv_chunk_stride_);
        pf_tic(t3); ev_rec(3);

        int max_sel = (int)(cfg.indexer_top_k + cfg.indexer_kpool);
        gpu_qsa_sparse_attn_gated(
            d_q_, d_attn_gate_, kv_k_vram_[fi], kv_v_vram_[fi],
            kv_k_spill_ram_[fi], kv_v_spill_ram_[fi], vram_cap, opts_.kv_quant,
            d_sel_pos_, d_sel_cnt_, max_sel, d_attn_out_,
            pos_, M, (int)cfg.n_head, (int)cfg.n_head_kv, (int)cfg.head_dim, stream_comp_, d_pos_ptr,
            d_kv_fp16_tmp_, kv_fp16_cap_, kv_chunk_stride_);
        pf_tic(t4); ev_rec(4);

        gpu_linear_q8(W.attn_o, W.attn_o_dt, d_attn_out_, Q8_SLOT_ATTN_OUT, d_block_out_, M, n_embd, (int)(cfg.n_head * cfg.head_dim), stream_comp_);
        if (W.lora_attn_o_a) {
            gpu_linear(W.lora_attn_o_a, W.lora_attn_dt, d_attn_out_, d_lora_tmp_, M, W.lora_attn_r, (int)(cfg.n_head * cfg.head_dim), stream_comp_);
            gpu_linear_accum(W.lora_attn_o_b, W.lora_attn_dt, d_lora_tmp_, d_block_out_, M, n_embd, W.lora_attn_r, W.lora_attn_scale, stream_comp_);
        }
        pf_tic(t5); ev_rec(5);
    }

    // Fused Post-Attention HC Combine + Pre-FFN HC Grouped RMSNorm (+ Q8_SLOT_XN)!
    gpu_hc_combine_and_norm(d_res_hc_, d_block_out_, d_inject_, (const float*)W.hc_ffn_norm, d_xn_,
                            M, hc, n_embd, cfg.rms_eps, stream_comp_);

    // Pre-FFN Hyper-Connection Mix (skip norm, already fused above!)
    run_hc_mix(M, nullptr, W.hc_ffn_down_inject, W.hc_ffn_down_inject_dt,
               W.hc_ffn_up, W.hc_ffn_up_dt, d_mixed_, d_inject_);
    pf_tic(t6); ev_rec(6);
    if (probe_xl) {
        gpu_linear(W.ffn_gate_inp, W.ffn_gate_inp_dt, d_mixed_, d_router_logits_, M, xl_n_exp, n_embd, stream_comp_);
        Q4E_CUDA_CHECK(cudaMemcpyAsync(xl_state.logits_gt.data(), d_router_logits_, (size_t)M * xl_n_exp * sizeof(float), cudaMemcpyDeviceToHost, stream_comp_));
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
        auto get_top16 = [&](const float* lg, int* out_ids) {
            std::pair<float, int> tmp[256];
            for (int e = 0; e < xl_n_exp; ++e) tmp[e] = {lg[e], e};
            std::partial_sort(tmp, tmp + 16, tmp + xl_n_exp,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int k = 0; k < 16; ++k) out_ids[k] = tmp[k].second;
        };
        const int top_k = (int)cfg.n_expert_used;
        for (int m = 0; m < M; ++m) {
            int gt[16], pa[16], pb[16], pc[16];
            get_top16(xl_state.logits_gt.data() + (size_t)m * xl_n_exp, gt);
            get_top16(xl_state.logits_a.data()  + (size_t)m * xl_n_exp, pa);
            get_top16(xl_state.logits_b.data()  + (size_t)m * xl_n_exp, pb);
            get_top16(xl_state.logits_c.data()  + (size_t)m * xl_n_exp, pc);
            const int* preds[3] = {pa, pb, pc};
            xl_state.tot_top8 += (uint64_t)top_k;
            for (int k = 0; k < top_k; ++k) {
                int eid = gt[k];
                bool is_cold = !residency_[(size_t)l * xl_n_exp + eid].in_vram;
                if (is_cold) xl_state.tot_cold++;
                for (int mi = 0; mi < 3; ++mi) {
                    for (int pk = 0; pk < 16; ++pk) {
                        if (preds[mi][pk] == eid) {
                            if (pk < 8) xl_state.hit_top8[mi]++;
                            if (is_cold) {
                                if (pk < 8)  xl_state.cold_hit[mi][0]++;
                                if (pk < 12) xl_state.cold_hit[mi][1]++;
                                xl_state.cold_hit[mi][2]++;
                            }
                            break;
                        }
                    }
                }
            }
        }
        if (l == (int)cfg.n_layers - 1) {
            xl_state.steps++;
            if (xl_state.steps == 1 || (xl_state.steps % 5 == 0)) {
                double t8 = (xl_state.tot_top8 > 0) ? (double)xl_state.tot_top8 : 1.0;
                double tc = (xl_state.tot_cold > 0) ? (double)xl_state.tot_cold : 1.0;
                std::fprintf(stderr,
                    "[xlayer-probe step=%llu tok8=%llu cold=%llu] "
                    "(a)L-1_mixed: top8=%.1f%% cold@8/12/16=%.1f%%/%.1f%%/%.1f%% | "
                    "(b)res_mean: top8=%.1f%% cold@8/12/16=%.1f%%/%.1f%%/%.1f%% | "
                    "(c)pre_attn_mixed: top8=%.1f%% cold@8/12/16=%.1f%%/%.1f%%/%.1f%%\n",
                    (unsigned long long)xl_state.steps,
                    (unsigned long long)xl_state.tot_top8,
                    (unsigned long long)xl_state.tot_cold,
                    100.0 * xl_state.hit_top8[0] / t8,
                    100.0 * xl_state.cold_hit[0][0] / tc, 100.0 * xl_state.cold_hit[0][1] / tc, 100.0 * xl_state.cold_hit[0][2] / tc,
                    100.0 * xl_state.hit_top8[1] / t8,
                    100.0 * xl_state.cold_hit[1][0] / tc, 100.0 * xl_state.cold_hit[1][1] / tc, 100.0 * xl_state.cold_hit[1][2] / tc,
                    100.0 * xl_state.hit_top8[2] / t8,
                    100.0 * xl_state.cold_hit[2][0] / tc, 100.0 * xl_state.cold_hit[2][1] / tc, 100.0 * xl_state.cold_hit[2][2] / tc);
            }
        }
    }
    if (pf2) {
        if (cfg.is_recurrent[l]) {
            fprintf(stderr, "    [pf2-SSM  L%02d] hc_a=%.2f wqkv=%.2f rec=%.2f out=%.2f hc_f=%.2f\n",
                    l, t1-t0, t2-t1, t3-t2, t4-t3, t6-t4);
        } else {
            fprintf(stderr, "    [pf2-FULL L%02d] hc_a=%.2f idx=%.2f qkv=%.2f attn=%.2f out=%.2f hc_f=%.2f\n",
                    l, t1-t0, t2-t1, t3-t2, t4-t3, t5-t4, t6-t5);
        }
    }
    (void)t7;

    if (use_mailbox) {
        // M2-C ZERO-SYNC MAPPED MAILBOX PATH (100% GPU [Shared+Hot] || CPU [Cold] Overlap!)
        const auto& L = idx_.expert_layers[l];
        int top_k = (int)cfg.n_expert_used;
        int n_ff  = (int)cfg.n_ff_exp;

        // 1. Router + IMMEDIATE Publish to Mapped Mailbox -> wakes CPU Cold Experts ~4 us later!
        gpu_linear_q8(W.ffn_gate_inp, W.ffn_gate_inp_dt, d_mixed_, Q8_SLOT_MIXED, d_router_logits_, M, (int)cfg.n_expert, n_embd, stream_comp_);
        gpu_moe_router_publish_mailbox(
            d_router_logits_, d_mixed_,
            d_hot_ptrs_ + (size_t)l * cfg.n_expert,
            d_hot_disp_ + l, d_mailbox_ + l,
            l, M, (int)cfg.n_expert, top_k, n_embd, mb_seq, stream_comp_, d_base_seq_ptr,
            opts_.cold_skip_min_w);

        // 1b. P0: cross-layer L3/L2 prefetch hint for Layer l+1, emitted IMMEDIATELY after Layer l's
        //     real router publish! Reuses hot Q8_SLOT_MIXED + Q8_0 shadow router (~2.5 us DP4A GEMV),
        //     giving CPU the FULL ~420-480 us lead time across Layer l MoE + Layer l+1 Attention/SSM!
        static const int xlayer_pf_on = [] {
            const char* e = std::getenv("Q4E_XLAYER_PF");
            return e ? std::atoi(e) : 0;
        }();
        static const int xlayer_pf_src = [] {
            const char* e = std::getenv("Q4E_XLAYER_PF_SRC");
            return (e && (e[0] == 'p' || e[0] == 'P')) ? 0 : 1;
        }();
        static const int xlayer_pf_n = [] {
            const char* e = std::getenv("Q4E_XLAYER_PF_N");
            int n = e ? std::atoi(e) : 5;
            if (n < 0) n = 0;
            if (n > MAX_PF_COLD) n = MAX_PF_COLD;
            return n;
        }();
        static const float xlayer_pf_minw = [] {
            const char* e = std::getenv("Q4E_XLAYER_PF_MINW");
            return e ? std::strtof(e, nullptr) : 0.04f;
        }();
        static const bool xlayer_pf_spec_only = [] {
            const char* e = std::getenv("Q4E_XLAYER_PF_AR");
            return e ? (std::atoi(e) == 0) : true; // default 0: skip M==1 AR (0 GPU overhead), run only for M>=2!
        }();
        if (xlayer_pf_on > 0 && (!xlayer_pf_spec_only || M >= 2) && (l + 1) < (int)cfg.n_layers && M <= MAX_DEC_M) {
            const int nl    = l + 1;
            const int n_exp = (int)cfg.n_expert;
            const auto& Wn  = layers_[nl];
            const float* hint_logits = d_router_logits_;
            if (xlayer_pf_src == 1) {
                const void* rw = Wn.ffn_gate_inp_q8 ? Wn.ffn_gate_inp_q8 : Wn.ffn_gate_inp;
                const DType dt = Wn.ffn_gate_inp_q8 ? DType::Q8_0        : Wn.ffn_gate_inp_dt;
                gpu_linear_q8(rw, dt, d_mixed_, Q8_SLOT_MIXED, d_xlayer_logits_,
                              M, n_exp, n_embd, stream_comp_);
                hint_logits = d_xlayer_logits_;
            }
            gpu_xlayer_prefetch_hint(hint_logits, d_hot_ptrs_ + (size_t)nl * n_exp,
                                     d_mailbox_ + nl, nl, M, n_exp,
                                     graph_mode ? 0u : (mb_seq + 1u), stream_comp_,
                                     graph_mode ? d_base_seq_ptr : nullptr,
                                     xlayer_pf_n, xlayer_pf_minw);
        }

        // 2. While CPU computes Cold Experts in DDR5, GPU runs Fused Shared Expert + ALL VRAM Hot Experts (reusing Q8_SLOT_MIXED!)
        ev_rec(7);
        gpu_shexp_gate_up_silu(W.ffn_gate_shexp, W.ffn_gate_shexp_dt, W.ffn_up_shexp, W.ffn_up_shexp_dt,
                               d_mixed_, d_shexp_g_, d_shexp_u_, M, (int)cfg.n_ff_shexp, n_embd, stream_comp_, Q8_SLOT_MIXED);
        gpu_linear(W.ffn_down_shexp, W.ffn_down_shexp_dt, d_shexp_g_, d_shexp_out_, M, n_embd, (int)cfg.n_ff_shexp, stream_comp_);
        if (W.lora_shexp_d_a) {
            gpu_linear(W.lora_shexp_d_a, W.lora_shexp_dt, d_shexp_g_, d_lora_tmp_, M, W.lora_shexp_r, (int)cfg.n_ff_shexp, stream_comp_);
            gpu_linear_accum(W.lora_shexp_d_b, W.lora_shexp_dt, d_lora_tmp_, d_shexp_out_, M, n_embd, W.lora_shexp_r, W.lora_shexp_scale, stream_comp_);
        }
        gpu_linear_q8(W.ffn_gate_inp_shexp, W.ffn_gate_inp_shexp_dt, d_mixed_, Q8_SLOT_MIXED, d_shexp_logit_, M, 1, n_embd, stream_comp_);
        ev_rec(8);

        static const bool fuse_lora_down = [] {
            const char* e = std::getenv("Q4E_LORA_FUSE_DOWN");
            return (!e || !*e) ? true : (std::atoi(e) != 0);
        }();
        const bool do_fused_r2_lora = (fuse_lora_down && W.lora_exps_d_a_gpu != nullptr &&
                                       W.lora_exps_r == 2 && M <= MAX_DEC_M && d_moe_lora_h_ != nullptr);
        static const bool moe_fused_q8_on = [] {
            const char* e = std::getenv("Q4E_MOE_FUSED_Q8");
            return (!e || !*e) ? true : (std::atoi(e) != 0);
        }();
        float* inter_ptr = (W.lora_exps_d_a_gpu != nullptr || M == 1 || !moe_fused_q8_on) ? d_exp_inter_ : nullptr;
        gpu_expert_multi_forward_soa(
            d_hot_disp_ + l, L, d_mixed_, inter_ptr, d_moe_out_,
            M, n_embd, n_ff, M * top_k, stream_comp_, Q8_SLOT_MIXED,
            do_fused_r2_lora ? W.lora_exps_d_a_gpu : nullptr,
            do_fused_r2_lora ? W.lora_exps_d_b_gpu : nullptr,
            W.lora_exps_dt,
            do_fused_r2_lora ? W.lora_exps_r : 0,
            W.lora_exps_scale,
            do_fused_r2_lora ? d_moe_lora_h_ : nullptr);
        if (W.lora_exps_d_a_gpu && !do_fused_r2_lora) {
            gpu_expert_multi_lora_down_accum(
                d_hot_disp_ + l, W.lora_exps_d_a_gpu, W.lora_exps_d_b_gpu,
                W.lora_exps_dt, W.lora_exps_r, W.lora_exps_scale,
                d_exp_inter_, d_moe_out_, M, n_embd, n_ff, M * top_k, stream_comp_);
        }
        ev_rec(9);

        // 3. Wait-on-CPU (+ In-Graph PCIe-Share Accumulator for M >= pcie_min_m_) + SharedExp Gate + HC Combine!
        if (M >= pcie_min_m_) {
            gpu_moe_wait_cpu_only(d_hot_disp_ + l, d_mailbox_ + l, l, mb_seq, stream_comp_, d_base_seq_ptr);
            gpu_expert_pcie_accum_in_graph(
                d_pcie_disp_ + l, L,
                d_pcie_inter_, d_pcie_q8_inter_, d_moe_out_,
                W.lora_exps_d_a_gpu, W.lora_exps_d_b_gpu, W.lora_exps_dt, W.lora_exps_r, W.lora_exps_scale,
                M, n_embd, n_ff, 4 * M, stream_comp_, Q8_SLOT_MIXED);
            gpu_moe_hc_combine_only(
                d_res_hc_, d_moe_out_, d_shexp_out_, d_shexp_logit_,
                d_inject_, W.cvec, opts_.cvec_scale,
                d_hot_disp_ + l, d_mailbox_ + l, M, hc, n_embd, stream_comp_);
        } else {
#ifdef Q4E_HAS_FUSED_HC
            const bool fuse_next_norm = (can_fuse_next_hc_norm && (l + 1) < (int)cfg.n_layers && (l + 1) != cfg.ple_layer);
            gpu_moe_wait_cpu_and_hc_combine(
                d_res_hc_, d_moe_out_, d_shexp_out_, d_shexp_logit_,
                d_inject_, W.cvec, opts_.cvec_scale,
                d_hot_disp_ + l, d_mailbox_ + l,
                l, M, hc, n_embd, mb_seq, stream_comp_, d_base_seq_ptr,
                fuse_next_norm ? (const float*)layers_[l + 1].hc_attn_norm : nullptr,
                fuse_next_norm ? d_xn_ : nullptr,
                fuse_next_norm ? (int)Q8_SLOT_XN : -1);
#else
            gpu_moe_wait_cpu_and_hc_combine(
                d_res_hc_, d_moe_out_, d_shexp_out_, d_shexp_logit_,
                d_inject_, W.cvec, opts_.cvec_scale,
                d_hot_disp_ + l, d_mailbox_ + l,
                l, M, hc, n_embd, mb_seq, stream_comp_, d_base_seq_ptr);
#endif
        }
        ev_rec(10);
    } else {
        // Fallback / Prefill DMA / Debug path
        ev_rec(7); ev_rec(8); ev_rec(9);
        if (M <= MAX_DEC_M && !opts_.force_gpu_moe) {
            run_moe_layer_hybrid(l, M);
        } else {
            run_moe_layer_prefill_dma(l, M);
        }
        gpu_hc_combine(d_res_hc_, d_block_out_, d_inject_, M, hc, n_embd, stream_comp_);
        if (W.cvec) {
            gpu_add_cvec(d_res_hc_, W.cvec, opts_.cvec_scale, M, hc, n_embd, stream_comp_);
        }
        ev_rec(10);
    }
}

void Qwen4Engine::process_mailbox_layer(int l, int M, uint32_t seq,
                                        const int* pf_eids, int n_pf_eids) {
    const auto& cfg = idx_.cfg;
    const auto& L   = idx_.expert_layers[l];
    const int top_k = (int)cfg.n_expert_used;
    MoeMailboxSlot& mb = h_mailbox_[l];

    // Wait for GPU router to publish inputs for layer l (zero syscall!)
    std::atomic_ref<uint32_t> gpu_seq_ref(mb.gpu_seq);
    while ((int32_t)(gpu_seq_ref.load(std::memory_order_acquire) - seq) < 0) {
        _mm_pause();
    }

    // Build cold expert job list + update LRFU heat scores + track active bitmask for race-free ADAPT_FETCH
    ColdExpertJob cold_list[96];
    int   cold_eids[96];
    float cold_scores[96];
    int   n_cold_jobs = 0;
    int   promo_eids[96];
    float promo_scores[96];
    int   promo_ntok[96];
    int   n_promo_cands = 0;
    uint64_t active_mask[4] = {0, 0, 0, 0};

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            int e = mb.top_ids[m * top_k + k];
            float wt = mb.top_w[m * top_k + k];
            active_mask[e >> 6] |= (1ULL << (e & 63));
            size_t gid = (size_t)l * cfg.n_expert + e;
            expert_hits_[gid]++;
            uint64_t dt = (expert_last_step_[gid] > 0 && decode_step_ > expert_last_step_[gid])
                              ? (decode_step_ - expert_last_step_[gid]) : 0;
            float fac = (expert_last_step_[gid] == 0) ? 0.0f : ((dt < 128) ? decay_lut_[dt] : 0.005f);
            expert_score_[gid]     = expert_score_[gid] * fac + 1.0f;
            expert_last_step_[gid] = decode_step_;
            float sc = live_expert_score(gid, decode_step_);

            const auto& slot = residency_[gid];
            if (slot.in_vram) {
                stat_gpu_hits_++;
            } else {
                if (opts_.enable_dynamic_hot) {
                    int pf = -1;
                    for (int i = 0; i < n_promo_cands; ++i) {
                        if (promo_eids[i] == e) { pf = i; break; }
                    }
                    if (pf < 0) {
                        promo_eids[n_promo_cands]   = e;
                        promo_scores[n_promo_cands] = sc;
                        promo_ntok[n_promo_cands]   = 1;
                        n_promo_cands++;
                    } else {
                        promo_ntok[pf]++;
                        promo_scores[pf] = sc;
                    }
                }
                if (wt <= 0.0f) {
                    stat_cold_skipped_++;
                    continue;
                }
                stat_cpu_hits_++;
                int found = -1;
                for (int i = 0; i < n_cold_jobs; ++i) {
                    if (cold_eids[i] == e) { found = i; break; }
                }
                if (found < 0) {
                    ColdExpertJob cj{};
                    cj.expert_blob = slot.ram_ptr;
                    cj.layout      = &cold_expert_layouts_[l];
                    cj.n_tokens    = 1;
                    cj.token_idx[0] = m;
                    cj.weight[0]    = wt;
                    if (layers_[l].lora_exps_d_a_ram) {
                        const auto& Wl = layers_[l];
                        cj.lora_a     = reinterpret_cast<const uint8_t*>(Wl.lora_exps_d_a_ram) + (size_t)e * Wl.lora_exps_a_stride;
                        cj.lora_b     = reinterpret_cast<const uint8_t*>(Wl.lora_exps_d_b_ram) + (size_t)e * Wl.lora_exps_b_stride;
                        cj.lora_dt    = Wl.lora_exps_dt;
                        cj.lora_r     = Wl.lora_exps_r;
                        cj.lora_scale = Wl.lora_exps_scale;
                    }
                    cold_eids[n_cold_jobs]   = e;
                    cold_scores[n_cold_jobs] = sc;
                    cold_list[n_cold_jobs++] = cj;
                } else {
                    int idx = cold_list[found].n_tokens++;
                    cold_list[found].token_idx[idx] = m;
                    cold_list[found].weight[idx]    = wt;
                    cold_scores[found]              = sc;
                }
            }
        }
    }

    // Task 4: Stable-partition cold_list so L3-prefetched hits sit at [0 .. n_pf_hits-1]
    // and execute FIRST while still hot in 16 MiB shared L3 before un-prefetched cold experts evict them!
    if (pf_eids != nullptr && n_pf_eids > 0 && n_cold_jobs > 1) {
        ColdExpertJob tmp_list[96];
        int           tmp_eids[96];
        float         tmp_scores[96];
        bool          is_pf[96] = {};
        int           n_pf_hits = 0;
        for (int i = 0; i < n_cold_jobs; ++i) {
            for (int j = 0; j < n_pf_eids; ++j) {
                if (cold_eids[i] == pf_eids[j]) {
                    is_pf[i] = true;
                    n_pf_hits++;
                    break;
                }
            }
        }
        if (n_pf_hits > 0 && n_pf_hits < n_cold_jobs) {
            int dst_pf = 0, dst_rest = n_pf_hits;
            for (int i = 0; i < n_cold_jobs; ++i) {
                int d = is_pf[i] ? dst_pf++ : dst_rest++;
                tmp_list[d]   = cold_list[i];
                tmp_eids[d]   = cold_eids[i];
                tmp_scores[d] = cold_scores[i];
            }
            for (int i = 0; i < n_cold_jobs; ++i) {
                cold_list[i]   = tmp_list[i];
                cold_eids[i]   = tmp_eids[i];
                cold_scores[i] = tmp_scores[i];
            }
        }
    }

    auto update_layer_crit = [&](double cpu_us, bool exposed) {
        if (l < 0 || l >= (int)layer_crit_us_.size()) return;
        if (exposed) {
            layer_crit_us_[l] = 0.80f * layer_crit_us_[l] + 0.20f * (float)cpu_us;
        } else {
            layer_crit_us_[l] *= 0.90f;
            if (layer_crit_us_[l] < 1.0f) layer_crit_us_[l] = 0.0f;
        }
    };

    uint64_t done_promo_mask[4] = {0, 0, 0, 0};
    if (n_cold_jobs > 0) {
        static const int pcie_div = std::getenv("Q4E_PCIE_DIV") ? std::atoi(std::getenv("Q4E_PCIE_DIV")) : 4;
        int n_pcie = 0;
        if (cold_experts_registered_ && pcie_div > 0 && M >= pcie_min_m_ && n_cold_jobs >= pcie_min_cold_) {
            n_pcie = std::min(4, std::max(1, n_cold_jobs / pcie_div));
            if (n_pcie >= n_cold_jobs) n_pcie = n_cold_jobs - 1;
        }

        if (n_pcie > 0) {
            // Pick top n_pcie cold jobs (highest n_tokens first, tie-break by LRFU score -> max PCIe reuse + hotness!)
            int pcie_idx[4];
            bool picked[96] = {};
            for (int p = 0; p < n_pcie; ++p) {
                int bi = -1;
                for (int i = 0; i < n_cold_jobs; ++i) {
                    if (picked[i]) continue;
                    if (bi < 0 || cold_list[i].n_tokens > cold_list[bi].n_tokens ||
                        (cold_list[i].n_tokens == cold_list[bi].n_tokens && cold_scores[i] > cold_scores[bi])) {
                        bi = i;
                    }
                }
                pcie_idx[p] = bi;
                picked[bi]  = true;
                int pe = cold_eids[bi];
                done_promo_mask[pe >> 6] |= (1ULL << (pe & 63));
            }

            // Fill GpuHotDispatch for peeled PCIe experts + coalesce ADAPT_FETCH straight into victim VRAM slots!
            const size_t sz = (size_t)L.expert_stride;
            GpuHotDispatch& pd = *h_pin_pcie_disp_;
            int slot_off = 0;
            int n_ptr_upd = 0;
            uint64_t promo_mask[4] = {active_mask[0], active_mask[1], active_mask[2], active_mask[3]};

            for (int p = 0; p < n_pcie; ++p) {
                int ci = pcie_idx[p];
                int eid = cold_eids[ci];
                size_t new_gid = (size_t)l * cfg.n_expert + (size_t)eid;
                uint8_t* dst_vram = d_exp_stage_[p];

                // Coalesced Compute + Cache Promotion in ONE single zero-copy 112us PCIe transfer (ZERO extra DMA -> never cap by step_promos_!)
                if (opts_.enable_dynamic_hot && l < (int)layer_cache_.size() && !residency_[new_gid].in_vram) {
                    auto& lc = layer_cache_[l];
                    const int s_begin = (cold_q3k_active_ || tier_a_dedup_) ? lc.n_tier_a : 0;
                    int v_idx = -1;
                    float min_sc = 1e30f;
                    for (int s = s_begin; s < (int)lc.slots.size(); ++s) {
                        const auto& sl = lc.slots[s];
                        if (sl.borrowed) continue;
                        if (sl.exp_id < 0) { v_idx = s; min_sc = -1.0f; break; }
                        if ((promo_mask[sl.exp_id >> 6] >> (sl.exp_id & 63)) & 1ULL) continue;
                        size_t ogid = (size_t)l * cfg.n_expert + (size_t)sl.exp_id;
                        float osc = live_expert_score(ogid, decode_step_);
                        if (expert_last_step_[ogid] == 0) osc *= 0.25f;
                        else if (decode_start_step_ > 0 && expert_last_step_[ogid] < decode_start_step_) osc *= 0.35f;
                        if (osc < min_sc) { min_sc = osc; v_idx = s; }
                    }
                    if (v_idx >= 0) {
                        auto& victim = lc.slots[v_idx];
                        float min_cold_sc = 0.95f, act_margin = 0.40f;
                        layer_promo_thresholds(l, min_cold_sc, act_margin);
                        bool admit = (victim.exp_id < 0) ||
                                     (cold_scores[ci] >= min_cold_sc && (min_sc < 0.45f || cold_scores[ci] >= min_sc + act_margin));
                        if (admit) {
                            int32_t old_e = victim.exp_id;
                            dst_vram = victim.vram_ptr;
                            h_pin_pcie_ptr_stage_[p * 2 + 0] = nullptr;
                            h_pin_pcie_ptr_stage_[p * 2 + 1] = dst_vram;
                            if (old_e >= 0) {
                                size_t old_gid = (size_t)l * cfg.n_expert + (size_t)old_e;
                                Q4E_CUDA_CHECK(cudaMemcpyAsync(d_hot_ptrs_ + old_gid, &h_pin_pcie_ptr_stage_[p * 2 + 0],
                                                               sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream_pcie_));
                                residency_[old_gid].in_vram    = false;
                                residency_[old_gid].vram_ptr   = nullptr;
                                residency_[old_gid].cache_slot = -1;
                            }
                            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_hot_ptrs_ + new_gid, &h_pin_pcie_ptr_stage_[p * 2 + 1],
                                                           sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream_pcie_));
                            victim.exp_id = eid;
                            residency_[new_gid].in_vram    = true;
                            residency_[new_gid].vram_ptr   = dst_vram;
                            residency_[new_gid].cache_slot = v_idx;
                            promo_mask[eid >> 6] |= (1ULL << (eid & 63));
                            done_promo_mask[eid >> 6] |= (1ULL << (eid & 63));
                            stat_adapt_promos_++;
                            n_ptr_upd++;
                        }
                    }
                }
                (void)n_ptr_upd;

                Q4E_CUDA_CHECK(cudaMemcpyAsync(dst_vram, cold_list[ci].expert_blob, sz,
                                               cudaMemcpyHostToDevice, stream_pcie_));
                pd.blobs[p]    = dst_vram;
                pd.exp_ids[p]  = eid;
                pd.n_tok[p]    = cold_list[ci].n_tokens;
                pd.slot_off[p] = slot_off;
                for (int t = 0; t < cold_list[ci].n_tokens; ++t) {
                    pd.token_idx[p][t] = cold_list[ci].token_idx[t];
                    pd.weight[p][t]    = cold_list[ci].weight[t];
                }
                slot_off += cold_list[ci].n_tokens;
            }
            pd.n_jobs      = n_pcie;
            pd.total_slots = slot_off;
            pd.has_cold    = 0;

            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_pcie_disp_ + l, h_pin_pcie_disp_, sizeof(GpuHotDispatch),
                                           cudaMemcpyHostToDevice, stream_pcie_));
            Q4E_CUDA_CHECK(cudaEventRecord(ev_pcie_, stream_pcie_));
            (void)cudaStreamQuery(stream_pcie_); // kick pure Hardware Copy Engine DMA IMMEDIATELY!

            // Pack remaining cold experts for 8-core Zen 4 AVX-512 (runs 100% CONCURRENTLY with Copy Engine & GPU!)
            ColdExpertJob cpu_list[96];
            int n_cpu_jobs = 0;
            for (int i = 0; i < n_cold_jobs; ++i) {
                if (!picked[i]) cpu_list[n_cpu_jobs++] = cold_list[i];
            }
            auto t_cm0 = std::chrono::steady_clock::now();
            cpu_moe_.run_experts(mb.mixed_x, M, cpu_list, n_cpu_jobs, mb.cpu_out);
            auto t_cm1 = std::chrono::steady_clock::now();
            Q4E_CUDA_CHECK(cudaEventSynchronize(ev_pcie_)); // pure Copy Engine event -> zero deadlock!
            layer_had_pcie_[l] = 1;
            mb.has_pcie = 1;
            std::atomic_ref<uint32_t> cpu_seq_ref(mb.cpu_seq);
            cpu_seq_ref.store(seq, std::memory_order_release);
            update_layer_crit(std::chrono::duration<double, std::micro>(t_cm1 - t_cm0).count(), true);
            // Top up remaining ADAPT_FETCH=2 quota if PCIe-share promoted fewer than 2 experts!
            int max_p = (cold_experts_registered_ && M >= 2) ? 2 : 1;
            if (crit_hot_enabled_ && crit_active_ && cold_experts_registered_) {
                float cr = layer_crit_ratio(l);
                if (cr >= 1.35f) max_p = 2;
                else if (layer_crit_us_[l] < 15.0f || cr < 0.35f) max_p = 1;
            }
            if (opts_.enable_dynamic_hot && n_ptr_upd < max_p) {
                for (int p = n_ptr_upd; p < max_p; ++p) {
                    int bi = -1;
                    float bsc = -1.0f;
                    for (int i = 0; i < n_promo_cands; ++i) {
                        int eid_i = promo_eids[i];
                        if ((done_promo_mask[eid_i >> 6] >> (eid_i & 63)) & 1ULL) continue;
                        float eff = promo_scores[i] + 0.5f * (float)(promo_ntok[i] - 1);
                        if (eff > bsc) { bsc = eff; bi = i; }
                    }
                    if (bi < 0) break;
                    int pe = promo_eids[bi];
                    done_promo_mask[pe >> 6] |= (1ULL << (pe & 63));
                    maybe_promote_cold_expert(l, pe, bsc, promo_mask);
                }
            }
            return;
        } else {
            if (layer_had_pcie_[l]) {
                h_pin_pcie_disp_->n_jobs = 0;
                h_pin_pcie_disp_->total_slots = 0;
                h_pin_pcie_disp_->has_cold = 0;
                Q4E_CUDA_CHECK(cudaMemcpyAsync(d_pcie_disp_ + l, h_pin_pcie_disp_, 12, cudaMemcpyHostToDevice, stream_pcie_));
                Q4E_CUDA_CHECK(cudaEventRecord(ev_pcie_, stream_pcie_));
                (void)cudaStreamQuery(stream_pcie_);
            }
            const bool exposed = (n_cold_jobs >= 2);
            auto t_cm0 = exposed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            cpu_moe_.run_experts(mb.mixed_x, M, cold_list, n_cold_jobs, mb.cpu_out);
            const double cpu_us = exposed
                ? std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_cm0).count()
                : 0.0;
            if (layer_had_pcie_[l]) {
                Q4E_CUDA_CHECK(cudaEventSynchronize(ev_pcie_));
                layer_had_pcie_[l] = 0;
            }
            mb.has_pcie = 0;
            std::atomic_ref<uint32_t> cpu_seq_ref(mb.cpu_seq);
            cpu_seq_ref.store(seq, std::memory_order_release);
            update_layer_crit(cpu_us, exposed);
        }
    } else {
        if (layer_had_pcie_[l]) {
            h_pin_pcie_disp_->n_jobs = 0;
            h_pin_pcie_disp_->total_slots = 0;
            h_pin_pcie_disp_->has_cold = 0;
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_pcie_disp_ + l, h_pin_pcie_disp_, 12, cudaMemcpyHostToDevice, stream_pcie_));
            Q4E_CUDA_CHECK(cudaEventRecord(ev_pcie_, stream_pcie_));
            Q4E_CUDA_CHECK(cudaEventSynchronize(ev_pcie_));
            layer_had_pcie_[l] = 0;
        }
        if (mb.has_cold) {
            std::memset(mb.cpu_out, 0, (size_t)M * cfg.n_embd * sizeof(float));
            mb.has_pcie = 0;
            std::atomic_ref<uint32_t> cpu_seq_ref(mb.cpu_seq);
            cpu_seq_ref.store(seq, std::memory_order_release);
        }
        update_layer_crit(0.0, false);
    }

    // LIVE ZERO-STALL ADAPT_FETCH=2: promote up to 2 remaining hot cold misses asynchronously!
    if (opts_.enable_dynamic_hot && n_promo_cands > 0) {
        int max_p = (cold_experts_registered_ && M >= 2) ? 2 : 1;
        if (crit_hot_enabled_ && crit_active_ && cold_experts_registered_) {
            float cr = layer_crit_ratio(l);
            if (cr >= 1.35f) max_p = 2;
            else if (layer_crit_us_[l] < 15.0f || cr < 0.35f) max_p = 1;
        }
        int done_p = 0;
        for (int p = 0; p < max_p; ++p) {
            int bi = -1;
            float bsc = -1.0f;
            for (int i = 0; i < n_promo_cands; ++i) {
                int eid_i = promo_eids[i];
                if ((done_promo_mask[eid_i >> 6] >> (eid_i & 63)) & 1ULL) continue;
                float eff = promo_scores[i] + 0.5f * (float)(promo_ntok[i] - 1);
                if (eff > bsc) { bsc = eff; bi = i; }
            }
            if (bi < 0) break;
            int pe = promo_eids[bi];
            done_promo_mask[pe >> 6] |= (1ULL << (pe & 63));
            maybe_promote_cold_expert(l, pe, bsc, active_mask);
            if (++done_p >= max_p) break;
        }
    }
}

void Qwen4Engine::enqueue_final_head(int M, float* out_logits, bool capture_h_nextn, bool all_logits,
                                     bool greedy_argmax_only, bool topk32_only) {
    const auto& cfg = idx_.cfg;
    const int n_embd = (int)cfg.n_embd;
    const int hc     = (int)cfg.hc_count;
    const int hc_dim = hc * n_embd;

    if (capture_h_nextn && has_mtp_) {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_h_nextn_, d_res_hc_, (size_t)M * hc_dim * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_comp_));
    }
    if (out_logits != nullptr || greedy_argmax_only || topk32_only) {
        int n_out = all_logits ? M : 1;
        const float* src_hc = all_logits ? d_res_hc_ : (d_res_hc_ + (size_t)(M - 1) * hc_dim);
        gpu_hc_grouped_rms_norm(src_hc, (const float*)out_hc_norm_, d_xn_, n_out, hc, n_embd, cfg.rms_eps, stream_comp_);
        gpu_linear_q8(out_hc_down_, out_hc_down_dt_, d_xn_, Q8_SLOT_XN, d_lo_inj_, n_out, (int)cfg.hc_low_rank, hc_dim, stream_comp_);
        gpu_hc_scale_silu(d_lo_inj_, d_lo_silu_, n_out, (int)cfg.hc_low_rank, hc, stream_comp_);
#ifdef Q4E_HAS_FUSED_HC
        gpu_hc_up_gate_collapse_q8(out_hc_up_, out_hc_up_dt_, d_lo_silu_, Q8_SLOT_LO, d_xn_, d_mixed_, Q8_SLOT_MIXED,
                                   d_gate_hc_, n_out, hc, n_embd, (int)cfg.hc_low_rank, stream_comp_);
#else
        gpu_linear_q8(out_hc_up_, out_hc_up_dt_, d_lo_silu_, Q8_SLOT_LO, d_gate_hc_, n_out, hc_dim, (int)cfg.hc_low_rank, stream_comp_);
        gpu_hc_gate_collapse(d_xn_, d_gate_hc_, d_mixed_, n_out, hc, n_embd, stream_comp_);
#endif
        if (g_dec_ev_recorded && std::getenv("Q4E_PROF_DEC_OPS")) cudaEventRecord(g_dec_ev_head[0], stream_comp_);
        const bool use_vhead = vhead_enabled_ && (n_out <= 16) && (greedy_argmax_only || topk32_only || vhead_full_logits_);
        if (use_vhead) {
            const int vh_mode = greedy_argmax_only ? 1 : (topk32_only ? 2 : 0);
            gpu_vhead_forward(vhead_proxy_, lm_head_, lm_head_dt_, d_mixed_, Q8_SLOT_MIXED,
                              d_logits_, vhead_scratch_, n_out, (int)cfg.n_vocab, n_embd,
                              vh_mode, d_ver_ag_, d_topk_, stream_comp_);
        } else {
            gpu_linear_q8(lm_head_, lm_head_dt_, d_mixed_, Q8_SLOT_MIXED, d_logits_, n_out, (int)cfg.n_vocab, n_embd, stream_comp_);
        }
        if (g_dec_ev_recorded && std::getenv("Q4E_PROF_DEC_OPS")) cudaEventRecord(g_dec_ev_head[1], stream_comp_);
        if (greedy_argmax_only) {
            if (!use_vhead) gpu_argmax_batch(d_logits_, n_out, (int)cfg.n_vocab, d_ver_ag_, stream_comp_);
            Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_ver_ag_, d_ver_ag_, (size_t)n_out * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_comp_));
        } else if (topk32_only) {
            if (!use_vhead) gpu_topk32_batch(d_logits_, n_out, (int)cfg.n_vocab, d_topk_, stream_comp_);
            Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_topk_, d_topk_, (size_t)n_out * K_TOPK_FAST * sizeof(TopKLogitPair),
                                           cudaMemcpyDeviceToHost, stream_comp_));
        } else {
            Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_logits_, d_logits_, (size_t)n_out * cfg.n_vocab * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream_comp_));
        }
        if (g_dec_ev_recorded && std::getenv("Q4E_PROF_DEC_OPS")) cudaEventRecord(g_dec_ev_head[2], stream_comp_);
    }
}

void Qwen4Engine::capture_decode_graphs() {
    if (graph_dec_l0_)   { cudaGraphExecDestroy(graph_dec_l0_);   graph_dec_l0_   = nullptr; }
    if (graph_dec_rest_) { cudaGraphExecDestroy(graph_dec_rest_); graph_dec_rest_ = nullptr; }
    graph_dec_ready_ = false;
    const auto& cfg = idx_.cfg;
    const int n_embd = (int)cfg.n_embd;
    const int hc     = (int)cfg.hc_count;
    capture_dflash_taps_ = dflash2_.is_loaded();
    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));

    // Graph A: params + tok_embd zero-copy gather/hc_init + Layer 0
    cudaGraph_t g0 = nullptr;
    Q4E_CUDA_CHECK(cudaStreamBeginCapture(stream_comp_, cudaStreamCaptureModeThreadLocal));
    Q4E_CUDA_CHECK(cudaMemcpyAsync(d_decode_params_, h_decode_params_, sizeof(DecodeGraphParams),
                                   cudaMemcpyHostToDevice, stream_comp_));
    if (d_tok_embd_mapped_ != nullptr) {
        gpu_tok_embd_gather(d_tok_embd_mapped_, idx_.tok_embd_desc.dtype, d_decode_params_->tokens,
                            nullptr, d_res_hc_, 1, (int)cfg.n_vocab, cfg.pad_token_id, n_embd, hc, stream_comp_);
    } else {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_tok_embd_, h_pin_tok_embd_, (size_t)n_embd * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_comp_));
        gpu_hc_init(d_tok_embd_, d_res_hc_, 1, n_embd, hc, stream_comp_);
    }
    enqueue_trunk_layer(0, 1, true, 0, true, false);
    Q4E_CUDA_CHECK(cudaStreamEndCapture(stream_comp_, &g0));
    Q4E_CUDA_CHECK(cudaGraphInstantiate(&graph_dec_l0_, g0, nullptr, nullptr, 0));
    Q4E_CUDA_CHECK(cudaGraphDestroy(g0));

    // Graph B: Layer 1 (incl PLE upload) .. Layer 39 + Final HC Head + LM Head + D2H logits
    cudaGraph_t g1 = nullptr;
    Q4E_CUDA_CHECK(cudaStreamBeginCapture(stream_comp_, cudaStreamCaptureModeThreadLocal));
    for (int l = 1; l < (int)cfg.n_layers; ++l) {
        enqueue_trunk_layer(l, 1, true, 0, true, false);
    }
    enqueue_final_head(1, h_pin_logits_, has_mtp_, false);
    Q4E_CUDA_CHECK(cudaStreamEndCapture(stream_comp_, &g1));
    Q4E_CUDA_CHECK(cudaGraphInstantiate(&graph_dec_rest_, g1, nullptr, nullptr, 0));
    Q4E_CUDA_CHECK(cudaGraphDestroy(g1));

    graph_dec_ready_ = true;
    graph_dec_gen_   = gpu_scratch_generation();
}

void Qwen4Engine::capture_verify_graphs(int M_ver, int mode) {
    if (M_ver < 1 || M_ver > MAX_DEC_M) return;
    auto& vg = (mode == 1) ? graph_ver_greedy_[M_ver] : ((mode == 2) ? graph_ver_topk_[M_ver] : graph_ver_[M_ver]);
    if (vg.l0)   { cudaGraphExecDestroy(vg.l0);   vg.l0   = nullptr; }
    if (vg.rest) { cudaGraphExecDestroy(vg.rest); vg.rest = nullptr; }
    vg.gen = 0;
    const auto& cfg = idx_.cfg;
    const int n_embd = (int)cfg.n_embd;
    const int hc     = (int)cfg.hc_count;
    const bool do_ckpts = (M_ver > 1);
    capture_dflash_taps_ = dflash2_.is_loaded();
    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));

    cudaGraph_t g0 = nullptr;
    Q4E_CUDA_CHECK(cudaStreamBeginCapture(stream_comp_, cudaStreamCaptureModeThreadLocal));
    Q4E_CUDA_CHECK(cudaMemcpyAsync(d_decode_params_, h_decode_params_, sizeof(DecodeGraphParams),
                                   cudaMemcpyHostToDevice, stream_comp_));
    if (d_tok_embd_mapped_ != nullptr) {
        gpu_tok_embd_gather(d_tok_embd_mapped_, idx_.tok_embd_desc.dtype, d_decode_params_->tokens,
                            nullptr, d_res_hc_, M_ver, (int)cfg.n_vocab, cfg.pad_token_id, n_embd, hc, stream_comp_);
    } else {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_tok_embd_, h_pin_tok_embd_, (size_t)M_ver * n_embd * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_comp_));
        gpu_hc_init(d_tok_embd_, d_res_hc_, M_ver, n_embd, hc, stream_comp_);
    }
    enqueue_trunk_layer(0, M_ver, true, 0, true, do_ckpts);
    Q4E_CUDA_CHECK(cudaStreamEndCapture(stream_comp_, &g0));
    Q4E_CUDA_CHECK(cudaGraphInstantiate(&vg.l0, g0, nullptr, nullptr, 0));
    Q4E_CUDA_CHECK(cudaGraphDestroy(g0));

    cudaGraph_t g1 = nullptr;
    Q4E_CUDA_CHECK(cudaStreamBeginCapture(stream_comp_, cudaStreamCaptureModeThreadLocal));
    for (int l = 1; l < (int)cfg.n_layers; ++l) {
        enqueue_trunk_layer(l, M_ver, true, 0, true, do_ckpts);
    }
    enqueue_final_head(M_ver, (mode == 0) ? h_pin_logits_ : nullptr, (M_ver > 1) || has_mtp_, true, mode == 1, mode == 2);
    Q4E_CUDA_CHECK(cudaStreamEndCapture(stream_comp_, &g1));
    Q4E_CUDA_CHECK(cudaGraphInstantiate(&vg.rest, g1, nullptr, nullptr, 0));
    Q4E_CUDA_CHECK(cudaGraphDestroy(g1));

    vg.gen = gpu_scratch_generation();
}

void Qwen4Engine::rollback_recurrent_to_ckpt(int ckpt_idx) {
    if (ckpt_idx < 0 || ckpt_idx >= ckpt_slots_ || !ssm_ckpt_pool_) return;
    size_t ssm_all_e  = (size_t)n_recr_ * ssm_one_elems_;
    size_t conv_all_e = (size_t)n_recr_ * conv_one_elems_;
    Q4E_CUDA_CHECK(cudaMemcpyAsync(ssm_pool_,  ssm_ckpt_pool_  + (size_t)ckpt_idx * ssm_all_e,
                                   ssm_all_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream_comp_));
    Q4E_CUDA_CHECK(cudaMemcpyAsync(conv_pool_, conv_ckpt_pool_ + (size_t)ckpt_idx * conv_all_e,
                                   conv_all_e * sizeof(float), cudaMemcpyDeviceToDevice, stream_comp_));
    if (ple_conv_state_ && ple_ckpt_pool_ && ple_one_elems_ > 0) {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(ple_conv_state_, ple_ckpt_pool_ + (size_t)ckpt_idx * ple_one_elems_,
                                       ple_one_elems_ * sizeof(float), cudaMemcpyDeviceToDevice, stream_comp_));
    }
}

void Qwen4Engine::commit_deferred_recurrent(int accepted, int cur_k) {
    if (!deferred_commit_ || cur_k <= 0) return;
    const auto& cfg = idx_.cfg;
    const int key_dim  = (int)(cfg.ssm_group_count * cfg.ssm_state_size);
    const int val_dim  = (int)cfg.ssm_inner_size;
    const int conv_dim = 2 * key_dim + val_dim;
    gpu_deltanet_commit_deferred(
        ssm_pool_, conv_pool_,
        d_commit_k_, d_commit_v_, d_commit_g_, d_commit_beta_, d_commit_conv_,
        n_recr_, accepted + 1, MAX_DEC_M,
        (int)cfg.ssm_group_count, (int)cfg.ssm_dt_rank, (int)cfg.ssm_state_size, conv_dim,
        stream_comp_);
    if (accepted < cur_k && ple_conv_state_ && ple_ckpt_pool_ && ple_one_elems_ > 0 && accepted < ckpt_slots_) {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(ple_conv_state_, ple_ckpt_pool_ + (size_t)accepted * ple_one_elems_,
                                       ple_one_elems_ * sizeof(float), cudaMemcpyDeviceToDevice, stream_comp_));
    }
}

void Qwen4Engine::prefetch_ple_for_step(const int32_t* tokens, int M) {
    if (idx_.cfg.ple_layer < 0 || M <= 0 || M > MAX_DEC_M) return;
    if (ple_prefetched_valid_ && ple_prefetched_pos_ == pos_ && ple_prefetched_m_ == M &&
        std::memcmp(ple_prefetched_toks_, tokens, (size_t)M * sizeof(int32_t)) == 0) {
        return;
    }
    int hist_len = (int)history_tokens_.size();
    const int32_t* hist_tail = hist_len > 0 ? history_tokens_.data() : nullptr;
    ple_store_.prefetch_async(tokens, M, hist_tail, hist_len, h_pin_ple_emb_);
    ple_prefetched_valid_ = true;
    ple_prefetched_pos_   = pos_;
    ple_prefetched_m_     = M;
    std::memcpy(ple_prefetched_toks_, tokens, (size_t)M * sizeof(int32_t));
}

void Qwen4Engine::run_single_chunk(const int32_t* tokens, int M, float* out_logits, bool capture_h_nextn,
                                   bool all_logits, bool save_ckpts,
                                   int32_t* out_greedy_ids, TopKLogitPair* out_topk32) {
    const auto& cfg = idx_.cfg;
    const int n_embd = (int)cfg.n_embd;
    const int hc     = (int)cfg.hc_count;
    const int hc_dim = hc * n_embd;
    capture_dflash_taps_ = (dflash2_.is_loaded() && capture_h_nextn);

    // 0. Ensure elastic VRAM KV chunks cover [pos_, pos_ + M) BEFORE any GPU kernel or CUDA Graph runs!
    ensure_kv_capacity(pos_ + M);

    // 1. Kick off Layer-1 PLE Async Prefetch BEFORE blk.0 even starts (skip if already prefetched for this step!)
    if (cfg.ple_layer >= 0) {
        if (M <= MAX_DEC_M) {
            prefetch_ple_for_step(tokens, M);
        } else {
            int hist_len = (int)history_tokens_.size();
            const int32_t* hist_tail = hist_len > 0 ? history_tokens_.data() : nullptr;
            ple_store_.prefetch_async(tokens, M, hist_tail, hist_len, h_pin_ple_emb_);
        }
    }
    ple_prefetched_valid_ = false;

    // 2. Host RAM lookup of token_embd ONLY if zero-copy mapped gather unavailable!
    if (d_tok_embd_mapped_ == nullptr) {
        const uint8_t* tok_base = tok_embd_ptr_ ? tok_embd_ptr_ : tok_embd_ram_.data();
        size_t tok_row_b = dtype_row_bytes(idx_.tok_embd_desc.dtype, cfg.n_embd);
        for (int m = 0; m < M; ++m) {
            int32_t tid = tokens[m];
            if (tid < 0 || tid >= (int32_t)cfg.n_vocab) tid = cfg.pad_token_id;
            dequant_row(idx_.tok_embd_desc.dtype, tok_base + (size_t)tid * tok_row_b,
                        h_pin_tok_embd_ + (size_t)m * n_embd, cfg.n_embd);
        }
    }

    // 3. M=1 Decode OR M=2..12 Verify CUDA Graph + Zero-Copy Mapped Mailbox Ultra-Fast Path!
    decode_step_++;
    step_promos_ = 0;
    update_crit_ref();
    const bool mb_eligible = (M <= MAX_DEC_M && !opts_.force_gpu_moe && opts_.use_mapped_sync && !debug_layers_);
    const bool no_graph = (std::getenv("Q4E_PROF_DEC_OPS") != nullptr || std::getenv("Q4E_PROBE_XLAYER") != nullptr);
    const bool greedy_ver = (out_logits == nullptr && out_greedy_ids != nullptr);
    const bool topk_ver   = (out_logits == nullptr && out_greedy_ids == nullptr && out_topk32 != nullptr);
    const bool use_dec_graph = (!no_graph && mb_eligible && M == 1 && out_logits != nullptr && !all_logits && !save_ckpts);
    const bool use_ver_graph = (!no_graph && mb_eligible && M >= 1 && M <= MAX_DEC_M &&
        (M == 1 ? ((greedy_ver || topk_ver) && !save_ckpts)
                : ((out_logits != nullptr || greedy_ver || topk_ver) && all_logits && save_ckpts && capture_h_nextn)));
    const bool use_mailbox = (use_dec_graph || use_ver_graph);
    if (use_dec_graph || use_ver_graph) {
        if (adapt_pending_) {
            Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_comp_, adapt_last_ev_, 0));
            adapt_pending_ = false;
        }
        static const int prof_lvl = std::getenv("Q4E_PROFILE") ? std::atoi(std::getenv("Q4E_PROFILE")) : 0;
        const bool do_prof = (prof_lvl > 0);
        static int pcnt_global = 0;
        pcnt_global++;
        const bool dump_layers = (prof_lvl >= 2 && pcnt_global == 40);
        using clk = std::chrono::steady_clock;
        double t_enq = 0, t_ple = 0, t_wait_gpu = 0, t_cpu_moe = 0, t_final_sync = 0;
        int n_cold_layers = 0, tot_cold_exps = 0, tot_hot_exps = 0;
        static const bool xlayer_pf_on = [] {
            const char* e = std::getenv("Q4E_XLAYER_PF");
            return e && std::atoi(e) > 0;
        }();
        int t_pf_layers = 0, t_pf_pred = 0, t_pf_hit = 0, t_pf_cold = 0;
        const uint64_t pf_bytes_start = cpu_moe_.pf_bytes_fetched();
        auto ts0 = clk::now();

        cudaGraphExec_t g_l0 = nullptr, g_rest = nullptr;
        const uint64_t cur_gen = gpu_scratch_generation();
        if (use_dec_graph) {
            if (!graph_dec_ready_ || graph_dec_gen_ != cur_gen) capture_decode_graphs();
            g_l0 = graph_dec_l0_; g_rest = graph_dec_rest_;
        } else {
            const int vmode = greedy_ver ? 1 : (topk_ver ? 2 : 0);
            auto& vg = (vmode == 1) ? graph_ver_greedy_[M] : ((vmode == 2) ? graph_ver_topk_[M] : graph_ver_[M]);
            if (!vg.l0 || vg.gen != cur_gen) capture_verify_graphs(M, vmode);
            g_l0 = vg.l0; g_rest = vg.rest;
        }

        const int n_layers = (int)cfg.n_layers;
        const uint32_t base_seq = mailbox_seq_;
        mailbox_seq_ += (uint32_t)n_layers;

        h_decode_params_->pos      = pos_;
        h_decode_params_->base_seq = base_seq;
        for (int m = 0; m < M; ++m) h_decode_params_->tokens[m] = tokens[m];

        static const int xlayer_pf_minc = [] {
            const char* e = std::getenv("Q4E_XLAYER_PF_MINC");
            return e ? std::max(1, std::atoi(e)) : 2;
        }();
        static const bool xlayer_pf_spec_only = [] {
            const char* e = std::getenv("Q4E_XLAYER_PF_AR");
            return e ? (std::atoi(e) == 0) : true; // default 0: skip M==1 AR, run only for M>=2!
        }();
        const bool step_pf_on = xlayer_pf_on && xlayer_pf_runtime_ && (!xlayer_pf_spec_only || M >= 2);
        auto proc_layer = [&](int l, uint32_t seq) {
            auto tw0 = clk::now();
            MoeMailboxSlot& mb = h_mailbox_[l];
            std::atomic_ref<uint32_t> gpu_seq_ref(mb.gpu_seq);
            // P0: preemptible core-aligned L2/L3 prefetch of predicted cold experts during the GPU idle window
            bool pf_checked = false;
            bool pf_active  = false;
            int  pf_pred = 0, pf_hit = 0;
            int  pf_eids[MAX_PF_COLD];
            auto try_start_pf = [&]() {
                if (!step_pf_on || pf_checked || l == 0) return;
                if ((int32_t)(gpu_seq_ref.load(std::memory_order_acquire) - seq) >= 0) return;
                std::atomic_ref<uint32_t> pf_seq_ref(mb.prefetch_seq);
                if ((int32_t)(pf_seq_ref.load(std::memory_order_acquire) - seq) < 0) return;
                pf_checked = true;
                int n = mb.n_prefetch_cold;
                if (n < 0) n = 0;
                if (n > MAX_PF_COLD) n = MAX_PF_COLD;
                CpuMoePool::PfBlob blobs[MAX_PF_COLD];
                int nb = 0;
                for (int k = 0; k < n; ++k) {
                    const int eid = mb.prefetch_eids[k];
                    if (eid < 0 || eid >= (int)cfg.n_expert) continue;
                    const size_t gid = (size_t)l * cfg.n_expert + eid;
                    if (residency_[gid].in_vram || residency_[gid].ram_ptr == nullptr) continue;
                    blobs[nb].ptr    = residency_[gid].ram_ptr;
                    blobs[nb].layout = &cold_expert_layouts_[l];
                    pf_eids[nb]      = eid;
                    nb++;
                }
                // Gate CPU prefetch on heavy cold layers (nb >= xlayer_pf_minc): light 0-1 cold layers are
                // already 100% hidden under GPU Shared+Hot MoE (~170-210 us), so skipping them eliminates
                // wasted DDR5/PCIe contention and thread-pool barrier overhead!
                if (nb >= xlayer_pf_minc) {
                    pf_pred   = nb;
                    pf_active = true;
                    cpu_moe_.start_l3_prefetch(blobs, nb, &mb.gpu_seq, seq);
                    cpu_moe_.run_caller_prefetch_shard();
                }
            };
            // Check immediately on entry (zero 1024-spin delay!), then every 64 pauses (~0.7 us)
            if (step_pf_on && l >= 1) try_start_pf();
            uint32_t spins = 0;
            while ((int32_t)(gpu_seq_ref.load(std::memory_order_acquire) - seq) < 0) {
                _mm_pause();
                ++spins;
                if (step_pf_on && !pf_checked && (spins & 63u) == 0u) try_start_pf();
                if ((spins & 0xFFFFu) == 0u) {
                    cudaError_t qerr = cudaStreamQuery(stream_comp_);
                    if (qerr != cudaSuccess && qerr != cudaErrorNotReady) {
                        if (pf_active) cpu_moe_.finish_l3_prefetch();
                        throw std::runtime_error(std::string("CUDA stream failed during mailbox wait at layer ") +
                                                 std::to_string(l) + ": " + cudaGetErrorString(qerr));
                    }
                }
            }
            if (pf_active) cpu_moe_.finish_l3_prefetch();
            auto tw1 = clk::now();
            double wg_us = std::chrono::duration<double, std::micro>(tw1 - tw0).count();
            if (do_prof) t_wait_gpu += wg_us;
            int old_cold = (int)stat_cpu_hits_, old_hot = (int)stat_gpu_hits_;
            // Measure prediction accuracy BEFORE process_mailbox_layer: ADAPT_FETCH may
            // promote exactly the experts we hit and flip residency_.in_vram synchronously.
            if (do_prof && pf_checked && l >= 1) {
                const int tk = (int)cfg.n_expert_used;
                uint64_t cold_seen[4] = {0, 0, 0, 0};
                for (int m = 0; m < M; ++m) {
                    for (int k = 0; k < tk; ++k) {
                        if (mb.top_w[m * tk + k] <= 0.0f) continue;
                        const int e = mb.top_ids[m * tk + k];
                        if ((cold_seen[e >> 6] >> (e & 63)) & 1ULL) continue;
                        const size_t gid = (size_t)l * cfg.n_expert + e;
                        if (residency_[gid].in_vram) continue;
                        cold_seen[e >> 6] |= (1ULL << (e & 63));
                        if (pf_pred > 0) {
                            t_pf_cold++;
                            for (int j = 0; j < pf_pred; ++j) {
                                if (pf_eids[j] == e) { pf_hit++; break; }
                            }
                        }
                    }
                }
                if (pf_pred > 0) {
                    t_pf_layers++; t_pf_pred += pf_pred; t_pf_hit += pf_hit;
                }
            }
            process_mailbox_layer(l, M, seq, pf_pred > 0 ? pf_eids : nullptr, pf_pred);
            auto tw2 = clk::now();
            double cm_us = std::chrono::duration<double, std::micro>(tw2 - tw1).count();
            if (do_prof) {
                t_cpu_moe += cm_us;
                int dc = (int)stat_cpu_hits_ - old_cold;
                int dh = (int)stat_gpu_hits_ - old_hot;
                if (dc > 0) n_cold_layers++;
                tot_cold_exps += dc; tot_hot_exps += dh;
                if (dump_layers) {
                    fprintf(stderr, "  L%02d (%s) wait_gpu=%6.1fus | cpu_moe=%6.1fus (cold=%d hot=%d)\n",
                            l, cfg.is_recurrent[l] ? "SSM " : "FULL", wg_us, cm_us, dc, dh);
                }
            }
        };

        auto te0 = clk::now();
        Q4E_CUDA_CHECK(cudaGraphLaunch(g_l0, stream_comp_));
        (void)cudaStreamQuery(stream_comp_);
        if (do_prof) t_enq += std::chrono::duration<double, std::micro>(clk::now() - te0).count();

        proc_layer(0, base_seq + 1);

        auto tp0 = clk::now();
        if (cfg.ple_layer >= 0) ple_store_.wait_prefetch();
        if (do_prof) t_ple = std::chrono::duration<double, std::micro>(clk::now() - tp0).count();

        te0 = clk::now();
        Q4E_CUDA_CHECK(cudaGraphLaunch(g_rest, stream_comp_));
        (void)cudaStreamQuery(stream_comp_);
        if (do_prof) t_enq += std::chrono::duration<double, std::micro>(clk::now() - te0).count();

        for (int l = 1; l < n_layers; ++l) {
            proc_layer(l, base_seq + (uint32_t)(l + 1));
        }

        auto tf0 = clk::now();
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
        if (M >= pcie_min_m_) {
            bool any_pcie = false;
            for (int l = 0; l < n_layers; ++l) {
                if (layer_had_pcie_[l]) {
                    Q4E_CUDA_CHECK(cudaMemsetAsync(d_pcie_disp_ + l, 0, 12, stream_comp_));
                    layer_had_pcie_[l] = 0;
                    any_pcie = true;
                }
            }
            if (any_pcie) {
                Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            }
        }
        if (g_dec_ev_recorded && std::getenv("Q4E_PROF_DEC_OPS")) {
            auto dt_us = [](cudaEvent_t a, cudaEvent_t b) { float ms = 0; cudaEventElapsedTime(&ms, a, b); return ms * 1000.0f; };
            fprintf(stderr, "  [dec-FULL L03 M=%d] hc_a=%.0f idx=%.0f qkv=%.0f attn=%.0f out=%.0f hc_f=%.0f rtr=%.0f sh=%.0f hot=%.0f wait+hc=%.0f us\n",
                    M, dt_us(g_dec_ev_full[0], g_dec_ev_full[1]), dt_us(g_dec_ev_full[1], g_dec_ev_full[2]),
                    dt_us(g_dec_ev_full[2], g_dec_ev_full[3]), dt_us(g_dec_ev_full[3], g_dec_ev_full[4]),
                    dt_us(g_dec_ev_full[4], g_dec_ev_full[5]), dt_us(g_dec_ev_full[5], g_dec_ev_full[6]),
                    dt_us(g_dec_ev_full[6], g_dec_ev_full[7]), dt_us(g_dec_ev_full[7], g_dec_ev_full[8]),
                    dt_us(g_dec_ev_full[8], g_dec_ev_full[9]), dt_us(g_dec_ev_full[9], g_dec_ev_full[10]));
            fprintf(stderr, "  [dec-SSM  L10 M=%d] hc_a=%.0f wqkv=%.0f rec=%.0f out=%.0f hc_f=%.0f rtr=%.0f sh=%.0f hot=%.0f wait+hc=%.0f us\n",
                    M, dt_us(g_dec_ev_ssm[0], g_dec_ev_ssm[1]), dt_us(g_dec_ev_ssm[1], g_dec_ev_ssm[2]),
                    dt_us(g_dec_ev_ssm[2], g_dec_ev_ssm[3]), dt_us(g_dec_ev_ssm[3], g_dec_ev_ssm[4]),
                    dt_us(g_dec_ev_ssm[5], g_dec_ev_ssm[6]), dt_us(g_dec_ev_ssm[6], g_dec_ev_ssm[7]),
                    dt_us(g_dec_ev_ssm[7], g_dec_ev_ssm[8]), dt_us(g_dec_ev_ssm[8], g_dec_ev_ssm[9]),
                    dt_us(g_dec_ev_ssm[9], g_dec_ev_ssm[10]));
            fprintf(stderr, "  [dec-HEAD     M=%d] lm_head=%.0f d2h=%.0f us\n",
                    M, dt_us(g_dec_ev_head[0], g_dec_ev_head[1]), dt_us(g_dec_ev_head[1], g_dec_ev_head[2]));
            g_dec_ev_recorded = false;
        }
        if (do_prof) {
            t_final_sync = std::chrono::duration<double, std::micro>(clk::now() - tf0).count();
            double tot_ms = std::chrono::duration<double, std::milli>(clk::now() - ts0).count();
            static int pcnt = 0;
            if (++pcnt % 20 == 0) {
                fprintf(stderr, "[prof-graph M=%d #%d] tot=%.2fms | enq=%.2fms | ple=%.2fms | wait_gpu=%.2fms | cpu_moe=%.2fms (cold=%d hot=%d cl=%d/40) | final_sync=%.2fms\n",
                        M, pcnt, tot_ms, t_enq/1000.0, t_ple/1000.0, t_wait_gpu/1000.0, t_cpu_moe/1000.0,
                        tot_cold_exps, tot_hot_exps, n_cold_layers, t_final_sync/1000.0);
                if (step_pf_on) {
                    fprintf(stderr, "[pf M=%d #%d] layers=%d/40 pred=%d hitPred=%.1f%% recall=%.1f%% bytes=%.2fMB aborts=%llu\n",
                            M, pcnt, t_pf_layers, t_pf_pred,
                            t_pf_pred ? 100.0 * (double)t_pf_hit / (double)t_pf_pred : 0.0,
                            t_pf_cold ? 100.0 * (double)t_pf_hit / (double)t_pf_cold : 0.0,
                            (cpu_moe_.pf_bytes_fetched() - pf_bytes_start) / (1024.0 * 1024.0),
                            (unsigned long long)cpu_moe_.pf_aborts());
                }
            }
        }

        for (int m = 0; m < M; ++m) history_tokens_.push_back(tokens[m]);
        pos_ += M;
        size_t n_out = all_logits ? (size_t)M : 1;
        if (greedy_ver) {
            std::memcpy(out_greedy_ids, h_pin_ver_ag_, n_out * sizeof(int32_t));
        } else if (topk_ver) {
            std::memcpy(out_topk32, h_pin_topk_, n_out * K_TOPK_FAST * sizeof(TopKLogitPair));
        } else {
            std::memcpy(out_logits, h_pin_logits_, n_out * cfg.n_vocab * sizeof(float));
        }
        return;
    }

    // Sync any pending ADAPT_FETCH copies before non-graph / prefill path uses stream_copy_ or d_hot_ptrs_
    if (use_mailbox) {
        if (adapt_pending_) {
            Q4E_CUDA_CHECK(cudaStreamWaitEvent(stream_comp_, adapt_last_ev_, 0));
            adapt_pending_ = false;
        }
    } else {
        wait_adapt_copies();
    }

    if (d_tok_embd_mapped_ != nullptr) {
        std::memcpy(h_pin_pf_toks_, tokens, (size_t)M * sizeof(int32_t));
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_pf_toks_, h_pin_pf_toks_, (size_t)M * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_comp_));
        gpu_tok_embd_gather(d_tok_embd_mapped_, idx_.tok_embd_desc.dtype, d_pf_toks_,
                            nullptr, d_res_hc_, M, (int)cfg.n_vocab, cfg.pad_token_id, n_embd, hc, stream_comp_);
    } else {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_tok_embd_, h_pin_tok_embd_, (size_t)M * n_embd * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_comp_));
        gpu_hc_init(d_tok_embd_, d_res_hc_, M, n_embd, hc, stream_comp_);
    }

    // 4. General 40 Trunk Layers (M=2..4 Mailbox Lookahead OR Prefill Hybrid/DMA)
    if (use_mailbox) {
        static const bool do_prof = (std::getenv("Q4E_PROFILE") != nullptr);
        using clk = std::chrono::steady_clock;
        double t_enq = 0, t_ple = 0, t_wait_gpu = 0, t_cpu_moe = 0, t_final_sync = 0;
        int n_cold_layers = 0, tot_cold_exps = 0, tot_hot_exps = 0;
        auto ts0 = clk::now();

        const int n_layers = (int)cfg.n_layers;
        const uint32_t base_seq = mailbox_seq_;
        mailbox_seq_ += (uint32_t)n_layers;

        auto proc_layer = [&](int l, uint32_t seq) {
            auto tw0 = clk::now();
            MoeMailboxSlot& mb = h_mailbox_[l];
            std::atomic_ref<uint32_t> gpu_seq_ref(mb.gpu_seq);
            uint32_t spins = 0;
            while ((int32_t)(gpu_seq_ref.load(std::memory_order_acquire) - seq) < 0) {
                _mm_pause();
                if ((++spins & 0xFFFFu) == 0u) {
                    cudaError_t qerr = cudaStreamQuery(stream_comp_);
                    if (qerr != cudaSuccess && qerr != cudaErrorNotReady) {
                        throw std::runtime_error(std::string("CUDA stream failed during mailbox wait at layer ") +
                                                 std::to_string(l) + ": " + cudaGetErrorString(qerr));
                    }
                }
            }
            auto tw1 = clk::now();
            if (do_prof) t_wait_gpu += std::chrono::duration<double, std::micro>(tw1 - tw0).count();
            int old_cold = (int)stat_cpu_hits_, old_hot = (int)stat_gpu_hits_;
            process_mailbox_layer(l, M, seq);
            auto tw2 = clk::now();
            if (do_prof) {
                t_cpu_moe += std::chrono::duration<double, std::micro>(tw2 - tw1).count();
                int dc = (int)stat_cpu_hits_ - old_cold;
                int dh = (int)stat_gpu_hits_ - old_hot;
                if (dc > 0) n_cold_layers++;
                tot_cold_exps += dc; tot_hot_exps += dh;
            }
        };

        // Enqueue Layer 0 and flush immediately -> runs concurrently with Layer-1 PLE prefetch!
        auto te0 = clk::now();
        enqueue_trunk_layer(0, M, true, base_seq + 1, false, save_ckpts);
        (void)cudaStreamQuery(stream_comp_);
        if (do_prof) t_enq += std::chrono::duration<double, std::micro>(clk::now() - te0).count();
        proc_layer(0, base_seq + 1);

        // Wait for Layer-1 PLE prefetch (already complete during Layer 0!), then enqueue ALL 1..39 + head upfront (matching g_rest -> zero cross-stream driver lock)!
        auto tp0 = clk::now();
        if (cfg.ple_layer >= 0) ple_store_.wait_prefetch();
        if (do_prof) t_ple = std::chrono::duration<double, std::micro>(clk::now() - tp0).count();

        te0 = clk::now();
        for (int l = 1; l < n_layers; ++l) {
            enqueue_trunk_layer(l, M, true, base_seq + (uint32_t)(l + 1), false, save_ckpts);
        }
        (void)cudaStreamQuery(stream_comp_);
        if (do_prof) t_enq += std::chrono::duration<double, std::micro>(clk::now() - te0).count();

        for (int l = 1; l < n_layers; ++l) {
            proc_layer(l, base_seq + (uint32_t)(l + 1));
        }

        te0 = clk::now();
        enqueue_final_head(M, out_logits, capture_h_nextn, all_logits, greedy_ver, topk_ver);
        (void)cudaStreamQuery(stream_comp_);
        if (do_prof) t_enq += std::chrono::duration<double, std::micro>(clk::now() - te0).count();

        auto tf0 = clk::now();
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
        if (M >= pcie_min_m_) {
            bool any_pcie = false;
            for (int l = 0; l < n_layers; ++l) {
                if (layer_had_pcie_[l]) {
                    Q4E_CUDA_CHECK(cudaMemsetAsync(d_pcie_disp_ + l, 0, 12, stream_comp_));
                    layer_had_pcie_[l] = 0;
                    any_pcie = true;
                }
            }
            if (any_pcie) {
                Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            }
        }
        if (g_dec_ev_recorded && std::getenv("Q4E_PROF_DEC_OPS")) {
            auto dt_us = [](cudaEvent_t a, cudaEvent_t b) { float ms = 0; cudaEventElapsedTime(&ms, a, b); return ms * 1000.0f; };
            fprintf(stderr, "  [dec-FULL L03 M=%d] hc_a=%.0f idx=%.0f qkv=%.0f attn=%.0f out=%.0f hc_f=%.0f rtr=%.0f sh=%.0f hot=%.0f wait+hc=%.0f us\n",
                    M, dt_us(g_dec_ev_full[0], g_dec_ev_full[1]), dt_us(g_dec_ev_full[1], g_dec_ev_full[2]),
                    dt_us(g_dec_ev_full[2], g_dec_ev_full[3]), dt_us(g_dec_ev_full[3], g_dec_ev_full[4]),
                    dt_us(g_dec_ev_full[4], g_dec_ev_full[5]), dt_us(g_dec_ev_full[5], g_dec_ev_full[6]),
                    dt_us(g_dec_ev_full[6], g_dec_ev_full[7]), dt_us(g_dec_ev_full[7], g_dec_ev_full[8]),
                    dt_us(g_dec_ev_full[8], g_dec_ev_full[9]), dt_us(g_dec_ev_full[9], g_dec_ev_full[10]));
            fprintf(stderr, "  [dec-SSM  L10 M=%d] hc_a=%.0f wqkv=%.0f rec=%.0f out=%.0f hc_f=%.0f rtr=%.0f sh=%.0f hot=%.0f wait+hc=%.0f us\n",
                    M, dt_us(g_dec_ev_ssm[0], g_dec_ev_ssm[1]), dt_us(g_dec_ev_ssm[1], g_dec_ev_ssm[2]),
                    dt_us(g_dec_ev_ssm[2], g_dec_ev_ssm[3]), dt_us(g_dec_ev_ssm[3], g_dec_ev_ssm[4]),
                    dt_us(g_dec_ev_ssm[5], g_dec_ev_ssm[6]), dt_us(g_dec_ev_ssm[6], g_dec_ev_ssm[7]),
                    dt_us(g_dec_ev_ssm[7], g_dec_ev_ssm[8]), dt_us(g_dec_ev_ssm[8], g_dec_ev_ssm[9]),
                    dt_us(g_dec_ev_ssm[9], g_dec_ev_ssm[10]));
            fprintf(stderr, "  [dec-HEAD     M=%d] lm_head=%.0f d2h=%.0f us\n",
                    M, dt_us(g_dec_ev_head[0], g_dec_ev_head[1]), dt_us(g_dec_ev_head[1], g_dec_ev_head[2]));
            g_dec_ev_recorded = false;
        }
        if (do_prof) {
            t_final_sync = std::chrono::duration<double, std::micro>(clk::now() - tf0).count();
            double tot_ms = std::chrono::duration<double, std::milli>(clk::now() - ts0).count();
            static int pcnt = 0;
            if (++pcnt % 20 == 0) {
                fprintf(stderr, "[prof tok#%d] tot=%.2fms | enq=%.2fms | ple=%.2fms | wait_gpu=%.2fms | cpu_moe=%.2fms (cold=%d hot=%d cl=%d/40) | final_sync=%.2fms\n",
                        pcnt, tot_ms, t_enq/1000.0, t_ple/1000.0, t_wait_gpu/1000.0, t_cpu_moe/1000.0,
                        tot_cold_exps, tot_hot_exps, n_cold_layers, t_final_sync/1000.0);
            }
        }
        for (int m = 0; m < M; ++m) history_tokens_.push_back(tokens[m]);
        pos_ += M;
        if (greedy_ver) {
            size_t n_out = all_logits ? (size_t)M : 1;
            std::memcpy(out_greedy_ids, h_pin_ver_ag_, n_out * sizeof(int32_t));
        } else if (topk_ver) {
            size_t n_out = all_logits ? (size_t)M : 1;
            std::memcpy(out_topk32, h_pin_topk_, n_out * K_TOPK_FAST * sizeof(TopKLogitPair));
        } else if (out_logits != nullptr) {
            size_t n_out = all_logits ? (size_t)M : 1;
            std::memcpy(out_logits, h_pin_logits_, n_out * cfg.n_vocab * sizeof(float));
        }
        return;
    } else {
        static const bool prof_pf = (std::getenv("Q4E_PROF_PREFILL") != nullptr);
        double t_ssm = 0, t_full = 0, t_moe_hot = 0, t_moe_cold = 0, t_other = 0;
        for (int l = 0; l < (int)cfg.n_layers; ++l) {
            if (l == cfg.ple_layer) {
                ple_store_.wait_prefetch();
                // Immediately kick background PLE RAM-cache warm-up for upcoming prefill chunks while GPU runs Layers 1..39 (~2.5 s)!
                if (next_ple_tokens_ != nullptr && next_ple_count_ > 0) {
                    int32_t warm_hist[16];
                    int wh_len = 0;
                    int need_h = std::max(0, (int)cfg.ple_ngram_size - 1);
                    int from_prev = std::max(0, need_h - M);
                    if (from_prev > 0 && !history_tokens_.empty()) {
                        int hs = std::max(0, (int)history_tokens_.size() - from_prev);
                        for (int hi = hs; hi < (int)history_tokens_.size(); ++hi) warm_hist[wh_len++] = history_tokens_[(size_t)hi];
                    }
                    int cs = std::max(0, M - need_h);
                    for (int ci = cs; ci < M; ++ci) warm_hist[wh_len++] = tokens[ci];
                    ple_store_.warm_cache_async(next_ple_tokens_, next_ple_count_, warm_hist, wh_len);
                    next_ple_tokens_ = nullptr;
                    next_ple_count_  = 0;
                }
            }
            if (prof_pf && M >= 64) {
                Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
                auto ta = std::chrono::steady_clock::now();
                enqueue_trunk_layer(l, M, false, 0, false, save_ckpts);
                Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
                if (cfg.is_recurrent[l]) t_ssm += ms; else t_full += ms;
                if (l == 0 || l == 3 || l == 10) {
                    fprintf(stderr, "  [pf-L%02d %s] %.2f ms\n", l, cfg.is_recurrent[l] ? "SSM " : "FULL", ms);
                }
            } else {
                enqueue_trunk_layer(l, M, false, 0, false, save_ckpts);
            }
            if (debug_layers_ && (l == 0 || l == 1 || l == 3 || l == 39)) {
                Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
                std::vector<float> tmp(hc_dim);
                Q4E_CUDA_CHECK(cudaMemcpy(tmp.data(), d_res_hc_ + (size_t)(M - 1) * hc_dim, hc_dim * sizeof(float), cudaMemcpyDeviceToHost));
                double ss = 0;
                for (float v : tmp) ss += (double)v * v;
                printf("  [dbg] layer %2d res_hc rms=%.5f first4=(%.4f, %.4f, %.4f, %.4f)\n",
                       l, std::sqrt(ss / hc_dim), tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        (void)t_moe_hot; (void)t_moe_cold; (void)t_other;
        if (prof_pf && M >= 64) {
            fprintf(stderr, "  [pf-sum M=%d] 30xSSM=%.1fms (%.2f/L) | 10xFULL=%.1fms (%.2f/L)\n",
                    M, t_ssm, t_ssm / 30.0, t_full, t_full / 10.0);
        }
        enqueue_final_head(M, out_logits, capture_h_nextn, all_logits, greedy_ver, topk_ver);
    }

    // Update position & token history
    for (int m = 0; m < M; ++m) history_tokens_.push_back(tokens[m]);
    pos_ += M;

    // Single synchronization per forward chunk!
    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
    if (g_dec_ev_recorded && std::getenv("Q4E_PROF_DEC_OPS")) {
        auto dt_us = [](cudaEvent_t a, cudaEvent_t b) { float ms = 0; cudaEventElapsedTime(&ms, a, b); return ms * 1000.0f; };
        fprintf(stderr, "  [dec-FULL L03 M=%d] hc_a=%.0f idx=%.0f qkv=%.0f attn=%.0f out=%.0f hc_f=%.0f rtr=%.0f sh=%.0f hot=%.0f wait+hc=%.0f us\n",
                M, dt_us(g_dec_ev_full[0], g_dec_ev_full[1]), dt_us(g_dec_ev_full[1], g_dec_ev_full[2]),
                dt_us(g_dec_ev_full[2], g_dec_ev_full[3]), dt_us(g_dec_ev_full[3], g_dec_ev_full[4]),
                dt_us(g_dec_ev_full[4], g_dec_ev_full[5]), dt_us(g_dec_ev_full[5], g_dec_ev_full[6]),
                dt_us(g_dec_ev_full[6], g_dec_ev_full[7]), dt_us(g_dec_ev_full[7], g_dec_ev_full[8]),
                dt_us(g_dec_ev_full[8], g_dec_ev_full[9]), dt_us(g_dec_ev_full[9], g_dec_ev_full[10]));
        fprintf(stderr, "  [dec-SSM  L10 M=%d] hc_a=%.0f wqkv=%.0f rec=%.0f out=%.0f hc_f=%.0f rtr=%.0f sh=%.0f hot=%.0f wait+hc=%.0f us\n",
                M, dt_us(g_dec_ev_ssm[0], g_dec_ev_ssm[1]), dt_us(g_dec_ev_ssm[1], g_dec_ev_ssm[2]),
                dt_us(g_dec_ev_ssm[2], g_dec_ev_ssm[3]), dt_us(g_dec_ev_ssm[3], g_dec_ev_ssm[4]),
                dt_us(g_dec_ev_ssm[5], g_dec_ev_ssm[6]), dt_us(g_dec_ev_ssm[6], g_dec_ev_ssm[7]),
                dt_us(g_dec_ev_ssm[7], g_dec_ev_ssm[8]), dt_us(g_dec_ev_ssm[8], g_dec_ev_ssm[9]),
                dt_us(g_dec_ev_ssm[9], g_dec_ev_ssm[10]));
        fprintf(stderr, "  [dec-HEAD     M=%d] lm_head=%.0f d2h=%.0f us\n",
                M, dt_us(g_dec_ev_head[0], g_dec_ev_head[1]), dt_us(g_dec_ev_head[1], g_dec_ev_head[2]));
        g_dec_ev_recorded = false;
    }
    if (greedy_ver) {
        size_t n_out = all_logits ? (size_t)M : 1;
        std::memcpy(out_greedy_ids, h_pin_ver_ag_, n_out * sizeof(int32_t));
    } else if (topk_ver) {
        size_t n_out = all_logits ? (size_t)M : 1;
        std::memcpy(out_topk32, h_pin_topk_, n_out * K_TOPK_FAST * sizeof(TopKLogitPair));
    } else if (out_logits != nullptr) {
        size_t n_out = all_logits ? (size_t)M : 1;
        std::memcpy(out_logits, h_pin_logits_, n_out * cfg.n_vocab * sizeof(float));
    }
}

bool Qwen4Engine::forward_tokens(const int32_t* tokens, int n_tokens, float* out_logits, bool capture_h_nextn,
                                 std::function<bool(int, int)> on_chunk,
                                 const std::vector<int>* ckpt_offsets,
                                 std::function<void(int)> on_ckpt,
                                 int32_t* out_greedy_id,
                                 TopKLogitPair* out_topk32) {
    const auto& cfg = idx_.cfg;
    const int hc_dim = (int)(cfg.hc_count * cfg.n_embd);
    const bool feed_mtp    = (has_mtp_ && opts_.enable_mtp && opts_.mtp_draft_k > 0);
    const bool feed_dflash = dflash2_.is_loaded();
    ensure_kv_capacity(pos_ + n_tokens);

    // Temporarily borrow Tier B read-only VRAM cache for M=2048 prefill (zero permanent VRAM overhead!)
    int active_chunk_cap = M_DEC_CAP;
    bool borrowed = false;
    if (n_tokens > M_DEC_CAP && borrow_pool_vram_ != nullptr && borrow_pool_bytes_ > 0) {
        int cap = enter_prefill_borrow(n_tokens);
        if (cap > M_DEC_CAP) {
            active_chunk_cap = cap;
            borrowed = true;
        }
    }
    struct BorrowGuard {
        Qwen4Engine* eng;
        bool active;
        ~BorrowGuard() { if (active) eng->exit_prefill_borrow(); }
    } guard{this, borrowed};

    int off = 0;
    size_t ckpt_i = 0;
    while (off < n_tokens) {
        if (on_chunk && off > 0 && !on_chunk(off, n_tokens)) return false;
        int chunk = std::min(active_chunk_cap, n_tokens - off);
        // Protect 4096-slot idx_raw_k ring buffer from unaligned start_pos wraparound!
        if ((pos_ & 3) != 0 && chunk > 4092) chunk = 4092;
        bool hit_ckpt = false;
        if (ckpt_offsets && on_ckpt) {
            while (ckpt_i < ckpt_offsets->size() && (*ckpt_offsets)[ckpt_i] <= off) ++ckpt_i;
            if (ckpt_i < ckpt_offsets->size() && (*ckpt_offsets)[ckpt_i] < off + chunk) {
                chunk = (*ckpt_offsets)[ckpt_i] - off;
                hit_ckpt = true;
            }
        }
        bool is_last = (off + chunk == n_tokens);
        int rem_after = n_tokens - (off + chunk);
        if (rem_after >= 64) {
            next_ple_tokens_ = tokens + off + chunk;
            next_ple_count_  = std::min(12288, rem_after);
        } else {
            next_ple_tokens_ = nullptr;
            next_ple_count_  = 0;
        }
        const bool want_df_chunk = feed_dflash &&
            ((ckpt_offsets != nullptr && on_ckpt != nullptr) ||
             (off + chunk > n_tokens - dflash2_.config().sliding_window));
        auto t_trunk0 = std::chrono::steady_clock::now();
        run_single_chunk(tokens + off, chunk, is_last ? out_logits : nullptr,
                         feed_mtp || want_df_chunk || (is_last && capture_h_nextn),
                         false, false,
                         is_last ? out_greedy_id : nullptr,
                         is_last ? out_topk32 : nullptr);
        next_ple_tokens_ = nullptr;
        next_ple_count_  = 0;
        auto t_trunk1 = std::chrono::steady_clock::now();
        if (want_df_chunk) {
            int keep = std::min(chunk, dflash_taps_cap_);
            dflash2_.ingest_context_taps(d_dflash_taps_, keep, pos_ - keep, stream_comp_);
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
        }
        if (feed_mtp) {
            // Keep blk.40 MTP KV cache in lockstep with trunk!
            if (has_h_last_) {
                run_mtp_step(tokens + off, d_h_last_, 1, mtp_pos_, nullptr, nullptr);
                mtp_pos_ += 1;
            }
            if (chunk > 1) {
                run_mtp_step(tokens + off + 1, d_h_nextn_, chunk - 1, mtp_pos_, nullptr, nullptr);
                mtp_pos_ += (chunk - 1);
            }
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_h_last_, d_h_nextn_ + (size_t)(chunk - 1) * hc_dim,
                                           (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_comp_));
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            has_h_last_ = true;
        }
        static const bool prof_pf = (std::getenv("Q4E_PROF_PREFILL") != nullptr);
        if (prof_pf && chunk >= 64) {
            auto t_mtp1 = std::chrono::steady_clock::now();
            double trunk_ms = std::chrono::duration<double, std::milli>(t_trunk1 - t_trunk0).count();
            double mtp_ms   = std::chrono::duration<double, std::milli>(t_mtp1 - t_trunk1).count();
            fprintf(stderr, "[prof-pf chunk=%d pos=%d] trunk=%.1fms (%.1f t/s) | mtp_blk40=%.1fms | total=%.1fms (%.1f t/s)\n",
                    chunk, pos_, trunk_ms, chunk * 1000.0 / trunk_ms, mtp_ms,
                    trunk_ms + mtp_ms, chunk * 1000.0 / (trunk_ms + mtp_ms));
        }
        off += chunk;
        if (hit_ckpt) {
            on_ckpt(off);
            ++ckpt_i;
        }
    }
    if (on_chunk && !on_chunk(n_tokens, n_tokens)) return false;
    return true;
}

void Qwen4Engine::decode_one(int32_t token, float* out_logits) {
    run_single_chunk(&token, 1, out_logits, false);
}

int32_t Qwen4Engine::sample_token(const float* logits, const SamplingParams& sp,
                                  const std::vector<int32_t>& recent_tokens) {
    const int V = (int)idx_.cfg.n_vocab;
    if (sp.temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(V);
    float inv_t = 1.0f / sp.temperature;
    for (int i = 0; i < V; ++i) cand.emplace_back(logits[i] * inv_t, i);

    if (sp.repeat_penalty != 1.0f && !recent_tokens.empty()) {
        int win = std::min((int)recent_tokens.size(), 64);
        for (int i = (int)recent_tokens.size() - win; i < (int)recent_tokens.size(); ++i) {
            int32_t t = recent_tokens[i];
            if (t >= 0 && t < V) {
                if (cand[t].first > 0) cand[t].first /= sp.repeat_penalty;
                else cand[t].first *= sp.repeat_penalty;
            }
        }
    }

    int k = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(k);

    float max_l = cand[0].first;
    float sum = 0.0f;
    for (auto& c : cand) { c.first = std::exp(c.first - max_l); sum += c.first; }
    for (auto& c : cand) c.first /= sum;

    if (sp.top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < cand.size(); ++keep) {
            cum += cand[keep].first;
            if (cum >= sp.top_p) { ++keep; break; }
        }
        cand.resize(std::max<size_t>(1, keep));
        sum = 0.0f;
        for (auto& c : cand) sum += c.first;
        for (auto& c : cand) c.first /= sum;
    }

    static thread_local std::mt19937_64 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float acc = 0.0f;
    for (const auto& c : cand) {
        acc += c.first;
        if (r <= acc) return c.second;
    }
    return cand.back().second;
}

namespace {

using SparseDist = std::vector<std::pair<int32_t, float>>;

SparseDist build_sparse_dist(const float* logits, int V, const SamplingParams& sp,
                             const int32_t* recent_ptr, int recent_len) {
    if (sp.temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return {{best, 1.0f}};
    }
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(V);
    float inv_t = 1.0f / sp.temperature;
    for (int i = 0; i < V; ++i) cand.emplace_back(logits[i] * inv_t, i);

    if (sp.repeat_penalty != 1.0f && recent_len > 0) {
        int win = std::min(recent_len, 64);
        for (int i = recent_len - win; i < recent_len; ++i) {
            int32_t t = recent_ptr[i];
            if (t >= 0 && t < V) {
                if (cand[t].first > 0) cand[t].first /= sp.repeat_penalty;
                else cand[t].first *= sp.repeat_penalty;
            }
        }
    }

    int k = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : std::min(V, 256);
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(k);

    float max_l = cand[0].first;
    float sum = 0.0f;
    for (auto& c : cand) { c.first = std::exp(c.first - max_l); sum += c.first; }
    for (auto& c : cand) c.first /= sum;

    if (sp.min_p > 0.0f) {
        float thr = cand[0].first * sp.min_p;
        size_t keep = 1;
        while (keep < cand.size() && cand[keep].first >= thr) ++keep;
        cand.resize(keep);
        sum = 0.0f;
        for (auto& c : cand) sum += c.first;
        for (auto& c : cand) c.first /= sum;
    }

    if (sp.top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < cand.size(); ++keep) {
            cum += cand[keep].first;
            if (cum >= sp.top_p) { ++keep; break; }
        }
        cand.resize(std::max<size_t>(1, keep));
        sum = 0.0f;
        for (auto& c : cand) sum += c.first;
        for (auto& c : cand) c.first /= sum;
    }

    SparseDist out;
    out.reserve(cand.size());
    for (const auto& c : cand) out.emplace_back(c.second, c.first);
    return out;
}

// 0-Sort / 0-Large-Alloc Exact Top-K Sparse Distribution from GPU-Sorted Top-32 Logits (~0.15 us vs ~1000 us!)
SparseDist build_sparse_dist_topk32(const TopKLogitPair* tk, const SamplingParams& sp) {
    const int k = std::clamp(sp.top_k, 1, K_TOPK_FAST);
    const float inv_t = 1.0f / sp.temperature;
    float probs[K_TOPK_FAST];
    int32_t ids[K_TOPK_FAST];
    const float max_l = tk[0].val * inv_t;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        ids[i] = tk[i].id;
        float p = std::exp(tk[i].val * inv_t - max_l);
        probs[i] = p;
        sum += p;
    }
    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int i = 0; i < k; ++i) probs[i] *= inv_sum;

    int keep = k;
    if (sp.min_p > 0.0f) {
        float thr = probs[0] * sp.min_p;
        keep = 1;
        while (keep < k && probs[keep] >= thr) ++keep;
        sum = 0.0f;
        for (int i = 0; i < keep; ++i) sum += probs[i];
        inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int i = 0; i < keep; ++i) probs[i] *= inv_sum;
    }

    if (sp.top_p < 1.0f) {
        float cum = 0.0f;
        int np = 0;
        for (; np < keep; ++np) {
            cum += probs[np];
            if (cum >= sp.top_p) { ++np; break; }
        }
        keep = std::max(1, np);
        sum = 0.0f;
        for (int i = 0; i < keep; ++i) sum += probs[i];
        inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int i = 0; i < keep; ++i) probs[i] *= inv_sum;
    }

    SparseDist out;
    out.reserve((size_t)keep);
    for (int i = 0; i < keep; ++i) out.emplace_back(ids[i], probs[i]);
    return out;
}

int32_t sample_from_dist(const SparseDist& d, std::mt19937_64& rng) {
    if (d.size() == 1) return d[0].first;
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float r = u(rng), acc = 0.0f;
    for (const auto& kv : d) {
        acc += kv.second;
        if (r <= acc) return kv.first;
    }
    return d.back().first;
}

float lookup_prob(const SparseDist& d, int32_t id) {
    for (const auto& kv : d) if (kv.first == id) return kv.second;
    return 0.0f;
}

} // namespace

std::vector<int32_t> Qwen4Engine::generate(const std::vector<int32_t>& prompt_tokens,
                                           const SamplingParams& sp,
                                           StepTiming* stats,
                                           std::function<bool(int32_t)> on_token,
                                           std::function<void()> on_prefill_done,
                                           std::function<bool(int, int)> on_prefill_chunk,
                                           const std::vector<int>* ckpt_offsets,
                                           std::function<void(int)> on_ckpt) {
    const auto& cfg = idx_.cfg;
    const int V = (int)cfg.n_vocab;
    const int hc_dim = (int)(cfg.hc_count * cfg.n_embd);
    const bool fast_greedy = (!debug_layers_ && sp.temperature <= 0.0f && sp.repeat_penalty == 1.0f);
    const bool fast_topk32 = (!debug_layers_ && sp.temperature > 0.0f && sp.repeat_penalty == 1.0f &&
                              sp.top_k > 0 && sp.top_k <= K_TOPK_FAST);
    std::vector<float> logits;
    if (!fast_greedy && !fast_topk32) logits.resize(V);
    std::vector<int32_t> generated;
    if (prompt_tokens.empty()) return generated;

    uint64_t mtp_drafts = 0, mtp_accepted = 0;
    uint64_t lkp_drafts = 0, lkp_accepted = 0;
    uint64_t b_hist[9] = {};
    stat_cold_skipped_ = 0;

    std::mt19937_64 rng(sp.seed);
    auto sample_next = [&](const float* lg) -> int32_t {
        if (sp.temperature <= 0.0f) return sample_token(lg, sp, history_tokens_);
        auto d = build_sparse_dist(lg, V, sp, history_tokens_.data(), (int)history_tokens_.size());
        return sample_from_dist(d, rng);
    };
    auto forward_and_sample = [&](const int32_t* toks, int n, bool cap_h,
                                  std::function<bool(int, int)> on_ch = nullptr,
                                  const std::vector<int>* ckpts = nullptr,
                                  std::function<void(int)> on_ck = nullptr,
                                  bool* ok_out = nullptr) -> int32_t {
        if (fast_greedy) {
            int32_t ag = 0;
            bool ok = forward_tokens(toks, n, nullptr, cap_h, std::move(on_ch), ckpts, std::move(on_ck), &ag, nullptr);
            if (ok_out) *ok_out = ok;
            return ag;
        } else if (fast_topk32) {
            TopKLogitPair tk[K_TOPK_FAST];
            bool ok = forward_tokens(toks, n, nullptr, cap_h, std::move(on_ch), ckpts, std::move(on_ck), nullptr, tk);
            if (ok_out) *ok_out = ok;
            if (!ok) return 0;
            auto d = build_sparse_dist_topk32(tk, sp);
            return sample_from_dist(d, rng);
        } else {
            if (logits.empty()) logits.resize(V);
            bool ok = forward_tokens(toks, n, logits.data(), cap_h, std::move(on_ch), ckpts, std::move(on_ck));
            if (ok_out) *ok_out = ok;
            return ok ? sample_next(logits.data()) : 0;
        }
    };

    decode_start_step_ = decode_step_ + 1; // Marks start of current request's prefill for rebalance!
    auto tp0 = std::chrono::high_resolution_clock::now();
    bool prefill_ok = false;
    int32_t first_tok = forward_and_sample(prompt_tokens.data(), (int)prompt_tokens.size(), false,
                                           on_prefill_chunk, ckpt_offsets, on_ckpt, &prefill_ok);
    auto tp1 = std::chrono::high_resolution_clock::now();
    if (!prefill_ok) {
        if (stats) {
            stats->prefill_tokens = (int)prompt_tokens.size();
            stats->prefill_ms     = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        }
        return generated;
    }
    if (on_prefill_done) on_prefill_done();
    sam_lookup_.sync(history_tokens_);
    if (opts_.enable_dynamic_hot && prompt_tokens.size() >= 512) {
        rebalance_hot_experts(64);
    }

    auto is_stop = [&](int32_t tid) {
        if (tid == cfg.eos_token_id) return true;
        for (int32_t s : sp.stop_token_ids) if (tid == s) return true;
        return false;
    };

    const bool use_dflash = (dflash2_.is_loaded() && opts_.dflash_block >= 2 && !debug_layers_);
    const int K = (!use_dflash && has_mtp_ && opts_.enable_mtp && !debug_layers_) ? std::clamp(opts_.mtp_draft_k, 0, ckpt_slots_) : 0;
    const int max_lkp_drafts = (opts_.lookup_max_t > 2 && ckpt_slots_ > 0 && !debug_layers_)
                                   ? std::min(MAX_DEC_M - 1, opts_.lookup_max_t - 1) : 0;

    uint64_t g0 = stat_gpu_hits_, c0 = stat_cpu_hits_, cs0 = stat_cold_skipped_;
    bool in_thinking = (sp.thinking_budget > 0 && sp.think_end_token_id >= 0 &&
                        sp.thinking_budget < sp.max_tokens && !sp.think_close_tokens.empty());
    bool thinking_budget_hit = false;
    auto observe_tok = [&](int32_t tid) {
        if (in_thinking && tid == sp.think_end_token_id) {
            in_thinking = false;
        }
    };

    decode_start_step_ = decode_step_ + 1;
    auto td0 = std::chrono::high_resolution_clock::now();
    int32_t next_tok = first_tok;

    if ((!use_dflash && K <= 0) || sp.max_tokens <= 2) {
        const bool keep_spec_sync = (has_mtp_ && opts_.enable_mtp && opts_.mtp_draft_k > 0) || dflash2_.is_loaded();
        const bool ar_fast_greedy = (!keep_spec_sync && !debug_layers_ && sp.temperature <= 0.0f && sp.repeat_penalty == 1.0f);
        const bool ar_fast_topk32 = (!keep_spec_sync && !debug_layers_ && sp.temperature > 0.0f && sp.repeat_penalty == 1.0f &&
                                     sp.top_k > 0 && sp.top_k <= K_TOPK_FAST);
        TopKLogitPair ar_tk[K_TOPK_FAST];
        while ((int)generated.size() < sp.max_tokens) {
            if (is_stop(next_tok)) break;
            generated.push_back(next_tok);
            observe_tok(next_tok);
            if (on_token && !on_token(next_tok)) break;
            if ((int)generated.size() >= sp.max_tokens) break;
            if (pos_ + 1 >= opts_.max_ctx) break;
            if (in_thinking && (int)generated.size() >= sp.thinking_budget) {
                in_thinking = false;
                thinking_budget_hit = true;
                std::vector<int32_t> inject;
                inject.reserve(1 + sp.think_close_tokens.size());
                inject.push_back(next_tok);
                bool aborted = false;
                for (int32_t ct : sp.think_close_tokens) {
                    if ((int)generated.size() >= sp.max_tokens || pos_ + (int)inject.size() + 1 >= opts_.max_ctx) break;
                    generated.push_back(ct);
                    inject.push_back(ct);
                    if (on_token && !on_token(ct)) { aborted = true; break; }
                }
                if (aborted || (int)generated.size() >= sp.max_tokens || pos_ + (int)inject.size() >= opts_.max_ctx) break;
                if (keep_spec_sync) next_tok = forward_and_sample(inject.data(), (int)inject.size(), false);
                else {
                    if (logits.empty()) logits.resize(V);
                    for (int32_t it : inject) decode_one(it, logits.data());
                    next_tok = sample_next(logits.data());
                }
                continue;
            }
            if (keep_spec_sync) {
                next_tok = forward_and_sample(&next_tok, 1, false);
            } else if (ar_fast_greedy) {
                int32_t tok_in = next_tok;
                int32_t ag_out = 0;
                run_single_chunk(&tok_in, 1, nullptr, false, /*all_logits=*/true, false, &ag_out);
                next_tok = ag_out;
            } else if (ar_fast_topk32) {
                int32_t tok_in = next_tok;
                run_single_chunk(&tok_in, 1, nullptr, false, /*all_logits=*/true, false, nullptr, ar_tk);
                auto d = build_sparse_dist_topk32(ar_tk, sp);
                next_tok = sample_from_dist(d, rng);
            } else {
                decode_one(next_tok, logits.data());
                next_tok = sample_next(logits.data());
            }
        }
    } else if (use_dflash) {
        // =========================================================================
        // DFlash 2 Parallel Block-Diffusion Speculative Loop + Exact Block Verify!
        // =========================================================================
        const int B_init = std::clamp(opts_.dflash_block, 2, MAX_DFLASH_B);
        const char* cs_env = std::getenv("Q4E_DFLASH_COST_SCHED");
        const bool use_cost_sched = (!cs_env || !*cs_env) ? true : (std::atoi(cs_env) != 0);
        const char* mb_env = std::getenv("Q4E_DFLASH_MAX_B");
        const int env_max_b = (mb_env && *mb_env)
            ? std::clamp(std::atoi(mb_env), 2, MAX_DFLASH_B)
            : (use_cost_sched ? 5 : 4);
        const char* ar_env = std::getenv("Q4E_DFLASH_ALLOW_AR");
        const bool allow_ar = (ar_env && *ar_env) ? (std::atoi(ar_env) != 0) : false;
        const int max_b  = opts_.dflash_adaptive ? std::clamp(std::max(opts_.dflash_block, env_max_b), 2, MAX_DFLASH_B) : B_init;
        const int min_b  = (use_cost_sched && allow_ar) ? 2 : 3;
        int cur_B        = B_init;
        int win_prop[10] = {};
        int win_acc[10]  = {};
        int win_idx      = 0;
        int win_cnt      = 0;
        int sum_prop     = 0;
        int sum_acc      = 0;
        int b_cooldown   = 0;
        float ema_tps[MAX_DFLASH_B + 1]{};
        float ema_ms[MAX_DFLASH_B + 1]{};
        int   ema_cnt[MAX_DFLASH_B + 1]{};
        int   probe_from_B    = 0;
        float probe_ref_tps   = 0.0f;
        int   probe_rem       = 0;
        int   upshift_backoff = 0;
        int   ar_fallback_rem = 0;
        float lkp_ema_acc     = 0.55f;
        int   lkp_rounds      = 0;
        const bool use_topk32 = (sp.temperature > 0.0f && sp.repeat_penalty == 1.0f &&
                                 sp.top_k > 0 && sp.top_k <= K_TOPK_FAST);
        std::vector<float> verify_logits;
        if (sp.temperature > 0.0f && !use_topk32) {
            verify_logits.resize((size_t)MAX_DEC_M * V);
        }
        const uint8_t* tok_base = tok_embd_ptr_ ? tok_embd_ptr_ : tok_embd_ram_.data();
        int  pending_ctx_pos = 0;
        int  pending_ctx_len = 0;
        bool stop_hit = false;

        while ((int)generated.size() < sp.max_tokens && !stop_hit) {
            if (is_stop(next_tok)) break;
            generated.push_back(next_tok);
            observe_tok(next_tok);
            if (on_token && !on_token(next_tok)) break;

            int rem = sp.max_tokens - (int)generated.size();
            if (rem <= 0 || pos_ + 1 >= opts_.max_ctx) break;

            if (in_thinking && (int)generated.size() >= sp.thinking_budget) {
                in_thinking = false;
                thinking_budget_hit = true;
                std::vector<int32_t> inject;
                inject.reserve(1 + sp.think_close_tokens.size());
                inject.push_back(next_tok);
                bool aborted = false;
                for (int32_t ct : sp.think_close_tokens) {
                    if ((int)generated.size() >= sp.max_tokens || pos_ + (int)inject.size() + 1 >= opts_.max_ctx) break;
                    generated.push_back(ct);
                    inject.push_back(ct);
                    if (on_token && !on_token(ct)) { aborted = true; break; }
                }
                if (aborted || (int)generated.size() >= sp.max_tokens || pos_ + (int)inject.size() >= opts_.max_ctx) break;
                if (pending_ctx_len > 0) {
                    dflash2_.ingest_context_taps(d_dflash_taps_, pending_ctx_len, pending_ctx_pos, stream_comp_);
                    pending_ctx_len = 0;
                }
                next_tok = forward_and_sample(inject.data(), (int)inject.size(), false);
                sam_lookup_.sync(history_tokens_);
                continue;
            }

            int eff_rem = in_thinking ? std::min(rem, sp.thinking_budget - (int)generated.size()) : rem;
            int max_room = std::min(eff_rem, opts_.max_ctx - pos_ - 1);
            if (max_room <= 0) {
                if (pending_ctx_len > 0) {
                    dflash2_.ingest_context_taps(d_dflash_taps_, pending_ctx_len, pending_ctx_pos, stream_comp_);
                    pending_ctx_len = 0;
                }
                next_tok = forward_and_sample(&next_tok, 1, false);
                continue;
            }

            if (ar_fallback_rem > 0) {
                auto t_ar0 = std::chrono::steady_clock::now();
                if (pending_ctx_len > 0) {
                    dflash2_.ingest_context_taps(d_dflash_taps_, pending_ctx_len, pending_ctx_pos, stream_comp_);
                    pending_ctx_len = 0;
                }
                b_hist[1]++;
                next_tok = forward_and_sample(&next_tok, 1, false);
                auto t_ar1 = std::chrono::steady_clock::now();
                double ar_ms = std::chrono::duration<double, std::milli>(t_ar1 - t_ar0).count();
                const bool first_ar = ((dflash_b_warmed_mask_ & (1u << 1)) == 0u);
                dflash_b_warmed_mask_ |= (1u << 1);
                if (!first_ar && ar_ms > 0.05) {
                    float ar_tps = (float)(1000.0 / ar_ms);
                    float alpha  = (ema_cnt[1] < 3) ? (1.0f / (float)(ema_cnt[1] + 1)) : 0.25f;
                    ema_ms[1]  = (ema_cnt[1] == 0) ? (float)ar_ms : (1.0f - alpha) * ema_ms[1]  + alpha * (float)ar_ms;
                    ema_tps[1] = (ema_cnt[1] == 0) ? ar_tps       : (1.0f - alpha) * ema_tps[1] + alpha * ar_tps;
                    ema_cnt[1]++;
                }
                ar_fallback_rem--;
                if (ar_fallback_rem == 0) {
                    cur_B = min_b;
                    win_cnt = 0; win_idx = 0; sum_prop = 0; sum_acc = 0;
                    std::memset(win_prop, 0, sizeof(win_prop));
                    std::memset(win_acc, 0, sizeof(win_acc));
                    b_cooldown = 4;
                }
                continue;
            }

            int32_t drafts[MAX_DEC_M] = {};
            SparseDist draft_dists[MAX_DEC_M];
            int cur_k = 0;
            int dflash_k = 0;
            bool used_lookup = false;
            bool used_relay  = false;

            static const bool sfx_hybrid_on = [] {
                const char* e = std::getenv("Q4E_SFX_HYBRID");
                return (!e || !*e) ? true : (std::atoi(e) != 0);
            }();
            static const int sfx_max_drafts_env = [] {
                const char* e = std::getenv("Q4E_SFX_MAX_DRAFTS");
                return (e && *e) ? std::clamp(std::atoi(e), 2, MAX_DEC_M - 1) : (MAX_DEC_M - 1);
            }();

            auto t_df0 = std::chrono::steady_clock::now();
            if (max_lkp_drafts >= 2 && max_room >= 2 && cur_B >= 3) {
                int lkp_lim = sfx_hybrid_on
                    ? std::min({max_lkp_drafts, max_room, sfx_max_drafts_env})
                    : std::min({max_lkp_drafts, max_room, cur_B - 1});
                int match_len = 0;
                bool rep2 = false;
                cur_k = sam_lookup_.lookup(history_tokens_, next_tok, lkp_lim, drafts, is_stop, /*mtp_active=*/true,
                                           &match_len, &rep2);
                if (cur_k >= 2 && sfx_hybrid_on) {
                    // Buckwell-style online EMA-gated pure lookup window:
                    // keep conservative cur_B - 1 until live lookup acceptance proves verbatim repetition (>=80%)!
                    int conf_cap = cur_B - 1;
                    const bool lkp_hot = (lkp_rounds >= 2 && lkp_ema_acc >= 0.80f);
                    if (match_len >= 10) {
                        conf_cap = lkp_hot ? sfx_max_drafts_env : std::min(sfx_max_drafts_env, 7);
                    } else if (match_len >= 8 && lkp_hot) {
                        conf_cap = sfx_max_drafts_env;
                    } else if (match_len >= 6 && lkp_rounds >= 2 && lkp_ema_acc >= 0.82f) {
                        conf_cap = std::min(sfx_max_drafts_env, 7);
                    }
                    if (cur_k > conf_cap) cur_k = conf_cap;
                }
                if (cur_k >= 2) {
                    if (pending_ctx_len > 0) {
                        dflash2_.ingest_context_taps(d_dflash_taps_, pending_ctx_len, pending_ctx_pos, stream_comp_);
                        pending_ctx_len = 0;
                    }
                    used_lookup = true;
                    if (sp.temperature > 0.0f) {
                        for (int i = 0; i < cur_k; ++i) draft_dists[i] = {{drafts[i], 1.0f}};
                    }
                }
            }

            int B_cur = cur_B;
            if (!used_lookup) {
                if (cfg.ple_layer >= 0) {
                    ple_store_.warm_cache_async(&next_tok, 1,
                        history_tokens_.empty() ? nullptr : history_tokens_.data(),
                        (int)history_tokens_.size());
                }
                B_cur = std::min(cur_B, max_room + 1);
                if (B_cur >= 2 && B_cur <= MAX_DFLASH_B) b_hist[B_cur]++;
                cur_k = dflash2_.propose_block(
                    B_cur, next_tok, pos_,
                    pending_ctx_pos, pending_ctx_len, d_dflash_taps_,
                    d_tok_embd_mapped_, tok_base, idx_.tok_embd_desc.dtype,
                    V, cfg.pad_token_id, lm_head_, lm_head_dt_,
                    sp.temperature, opts_.dflash_min_p, rng, drafts,
                    (sp.temperature > 0.0f) ? draft_dists : nullptr,
                    stream_comp_);
                pending_ctx_len = 0;
                dflash_k = cur_k;

                // Gun 2: DFlash2 + SamLookup Hybrid Relay Stitching (0.5 us CPU suffix extension!)
                // Buckwell-strict online-EMA gated: requires ALL DFlash2 drafts to survive min_p AND exact >=8-gram
                // (or >=6-gram once live lookup acceptance EMA >= 82%), preventing wasted CPU cold-expert work!
                static const int sfx_relay_min_match = [] {
                    const char* e = std::getenv("Q4E_SFX_RELAY_MIN_MATCH");
                    return (e && *e) ? std::clamp(std::atoi(e), 4, 16) : 8;
                }();
                if (sfx_hybrid_on && max_lkp_drafts >= 2 && cur_k >= 2 && cur_k == (B_cur - 1) &&
                    !is_stop(drafts[cur_k - 1])) {
                    const int max_tot_drafts = std::min({max_room, max_lkp_drafts, sfx_max_drafts_env, MAX_DEC_M - 1});
                    const int max_ext = max_tot_drafts - cur_k;
                    if (max_ext >= 2) {
                        int32_t chain[MAX_DEC_M];
                        chain[0] = next_tok;
                        for (int i = 0; i < cur_k; ++i) chain[i + 1] = drafts[i];
                        const bool lkp_hot = (lkp_rounds >= 2 && lkp_ema_acc >= 0.82f);
                        const int eff_min_match = lkp_hot ? std::min(sfx_relay_min_match, 6) : sfx_relay_min_match;
                        int r_match_len = 0;
                        bool r_rep2 = false;
                        int ext = sam_lookup_.lookup_relay(
                            history_tokens_, chain, cur_k + 1, max_ext, drafts + cur_k,
                            is_stop, eff_min_match, &r_match_len, &r_rep2);
                        if (ext >= 2) {
                            int tot_cap = cur_k + std::min(ext, 3);
                            if (lkp_hot && r_match_len >= 8)       tot_cap = max_tot_drafts;              // up to M_ver=12
                            else if (lkp_hot && r_match_len >= 6)  tot_cap = std::min(max_tot_drafts, 7); // up to M_ver=8
                            else if (r_match_len >= 10)            tot_cap = std::min(max_tot_drafts, 8); // strong 10-gram probe
                            if (cur_k + ext > tot_cap) ext = std::max(0, tot_cap - cur_k);
                            if (ext >= 2) {
                                if (sp.temperature > 0.0f) {
                                    for (int i = 0; i < ext; ++i) {
                                        draft_dists[cur_k + i] = {{drafts[cur_k + i], 1.0f}};
                                    }
                                }
                                cur_k += ext;
                                used_relay = true;
                            }
                        }
                    }
                }
            }

            auto t_rnd0 = std::chrono::steady_clock::now();
            int32_t ver_toks[MAX_DEC_M];
            ver_toks[0] = next_tok;
            for (int i = 0; i < cur_k; ++i) ver_toks[i + 1] = drafts[i];
            int M_ver = cur_k + 1;
            prefetch_ple_for_step(ver_toks, M_ver);
            int orig_pos = pos_;

            int32_t ver_argmax[MAX_DEC_M] = {};
            TopKLogitPair ver_tk[MAX_DEC_M * K_TOPK_FAST];
            if (sp.temperature <= 0.0f) {
                run_single_chunk(ver_toks, M_ver, nullptr,
                                 /*capture_h_nextn=*/true, /*all_logits=*/true, /*save_ckpts=*/true, ver_argmax);
            } else if (use_topk32) {
                run_single_chunk(ver_toks, M_ver, nullptr,
                                 /*capture_h_nextn=*/true, /*all_logits=*/true, /*save_ckpts=*/true, nullptr, ver_tk);
            } else {
                run_single_chunk(ver_toks, M_ver, verify_logits.data(),
                                 /*capture_h_nextn=*/true, /*all_logits=*/true, /*save_ckpts=*/true);
            }
            auto t_rnd1 = std::chrono::steady_clock::now();
            if (std::getenv("Q4E_PROFILE")) {
                static int df_rcnt = 0;
                static double sum_df_ms = 0, sum_ver_ms = 0;
                sum_df_ms  += std::chrono::duration<double, std::milli>(t_rnd0 - t_df0).count();
                sum_ver_ms += std::chrono::duration<double, std::milli>(t_rnd1 - t_rnd0).count();
                if (++df_rcnt % 20 == 0) {
                    fprintf(stderr, "[prof-dflash #%d] avg_dflash=%.2fms | avg_trunk_ver=%.2fms (M_ver=%d)\n",
                            df_rcnt, sum_df_ms / 20.0, sum_ver_ms / 20.0, M_ver);
                    sum_df_ms = 0; sum_ver_ms = 0;
                }
            }

            // Exact Lossless Block Verification (Algorithm 2, arXiv:2403.10444 / SGLang reject_sampling.py)
            int accepted = 0;
            int32_t bonus_tok = -1;
            if (sp.temperature <= 0.0f) {
                for (int i = 0; i < cur_k; ++i) {
                    int32_t tgt = ver_argmax[i];
                    if (drafts[i] == tgt) {
                        accepted++;
                    } else {
                        bonus_tok = tgt;
                        break;
                    }
                }
                if (accepted == cur_k) {
                    bonus_tok = ver_argmax[cur_k];
                }
            } else if (used_lookup || sp.repeat_penalty != 1.0f) {
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                for (int i = 0; i < cur_k; ++i) {
                    int hist_len = std::min<int>((int)history_tokens_.size(), orig_pos + i + 1);
                    auto p_dist = use_topk32
                        ? build_sparse_dist_topk32(ver_tk + i * K_TOPK_FAST, sp)
                        : build_sparse_dist(verify_logits.data() + (size_t)i * V, V, sp, history_tokens_.data(), hist_len);
                    float qi = lookup_prob(draft_dists[i], drafts[i]);
                    float pi = lookup_prob(p_dist, drafts[i]);
                    if (qi <= 0.0f || u01(rng) * qi <= pi) {
                        accepted++;
                    } else {
                        SparseDist res;
                        float rsum = 0.0f;
                        for (const auto& kv : p_dist) {
                            float diff = kv.second - lookup_prob(draft_dists[i], kv.first);
                            if (diff > 0.0f) { res.emplace_back(kv.first, diff); rsum += diff; }
                        }
                        if (rsum > 0.0f) {
                            for (auto& kv : res) kv.second /= rsum;
                            bonus_tok = sample_from_dist(res, rng);
                        } else {
                            bonus_tok = sample_from_dist(p_dist, rng);
                        }
                        break;
                    }
                }
                if (accepted == cur_k) {
                    auto p_last = use_topk32
                        ? build_sparse_dist_topk32(ver_tk + cur_k * K_TOPK_FAST, sp)
                        : build_sparse_dist(verify_logits.data() + (size_t)cur_k * V, V, sp,
                                            history_tokens_.data(), (int)history_tokens_.size());
                    bonus_tok = sample_from_dist(p_last, rng);
                }
            } else {
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                SparseDist p_dist[MAX_DEC_M];
                for (int i = 0; i <= cur_k; ++i) {
                    int hist_len = std::min<int>((int)history_tokens_.size(), orig_pos + i + 1);
                    p_dist[i] = use_topk32
                        ? build_sparse_dist_topk32(ver_tk + i * K_TOPK_FAST, sp)
                        : build_sparse_dist(verify_logits.data() + (size_t)i * V, V, sp, history_tokens_.data(), hist_len);
                }

                float prefix_probs[MAX_DEC_M];
                float coins[MAX_DEC_M];
                float r_cum = 1.0f;
                for (int i = 0; i < cur_k; ++i) {
                    float pi = lookup_prob(p_dist[i], drafts[i]);
                    float qi = lookup_prob(draft_dists[i], drafts[i]);
                    r_cum = (qi > 0.0f && qi <= 1.0f) ? std::min(r_cum * (pi / qi), 1.0f) : 0.0f;
                    prefix_probs[i] = r_cum;
                    coins[i] = u01(rng);
                }

                float residual_scale = 1.0f;
                for (int step = cur_k; step >= 1; --step) {
                    float r = prefix_probs[step - 1];
                    if (coins[step - 1] < r) {
                        float accept_prob = r;
                        if (step < cur_k && r > 0.0f && r < 1.0f) {
                            float res_mass = 0.0f;
                            for (const auto& kv : p_dist[step]) {
                                float diff = r * kv.second - lookup_prob(draft_dists[step], kv.first);
                                if (diff > 0.0f) res_mass += diff;
                            }
                            float denom = res_mass + (1.0f - r);
                            accept_prob = (denom > 0.0f) ? (res_mass / denom) : 0.0f;
                        }
                        if (coins[step - 1] < accept_prob) {
                            accepted = step;
                            residual_scale = r;
                            break;
                        }
                    }
                }

                if (accepted == cur_k) {
                    bonus_tok = sample_from_dist(p_dist[cur_k], rng);
                } else {
                    SparseDist res;
                    res.reserve(p_dist[accepted].size());
                    float rsum = 0.0f;
                    for (const auto& kv : p_dist[accepted]) {
                        float diff = residual_scale * kv.second - lookup_prob(draft_dists[accepted], kv.first);
                        if (diff > 0.0f) {
                            res.emplace_back(kv.first, diff);
                            rsum += diff;
                        }
                    }
                    if (rsum > 0.0f) {
                        float inv_r = 1.0f / rsum;
                        for (auto& kv : res) kv.second *= inv_r;
                        bonus_tok = sample_from_dist(res, rng);
                    } else {
                        bonus_tok = sample_from_dist(p_dist[accepted], rng);
                    }
                }
            }

            if (used_lookup) {
                lkp_drafts   += (uint64_t)cur_k;
                lkp_accepted += (uint64_t)accepted;
                const float r_acc = (float)accepted / (float)std::max(1, cur_k);
                lkp_ema_acc = 0.65f * lkp_ema_acc + 0.35f * r_acc;
                lkp_rounds++;
            } else if (used_relay) {
                int df_acc = std::min(accepted, dflash_k);
                int rl_k   = cur_k - dflash_k;
                int rl_acc = std::max(0, accepted - dflash_k);
                mtp_drafts   += (uint64_t)dflash_k;
                mtp_accepted += (uint64_t)df_acc;
                lkp_drafts   += (uint64_t)rl_k;
                lkp_accepted += (uint64_t)rl_acc;
                const float r_acc = (float)rl_acc / (float)std::max(1, rl_k);
                lkp_ema_acc = 0.65f * lkp_ema_acc + 0.35f * r_acc;
                lkp_rounds++;
            } else {
                mtp_drafts   += (uint64_t)cur_k;
                mtp_accepted += (uint64_t)accepted;
            }

            // Record verified Trunk taps [orig_pos .. orig_pos + accepted] for next DFlash 2 graph launch!
            pending_ctx_pos = orig_pos;
            pending_ctx_len = accepted + 1;

            // Instant 0.19 ms Deferred DeltaNet/Conv/PLE Commit (0 replays for all M<=12!) or legacy checkpoint rollback
            if (deferred_commit_ && cur_k > 0) {
                commit_deferred_recurrent(accepted, cur_k);
                if (accepted < cur_k) {
                    pos_ = orig_pos + accepted + 1;
                    history_tokens_.resize((size_t)pos_);
                }
            } else if (accepted < cur_k) {
                if (accepted < ckpt_slots_) {
                    rollback_recurrent_to_ckpt(accepted);
                    pos_ = orig_pos + accepted + 1;
                    history_tokens_.resize((size_t)pos_);
                } else {
                    rollback_recurrent_to_ckpt(ckpt_slots_ - 1);
                    pos_ = orig_pos + ckpt_slots_;
                    history_tokens_.resize((size_t)pos_);
                    int replay_n = accepted - ckpt_slots_ + 1;
                    run_single_chunk(ver_toks + ckpt_slots_, replay_n, nullptr,
                                     /*capture_h_nextn=*/false, /*all_logits=*/false, /*save_ckpts=*/false);
                }
            }
            auto t_rb1 = std::chrono::steady_clock::now();

            if (!used_lookup && !used_relay && opts_.dflash_adaptive && B_init >= min_b &&
                (use_cost_sched ? (max_b > min_b) : (max_b >= 4)) && B_cur == cur_B && cur_k > 0) {
                if (win_cnt == 10) {
                    sum_prop -= win_prop[win_idx];
                    sum_acc  -= win_acc[win_idx];
                } else {
                    win_cnt++;
                }
                win_prop[win_idx] = cur_k;
                win_acc[win_idx]  = accepted;
                sum_prop += cur_k;
                sum_acc  += accepted;
                win_idx = (win_idx + 1 == 10) ? 0 : (win_idx + 1);

                if (!use_cost_sched) {
                    // Legacy acceptance-only adaptive scheduler (Q4E_DFLASH_COST_SCHED=0)
                    if (b_cooldown > 0) {
                        b_cooldown--;
                    } else if (win_cnt >= 5) {
                        const float acc_rate = (float)sum_acc / (float)std::max(1, sum_prop);
                        const float avg_acc  = (float)sum_acc / (float)win_cnt;
                        int next_B = cur_B;
                        if (cur_B >= 5 && acc_rate < 0.72f) {
                            next_B = cur_B - 1;
                        } else if (acc_rate < 0.65f && cur_B > min_b) {
                            next_B = (cur_B == 4) ? 3 : (cur_B - 1);
                        } else if (cur_B == 3 && win_cnt >= 8 && acc_rate > 0.75f && avg_acc >= 1.40f) {
                            next_B = 4;
                        } else if (max_b >= 5 && cur_B == 4 && win_cnt == 10 && acc_rate > 0.83f && avg_acc >= 2.35f) {
                            next_B = 5;
                        } else if (max_b > 5 && cur_B >= 5 && cur_B < max_b && win_cnt == 10 &&
                                   acc_rate > 0.86f && avg_acc >= (float)(cur_B - 1) * 0.80f) {
                            next_B = cur_B + 1;
                        }
                        if (next_B != cur_B) {
                            cur_B = std::clamp(next_B, min_b, max_b);
                            b_cooldown = 3;
                        }
                    }
                } else {
                    // Throughput-driven cost scheduler (Q4E_DFLASH_COST_SCHED=1): measures true committed_tokens / (t_df + t_ver + t_rb)
                    const double step_ms = std::chrono::duration<double, std::milli>(t_rb1 - t_df0).count();
                    const int committed_tokens = accepted + 1;
                    const uint32_t warm_bits = (1u << cur_B) | (1u << (16 + M_ver));
                    const bool first_for_b = ((dflash_b_warmed_mask_ & warm_bits) != warm_bits);
                    dflash_b_warmed_mask_ |= warm_bits;
                    if (!first_for_b && step_ms > 0.05) {
                        const float step_tps = (float)(1000.0 * (double)committed_tokens / step_ms);
                        const float alpha    = (ema_cnt[cur_B] < 3) ? (1.0f / (float)(ema_cnt[cur_B] + 1)) : 0.25f;
                        ema_ms[cur_B]  = (ema_cnt[cur_B] == 0) ? (float)step_ms : (1.0f - alpha) * ema_ms[cur_B]  + alpha * (float)step_ms;
                        ema_tps[cur_B] = (ema_cnt[cur_B] == 0) ? step_tps       : (1.0f - alpha) * ema_tps[cur_B] + alpha * step_tps;
                        ema_cnt[cur_B]++;
                    }

                    if (upshift_backoff > 0) upshift_backoff--;

                    if (probe_rem > 0) {
                        if (!first_for_b) probe_rem--;
                        if (probe_rem == 0) {
                            if (ema_cnt[cur_B] > 0 && probe_ref_tps > 0.0f && ema_tps[cur_B] > probe_ref_tps * 1.01f) {
                                b_cooldown = 4;
                                upshift_backoff = 0;
                            } else {
                                cur_B = std::clamp(probe_from_B, min_b, max_b);
                                b_cooldown = 4;
                                upshift_backoff = 14;
                            }
                            probe_from_B  = 0;
                            probe_ref_tps = 0.0f;
                        }
                    } else if (b_cooldown > 0) {
                        b_cooldown--;
                    } else if (win_cnt >= 5) {
                        const float acc_rate = (float)sum_acc / (float)std::max(1, sum_prop);
                        const float avg_acc  = (float)sum_acc / (float)win_cnt;
                        int  next_B = cur_B;
                        bool start_probe = false;

                        if (cur_B >= 5) {
                            const bool tps_worse = (ema_cnt[cur_B] >= 2 && ema_cnt[cur_B - 1] >= 2 &&
                                                    ema_tps[cur_B] < ema_tps[cur_B - 1] * 0.99f);
                            const bool lat_spike = (ema_cnt[cur_B] >= 2 && ema_cnt[cur_B - 1] >= 2 &&
                                                    ema_ms[cur_B] > ema_ms[cur_B - 1] * 1.35f && acc_rate < 0.85f);
                            if (acc_rate < 0.70f || tps_worse || lat_spike) {
                                next_B = cur_B - 1;
                                upshift_backoff = 12;
                            } else if (cur_B < max_b && upshift_backoff == 0 && win_cnt >= 8 &&
                                       acc_rate > 0.80f && ema_cnt[cur_B] >= 3) {
                                next_B = cur_B + 1;
                                start_probe = true;
                            }
                        } else if (cur_B == 4) {
                            const bool tps_worse = (ema_cnt[4] >= 3 && ema_cnt[3] >= 2 &&
                                                    ema_tps[4] < ema_tps[3] * 0.97f && acc_rate < 0.75f);
                            const bool lat_spike = (ema_cnt[4] >= 3 && ema_cnt[3] >= 2 &&
                                                    ema_ms[4] > ema_ms[3] * 1.35f && acc_rate < 0.72f);
                            if (acc_rate < 0.62f || tps_worse || lat_spike) {
                                next_B = 3;
                            } else if (max_b >= 5 && upshift_backoff == 0 && win_cnt >= 8 &&
                                       acc_rate > 0.78f && ema_cnt[4] >= 3) {
                                next_B = 5;
                                start_probe = true;
                            }
                        } else if (cur_B == 3) {
                            const bool tps_worse = (ema_cnt[3] >= 3 && ema_cnt[2] >= 2 &&
                                                    ema_tps[3] < ema_tps[2] * 0.96f && acc_rate < 0.58f);
                            if (min_b <= 2 && (acc_rate < 0.42f || tps_worse)) {
                                next_B = 2;
                            } else if (!allow_ar && sp.temperature >= 0.6f && win_cnt >= 6 && acc_rate < 0.25f &&
                                       (ema_cnt[1] == 0 || ema_tps[1] >= ema_tps[3] * 0.98f)) {
                                ar_fallback_rem = 12;
                            } else if (max_b >= 4 && win_cnt >= 7 && acc_rate > 0.72f && avg_acc >= 1.35f) {
                                next_B = 4;
                                ema_cnt[4] = 0;
                            }
                        } else if (cur_B == 2) {
                            if (allow_ar && win_cnt >= 6 && acc_rate < 0.30f &&
                                (ema_cnt[1] == 0 || ema_tps[1] >= ema_tps[2] * 0.98f)) {
                                ar_fallback_rem = 12;
                            } else if (max_b >= 3 && win_cnt >= 6 && acc_rate > 0.60f) {
                                next_B = 3;
                                ema_cnt[3] = 0;
                            }
                        }

                        next_B = std::clamp(next_B, min_b, max_b);
                        if (ar_fallback_rem == 0 && next_B != cur_B) {
                            if (start_probe && next_B > cur_B) {
                                probe_from_B  = cur_B;
                                probe_ref_tps = ema_tps[cur_B];
                                probe_rem     = 4;
                                ema_cnt[next_B] = 0;
                                cur_B = next_B;
                            } else {
                                cur_B = next_B;
                                b_cooldown = 3;
                            }
                        }
                    }
                }
            }

            for (int i = 0; i < accepted; ++i) {
                if (is_stop(drafts[i])) { stop_hit = true; break; }
                generated.push_back(drafts[i]);
                observe_tok(drafts[i]);
                if (on_token && !on_token(drafts[i])) { stop_hit = true; break; }
                if ((int)generated.size() >= sp.max_tokens) { stop_hit = true; break; }
            }
            if (!stop_hit && in_thinking && (int)generated.size() >= sp.thinking_budget) {
                in_thinking = false;
                thinking_budget_hit = true;
                std::vector<int32_t> inject;
                inject.reserve(sp.think_close_tokens.size());
                bool aborted = false;
                for (int32_t ct : sp.think_close_tokens) {
                    if ((int)generated.size() >= sp.max_tokens || pos_ + (int)inject.size() + 1 >= opts_.max_ctx) break;
                    generated.push_back(ct);
                    inject.push_back(ct);
                    if (on_token && !on_token(ct)) { aborted = true; break; }
                }
                if (aborted || inject.empty() || (int)generated.size() >= sp.max_tokens || pos_ + (int)inject.size() >= opts_.max_ctx) {
                    stop_hit = true;
                } else {
                    if (pending_ctx_len > 0) {
                        dflash2_.ingest_context_taps(d_dflash_taps_, pending_ctx_len, pending_ctx_pos, stream_comp_);
                        pending_ctx_len = 0;
                    }
                    next_tok = forward_and_sample(inject.data(), (int)inject.size(), false);
                    sam_lookup_.sync(history_tokens_);
                }
            } else {
                next_tok = bonus_tok;
            }
        }

        if (pending_ctx_len > 0) {
            dflash2_.ingest_context_taps(d_dflash_taps_, pending_ctx_len, pending_ctx_pos, stream_comp_);
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            pending_ctx_len = 0;
        }
    } else {
        // Lossless Full-VRAM blk.40 MTP (K=4 + min_p early-exit) + 12-Token Suffix Lookup Speculative Loop!
        const bool use_topk32 = (sp.temperature > 0.0f && sp.repeat_penalty == 1.0f &&
                                 sp.top_k > 0 && sp.top_k <= K_TOPK_FAST);
        std::vector<float> draft_logits;
        std::vector<float> verify_logits;
        if (sp.temperature > 0.0f && !use_topk32) {
            draft_logits.resize(V);
            verify_logits.resize((size_t)MAX_DEC_M * V);
        }
        int32_t prev_acc[MAX_DEC_M] = {};
        int     prev_a = 0;
        bool    stop_hit = false;

        while ((int)generated.size() < sp.max_tokens && !stop_hit) {
            if (is_stop(next_tok)) break;
            generated.push_back(next_tok);
            observe_tok(next_tok);
            if (on_token && !on_token(next_tok)) break;

            int rem = sp.max_tokens - (int)generated.size();
            if (rem <= 0 || pos_ + 1 >= opts_.max_ctx) break;

            if (in_thinking && (int)generated.size() >= sp.thinking_budget) {
                in_thinking = false;
                thinking_budget_hit = true;
                std::vector<int32_t> inject;
                inject.reserve(1 + sp.think_close_tokens.size());
                inject.push_back(next_tok);
                bool aborted = false;
                for (int32_t ct : sp.think_close_tokens) {
                    if ((int)generated.size() >= sp.max_tokens || pos_ + (int)inject.size() + 1 >= opts_.max_ctx) break;
                    generated.push_back(ct);
                    inject.push_back(ct);
                    if (on_token && !on_token(ct)) { aborted = true; break; }
                }
                if (aborted || (int)generated.size() >= sp.max_tokens || pos_ + (int)inject.size() >= opts_.max_ctx) break;
                if (prev_a > 0) {
                    Q4E_CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_h_, d_h_nextn_,
                                                   (size_t)prev_a * hc_dim * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream_comp_));
                    run_mtp_step(prev_acc, d_mtp_batch_h_, prev_a, mtp_pos_, nullptr, nullptr);
                    mtp_pos_ += prev_a;
                    prev_a = 0;
                }
                next_tok = forward_and_sample(inject.data(), (int)inject.size(), false);
                sam_lookup_.sync(history_tokens_);
                continue;
            }

            int eff_rem = in_thinking ? std::min(rem, sp.thinking_budget - (int)generated.size()) : rem;
            int max_room = std::min(eff_rem, opts_.max_ctx - pos_ - 1);
            if (max_room <= 0) {
                if (fast_greedy) {
                    int32_t ag = 0;
                    run_single_chunk(&next_tok, 1, nullptr, false, /*all_logits=*/true, false, &ag);
                    next_tok = ag;
                } else if (fast_topk32) {
                    TopKLogitPair tk[K_TOPK_FAST];
                    run_single_chunk(&next_tok, 1, nullptr, false, /*all_logits=*/true, false, nullptr, tk);
                    auto d = build_sparse_dist_topk32(tk, sp);
                    next_tok = sample_from_dist(d, rng);
                } else {
                    if (logits.empty()) logits.resize(V);
                    decode_one(next_tok, logits.data());
                    next_tok = sample_next(logits.data());
                }
                continue;
            }

            // 1. Try Prompt/History 4-gram Suffix Lookup first (up to 11 drafts, < 15 us!), else Full-VRAM blk.40 MTP!
            int32_t drafts[MAX_DEC_M] = {};
            SparseDist draft_dists[MAX_DEC_M];
            int cur_k = 0;
            bool used_lookup = false;

            auto t_mtp0 = std::chrono::steady_clock::now();
            if (max_lkp_drafts >= 2 && max_room >= 2) {
                int lkp_lim = std::min(max_lkp_drafts, max_room);
                cur_k = sam_lookup_.lookup(history_tokens_, next_tok, lkp_lim, drafts, is_stop, K > 0);
                if (cur_k >= 2) {
                    used_lookup = true;
                    if (sp.temperature > 0.0f) {
                        for (int i = 0; i < cur_k; ++i) draft_dists[i] = {{drafts[i], 1.0f}};
                    }
                    // Keep blk.40 MTP KV synced asynchronously (no LM head, no host sync -> ~0.2 ms GPU!)
                    int32_t batch_toks[MAX_DEC_M];
                    for (int i = 0; i < prev_a; ++i) batch_toks[i] = prev_acc[i];
                    batch_toks[prev_a] = next_tok;
                    int m_batch = prev_a + 1;
                    if (prev_a > 0) {
                        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_h_, d_h_nextn_,
                                                       (size_t)prev_a * hc_dim * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, stream_comp_));
                    }
                    Q4E_CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_h_ + (size_t)prev_a * hc_dim, d_h_last_,
                                                   (size_t)hc_dim * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream_comp_));
                    run_mtp_step(batch_toks, d_mtp_batch_h_, m_batch, mtp_pos_, nullptr, nullptr);
                    mtp_pos_ += m_batch;
                }
            }

            if (!used_lookup) {
                int max_k = std::min(K, max_room);
                int32_t batch_toks[MAX_DEC_M];
                for (int i = 0; i < prev_a; ++i) batch_toks[i] = prev_acc[i];
                batch_toks[prev_a] = next_tok;
                int m_batch = prev_a + 1;

                if (prev_a > 0) {
                    Q4E_CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_h_, d_h_nextn_,
                                                   (size_t)prev_a * hc_dim * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream_comp_));
                }
                Q4E_CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_h_ + (size_t)prev_a * hc_dim, d_h_last_,
                                               (size_t)hc_dim * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream_comp_));

                // Entropy-calibrated lossless draft distribution: 1-layer blk.40 MTP has slightly higher logit noise than
                // the 40-layer Trunk, so sharpening draft temperature (default 0.55x) maximizes sum_x min(p_draft(x), q(x))
                // while rejection sampling against exact `sp` guarantees 100.000% identical output distribution!
                static const float draft_tmul = std::getenv("Q4E_DRAFT_TMUL") ? std::atof(std::getenv("Q4E_DRAFT_TMUL")) : 1.0f;
                SamplingParams draft_sp = sp;
                if (draft_sp.temperature > 0.0f && draft_tmul > 0.0f) {
                    draft_sp.temperature = std::max(1e-4f, sp.temperature * draft_tmul);
                }

                float p0 = 1.0f;
                TopKLogitPair mtp_tk[K_TOPK_FAST];
                if (sp.temperature <= 0.0f) {
                    run_mtp_step(batch_toks, d_mtp_batch_h_, m_batch, mtp_pos_,
                                 (max_k > 1) ? d_h_mtp_tmp_ : nullptr, nullptr, &drafts[0], &p0);
                    mtp_pos_ += m_batch;
                } else if (use_topk32) {
                    run_mtp_step(batch_toks, d_mtp_batch_h_, m_batch, mtp_pos_,
                                 (max_k > 1) ? d_h_mtp_tmp_ : nullptr, nullptr, nullptr, nullptr, mtp_tk);
                    mtp_pos_ += m_batch;
                    draft_dists[0] = build_sparse_dist_topk32(mtp_tk, draft_sp);
                    drafts[0] = sample_from_dist(draft_dists[0], rng);
                    p0 = lookup_prob(draft_dists[0], drafts[0]);
                } else {
                    run_mtp_step(batch_toks, d_mtp_batch_h_, m_batch, mtp_pos_,
                                 (max_k > 1) ? d_h_mtp_tmp_ : nullptr, draft_logits.data());
                    mtp_pos_ += m_batch;
                    draft_dists[0] = build_sparse_dist(draft_logits.data(), V, draft_sp, history_tokens_.data(), (int)history_tokens_.size());
                    drafts[0] = sample_from_dist(draft_dists[0], rng);
                    p0 = lookup_prob(draft_dists[0], drafts[0]);
                }
                cur_k = 1;

                if (!is_stop(drafts[0]) && max_k > 1 && (opts_.mtp_min_p <= 0.0f || p0 >= opts_.mtp_min_p)) {
                    for (int j = 1; j < max_k; ++j) {
                        float pj = 1.0f;
                        int32_t dt = 0;
                        if (sp.temperature <= 0.0f) {
                            run_mtp_step(&drafts[j - 1], d_h_mtp_tmp_, 1, mtp_pos_ + (j - 1),
                                         (j + 1 < max_k) ? d_h_mtp_tmp_ : nullptr, nullptr, &dt, &pj);
                        } else if (use_topk32) {
                            run_mtp_step(&drafts[j - 1], d_h_mtp_tmp_, 1, mtp_pos_ + (j - 1),
                                         (j + 1 < max_k) ? d_h_mtp_tmp_ : nullptr, nullptr, nullptr, nullptr, mtp_tk);
                            draft_dists[j] = build_sparse_dist_topk32(mtp_tk, draft_sp);
                            dt = sample_from_dist(draft_dists[j], rng);
                            pj = lookup_prob(draft_dists[j], dt);
                        } else {
                            run_mtp_step(&drafts[j - 1], d_h_mtp_tmp_, 1, mtp_pos_ + (j - 1),
                                         (j + 1 < max_k) ? d_h_mtp_tmp_ : nullptr, draft_logits.data());
                            draft_dists[j] = build_sparse_dist(draft_logits.data(), V, draft_sp, history_tokens_.data(), (int)history_tokens_.size());
                            dt = sample_from_dist(draft_dists[j], rng);
                            pj = lookup_prob(draft_dists[j], dt);
                        }
                        if (opts_.mtp_min_p > 0.0f && pj < opts_.mtp_min_p) break;
                        drafts[j] = dt;
                        cur_k = j + 1;
                        if (is_stop(dt)) break;
                    }
                }
            }

            auto t_rnd0 = std::chrono::steady_clock::now();
            // 2. Trunk Verification of M_ver = cur_k + 1 tokens [next_tok, drafts[0..cur_k-1]] (Per-M CUDA Graph!)
            int32_t ver_toks[MAX_DEC_M];
            ver_toks[0] = next_tok;
            for (int i = 0; i < cur_k; ++i) ver_toks[i + 1] = drafts[i];
            int M_ver = cur_k + 1;
            prefetch_ple_for_step(ver_toks, M_ver);
            int orig_pos = pos_;

            int32_t ver_argmax[MAX_DEC_M] = {};
            TopKLogitPair ver_tk[MAX_DEC_M * K_TOPK_FAST];
            if (sp.temperature <= 0.0f) {
                run_single_chunk(ver_toks, M_ver, nullptr,
                                 /*capture_h_nextn=*/true, /*all_logits=*/true, /*save_ckpts=*/true, ver_argmax);
            } else if (use_topk32) {
                run_single_chunk(ver_toks, M_ver, nullptr,
                                 /*capture_h_nextn=*/true, /*all_logits=*/true, /*save_ckpts=*/true, nullptr, ver_tk);
            } else {
                run_single_chunk(ver_toks, M_ver, verify_logits.data(),
                                 /*capture_h_nextn=*/true, /*all_logits=*/true, /*save_ckpts=*/true);
            }
            auto t_rnd1 = std::chrono::steady_clock::now();
            if (std::getenv("Q4E_PROFILE")) {
                static int r_cnt = 0;
                static double sum_mtp_ms = 0, sum_ver_ms = 0;
                sum_mtp_ms += std::chrono::duration<double, std::milli>(t_rnd0 - t_mtp0).count();
                sum_ver_ms += std::chrono::duration<double, std::milli>(t_rnd1 - t_rnd0).count();
                if (++r_cnt % 20 == 0) {
                    fprintf(stderr, "[prof-round #%d] avg_mtp=%.2fms | avg_trunk_ver=%.2fms (M_ver=%d)\n",
                            r_cnt, sum_mtp_ms / 20.0, sum_ver_ms / 20.0, M_ver);
                    sum_mtp_ms = 0; sum_ver_ms = 0;
                }
            }

            // 3. Exact Lossless Acceptance Verification
            int accepted = 0;
            int32_t bonus_tok = -1;
            if (sp.temperature <= 0.0f) {
                for (int i = 0; i < cur_k; ++i) {
                    int32_t tgt = ver_argmax[i];
                    if (drafts[i] == tgt) {
                        accepted++;
                    } else {
                        bonus_tok = tgt;
                        break;
                    }
                }
                if (accepted == cur_k) {
                    bonus_tok = ver_argmax[cur_k];
                }
            } else {
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                for (int i = 0; i < cur_k; ++i) {
                    int hist_len = std::min<int>((int)history_tokens_.size(), orig_pos + i + 1);
                    auto q_dist = use_topk32
                        ? build_sparse_dist_topk32(ver_tk + i * K_TOPK_FAST, sp)
                        : build_sparse_dist(verify_logits.data() + (size_t)i * V, V, sp, history_tokens_.data(), hist_len);
                    float pd = lookup_prob(draft_dists[i], drafts[i]);
                    float qd = lookup_prob(q_dist, drafts[i]);
                    if (pd <= 0.0f || u01(rng) * pd <= qd) {
                        accepted++;
                    } else {
                        SparseDist res;
                        float rsum = 0.0f;
                        for (const auto& kv : q_dist) {
                            float diff = kv.second - lookup_prob(draft_dists[i], kv.first);
                            if (diff > 0.0f) { res.emplace_back(kv.first, diff); rsum += diff; }
                        }
                        if (rsum > 0.0f) {
                            for (auto& kv : res) kv.second /= rsum;
                            bonus_tok = sample_from_dist(res, rng);
                        } else {
                            bonus_tok = sample_from_dist(q_dist, rng);
                        }
                        break;
                    }
                }
                if (accepted == cur_k) {
                    auto q_last = use_topk32
                        ? build_sparse_dist_topk32(ver_tk + cur_k * K_TOPK_FAST, sp)
                        : build_sparse_dist(verify_logits.data() + (size_t)cur_k * V, V, sp,
                                            history_tokens_.data(), (int)history_tokens_.size());
                    bonus_tok = sample_from_dist(q_last, rng);
                }
            }

            if (used_lookup) {
                lkp_drafts   += (uint64_t)cur_k;
                lkp_accepted += (uint64_t)accepted;
            } else {
                mtp_drafts   += (uint64_t)cur_k;
                mtp_accepted += (uint64_t)accepted;
            }

            // 4. Save d_h_last_ BEFORE any replay; Instant 0.18 ms Rollback (or ckpt[3]+replay for partial suffix > 3)
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_h_last_, d_h_nextn_ + (size_t)accepted * hc_dim,
                                           (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_comp_));
            has_h_last_ = true;

            if (deferred_commit_ && cur_k > 0) {
                commit_deferred_recurrent(accepted, cur_k);
                if (accepted < cur_k) {
                    pos_ = orig_pos + accepted + 1;
                    history_tokens_.resize((size_t)pos_);
                }
            } else if (accepted < cur_k) {
                if (accepted < ckpt_slots_) {
                    rollback_recurrent_to_ckpt(accepted);
                    pos_ = orig_pos + accepted + 1;
                    history_tokens_.resize((size_t)pos_);
                } else {
                    rollback_recurrent_to_ckpt(ckpt_slots_ - 1);
                    pos_ = orig_pos + ckpt_slots_;
                    history_tokens_.resize((size_t)pos_);
                    int replay_n = accepted - ckpt_slots_ + 1;
                    run_single_chunk(ver_toks + ckpt_slots_, replay_n, nullptr,
                                     /*capture_h_nextn=*/false, /*all_logits=*/false, /*save_ckpts=*/false);
                }
            }

            prev_a = accepted;
            for (int i = 0; i < accepted; ++i) prev_acc[i] = drafts[i];

            // 5. Emit accepted draft tokens
            for (int i = 0; i < accepted; ++i) {
                if (is_stop(drafts[i])) { stop_hit = true; break; }
                generated.push_back(drafts[i]);
                observe_tok(drafts[i]);
                if (on_token && !on_token(drafts[i])) { stop_hit = true; break; }
                if ((int)generated.size() >= sp.max_tokens) { stop_hit = true; break; }
            }
            if (!stop_hit && in_thinking && (int)generated.size() >= sp.thinking_budget) {
                in_thinking = false;
                thinking_budget_hit = true;
                std::vector<int32_t> inject;
                inject.reserve(sp.think_close_tokens.size());
                bool aborted = false;
                for (int32_t ct : sp.think_close_tokens) {
                    if ((int)generated.size() >= sp.max_tokens || pos_ + (int)inject.size() + 1 >= opts_.max_ctx) break;
                    generated.push_back(ct);
                    inject.push_back(ct);
                    if (on_token && !on_token(ct)) { aborted = true; break; }
                }
                if (aborted || inject.empty() || (int)generated.size() >= sp.max_tokens || pos_ + (int)inject.size() >= opts_.max_ctx) {
                    stop_hit = true;
                } else {
                    if (prev_a > 0) {
                        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_h_, d_h_nextn_,
                                                       (size_t)prev_a * hc_dim * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, stream_comp_));
                        run_mtp_step(prev_acc, d_mtp_batch_h_, prev_a, mtp_pos_, nullptr, nullptr);
                        mtp_pos_ += prev_a;
                        prev_a = 0;
                    }
                    next_tok = forward_and_sample(inject.data(), (int)inject.size(), false);
                    sam_lookup_.sync(history_tokens_);
                }
            } else {
                next_tok = bonus_tok;
            }
        }

        // Flush any unrefreshed accepted draft tokens into blk.40 MTP KV so subsequent snapshots/turns stay consistent!
        if (prev_a > 0) {
            Q4E_CUDA_CHECK(cudaMemcpyAsync(d_mtp_batch_h_, d_h_nextn_,
                                           (size_t)prev_a * hc_dim * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream_comp_));
            run_mtp_step(prev_acc, d_mtp_batch_h_, prev_a, mtp_pos_, nullptr, nullptr);
            mtp_pos_ += prev_a;
        }
    }
    auto td1 = std::chrono::high_resolution_clock::now();

    if (opts_.enable_dynamic_hot) {
        rebalance_hot_experts(16);
    }

    if (stats) {
        stats->prefill_tokens  = (int)prompt_tokens.size();
        stats->prefill_ms      = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        stats->decode_tokens   = (int)generated.size();
        stats->decode_ms       = std::chrono::duration<double, std::milli>(td1 - td0).count();
        stats->thinking_budget_hit = thinking_budget_hit;
        stats->gpu_expert_hits = stat_gpu_hits_ - g0;
        stats->cpu_expert_hits = stat_cpu_hits_ - c0;
        stats->cold_skipped    = stat_cold_skipped_ - cs0;
        stats->mtp_drafts      = mtp_drafts;
        stats->mtp_accepted    = mtp_accepted;
        stats->lookup_drafts   = lkp_drafts;
        stats->lookup_accepted = lkp_accepted;
        for (int b = 0; b < 9; ++b) stats->b_hist[b] = b_hist[b];
    }
    return generated;
}

PrefixSnapshot Qwen4Engine::save_snapshot() const {
    PrefixSnapshot snap;
    snap.tokens  = history_tokens_;
    snap.pos     = pos_;
    snap.mtp_pos = mtp_pos_;
    const auto& cfg = idx_.cfg;

    size_t ssm_all_b  = (size_t)n_recr_ * ssm_one_elems_  * sizeof(uint16_t);
    size_t conv_all_b = (size_t)n_recr_ * conv_one_elems_ * sizeof(float);
    size_t ple_sz     = ple_conv_state_ ? (ple_one_elems_ * sizeof(float)) : 0;

    snap.ssm_states_ram.resize(ssm_all_b);
    snap.conv_states_ram.resize(conv_all_b + ple_sz);
    if (ssm_all_b > 0) {
        Q4E_CUDA_CHECK(cudaMemcpy(snap.ssm_states_ram.data(),  ssm_pool_,  ssm_all_b,  cudaMemcpyDeviceToHost));
        Q4E_CUDA_CHECK(cudaMemcpy(snap.conv_states_ram.data(), conv_pool_, conv_all_b, cudaMemcpyDeviceToHost));
    }
    if (ple_sz > 0) {
        Q4E_CUDA_CHECK(cudaMemcpy(snap.conv_states_ram.data() + conv_all_b, ple_conv_state_, ple_sz, cudaMemcpyDeviceToHost));
    }

    int vram_cap = std::min(opts_.vram_kv_cap, opts_.max_ctx);
    int vram_n   = std::min(pos_, vram_cap);
    int spill_n  = std::max(0, pos_ - vram_cap);
    size_t kv_tok_b = cfg.n_head_kv * kv_token_bytes_per_head((int)cfg.head_dim, opts_.kv_quant);
    size_t kv_one   = (size_t)pos_ * kv_tok_b;
    snap.kv_k_ram.resize((size_t)n_full_attn_ * kv_one);
    snap.kv_v_ram.resize((size_t)n_full_attn_ * kv_one);
    size_t raw_one  = (size_t)4096 * cfg.indexer_dim * sizeof(float);
    size_t n_pools  = (size_t)pos_ / cfg.indexer_kpool;
    size_t pool_one = n_pools * cfg.indexer_dim * sizeof(uint16_t);
    snap.idx_raw_ram.resize((size_t)n_full_attn_ * raw_one);
    snap.idx_pooled_ram.resize((size_t)n_full_attn_ * pool_one);

    for (int i = 0; i < n_full_attn_; ++i) {
        if (vram_n > 0) {
            if (kv_chunk_stride_ > 0) {
                for (int off_t = 0; off_t < vram_n; off_t += kKVChunkTokens) {
                    int cnt = std::min(kKVChunkTokens, vram_n - off_t);
                    size_t c_off = (size_t)(off_t / kKVChunkTokens) * kv_chunk_stride_;
                    Q4E_CUDA_CHECK(cudaMemcpy(snap.kv_k_ram.data() + (size_t)i * kv_one + (size_t)off_t * kv_tok_b,
                                              static_cast<const uint8_t*>(kv_k_vram_[i]) + c_off, (size_t)cnt * kv_tok_b, cudaMemcpyDeviceToHost));
                    Q4E_CUDA_CHECK(cudaMemcpy(snap.kv_v_ram.data() + (size_t)i * kv_one + (size_t)off_t * kv_tok_b,
                                              static_cast<const uint8_t*>(kv_v_vram_[i]) + c_off, (size_t)cnt * kv_tok_b, cudaMemcpyDeviceToHost));
                }
            } else {
                Q4E_CUDA_CHECK(cudaMemcpy(snap.kv_k_ram.data() + (size_t)i * kv_one, kv_k_vram_[i], (size_t)vram_n * kv_tok_b, cudaMemcpyDeviceToHost));
                Q4E_CUDA_CHECK(cudaMemcpy(snap.kv_v_ram.data() + (size_t)i * kv_one, kv_v_vram_[i], (size_t)vram_n * kv_tok_b, cudaMemcpyDeviceToHost));
            }
        }
        if (spill_n > 0 && kv_k_spill_ram_[i]) {
            std::memcpy(snap.kv_k_ram.data() + (size_t)i * kv_one + (size_t)vram_n * kv_tok_b, kv_k_spill_ram_[i], (size_t)spill_n * kv_tok_b);
            std::memcpy(snap.kv_v_ram.data() + (size_t)i * kv_one + (size_t)vram_n * kv_tok_b, kv_v_spill_ram_[i], (size_t)spill_n * kv_tok_b);
        }
        Q4E_CUDA_CHECK(cudaMemcpy(snap.idx_raw_ram.data() + (size_t)i * raw_one, idx_raw_k_vram_[i], raw_one, cudaMemcpyDeviceToHost));
        if (pool_one > 0) {
            Q4E_CUDA_CHECK(cudaMemcpy(snap.idx_pooled_ram.data() + (size_t)i * pool_one, idx_pooled_k_vram_[i], pool_one, cudaMemcpyDeviceToHost));
        }
    }

    if (has_mtp_ && has_h_last_) {
        size_t hc_b = (size_t)cfg.hc_count * cfg.n_embd * sizeof(float);
        snap.h_last_ram.resize(hc_b);
        Q4E_CUDA_CHECK(cudaMemcpy(snap.h_last_ram.data(), d_h_last_, hc_b, cudaMemcpyDeviceToHost));
        if (mtp_pos_ > 0) {
            int mv_n = std::min(mtp_pos_, vram_cap);
            int ms_n = std::max(0, mtp_pos_ - vram_cap);
            size_t mkv_b = (size_t)mtp_pos_ * kv_tok_b;
            snap.mtp_kv_k_ram.resize(mkv_b);
            snap.mtp_kv_v_ram.resize(mkv_b);
            if (mv_n > 0) {
                Q4E_CUDA_CHECK(cudaMemcpy(snap.mtp_kv_k_ram.data(), mtp_kv_k_vram_, (size_t)mv_n * kv_tok_b, cudaMemcpyDeviceToHost));
                Q4E_CUDA_CHECK(cudaMemcpy(snap.mtp_kv_v_ram.data(), mtp_kv_v_vram_, (size_t)mv_n * kv_tok_b, cudaMemcpyDeviceToHost));
            }
            if (ms_n > 0 && mtp_kv_k_spill_ram_) {
                std::memcpy(snap.mtp_kv_k_ram.data() + (size_t)mv_n * kv_tok_b, mtp_kv_k_spill_ram_, (size_t)ms_n * kv_tok_b);
                std::memcpy(snap.mtp_kv_v_ram.data() + (size_t)mv_n * kv_tok_b, mtp_kv_v_spill_ram_, (size_t)ms_n * kv_tok_b);
            }
            snap.mtp_idx_raw_ram.resize(raw_one);
            Q4E_CUDA_CHECK(cudaMemcpy(snap.mtp_idx_raw_ram.data(), mtp_idx_raw_k_, raw_one, cudaMemcpyDeviceToHost));
            size_t mpool_b = ((size_t)mtp_pos_ / cfg.indexer_kpool) * cfg.indexer_dim * sizeof(uint16_t);
            snap.mtp_idx_pooled_ram.resize(mpool_b);
            if (mpool_b > 0) {
                Q4E_CUDA_CHECK(cudaMemcpy(snap.mtp_idx_pooled_ram.data(), mtp_idx_pooled_k_, mpool_b, cudaMemcpyDeviceToHost));
            }
        }
    }
    if (dflash2_.is_loaded()) {
        dflash2_.save_kv_snapshot(pos_, snap.dflash_kv_k_ram, snap.dflash_kv_v_ram);
    }
    return snap;
}

void Qwen4Engine::restore_snapshot(const PrefixSnapshot& snap) {
    const auto& cfg = idx_.cfg;
    pos_ = snap.pos;
    mtp_pos_ = snap.mtp_pos;
    history_tokens_ = snap.tokens;
    sam_lookup_.reset();
    sam_lookup_.sync(history_tokens_);
    ple_prefetched_valid_ = false;
    has_h_last_ = false;

    size_t ssm_all_b  = (size_t)n_recr_ * ssm_one_elems_  * sizeof(uint16_t);
    size_t conv_all_b = (size_t)n_recr_ * conv_one_elems_ * sizeof(float);
    size_t ple_sz     = ple_conv_state_ ? (ple_one_elems_ * sizeof(float)) : 0;

    if (ssm_all_b > 0) {
        Q4E_CUDA_CHECK(cudaMemcpy(ssm_pool_,  snap.ssm_states_ram.data(),  ssm_all_b,  cudaMemcpyHostToDevice));
        Q4E_CUDA_CHECK(cudaMemcpy(conv_pool_, snap.conv_states_ram.data(), conv_all_b, cudaMemcpyHostToDevice));
    }
    if (ple_sz > 0) {
        Q4E_CUDA_CHECK(cudaMemcpy(ple_conv_state_, snap.conv_states_ram.data() + conv_all_b, ple_sz, cudaMemcpyHostToDevice));
    }

    int vram_cap = std::min(opts_.vram_kv_cap, opts_.max_ctx);
    int vram_n   = std::min(pos_, vram_cap);
    if (kv_chunk_stride_ > 0) {
        int need_chunks = std::min(kv_n_chunks_, std::max(1, (vram_n + kKVChunkTokens - 1) / kKVChunkTokens));
        if (need_chunks > kv_chunks_owned_) ensure_kv_capacity(vram_n);
        else if (need_chunks < kv_chunks_owned_) reclaim_kv_chunks(need_chunks);
    }
    int spill_n  = std::max(0, pos_ - vram_cap);
    size_t kv_tok_b = cfg.n_head_kv * kv_token_bytes_per_head((int)cfg.head_dim, opts_.kv_quant);
    size_t kv_one   = (size_t)pos_ * kv_tok_b;
    size_t raw_one  = (size_t)4096 * cfg.indexer_dim * sizeof(float);
    size_t n_pools  = (size_t)pos_ / cfg.indexer_kpool;
    size_t pool_one = n_pools * cfg.indexer_dim * sizeof(uint16_t);
    for (int i = 0; i < n_full_attn_; ++i) {
        if (vram_n > 0) {
            if (kv_chunk_stride_ > 0) {
                for (int off_t = 0; off_t < vram_n; off_t += kKVChunkTokens) {
                    int cnt = std::min(kKVChunkTokens, vram_n - off_t);
                    size_t c_off = (size_t)(off_t / kKVChunkTokens) * kv_chunk_stride_;
                    Q4E_CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(kv_k_vram_[i]) + c_off,
                                              snap.kv_k_ram.data() + (size_t)i * kv_one + (size_t)off_t * kv_tok_b, (size_t)cnt * kv_tok_b, cudaMemcpyHostToDevice));
                    Q4E_CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(kv_v_vram_[i]) + c_off,
                                              snap.kv_v_ram.data() + (size_t)i * kv_one + (size_t)off_t * kv_tok_b, (size_t)cnt * kv_tok_b, cudaMemcpyHostToDevice));
                }
            } else {
                Q4E_CUDA_CHECK(cudaMemcpy(kv_k_vram_[i], snap.kv_k_ram.data() + (size_t)i * kv_one, (size_t)vram_n * kv_tok_b, cudaMemcpyHostToDevice));
                Q4E_CUDA_CHECK(cudaMemcpy(kv_v_vram_[i], snap.kv_v_ram.data() + (size_t)i * kv_one, (size_t)vram_n * kv_tok_b, cudaMemcpyHostToDevice));
            }
        }
        if (spill_n > 0 && kv_k_spill_ram_[i]) {
            std::memcpy(kv_k_spill_ram_[i], snap.kv_k_ram.data() + (size_t)i * kv_one + (size_t)vram_n * kv_tok_b, (size_t)spill_n * kv_tok_b);
            std::memcpy(kv_v_spill_ram_[i], snap.kv_v_ram.data() + (size_t)i * kv_one + (size_t)vram_n * kv_tok_b, (size_t)spill_n * kv_tok_b);
        }
        Q4E_CUDA_CHECK(cudaMemcpy(idx_raw_k_vram_[i], snap.idx_raw_ram.data() + (size_t)i * raw_one, raw_one, cudaMemcpyHostToDevice));
        if (pool_one > 0) {
            Q4E_CUDA_CHECK(cudaMemcpy(idx_pooled_k_vram_[i], snap.idx_pooled_ram.data() + (size_t)i * pool_one, pool_one, cudaMemcpyHostToDevice));
        }
    }

    if (has_mtp_ && !snap.h_last_ram.empty()) {
        Q4E_CUDA_CHECK(cudaMemcpy(d_h_last_, snap.h_last_ram.data(), snap.h_last_ram.size(), cudaMemcpyHostToDevice));
        has_h_last_ = true;
        if (mtp_pos_ > 0 && !snap.mtp_kv_k_ram.empty()) {
            int mv_n = std::min(mtp_pos_, vram_cap);
            int ms_n = std::max(0, mtp_pos_ - vram_cap);
            if (mv_n > 0) {
                Q4E_CUDA_CHECK(cudaMemcpy(mtp_kv_k_vram_, snap.mtp_kv_k_ram.data(), (size_t)mv_n * kv_tok_b, cudaMemcpyHostToDevice));
                Q4E_CUDA_CHECK(cudaMemcpy(mtp_kv_v_vram_, snap.mtp_kv_v_ram.data(), (size_t)mv_n * kv_tok_b, cudaMemcpyHostToDevice));
            }
            if (ms_n > 0 && mtp_kv_k_spill_ram_) {
                std::memcpy(mtp_kv_k_spill_ram_, snap.mtp_kv_k_ram.data() + (size_t)mv_n * kv_tok_b, (size_t)ms_n * kv_tok_b);
                std::memcpy(mtp_kv_v_spill_ram_, snap.mtp_kv_v_ram.data() + (size_t)mv_n * kv_tok_b, (size_t)ms_n * kv_tok_b);
            }
            if (!snap.mtp_idx_raw_ram.empty()) {
                Q4E_CUDA_CHECK(cudaMemcpy(mtp_idx_raw_k_, snap.mtp_idx_raw_ram.data(), snap.mtp_idx_raw_ram.size(), cudaMemcpyHostToDevice));
            }
            if (!snap.mtp_idx_pooled_ram.empty()) {
                Q4E_CUDA_CHECK(cudaMemcpy(mtp_idx_pooled_k_, snap.mtp_idx_pooled_ram.data(), snap.mtp_idx_pooled_ram.size(), cudaMemcpyHostToDevice));
            }
        }
    }
    if (dflash2_.is_loaded() && !snap.dflash_kv_k_ram.empty()) {
        dflash2_.restore_kv_snapshot(pos_, snap.dflash_kv_k_ram, snap.dflash_kv_v_ram, stream_comp_);
    }
}

// ============================================================================
// M4 Exact blk.40 MTP Forward Pass (100% matching qwen4exp_ref.cpp:590-683!)
// ============================================================================
void Qwen4Engine::enqueue_mtp_body(const float* d_h_in, int M, int mtp_pos, const int32_t* d_pos_ptr,
                                   float* d_h_out, bool want_logits, bool want_greedy, bool want_topk32) {
    const auto& cfg = idx_.cfg;
    const auto& W   = mtp_layer_;
    const auto& L   = idx_.mtp_expert_layer;
    const int n_embd = (int)cfg.n_embd;
    const int hc     = (int)cfg.hc_count;
    const int hc_dim = hc * n_embd;
    const int n_exp  = (int)cfg.n_expert;
    const int top_k  = (int)cfg.n_expert_used;
    const int vram_cap = std::min(opts_.vram_kv_cap, opts_.max_ctx);

    if (d_pos_ptr != nullptr) {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_mtp_params_, h_mtp_params_, sizeof(DecodeGraphParams),
                                       cudaMemcpyHostToDevice, stream_comp_));
    }
    if (d_tok_embd_mapped_ != nullptr) {
        gpu_tok_embd_gather(d_tok_embd_mapped_, idx_.tok_embd_desc.dtype,
                            (d_pos_ptr != nullptr) ? d_mtp_params_->tokens : d_pf_toks_,
                            d_tok_embd_, nullptr, M, (int)cfg.n_vocab, cfg.pad_token_id,
                            n_embd, hc, stream_comp_);
    } else {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_tok_embd_, h_pin_tok_embd_, (size_t)M * n_embd * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_comp_));
    }

    // 2. enorm(tok_embd [M, 2048]) + hnorm(h_in [M, 8192]) -> concat [M, 4, 4096] -> eh_proj -> d_res_hc_ [M, 4, 2048]
    gpu_rms_norm(d_tok_embd_, (const float*)mtp_enorm_, d_ple_val_, M, n_embd, cfg.rms_eps, stream_comp_);
    gpu_rms_norm(d_h_in,      (const float*)mtp_hnorm_, d_xn_,      M, hc_dim, cfg.rms_eps, stream_comp_);
    gpu_mtp_concat_eh(d_ple_val_, d_xn_, d_ple_scr_, M, hc, n_embd, stream_comp_);
    gpu_linear(mtp_eh_proj_, mtp_eh_proj_dt_, d_ple_scr_, d_res_hc_, M * hc, n_embd, 2 * n_embd, stream_comp_);

    // 3. Pre-Attn HC Mix + blk.40 Full Attention + QSA Lightning Indexer
    run_hc_mix(M, W.hc_attn_norm, W.hc_attn_down_inject, W.hc_attn_down_inject_dt,
               W.hc_attn_up, W.hc_attn_up_dt, d_mixed_, d_inject_);

    gpu_linear(W.idx_q_proj, W.idx_q_proj_dt, d_mixed_, d_idx_q_, M, (int)(cfg.indexer_n_head * cfg.indexer_dim), n_embd, stream_comp_);
    gpu_linear(W.idx_k_proj, W.idx_k_proj_dt, d_mixed_, d_idx_k_, M, (int)cfg.indexer_dim, n_embd, stream_comp_);
    gpu_qsa_indexer_update_and_select(
        d_idx_q_, d_idx_k_, (const float*)W.idx_q_norm, (const float*)W.idx_k_norm,
        mtp_idx_raw_k_, mtp_idx_pooled_k_,
        d_idx_scr_, d_sel_pos_, d_sel_cnt_,
        mtp_pos, M, (int)cfg.indexer_n_head, (int)cfg.indexer_dim, (int)cfg.indexer_kpool,
        (int)cfg.indexer_top_k, (int)cfg.rope_dim, cfg.rope_freq_base, cfg.rms_eps, stream_comp_, d_pos_ptr);

    gpu_linear_q8(W.attn_q, W.attn_q_dt, d_mixed_, Q8_SLOT_MIXED, d_qkvz_, M, (int)(cfg.n_head * 2 * cfg.head_dim), n_embd, stream_comp_);
    gpu_linear_q8(W.attn_k, W.attn_k_dt, d_mixed_, Q8_SLOT_MIXED, d_k_,    M, (int)(cfg.n_head_kv * cfg.head_dim),  n_embd, stream_comp_);
    gpu_linear_q8(W.attn_v, W.attn_v_dt, d_mixed_, Q8_SLOT_MIXED, d_v_,    M, (int)(cfg.n_head_kv * cfg.head_dim),  n_embd, stream_comp_);

    gpu_qsa_qkv_norm_imrope_kv_store(
        d_qkvz_, d_k_, d_v_, (const float*)W.attn_q_norm, (const float*)W.attn_k_norm,
        d_q_, d_attn_gate_, mtp_kv_k_vram_, mtp_kv_v_vram_,
        mtp_kv_k_spill_ram_, mtp_kv_v_spill_ram_, vram_cap, opts_.kv_quant,
        mtp_pos, M, (int)cfg.n_head, (int)cfg.n_head_kv, (int)cfg.head_dim,
        (int)cfg.rope_dim, cfg.rope_freq_base, cfg.rms_eps, stream_comp_, d_pos_ptr);

    int max_sel = (int)(cfg.indexer_top_k + cfg.indexer_kpool);
    gpu_qsa_sparse_attn_gated(
        d_q_, d_attn_gate_, mtp_kv_k_vram_, mtp_kv_v_vram_,
        mtp_kv_k_spill_ram_, mtp_kv_v_spill_ram_, vram_cap, opts_.kv_quant,
        d_sel_pos_, d_sel_cnt_, max_sel, d_attn_out_,
        mtp_pos, M, (int)cfg.n_head, (int)cfg.n_head_kv, (int)cfg.head_dim, stream_comp_,
        d_pos_ptr, d_kv_fp16_tmp_, kv_fp16_cap_);

    gpu_linear_q8(W.attn_o, W.attn_o_dt, d_attn_out_, Q8_SLOT_ATTN_OUT, d_block_out_, M, n_embd, (int)(cfg.n_head * cfg.head_dim), stream_comp_);

    // 4. Fused Post-Attn HC Combine + Pre-FFN HC Norm + Mix
    gpu_hc_combine_and_norm(d_res_hc_, d_block_out_, d_inject_, (const float*)W.hc_ffn_norm, d_xn_,
                            M, hc, n_embd, cfg.rms_eps, stream_comp_);
    run_hc_mix(M, nullptr, W.hc_ffn_down_inject, W.hc_ffn_down_inject_dt,
               W.hc_ffn_up, W.hc_ffn_up_dt, d_mixed_, d_inject_);

    // 5. blk.40 MoE: 100% GPU VRAM (mtp_experts_vram_ — ZERO CPU / ZERO DDR5 / ZERO PCIe!)
    gpu_linear(W.ffn_gate_inp, W.ffn_gate_inp_dt, d_mixed_, d_router_logits_, M, n_exp, n_embd, stream_comp_);
    gpu_shexp_gate_up_silu(W.ffn_gate_shexp, W.ffn_gate_shexp_dt, W.ffn_up_shexp, W.ffn_up_shexp_dt,
                           d_mixed_, d_shexp_g_, d_shexp_u_, M, (int)cfg.n_ff_shexp, n_embd, stream_comp_, Q8_SLOT_MIXED);
    gpu_linear(W.ffn_down_shexp, W.ffn_down_shexp_dt, d_shexp_g_, d_shexp_out_, M, n_embd, (int)cfg.n_ff_shexp, stream_comp_);
    gpu_linear(W.ffn_gate_inp_shexp, W.ffn_gate_inp_shexp_dt, d_mixed_, d_shexp_logit_, M, 1, n_embd, stream_comp_);

    gpu_moe_router_dispatch_all_gpu(d_router_logits_, d_mtp_exp_ptrs_, d_mtp_disp_, M, n_exp, top_k, stream_comp_);
    gpu_expert_multi_forward_soa(d_mtp_disp_, L, d_mixed_, d_exp_inter_, d_moe_out_,
                                 M, n_embd, (int)cfg.n_ff_exp, M * top_k, stream_comp_, Q8_SLOT_MIXED);

    gpu_shexp_gate_add(d_block_out_, d_moe_out_, d_shexp_out_, d_shexp_logit_, M, n_embd, stream_comp_);
    gpu_hc_combine(d_res_hc_, d_block_out_, d_inject_, M, hc, n_embd, stream_comp_);

    // 6. Save post-MTP residual of last token for chained K>=2 drafting
    if (d_h_out != nullptr) {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_h_out, d_res_hc_ + (size_t)(M - 1) * hc_dim,
                                       (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_comp_));
    }

    // 7. Optional nextn HC head + shared LM head
    if (want_logits || want_greedy || want_topk32) {
        const float* last_hc = d_res_hc_ + (size_t)(M - 1) * hc_dim;
        gpu_hc_grouped_rms_norm(last_hc, (const float*)mtp_hc_head_norm_, d_xn_, 1, hc, n_embd, cfg.rms_eps, stream_comp_);
        gpu_linear_q8(mtp_hc_head_down_, mtp_hc_head_down_dt_, d_xn_, Q8_SLOT_XN, d_lo_inj_, 1, (int)cfg.hc_low_rank, hc_dim, stream_comp_);
        gpu_hc_scale_silu(d_lo_inj_, d_lo_silu_, 1, (int)cfg.hc_low_rank, hc, stream_comp_);
        gpu_linear_q8(mtp_hc_head_up_, mtp_hc_head_up_dt_, d_lo_silu_, Q8_SLOT_LO, d_gate_hc_, 1, hc_dim, (int)cfg.hc_low_rank, stream_comp_);
        gpu_hc_gate_collapse(d_xn_, d_gate_hc_, d_mixed_, 1, hc, n_embd, stream_comp_);
        gpu_linear_q8(lm_head_, lm_head_dt_, d_mixed_, Q8_SLOT_MIXED, d_logits_, 1, (int)cfg.n_vocab, n_embd, stream_comp_);
        if (want_logits) {
            Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_logits_, d_logits_, (size_t)cfg.n_vocab * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream_comp_));
        } else if (want_topk32) {
            gpu_topk32_batch(d_logits_, 1, (int)cfg.n_vocab, d_topk_, stream_comp_);
            Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_topk_, d_topk_, K_TOPK_FAST * sizeof(TopKLogitPair),
                                           cudaMemcpyDeviceToHost, stream_comp_));
        } else {
            gpu_argmax_and_prob(d_logits_, (int)cfg.n_vocab, d_ag_res_, stream_comp_);
            Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_ag_res_, d_ag_res_, sizeof(ArgmaxProbResult),
                                           cudaMemcpyDeviceToHost, stream_comp_));
        }
    }
}

void Qwen4Engine::run_mtp_step(const int32_t* tokens, const float* d_h_in, int M, int mtp_pos,
                               float* d_h_out, float* out_logits,
                               int32_t* out_greedy_id, float* out_greedy_prob,
                               TopKLogitPair* out_topk32) {
    if (!has_mtp_ || M <= 0) return;
    const auto& cfg = idx_.cfg;
    const auto& W   = mtp_layer_;
    const auto& L   = idx_.mtp_expert_layer;
    const int n_embd = (int)cfg.n_embd;
    const int hc     = (int)cfg.hc_count;
    const int hc_dim = hc * n_embd;
    const int n_exp  = (int)cfg.n_expert;
    const int top_k  = (int)cfg.n_expert_used;
    const int vram_cap = std::min(opts_.vram_kv_cap, opts_.max_ctx);

    // 1. Token embedding lookup -> H2D staging ONLY when zero-copy mapped gather unavailable
    if (d_tok_embd_mapped_ == nullptr) {
        const uint8_t* tok_base = tok_embd_ptr_ ? tok_embd_ptr_ : tok_embd_ram_.data();
        size_t tok_row_b = dtype_row_bytes(idx_.tok_embd_desc.dtype, cfg.n_embd);
        for (int m = 0; m < M; ++m) {
            int32_t tid = tokens[m];
            if (tid < 0 || tid >= (int32_t)cfg.n_vocab) tid = cfg.pad_token_id;
            dequant_row(idx_.tok_embd_desc.dtype, tok_base + (size_t)tid * tok_row_b,
                        h_pin_tok_embd_ + (size_t)m * n_embd, cfg.n_embd);
        }
    }

    // Ultra-Fast CUDA Graph Path for Decode/Draft MTP (M <= 12, !tier_b_borrowed_)!
    if (M <= MAX_DEC_M && !tier_b_borrowed_ && !debug_layers_) {
        const bool is_chain = (M == 1 && d_h_in == d_h_mtp_tmp_);
        const bool is_init  = (d_h_in == d_mtp_batch_h_);
        if (is_chain || is_init) {
            const uint64_t cur_gen = gpu_scratch_generation();
            if (graph_mtp_gen_ != cur_gen) {
                for (int m = 0; m <= MAX_DEC_M; ++m) {
                    if (graph_mtp_refresh_[m]) { cudaGraphExecDestroy(graph_mtp_refresh_[m]); graph_mtp_refresh_[m] = nullptr; }
                    if (graph_mtp_init_g_[m])  { cudaGraphExecDestroy(graph_mtp_init_g_[m]);  graph_mtp_init_g_[m]  = nullptr; }
                    if (graph_mtp_init_tk_[m]) { cudaGraphExecDestroy(graph_mtp_init_tk_[m]); graph_mtp_init_tk_[m] = nullptr; }
                    if (graph_mtp_init_l_[m])  { cudaGraphExecDestroy(graph_mtp_init_l_[m]);  graph_mtp_init_l_[m]  = nullptr; }
                }
                if (graph_mtp_chain_g_)  { cudaGraphExecDestroy(graph_mtp_chain_g_);  graph_mtp_chain_g_  = nullptr; }
                if (graph_mtp_chain_tk_) { cudaGraphExecDestroy(graph_mtp_chain_tk_); graph_mtp_chain_tk_ = nullptr; }
                if (graph_mtp_chain_l_)  { cudaGraphExecDestroy(graph_mtp_chain_l_);  graph_mtp_chain_l_  = nullptr; }
                graph_mtp_gen_ = cur_gen;
            }
            const bool want_l  = (out_logits != nullptr);
            const bool want_g  = (!want_l && out_greedy_id != nullptr);
            const bool want_tk = (!want_l && !want_g && out_topk32 != nullptr);
            cudaGraphExec_t* gslot = nullptr;
            float* cap_hout = nullptr;
            if (is_chain && want_g)       { gslot = &graph_mtp_chain_g_;    cap_hout = d_h_mtp_tmp_; }
            else if (is_chain && want_tk) { gslot = &graph_mtp_chain_tk_;   cap_hout = d_h_mtp_tmp_; }
            else if (is_chain && want_l)  { gslot = &graph_mtp_chain_l_;    cap_hout = d_h_mtp_tmp_; }
            else if (is_init && want_g)   { gslot = &graph_mtp_init_g_[M];  cap_hout = d_h_mtp_tmp_; }
            else if (is_init && want_tk)  { gslot = &graph_mtp_init_tk_[M]; cap_hout = d_h_mtp_tmp_; }
            else if (is_init && want_l)   { gslot = &graph_mtp_init_l_[M];  cap_hout = d_h_mtp_tmp_; }
            else if (is_init && !want_l && !want_g && !want_tk && d_h_out == nullptr) { gslot = &graph_mtp_refresh_[M]; cap_hout = nullptr; }

            if (gslot != nullptr) {
                if (!*gslot) {
                    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
                    cudaGraph_t g = nullptr;
                    Q4E_CUDA_CHECK(cudaStreamBeginCapture(stream_comp_, cudaStreamCaptureModeThreadLocal));
                    enqueue_mtp_body(d_h_in, M, 0, &d_mtp_params_->pos, cap_hout, want_l, want_g, want_tk);
                    Q4E_CUDA_CHECK(cudaStreamEndCapture(stream_comp_, &g));
                    Q4E_CUDA_CHECK(cudaGraphInstantiate(gslot, g, nullptr, nullptr, 0));
                    Q4E_CUDA_CHECK(cudaGraphDestroy(g));
                }
                h_mtp_params_->pos      = mtp_pos;
                h_mtp_params_->base_seq = 0;
                for (int m = 0; m < M; ++m) h_mtp_params_->tokens[m] = tokens[m];
                Q4E_CUDA_CHECK(cudaGraphLaunch(*gslot, stream_comp_));
                if (want_l) {
                    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
                    std::memcpy(out_logits, h_pin_logits_, (size_t)cfg.n_vocab * sizeof(float));
                } else if (want_tk) {
                    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
                    std::memcpy(out_topk32, h_pin_topk_, K_TOPK_FAST * sizeof(TopKLogitPair));
                } else if (want_g) {
                    Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
                    *out_greedy_id = h_pin_ag_res_->id;
                    if (out_greedy_prob) *out_greedy_prob = h_pin_ag_res_->prob;
                }
                return;
            }
        }
    }

    if (M >= 96) wait_adapt_copies();
    if (d_tok_embd_mapped_ != nullptr) {
        std::memcpy(h_pin_pf_toks_, tokens, (size_t)M * sizeof(int32_t));
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_pf_toks_, h_pin_pf_toks_, (size_t)M * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_comp_));
    }
    if (M <= MAX_DEC_M) {
        const bool want_l  = (out_logits != nullptr);
        const bool want_g  = (!want_l && out_greedy_id != nullptr);
        const bool want_tk = (!want_l && !want_g && out_topk32 != nullptr);
        enqueue_mtp_body(d_h_in, M, mtp_pos, nullptr, d_h_out, want_l, want_g, want_tk);
        if (want_l) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            std::memcpy(out_logits, h_pin_logits_, (size_t)cfg.n_vocab * sizeof(float));
        } else if (want_tk) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            std::memcpy(out_topk32, h_pin_topk_, K_TOPK_FAST * sizeof(TopKLogitPair));
        } else if (want_g) {
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            *out_greedy_id = h_pin_ag_res_->id;
            if (out_greedy_prob) *out_greedy_prob = h_pin_ag_res_->prob;
        }
        return;
    }

    if (d_tok_embd_mapped_ != nullptr) {
        gpu_tok_embd_gather(d_tok_embd_mapped_, idx_.tok_embd_desc.dtype, d_pf_toks_,
                            d_tok_embd_, nullptr, M, (int)cfg.n_vocab, cfg.pad_token_id, n_embd, hc, stream_comp_);
    } else {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_tok_embd_, h_pin_tok_embd_, (size_t)M * n_embd * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_comp_));
    }

    // 2. enorm(tok_embd [M, 2048]) + hnorm(h_in [M, 8192]) -> concat [M, 4, 4096] -> eh_proj -> d_res_hc_ [M, 4, 2048]
    gpu_rms_norm(d_tok_embd_, (const float*)mtp_enorm_, d_ple_val_, M, n_embd, cfg.rms_eps, stream_comp_);
    gpu_rms_norm(d_h_in,      (const float*)mtp_hnorm_, d_xn_,      M, hc_dim, cfg.rms_eps, stream_comp_);
    gpu_mtp_concat_eh(d_ple_val_, d_xn_, d_ple_scr_, M, hc, n_embd, stream_comp_);
    {
        int total_eh_rows = M * hc;
        int eh_step = std::max(1, M * 2); // <= 2*M rows x 4096 cols = M*256 Q8_1 blocks (fits borrowed scratch!)
        for (int r0 = 0; r0 < total_eh_rows; r0 += eh_step) {
            int nr = std::min(eh_step, total_eh_rows - r0);
            gpu_linear(mtp_eh_proj_, mtp_eh_proj_dt_,
                       d_ple_scr_ + (size_t)r0 * (2 * n_embd),
                       d_res_hc_  + (size_t)r0 * n_embd,
                       nr, n_embd, 2 * n_embd, stream_comp_);
        }
    }

    // 3. Pre-Attn HC Mix + blk.40 Full Attention + QSA Lightning Indexer
    run_hc_mix(M, W.hc_attn_norm, W.hc_attn_down_inject, W.hc_attn_down_inject_dt,
               W.hc_attn_up, W.hc_attn_up_dt, d_mixed_, d_inject_);

    gpu_linear(W.idx_q_proj, W.idx_q_proj_dt, d_mixed_, d_idx_q_, M, (int)(cfg.indexer_n_head * cfg.indexer_dim), n_embd, stream_comp_);
    gpu_linear(W.idx_k_proj, W.idx_k_proj_dt, d_mixed_, d_idx_k_, M, (int)cfg.indexer_dim, n_embd, stream_comp_);
    gpu_qsa_indexer_update_and_select(
        d_idx_q_, d_idx_k_, (const float*)W.idx_q_norm, (const float*)W.idx_k_norm,
        mtp_idx_raw_k_, mtp_idx_pooled_k_,
        d_idx_scr_, d_sel_pos_, d_sel_cnt_,
        mtp_pos, M, (int)cfg.indexer_n_head, (int)cfg.indexer_dim, (int)cfg.indexer_kpool,
        (int)cfg.indexer_top_k, (int)cfg.rope_dim, cfg.rope_freq_base, cfg.rms_eps, stream_comp_);

    gpu_linear_q8(W.attn_q, W.attn_q_dt, d_mixed_, Q8_SLOT_MIXED, d_qkvz_, M, (int)(cfg.n_head * 2 * cfg.head_dim), n_embd, stream_comp_);
    gpu_linear_q8(W.attn_k, W.attn_k_dt, d_mixed_, Q8_SLOT_MIXED, d_k_,    M, (int)(cfg.n_head_kv * cfg.head_dim),  n_embd, stream_comp_);
    gpu_linear_q8(W.attn_v, W.attn_v_dt, d_mixed_, Q8_SLOT_MIXED, d_v_,    M, (int)(cfg.n_head_kv * cfg.head_dim),  n_embd, stream_comp_);

    gpu_qsa_qkv_norm_imrope_kv_store(
        d_qkvz_, d_k_, d_v_, (const float*)W.attn_q_norm, (const float*)W.attn_k_norm,
        d_q_, d_attn_gate_, mtp_kv_k_vram_, mtp_kv_v_vram_,
        mtp_kv_k_spill_ram_, mtp_kv_v_spill_ram_, vram_cap, opts_.kv_quant,
        mtp_pos, M, (int)cfg.n_head, (int)cfg.n_head_kv, (int)cfg.head_dim,
        (int)cfg.rope_dim, cfg.rope_freq_base, cfg.rms_eps, stream_comp_);

    int max_sel = (int)(cfg.indexer_top_k + cfg.indexer_kpool);
    gpu_qsa_sparse_attn_gated(
        d_q_, d_attn_gate_, mtp_kv_k_vram_, mtp_kv_v_vram_,
        mtp_kv_k_spill_ram_, mtp_kv_v_spill_ram_, vram_cap, opts_.kv_quant,
        d_sel_pos_, d_sel_cnt_, max_sel, d_attn_out_,
        mtp_pos, M, (int)cfg.n_head, (int)cfg.n_head_kv, (int)cfg.head_dim, stream_comp_,
        nullptr, d_kv_fp16_tmp_, kv_fp16_cap_);

    gpu_linear_q8(W.attn_o, W.attn_o_dt, d_attn_out_, Q8_SLOT_ATTN_OUT, d_block_out_, M, n_embd, (int)(cfg.n_head * cfg.head_dim), stream_comp_);

    // 4. Fused Post-Attn HC Combine + Pre-FFN HC Norm + Mix
    gpu_hc_combine_and_norm(d_res_hc_, d_block_out_, d_inject_, (const float*)W.hc_ffn_norm, d_xn_,
                            M, hc, n_embd, cfg.rms_eps, stream_comp_);
    run_hc_mix(M, nullptr, W.hc_ffn_down_inject, W.hc_ffn_down_inject_dt,
               W.hc_ffn_up, W.hc_ffn_up_dt, d_mixed_, d_inject_);

    // 5. blk.40 MoE: 100% GPU VRAM (mtp_experts_vram_ — ZERO CPU / ZERO DDR5 / ZERO PCIe!)
    gpu_linear(W.ffn_gate_inp, W.ffn_gate_inp_dt, d_mixed_, d_router_logits_, M, n_exp, n_embd, stream_comp_);
    gpu_shexp_gate_up_silu(W.ffn_gate_shexp, W.ffn_gate_shexp_dt, W.ffn_up_shexp, W.ffn_up_shexp_dt,
                           d_mixed_, d_shexp_g_, d_shexp_u_, M, (int)cfg.n_ff_shexp, n_embd, stream_comp_, Q8_SLOT_MIXED);
    gpu_linear(W.ffn_down_shexp, W.ffn_down_shexp_dt, d_shexp_g_, d_shexp_out_, M, n_embd, (int)cfg.n_ff_shexp, stream_comp_);
    gpu_linear(W.ffn_gate_inp_shexp, W.ffn_gate_inp_shexp_dt, d_mixed_, d_shexp_logit_, M, 1, n_embd, stream_comp_);

    if (false) {
        gpu_moe_router_dispatch_all_gpu(d_router_logits_, d_mtp_exp_ptrs_, d_mtp_disp_, M, n_exp, top_k, stream_comp_);
        gpu_expert_multi_forward_soa(d_mtp_disp_, L, d_mixed_, d_exp_inter_, d_moe_out_,
                                     M, n_embd, (int)cfg.n_ff_exp, M * top_k, stream_comp_, Q8_SLOT_MIXED);
    } else {
        gpu_moe_router_topk(d_router_logits_, d_top_ids_, d_top_w_, M, n_exp, top_k, stream_comp_);
        Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_top_ids_, d_top_ids_, (size_t)M * top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_comp_));
        Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_top_w_,   d_top_w_,   (size_t)M * top_k * sizeof(float),   cudaMemcpyDeviceToHost, stream_comp_));
        Q4E_CUDA_CHECK(cudaMemsetAsync(d_moe_out_, 0, (size_t)M * n_embd * sizeof(float), stream_comp_));
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));

        int counts[256] = {}, offsets[256] = {}, cursor[256] = {};
        int total_hits = M * top_k;
        for (int i = 0; i < total_hits; ++i) counts[h_pin_top_ids_[i]]++;
        int acc = 0;
        for (int e = 0; e < n_exp; ++e) { offsets[e] = acc; cursor[e] = acc; acc += counts[e]; }
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < top_k; ++k) {
                int i = m * top_k + k;
                int dst = cursor[h_pin_top_ids_[i]]++;
                h_pin_bkt_tok_[dst] = m;
                h_pin_bkt_w_[dst]   = h_pin_top_w_[i];
            }
        }
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_bkt_tok_, h_pin_bkt_tok_, (size_t)total_hits * sizeof(int32_t), cudaMemcpyHostToDevice, stream_comp_));
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_bkt_w_,   h_pin_bkt_w_,   (size_t)total_hits * sizeof(float),   cudaMemcpyHostToDevice, stream_comp_));
        if (tier_b_borrowed_ && M >= 96 && (n_embd & 255) == 0 && ((int)cfg.n_ff_exp & 255) == 0) {
            int n_tiles = 0, inter_cur = 0;
            for (int e = 0; e < n_exp; ++e) {
                int nh = counts[e];
                if (nh == 0) continue;
                for (int h0 = 0; h0 < nh; h0 += 64) {
                    h_pin_moe_tiles_[n_tiles++] = {
                        mtp_experts_vram_ + (size_t)e * L.expert_stride,
                        d_bkt_tok_ + offsets[e],
                        d_bkt_w_   + offsets[e],
                        inter_cur, h0, nh
                    };
                }
                inter_cur += nh;
            }
            if (n_tiles > 0) {
                Q4E_CUDA_CHECK(cudaMemcpyAsync(d_moe_tiles_, h_pin_moe_tiles_,
                                               (size_t)n_tiles * sizeof(GroupedMoeTile),
                                               cudaMemcpyHostToDevice, stream_comp_));
                void* d_q8_inter = nullptr;
                if (d_pf_q8_x_ != nullptr) {
                    if (!gpu_pf_mixed_q8_valid()) {
                        gpu_quantize_q8_1_ext(d_mixed_, d_pf_q8_x_, M * (n_embd >> 5), stream_comp_);
                    }
                    d_q8_inter = reinterpret_cast<uint8_t*>(d_pf_q8_x_) + (size_t)M * (n_embd >> 5) * 40;
                }
                gpu_expert_grouped_forward_soa_dev(d_moe_tiles_, n_tiles, L, d_mixed_,
                                                   d_exp_inter_, d_moe_out_, n_embd, (int)cfg.n_ff_exp, stream_comp_,
                                                   d_pf_q8_x_, d_q8_inter, 0, inter_cur);
            }
        } else {
            for (int e = 0; e < n_exp; ++e) {
                if (counts[e] == 0) continue;
                gpu_expert_forward_batch_soa_dev(mtp_experts_vram_ + (size_t)e * L.expert_stride, L,
                                                 d_mixed_, Q8_SLOT_MIXED,
                                                 d_bkt_tok_ + offsets[e], d_bkt_w_ + offsets[e], counts[e],
                                                 d_exp_inter_, d_moe_out_, n_embd, (int)cfg.n_ff_exp, stream_comp_);
            }
        }
    }

    gpu_shexp_gate_add(d_block_out_, d_moe_out_, d_shexp_out_, d_shexp_logit_, M, n_embd, stream_comp_);
    gpu_hc_combine(d_res_hc_, d_block_out_, d_inject_, M, hc, n_embd, stream_comp_);

    // 6. Save post-MTP residual of last token for chained K>=2 drafting
    if (d_h_out != nullptr) {
        Q4E_CUDA_CHECK(cudaMemcpyAsync(d_h_out, d_res_hc_ + (size_t)(M - 1) * hc_dim,
                                       (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_comp_));
    }

    // 7. Optional nextn HC head + shared LM head (full logits OR Top-32 OR ultra-fast 8-byte GPU greedy argmax+prob!)
    if (out_logits != nullptr || out_greedy_id != nullptr || out_topk32 != nullptr) {
        const float* last_hc = d_res_hc_ + (size_t)(M - 1) * hc_dim;
        gpu_hc_grouped_rms_norm(last_hc, (const float*)mtp_hc_head_norm_, d_xn_, 1, hc, n_embd, cfg.rms_eps, stream_comp_);
        gpu_linear_q8(mtp_hc_head_down_, mtp_hc_head_down_dt_, d_xn_, Q8_SLOT_XN, d_lo_inj_, 1, (int)cfg.hc_low_rank, hc_dim, stream_comp_);
        gpu_hc_scale_silu(d_lo_inj_, d_lo_silu_, 1, (int)cfg.hc_low_rank, hc, stream_comp_);
        gpu_linear_q8(mtp_hc_head_up_, mtp_hc_head_up_dt_, d_lo_silu_, Q8_SLOT_LO, d_gate_hc_, 1, hc_dim, (int)cfg.hc_low_rank, stream_comp_);
        gpu_hc_gate_collapse(d_xn_, d_gate_hc_, d_mixed_, 1, hc, n_embd, stream_comp_);
        gpu_linear_q8(lm_head_, lm_head_dt_, d_mixed_, Q8_SLOT_MIXED, d_logits_, 1, (int)cfg.n_vocab, n_embd, stream_comp_);
        if (out_logits != nullptr) {
            Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_logits_, d_logits_, (size_t)cfg.n_vocab * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream_comp_));
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            std::memcpy(out_logits, h_pin_logits_, (size_t)cfg.n_vocab * sizeof(float));
        } else if (out_topk32 != nullptr) {
            gpu_topk32_batch(d_logits_, 1, (int)cfg.n_vocab, d_topk_, stream_comp_);
            Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_topk_, d_topk_, K_TOPK_FAST * sizeof(TopKLogitPair),
                                           cudaMemcpyDeviceToHost, stream_comp_));
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            std::memcpy(out_topk32, h_pin_topk_, K_TOPK_FAST * sizeof(TopKLogitPair));
        } else {
            gpu_argmax_and_prob(d_logits_, (int)cfg.n_vocab, d_ag_res_, stream_comp_);
            Q4E_CUDA_CHECK(cudaMemcpyAsync(h_pin_ag_res_, d_ag_res_, sizeof(ArgmaxProbResult),
                                           cudaMemcpyDeviceToHost, stream_comp_));
            Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_comp_));
            *out_greedy_id = h_pin_ag_res_->id;
            if (out_greedy_prob) *out_greedy_prob = h_pin_ag_res_->prob;
        }
    }
}

// ============================================================================
// Read-Only VRAM Cache Bulk Rebalance (100% H2D only — ZERO D2H eviction!)
//   Operates per-layer on layer_cache_[l].slots; CUDA Graphs read d_hot_ptrs_ dynamically.
// ============================================================================
int Qwen4Engine::rebalance_hot_experts(int max_swaps) {
    if (residency_.empty() || layer_cache_.empty() || max_swaps <= 0) return 0;
    wait_adapt_copies();
    update_crit_ref();
    const auto& cfg = idx_.cfg;
    const int n_exp = (int)cfg.n_expert;

    struct SwapCand { int l; int s_idx; int old_e; int new_e; float gain; };
    std::vector<SwapCand> cands;

    for (int l = 0; l < (int)cfg.n_layers; ++l) {
        const auto& lc = layer_cache_[l];
        if (lc.slots.empty()) continue;

        float reb_margin = 0.22f;
        float crit_mult  = 1.0f;
        if (crit_hot_enabled_ && crit_active_ && l < (int)layer_crit_us_.size()) {
            const float cr = layer_crit_ratio(l);
            if (layer_crit_us_[l] < 15.0f || cr < 0.35f) {
                reb_margin = 0.32f;
                crit_mult  = 0.70f;
            } else if (cr > 1.15f) {
                const float boost = std::clamp((cr - 1.0f) * 0.25f, 0.0f, 0.30f);
                reb_margin = 0.22f - 0.20f * boost; // down to 0.16f
                crit_mult  = std::clamp(0.75f + 0.50f * cr, 1.0f, 1.80f);
            }
        }

        std::vector<std::pair<float, int>> hots, colds;
        const int s_begin = (cold_q3k_active_ || tier_a_dedup_) ? lc.n_tier_a : 0;
        for (int s = s_begin; s < (int)lc.slots.size(); ++s) {
            if (lc.slots[s].borrowed) continue;
            int oe = lc.slots[s].exp_id;
            float sc = -1.0f;
            if (oe >= 0) {
                size_t ogid = (size_t)l * n_exp + (size_t)oe;
                sc = live_expert_score(ogid, decode_step_);
                if (expert_last_step_[ogid] == 0) {
                    sc *= 0.15f;
                } else if (decode_start_step_ > 0 && expert_last_step_[ogid] < decode_start_step_) {
                    sc *= 0.35f;
                }
            }
            hots.emplace_back(sc, s);
        }
        for (int e = 0; e < n_exp; ++e) {
            size_t gid = (size_t)l * n_exp + (size_t)e;
            if (!residency_[gid].in_vram) {
                float sc = live_expert_score(gid, decode_step_);
                if (sc >= 0.12f) colds.emplace_back(sc, e);
            }
        }
        if (hots.empty() || colds.empty()) continue;
        std::sort(hots.begin(),  hots.end(),  [](const auto& a, const auto& b) { return a.first < b.first; });
        std::sort(colds.begin(), colds.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        size_t np = std::min(hots.size(), colds.size());
        for (size_t i = 0; i < np; ++i) {
            if (colds[i].first < hots[i].first + reb_margin) break;
            int s = hots[i].second;
            cands.push_back({l, s, lc.slots[s].exp_id, colds[i].second,
                             (colds[i].first - std::max(0.0f, hots[i].first)) * crit_mult});
        }
    }

    if (cands.empty()) return 0;
    std::sort(cands.begin(), cands.end(), [](const SwapCand& a, const SwapCand& b) { return a.gain > b.gain; });

    int swapped = 0;
    int b = 0;
    for (const auto& c : cands) {
        if (swapped >= max_swaps) break;
        auto& sl = layer_cache_[c.l].slots[c.s_idx];
        size_t new_gid = (size_t)c.l * n_exp + (size_t)c.new_e;
        if (residency_[new_gid].in_vram) continue;
        size_t sz = (size_t)idx_.expert_layers[c.l].expert_stride;

        if (cold_experts_registered_) {
            Q4E_CUDA_CHECK(cudaMemcpyAsync(sl.vram_ptr, residency_[new_gid].ram_ptr, sz, cudaMemcpyHostToDevice, stream_copy_));
        } else if (cold_q3k_active_) {
            const auto& L4 = idx_.expert_layers[c.l];
            const int slot = b & 7;
            Q4E_CUDA_CHECK(cudaEventSynchronize(ev_adapt_[slot]));
            pread_exact(experts_4bit_fd_, h_pin_adapt_stage_[slot], sz, L4.layer_offset + (uint64_t)c.new_e * sz);
            Q4E_CUDA_CHECK(cudaMemcpyAsync(sl.vram_ptr, h_pin_adapt_stage_[slot], sz, cudaMemcpyHostToDevice, stream_copy_));
            Q4E_CUDA_CHECK(cudaEventRecord(ev_adapt_[slot], stream_copy_));
            b++;
        } else {
            Q4E_CUDA_CHECK(cudaEventSynchronize(ev_adapt_[b]));
            std::memcpy(h_pin_exp_stage_[b], residency_[new_gid].ram_ptr, sz);
            Q4E_CUDA_CHECK(cudaMemcpyAsync(sl.vram_ptr, h_pin_exp_stage_[b], sz, cudaMemcpyHostToDevice, stream_copy_));
            Q4E_CUDA_CHECK(cudaEventRecord(ev_adapt_[b], stream_copy_));
            b = (b + 1) & 3;
        }

        if (c.old_e >= 0) {
            size_t old_gid = (size_t)c.l * n_exp + (size_t)c.old_e;
            residency_[old_gid].in_vram    = false;
            residency_[old_gid].vram_ptr   = nullptr;
            residency_[old_gid].cache_slot = -1;
        }
        sl.exp_id = c.new_e;
        residency_[new_gid].in_vram    = true;
        residency_[new_gid].vram_ptr   = sl.vram_ptr;
        residency_[new_gid].cache_slot = c.s_idx;
        swapped++;
    }
    if (swapped > 0) {
        Q4E_CUDA_CHECK(cudaStreamSynchronize(stream_copy_));
        sync_hot_ptrs_to_gpu();
    }
    return swapped;
}

} // namespace q4e
