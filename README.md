# q4e-engine

**English** | [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-00599C.svg)](#requirements--build)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20(sm__120a)-76B900.svg)](#requirements--build)
[![AVX-512 VNNI](https://img.shields.io/badge/CPU-AVX--512%20VNNI-ED1C24.svg)](#architecture-highlights)

**q4e-engine** is a bespoke, zero-external-dependency C++23 / CUDA / AVX-512 heterogeneous inference engine built to run **Qwen4-35B-A3B** (35B MoE, 256-choose-8 experts, 40-layer hybrid Gated DeltaNet SSM + QSA Sparse Attention + 4-stream Hyper-Connections + 11.52 GB Layer-1 PLE) at high throughput on a consumer **8 GB VRAM Blackwell GPU** (`sm_120a`) paired with **32 GB DDR5** and an **AVX-512 VNNI** CPU.

On an **RTX 5060 Laptop GPU (8 GB GDDR7)** + **AMD Ryzen 7 H 260 (8-core Zen 4)** + **32 GB DDR5**, `q4e-engine` achieves:

- **87.0–89.5 tok/s** pure autoregressive (`M = 1`) decode
- **~136.0 tok/s** 5-regime mean throughput with lossless DFlash 2 + SamLookup speculative decoding (`temp = 0.6`, 512 tokens)
- **155–161 tok/s** on 1024-token code refactoring and up to **230.5 tok/s** on high-overlap JSON editing
- **104.8 tok/s** decode & **1,508 tok/s** prefill at **9K context**, scaling up to **262,144 context** with elastic VRAM KV pooling and pinned RAM spill

---

## Architecture Highlights

### 1. Heterogeneous GPU + CPU MoE Pipeline
- **128B-Aligned SOA Expert Layout (`experts.q4e`)**: Losslessly repacks GGUF MoE experts (`IQ4_XS` gate/up + `Q4_K` down) into Structure-of-Arrays blobs for coalesced GPU reads and AVX-512 VNNI CPU execution.
- **Segmented CUDA Graphs + Zero-Copy Mapped Mailbox**: Captures per-batch-size decode graphs (`g_l0` + `g_rest`) while overlapping GPU dense/shared/hot-expert compute (`3,278–3,419` hot slots in VRAM = **32%–33%** of all 10,240 experts, covering **~85%–89%** of routed hits) with **7 pinned AVX-512 VNNI CPU threads** executing DDR5 cold experts concurrently.
- **Dynamic Hot Expert Caching (`ADAPT_FETCH` + `HybriMoE`)**: Hysteretic LRFU VRAM↔RAM promotion over async PCIe streams with per-layer CPU critical-path-aware rebalancing (`Q4E_CRIT_HOT=1`) and optional cache-aware long-tail cold expert pruning (`--cold-skip-w`).

### 2. Blackwell (`sm_120a`) Native Kernel Suite
- **1-Bit `vproxy` Two-Stage LM Head (`src/vhead_kernels.cu`)**: Blackwell INT8 Tensor Core 1-bit screening + deduplicated exact rescoring (`Q4E_VHEAD_1BIT=1`), cutting `lm_head` latency from ~906 µs down to **~280 µs flat** across `M = 1..12`. Combined with host-pinned `output.weight` offload (`Q4E_HEAD_HOST=1`), VRAM only holds a `76.7 MiB` 1-bit proxy, freeing **+122 hot expert slots**.
- **Native INT8 & NVFP4 Tensor Core Decode (`src/dec_tc_kernels.cu`)**: Hardware `cvt.rn.f16x2.e2m1x2` / `e4m3x2` FP16 Tensor Core linears and fused `gate_up_silu` for NVFP4 weights (DFlash 2 & 40-layer Shared Experts), INT8 TC decode linears for `Q6_K`/`Q5_K`/`Q8_0`, and Blackwell Programmatic Dependent Launch (`Q4E_PDL=1`).
- **Fused DeltaNet & Deferred Commit**: Single-wave fused DeltaNet conv + L2 + recurrence + gated RMSNorm + `Q8_1` (`Q4E_GDN_FUSED=1`), paired with read-only verify + a single `0.19 ms` all-layer deferred commit kernel (`Q4E_DEFERRED_COMMIT=1`, `24 MB` commit tape, zero 40-layer replays across `M = 1..12`).
- **Router, LoRA & Multi-Expert Fusion**: `Q8_0` router GEMV (`Q4E_ROUTER_Q8=1`), zero-atomic fused rank-2 MoE LoRA inside `down_accum` (`Q4E_LORA_FUSE_DOWN=1`), and SMEM-staged single-pass fused multi-expert Gate+Up+SwiGLU+Q8_1 (`Q4E_MOE_FUSED_Q8=1`).

### 3. Elastic 256K Context & Zero-Stall Layer-1 PLE
- **Elastic Chunked VRAM KV Pool (`Q4E_ELASTIC_KV=1`)**: Manages 10 QSA Lightning Indexer attention layers in `Q4_0`/`Q8_0`/`FP16` KV chunks (`4,096` tokens/chunk, default `64K` VRAM KV cap with pinned host RAM spill up to `262K`). Idle 4K KV chunks are dynamically lent as Tier-C hot expert slots (**+207 slots**) and transparently reclaimed as context grows.
- **Zero-Stall PLE Store (`src/ple_store.cpp`)**: Serves the `11.52 GB` `IQ4_NL` Layer-1 Per-Layer 3-gram Embedding table via read-only `mmap` + `1,024 MiB` striped direct-mapped RAM cache + `mincore()`-guided two-tier prefetch (lock-free spin pool for page-cache hits, `QD = 16` async NVMe pool for cold pages), hiding PLE wait time behind Layer 0 (~`0.00 ms` steady state).

### 4. Lossless Hybrid Speculative Decoding
- **DFlash 2 Block-Diffusion Drafter (`src/dflash2.cpp`, `src/dflash2_kernels.cu`)**: 5-layer NVFP4-quantized parallel drafter tapping trunk layers `[20, 24, 28, 32, 36]`, accelerated by a `40,960`-token `Q4_0` INT8-TC shortlist and a throughput-driven adaptive block-size scheduler (`B = 3..5`, `Q4E_DFLASH_COST_SCHED=1`).
- **SamLookup Hybrid Suffix Relay (`include/q4e/sam_lookup.hpp`)**: O(1) incremental rolling-hash suffix matcher (`< 3 µs`) with online-EMA-gated DFlash2 + SamLookup relay stitching (`Q4E_SFX_HYBRID=1`, verify window up to `M_ver = 12`).
- **Native MTP Fallback**: Supports the model's built-in `blk.40` multi-token prediction head when DFlash 2 weights are not provided.

### 5. Dual-Protocol Production Server (`q4e-server`)
- Single-binary HTTP/1.1 + SSE server implementing both **OpenAI** (`/v1/chat/completions`, `/v1/models`) and **Anthropic** (`/v1/messages`, `/v1/messages/count_tokens`) APIs, plus `/health`, `/props`, and `/slots`.
- Built-in streaming `<think>` reasoning separation, structured tool-call parsing (`src/chat_template.cpp`), dynamic LoRA & Control Vector injection, and RAM + NVMe persistent **Prefix Snapshot Cache** (`src/prefix_cache.cpp`).

---

## Benchmarks

Measured on **NVIDIA GeForce RTX 5060 Laptop GPU (8 GB GDDR7, `sm_120a`)** + **AMD Ryzen 7 H 260 (Zen 4, 8C/16T AVX-512)** + **32 GB DDR5**, running **Qwen4-35B-A3B (`hybrid-shexp-r8` pack)** + Cyber-LoRA (`rank=2`) + DFlash 2 (`B=3..5` adaptive) + SamLookup, `ctx=262144`, `vram_kv=65536` (`Q4_0`), `cold_skip_w=0.08`:

### Quality Gate (800-Position Teacher-Forced KL)
| Pack | Dense VRAM | Hot Expert Slots (DF / AR) | Top-1 Match | Mean KL |
|---|---:|---:|---:|---:|
| `qwen4-35b-a3b-hybrid-shexp-r8` *(default)* | `1.29 GiB` (+`280 MiB` host head) | `3,278 / 3,419` (`32.0% / 33.4%`) | **94.75%** | **0.0365** |
| `qwen4-35b-a3b-mixed-q6-r8` *(conservative)* | — | `+38` vs `mixed-q6` | **96.12%** | **0.0316** |

### Throughput (`hybrid-shexp-r8`)
| Workload | Mode | Prompt / Decode | Decode Speed | Prefill Speed | Notes |
|---|---|---|---:|---:|---|
| `code` (AR `M=1`) | Autoregressive | 126 / 256 tok | **89.47 tok/s** | 460 tok/s | VRAM hit 88.8% |
| `zh_direct` (AR `M=1`) | Autoregressive | 131 / 256 tok | **87.00 tok/s** | 468 tok/s | VRAM hit 84.9% |
| `code` (`suite.txt`, `temp=0.6`, 3 reps) | DFlash2 + SamLookup | 126 / 512 tok | **128.1 tok/s** | 487 tok/s | 120.5 / 132.3 / 131.6 |
| `stem` (`suite.txt`, `temp=0.6`, 3 reps) | DFlash2 + SamLookup | 222 / 512 tok | **144.0 tok/s** | 712 tok/s | 149.7 / 146.7 / 135.5 |
| `zh_direct` (`suite.txt`, `temp=0.6`, 3 reps) | DFlash2 + SamLookup | 131 / 512 tok | **142.4 tok/s** | 517 tok/s | 149.5 / 140.9 / 136.7 |
| `zh_think` (`suite.txt`, `temp=0.6`, 3 reps) | DFlash2 + SamLookup | 206 / 512 tok | **137.0 tok/s** | 680 tok/s | 133.7 / 141.7 / 135.6 |
| `repo_cpp` (`suite.txt`, `temp=0.6`, 3 reps) | DFlash2 + SamLookup | 415 / 512 tok | **128.6 tok/s** | 886 tok/s | 132.3 / 121.7 / 131.7 |
| **5-Regime Mean (`temp=0.6`)** | **DFlash2 + SamLookup** | **512 tok × 3** | **~136.0 tok/s** | — | — |
| Code Refactor (`temp=0.0` / `0.6`) | DFlash2 + SamLookup | 493 / 1024 tok | **160.9 / 155.6 tok/s** | 942 tok/s | DFlash accept ~89% |
| Verbatim JSON Edit (`temp=0.0`) | Hybrid Suffix Relay | 778 / 600 tok | **230.5 tok/s** | 1,100 tok/s | Lookup accept 88.6% |
| 9K Long Context (Elastic KV reclaim) | DFlash2 + SamLookup | 9,041 / 256 tok | **104.8 tok/s** | **1,508 tok/s** | VRAM hit 86.0% |

---

## Requirements & Build

### Prerequisites
- **OS**: Linux (x86_64)
- **GPU**: NVIDIA Blackwell GPU (`sm_120a` / compute capability 12.0a, required for native FP4/FP8 `cvt.rn.f16x2.e2m1x2` & PDL instructions)
- **CPU**: x86_64 CPU with `AVX-512F`, `AVX-512BW`, `AVX-512VNNI`, `F16C`
- **Toolchain**:
  - CMake >= 3.28
  - C++23 compiler (GCC 13+ / Clang 17+)
  - CUDA Toolkit 13.x (configured with `CMAKE_CUDA_ARCHITECTURES=120a-real`)

### Compile

```bash
# Optional: source local CUDA 13.x environment (adjust paths in scripts/env.sh if needed)
source scripts/env.sh

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

This builds the following executables in `build/`:

| Binary | Purpose |
|---|---|
| `q4e-pack` | Losslessly packs a GGUF model directory/file into `.q4e` format (SOA experts, dense weights, tokenizer) with bit-exact verification (`--verify`) |
| `q4e-server` | Dual-protocol OpenAI + Anthropic HTTP/SSE inference server |
| `q4e-verify` | CLI inference runner, expert heat calibrator, teacher-forced KL evaluator, and multi-regime benchmark harness |
| `build_nvfp4_pack` | Builds mixed-precision / native BF16→NVFP4 / `Q8_0`-router packs (e.g. `hybrid-shexp`, `mixed-q6`, `nvfp4-head`) with optional FP32 pre-quant LoRA fusion |
| `build_cold_q3k_mirror` | Experimental offline generator for planar `Q3_K` CPU cold-expert mirror (`experts_cold_q3k.q4e`) |
| `m0_hw_bench` | Micro-benchmark for GPU GDDR7 / PCIe H2D / CPU bandwidth validation |

---

## Quick Start

### 1. Pack a GGUF Model

```bash
./build/q4e-pack /path/to/qwen4-35b-a3b-gguf/ ./packs/qwen4-35b-a3b-ud-iq4_xs --verify --threads 8
```

*(Optional)* To build a 1st-generation `BF16 -> NVFP4` hybrid pack (`hybrid-shexp-r8`) with `Q8_0` routers and pre-fused LoRA:

```bash
# 1. Sparse HTTP-Range download of only the ~4.6 GB BF16 dense tensors from Hugging Face
python3 tools/fetch_hf_bf16_dense.py --out /path/to/bf16_dense_only.safetensors

# 2. Build hybrid pack reusing experts.q4e via hardlinks
./build/build_nvfp4_pack \
  ./packs/qwen4-35b-a3b-ud-iq4_xs \
  ./packs/qwen4-35b-a3b-hybrid-shexp-r8 \
  --mode hybrid-shexp \
  --hf-bf16 /path/to/bf16_dense_only.safetensors \
  --router-q8 \
  --fuse-lora /path/to/lora.gguf --lora-scale 1.0 \
  --threads 8
```

### 2. Start the Inference Server

Using the convenience script (configurable via environment variables):

```bash
Q4E_PACK=./packs/qwen4-35b-a3b-hybrid-shexp-r8 \
Q4E_DFLASH=/path/to/dflash2-incoai \
Q4E_LORA=/path/to/lora.gguf \
Q4E_HOST=127.0.0.1 \
Q4E_PORT=8080 \
./scripts/start-q4e-server.sh
```

Or invoke `q4e-server` directly:

```bash
./build/q4e-server \
  --pack ./packs/qwen4-35b-a3b-hybrid-shexp-r8 \
  --host 127.0.0.1 --port 8080 \
  --ctx 262144 --vram-kv 65536 --kv-q4 \
  --hot-mb 5600 --threads 8 \
  --dflash /path/to/dflash2-incoai --dflash-block 4 --dflash-min-p 0.45 --dflash-shortlist 40960 --dflash-adaptive \
  --lookup-max-t 12 --cold-skip-w 0.08 --dynamic-hot \
  --cache-mb 1024 --cache-dir ./cache
```

### 3. Send Requests

**OpenAI-Compatible Chat Completions (`/v1/chat/completions`)**
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a warp-shuffle reduction in CUDA."}],
    "temperature": 0.6,
    "max_tokens": 512,
    "stream": true
  }'
```

**Anthropic-Compatible Messages API (`/v1/messages`)**
```bash
curl -s http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Explain Gated DeltaNet vs full attention."}]
  }'
```

---

## Key Runtime Environment Variables

All Blackwell optimizations are enabled by default in `q4e-server` / `q4e-verify` and can be toggled for A/B testing or debugging:

| Variable | Default | Description |
|---|---:|---|
| `Q4E_VHEAD_1BIT` | `1` | Blackwell INT8-TC 1-bit `vproxy` two-stage LM head |
| `Q4E_HEAD_HOST` | `1` | Keep full `output.weight` in pinned host RAM (`+122` hot expert slots) |
| `Q4E_ELASTIC_KV` | `1` | 4K-chunked elastic KV pool lending idle KV chunks as Tier-C hot experts (`+207` slots) |
| `Q4E_GDN_FUSED` | `1` | Fused DeltaNet conv/L2/gate & single-wave BF16 recurrence + gated RMSNorm + Q8_1 |
| `Q4E_DEFERRED_COMMIT` | `1` | Read-only verify + single all-layer DeltaNet/Conv commit kernel (`0` replays for `M=1..12`) |
| `Q4E_DEC_TC` / `Q4E_DEC_TC_MIN_M` | `1` / `5` | Blackwell INT8 Tensor Core decode linears (`Q6_K`/`Q5_K`/`Q8_0`) |
| `Q4E_NVFP4_TC` | `1` | Blackwell native E2M1/E4M3→FP16 TC linear & fused `gate_up_silu` |
| `Q4E_DF_SHORT_TC` | `1` | Coalesced `Q4_0` INT8-TC DFlash2 shortlist + warp-bitonic Top-32 |
| `Q4E_PDL` | `1` | Blackwell Programmatic Dependent Launch (`griddepcontrol`) across decode kernels |
| `Q4E_ROUTER_Q8` | `1` | `Q8_0` router GEMV |
| `Q4E_LORA_FUSE_DOWN` | `1` | Zero-atomic fused rank-2 MoE LoRA inside `down_accum` |
| `Q4E_MOE_FUSED_Q8` | `1` | SMEM-staged single-pass fused multi-expert Gate+Up+SwiGLU+Q8_1 |
| `Q4E_SFX_HYBRID` | `1` | Online-EMA-gated DFlash2 + SamLookup hybrid relay stitching |
| `Q4E_DFLASH_COST_SCHED` / `Q4E_DFLASH_MAX_B` | `1` / `5` | Throughput-driven adaptive DFlash2 block scheduler (`B=3..5`) |
| `Q4E_CRIT_HOT` | `1` | HybriMoE per-layer CPU critical-path-aware hot cache rebalancing |
| `Q4E_TIER_A_DEDUP` | `0` | Opt-in for low-RAM hosts: freeze Tier-A in VRAM to save ~3.6–3.9 GiB DDR5 |
| `Q4E_PROFILE` / `Q4E_PROF_DEC_OPS` | `0` | Microsecond profiling (`Q4E_PROFILE=1/2` keeps CUDA Graphs; `Q4E_PROF_DEC_OPS=1` traces per-op CUDA events) |

---

## Repository Layout

```text
.
├── CMakeLists.txt                # C++23 + CUDA sm_120a build configuration
├── include/q4e/                  # Engine headers (engine, cuda_kernels, cpu_moe, dflash2, sam_lookup, ple_store, prefix_cache, ...)
├── src/
│   ├── engine.cpp                # Core heterogeneous scheduler, CUDA Graph capture, Elastic KV, ADAPT_FETCH
│   ├── cuda_kernels.cu           # Dense/MoE/DeltaNet/QSA/HC/LoRA CUDA kernels
│   ├── dec_tc_kernels.cu         # Blackwell INT8 & native NVFP4 Tensor Core decode kernels + PDL
│   ├── vhead_kernels.cu          # Blackwell 1-bit vproxy two-stage LM head kernels
│   ├── dflash2.cpp / _kernels.cu # DFlash 2 parallel block-diffusion drafter & INT8-TC shortlist
│   ├── cpu_moe_avx512.cpp        # 7-core pinned AVX-512 VNNI cold-expert compute pool
│   ├── ple_store.cpp             # Zero-stall mmap + striped cache + mincore two-tier PLE store
│   ├── prefix_cache.cpp          # Persistent RAM + NVMe prefix state snapshot cache
│   ├── chat_template.cpp         # Streaming <think> & tool-call parser (OpenAI / Anthropic)
│   ├── q4e_server_main.cpp       # Dual-protocol HTTP/SSE server
│   ├── q4e_pack_main.cpp         # GGUF -> .q4e packer & bit-exact verifier
│   └── q4e_verify_main.cpp       # CLI runner, KL gate evaluator & benchmark harness
├── tools/                        # BF16 sparse HF fetcher, NVFP4/hybrid pack builder, Q3_K mirror builder
├── scripts/                      # Environment setup & production server launcher
├── bench/                        # Benchmark prompts, suites, runner scripts & hardware micro-bench
├── NEXT_PHASE_HANDOFF.md         # Detailed architecture blueprint & optimization notes (ZH)
├── P0_RESULTS.md                 # Cross-layer L3 prefetch experiment log (ZH)
└── P1P2_RESULTS.md               # Q3_K cold mirror & P2 NVFP4 KL gate experiment log (ZH)
```

---

## License

This project is licensed under the [MIT License](LICENSE).
