# q4e-engine

[English](README.md) | **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-00599C.svg)](#环境要求与编译)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20(sm__120a)-76B900.svg)](#环境要求与编译)
[![AVX-512 VNNI](https://img.shields.io/badge/CPU-AVX--512%20VNNI-ED1C24.svg)](#核心架构特性)

**q4e-engine** 是一款零外部依赖的 C++23 / CUDA / AVX-512 异构推理引擎，专为在消费级 **8 GB 显存 Blackwell GPU**（`sm_120a`）+ **32 GB DDR5** + **AVX-512 VNNI CPU** 平台上高速运行 **Qwen4-35B-A3B**（35B MoE，256 选 8 专家，40 层混合 Gated DeltaNet SSM + QSA 稀疏注意力 + 4 流 Hyper-Connections + 11.52 GB Layer-1 PLE）而深度定制。

在 **RTX 5060 Laptop GPU (8 GB GDDR7)** + **AMD Ryzen 7 H 260 (8 核 Zen 4)** + **32 GB DDR5** 上，`q4e-engine` 实测可达：

- **87.0–89.5 tok/s** 纯自回归（AR `M = 1`）解码速度
- **~136.0 tok/s** 5 场景平均吞吐（无损 DFlash 2 + SamLookup 混合投机解码，`temp = 0.6`，512 tokens）
- **155–161 tok/s** 1024-token 代码重构吞吐，高重合 JSON 编辑场景最高可达 **230.5 tok/s**
- **9K 长上下文**下 **104.8 tok/s** 解码与 **1,508 tok/s** Prefill，支持最高 **262,144** 上下文窗口（弹性显存 KV 池 + 主机 Pinned RAM 溢出）

---

## 核心架构特性

### 1. GPU + CPU 异构零拷贝 MoE 流水线
- **128B 对齐 SOA 专家布局（`experts.q4e`）**：将 GGUF MoE 专家权重（`IQ4_XS` gate/up + `Q4_K` down）无损重排为 Structure-of-Arrays 结构，兼顾 GPU 合并访存与 CPU AVX-512 VNNI 吞吐。
- **分段 CUDA Graph + 零拷贝 Mapped Mailbox**：按 batch 维度捕获分段解码图（`g_l0` + `g_rest`），GPU 侧运行稠密主干 + 共享专家 + 显存热专家（**3,278–3,419** 个热专家槽，占全部 10,240 专家的 **32%–33%**，覆盖约 **85%–89%** 路由命中），同时 **7 个绑核 AVX-512 VNNI CPU 线程**并行计算 DDR5 冷专家。
- **动态热专家调度（`ADAPT_FETCH` + `HybriMoE`）**：通过独立异步 PCIe 流执行带滞回的 LRFU 显存↔内存晋升，结合基于逐层 CPU 关键路径的动态均衡（`Q4E_CRIT_HOT=1`）与可选的缓存感知长尾冷专家裁剪（`--cold-skip-w`）。

### 2. Blackwell (`sm_120a`) 原生内核套件
- **1-Bit `vproxy` 两阶段 LM Head（`src/vhead_kernels.cu`）**：基于 Blackwell INT8 Tensor Core 的 1-bit 初筛 + 去重精确重打分（`Q4E_VHEAD_1BIT=1`），将 `lm_head` 耗时从 ~906 µs 压低至 `M = 1..12` 平坦 **~280 µs**。配合完整 `output.weight` 常驻主机 Pinned RAM（`Q4E_HEAD_HOST=1`），显存仅保留 `76.7 MiB` 的 1-bit 代理表，额外释放 **+122 个热专家槽**。
- **原生 INT8 与 NVFP4 Tensor Core 解码（`src/dec_tc_kernels.cu`）**：利用硬件指令 `cvt.rn.f16x2.e2m1x2` / `e4m3x2` 实现 FP16 Tensor Core NVFP4 线性层与融合 `gate_up_silu`（加速 DFlash 2 与 40 层共享专家），支持 `Q6_K`/`Q5_K`/`Q8_0` 的 INT8 TC 解码线性层，以及 Blackwell Programmatic Dependent Launch（`Q4E_PDL=1`）。
- **融合 DeltaNet 与延迟提交（Deferred Commit）**：单波融合 DeltaNet conv + L2 + BF16 递归 + gated RMSNorm + `Q8_1`（`Q4E_GDN_FUSED=1`）；验证阶段只读状态，提交阶段通过单次 `0.19 ms` 全层延迟提交内核完成写回（`Q4E_DEFERRED_COMMIT=1`，仅占 `24 MB` 显存，彻底消除 `M = 1..12` 的 40 层状态重放）。
- **Router、LoRA 与多专家融合**：支持 `Q8_0` 路由器 GEMV（`Q4E_ROUTER_Q8=1`）、`down_accum` 内部零原子融合 rank-2 MoE LoRA（`Q4E_LORA_FUSE_DOWN=1`）以及 SMEM 暂存单趟多专家 Gate+Up+SwiGLU+Q8_1 融合内核（`Q4E_MOE_FUSED_Q8=1`）。

### 3. 256K 弹性上下文与零等待 Layer-1 PLE
- **弹性分块显存 KV 池（`Q4E_ELASTIC_KV=1`）**：为 10 层 QSA Lightning Indexer 全注意力提供 `Q4_0`/`Q8_0`/`FP16` 分块 KV 管理（每块 `4,096` tokens，默认 `64K` 显存容量，超出平滑溢出至主机 Pinned RAM，最高支持 `262K`）。空闲的 4K KV 块可动态借出充当 Tier-C 热专家槽（**+207 槽**），随上下文增长自动回收。
- **零关键路径等待 PLE 存储（`src/ple_store.cpp`）**：针对 `11.52 GB` 的 `IQ4_NL` Layer-1 3-gram PLE 表，采用只读页对齐 `mmap` + `1,024 MiB` 分条锁直接映射内存缓存 + 基于 `mincore()` 的两级预取（页缓存命中走无锁自旋线程池，冷页走 `QD = 16` 异步 NVMe 池），将 PLE 等待隐藏在 Layer 0 之后（稳态 `~0.00 ms`）。

### 4. 无损混合投机解码
- **DFlash 2 并行块扩散草稿器（`src/dflash2.cpp`, `src/dflash2_kernels.cu`）**：采集主干第 `[20, 24, 28, 32, 36]` 层特征的 5 层 NVFP4 量化草稿器，配备 `40,960` 词表 `Q4_0` INT8-TC 短名单与吞吐驱动的自适应块大小调度（`B = 3..5`，`Q4E_DFLASH_COST_SCHED=1`）。
- **SamLookup 混合后缀接力（`include/q4e/sam_lookup.hpp`）**：O(1) 增量滚动哈希后缀匹配器（`< 3 µs`），支持在线 EMA 门控的 DFlash2 + SamLookup 接力拼接（`Q4E_SFX_HYBRID=1`，验证窗口最高至 `M_ver = 12`）。
- **原生 MTP 回退**：未提供 DFlash 2 权重时自动支持模型内置的 `blk.40` MTP 多词预测头。

### 5. 双协议生产级推理服务（`q4e-server`）
- 单二进制 HTTP/1.1 + SSE 服务，原生同时兼容 **OpenAI**（`/v1/chat/completions`、`/v1/models`）与 **Anthropic**（`/v1/messages`、`/v1/messages/count_tokens`）协议，并提供 `/health`、`/props`、`/slots` 监控接口。
- 内置流式 `<think>` 思考分离、结构化 Tool Call 解析（`src/chat_template.cpp`）、动态 LoRA 与 Control Vector 挂载，以及内存 + NVMe 持久化的 **Prefix Snapshot 前缀状态缓存**（`src/prefix_cache.cpp`）。

---

## 基准测试成绩

测试平台：**NVIDIA GeForce RTX 5060 Laptop GPU (8 GB GDDR7, `sm_120a`)** + **AMD Ryzen 7 H 260 (Zen 4, 8C/16T AVX-512)** + **32 GB DDR5**；运行 **Qwen4-35B-A3B（`hybrid-shexp-r8` 模型包）** + Cyber-LoRA（`rank=2`）+ DFlash 2（`B=3..5` 自适应）+ SamLookup，`ctx=262144`，`vram_kv=65536`（`Q4_0`），`cold_skip_w=0.08`：

### 质量门控（800 位置 Teacher-Forced KL）
| 模型包 | Dense 显存 | 显存热专家槽（DF / AR） | Top-1 吻合率 | Mean KL |
|---|---:|---:|---:|---:|
| `qwen4-35b-a3b-hybrid-shexp-r8` *（默认）* | `1.29 GiB`（+`280 MiB` 宿主头） | `3,278 / 3,419`（`32.0% / 33.4%`） | **94.75%** | **0.0365** |
| `qwen4-35b-a3b-mixed-q6-r8` *（超保守档）* | — | 较 `mixed-q6` `+38` | **96.12%** | **0.0316** |

### 实测吞吐（`hybrid-shexp-r8`）
| 测试场景 | 解码模式 | Prompt / Decode | 解码速度 | Prefill 速度 | 备注 |
|---|---|---|---:|---:|---|
| `code`（AR `M=1`） | 纯自回归 | 126 / 256 tok | **89.47 tok/s** | 460 tok/s | 显存热专家命中 88.8% |
| `zh_direct`（AR `M=1`） | 纯自回归 | 131 / 256 tok | **87.00 tok/s** | 468 tok/s | 显存热专家命中 84.9% |
| `code`（`suite.txt`, `temp=0.6`, 3 轮） | DFlash2 + SamLookup | 126 / 512 tok | **128.1 tok/s** | 487 tok/s | 120.5 / 132.3 / 131.6 |
| `stem`（`suite.txt`, `temp=0.6`, 3 轮） | DFlash2 + SamLookup | 222 / 512 tok | **144.0 tok/s** | 712 tok/s | 149.7 / 146.7 / 135.5 |
| `zh_direct`（`suite.txt`, `temp=0.6`, 3 轮） | DFlash2 + SamLookup | 131 / 512 tok | **142.4 tok/s** | 517 tok/s | 149.5 / 140.9 / 136.7 |
| `zh_think`（`suite.txt`, `temp=0.6`, 3 轮） | DFlash2 + SamLookup | 206 / 512 tok | **137.0 tok/s** | 680 tok/s | 133.7 / 141.7 / 135.6 |
| `repo_cpp`（`suite.txt`, `temp=0.6`, 3 轮） | DFlash2 + SamLookup | 415 / 512 tok | **128.6 tok/s** | 886 tok/s | 132.3 / 121.7 / 131.7 |
| **5 场景总均值（`temp=0.6`）** | **DFlash2 + SamLookup** | **512 tok × 3** | **~136.0 tok/s** | — | — |
| 代码重构（`temp=0.0` / `0.6`） | DFlash2 + SamLookup | 493 / 1024 tok | **160.9 / 155.6 tok/s** | 942 tok/s | DFlash 接受率 ~89% |
| 原样 JSON 编辑（`temp=0.0`） | 混合后缀接力 | 778 / 600 tok | **230.5 tok/s** | 1,100 tok/s | Lookup 接受率 88.6% |
| 9K 长上下文（弹性 KV 自动回收） | DFlash2 + SamLookup | 9,041 / 256 tok | **104.8 tok/s** | **1,508 tok/s** | 显存热专家命中 86.0% |

---

## 环境要求与编译

### 运行与构建依赖
- **操作系统**：Linux（x86_64）
- **GPU**：NVIDIA Blackwell 架构显卡（`sm_120a` / 计算能力 12.0a，需支持原生 FP4/FP8 `cvt.rn.f16x2.e2m1x2` 与 PDL 指令）
- **CPU**：支持 `AVX-512F`、`AVX-512BW`、`AVX-512VNNI`、`F16C` 的 x86_64 处理器
- **工具链**：
  - CMake >= 3.28
  - 支持 C++23 的编译器（GCC 13+ / Clang 17+）
  - CUDA Toolkit 13.x（编译架构配置为 `CMAKE_CUDA_ARCHITECTURES=120a-real`）

### 编译步骤

```bash
# 可选：加载本地 CUDA 13.x 环境变量（请按实际环境调整 scripts/env.sh 中的路径）
source scripts/env.sh

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

编译完成后会在 `build/` 目录生成以下可执行文件：

| 二进制文件 | 用途说明 |
|---|---|
| `q4e-pack` | 将 GGUF 模型无损打包为 `.q4e` 格式（SOA 专家、稠密权重、分词器），支持 `--verify` 逐比特无损校验 |
| `q4e-server` | 兼容 OpenAI 与 Anthropic 双协议的 HTTP/SSE 推理服务器 |
| `q4e-verify` | 命令行推理工具，支持专家热度校准、Teacher-Forced KL 质量门测试与多场景基准测试 |
| `build_nvfp4_pack` | 构建混合精度 / 原生 BF16→NVFP4 / `Q8_0` 路由器模型包（如 `hybrid-shexp`、`mixed-q6`、`nvfp4-head`），支持量化前 FP32 LoRA 融合 |
| `build_cold_q3k_mirror` | 实验性离线工具，用于生成 Planar `Q3_K` CPU 冷专家镜像（`experts_cold_q3k.q4e`） |
| `m0_hw_bench` | GPU GDDR7 / PCIe H2D / CPU 内存物理带宽微基准测试工具 |

---

## 快速上手

### 1. 打包 GGUF 模型

```bash
./build/q4e-pack /path/to/qwen4-35b-a3b-gguf/ ./packs/qwen4-35b-a3b-ud-iq4_xs --verify --threads 8
```

*（可选）* 构建一代 `BF16 -> NVFP4` 混合包（`hybrid-shexp-r8`），启用 `Q8_0` 路由器并预先融合 LoRA：

```bash
# 1. 通过稀疏 HTTP-Range 请求仅从 Hugging Face 拉取约 4.6 GB 的 BF16 稠密张量
python3 tools/fetch_hf_bf16_dense.py --out /path/to/bf16_dense_only.safetensors

# 2. 生成混合模型包（自动硬链接复用 experts.q4e）
./build/build_nvfp4_pack \
  ./packs/qwen4-35b-a3b-ud-iq4_xs \
  ./packs/qwen4-35b-a3b-hybrid-shexp-r8 \
  --mode hybrid-shexp \
  --hf-bf16 /path/to/bf16_dense_only.safetensors \
  --router-q8 \
  --fuse-lora /path/to/lora.gguf --lora-scale 1.0 \
  --threads 8
```

### 2. 启动推理服务

使用启动脚本（支持通过环境变量覆盖各项参数）：

```bash
Q4E_PACK=./packs/qwen4-35b-a3b-hybrid-shexp-r8 \
Q4E_DFLASH=/path/to/dflash2-incoai \
Q4E_LORA=/path/to/lora.gguf \
Q4E_HOST=127.0.0.1 \
Q4E_PORT=8080 \
./scripts/start-q4e-server.sh
```

或直接运行 `q4e-server`：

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

### 3. 调用 API 示例

**OpenAI 兼容接口（`/v1/chat/completions`）**
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "写一个基于 warp shuffle 的 CUDA 归约核函数。"}],
    "temperature": 0.6,
    "max_tokens": 512,
    "stream": true
  }'
```

**Anthropic 兼容接口（`/v1/messages`）**
```bash
curl -s http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "解释一下 Gated DeltaNet 与传统全注意力的区别。"}]
  }'
```

---

## 核心运行时环境变量

下列 Blackwell 优化项在 `q4e-server` / `q4e-verify` 中均默认开启，可按需通过环境变量开关以进行 A/B 对比或调试：

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `Q4E_VHEAD_1BIT` | `1` | Blackwell INT8-TC 1-bit `vproxy` 两阶段 LM Head |
| `Q4E_HEAD_HOST` | `1` | 完整 `output.weight` 常驻主机 Pinned RAM（显存多出 `+122` 热专家槽） |
| `Q4E_ELASTIC_KV` | `1` | 4K 分块弹性 KV 池，空闲 KV 块借出作为 Tier-C 热专家槽（`+207` 槽） |
| `Q4E_GDN_FUSED` | `1` | 融合 DeltaNet conv/L2/gate 及单波 BF16 递归 + gated RMSNorm + Q8_1 |
| `Q4E_DEFERRED_COMMIT` | `1` | 只读验证 + 单次全层 DeltaNet/Conv 延迟提交内核（`M=1..12` 零重放） |
| `Q4E_DEC_TC` / `Q4E_DEC_TC_MIN_M` | `1` / `5` | Blackwell INT8 Tensor Core 解码线性层（`Q6_K`/`Q5_K`/`Q8_0`） |
| `Q4E_NVFP4_TC` | `1` | Blackwell 原生 E2M1/E4M3→FP16 TC 线性层与融合 `gate_up_silu` |
| `Q4E_DF_SHORT_TC` | `1` | 合并访存 `Q4_0` INT8-TC DFlash2 短名单 + warp-bitonic Top-32 |
| `Q4E_PDL` | `1` | Blackwell Programmatic Dependent Launch（`griddepcontrol`） |
| `Q4E_ROUTER_Q8` | `1` | `Q8_0` 路由器 GEMV |
| `Q4E_LORA_FUSE_DOWN` | `1` | `down_accum` 内零原子融合 rank-2 MoE LoRA |
| `Q4E_MOE_FUSED_Q8` | `1` | SMEM 暂存单趟多专家 Gate+Up+SwiGLU+Q8_1 融合内核 |
| `Q4E_SFX_HYBRID` | `1` | 在线 EMA 门控的 DFlash2 + SamLookup 混合后缀接力 |
| `Q4E_DFLASH_COST_SCHED` / `Q4E_DFLASH_MAX_B` | `1` / `5` | 吞吐驱动的自适应 DFlash2 块大小调度（`B=3..5`） |
| `Q4E_CRIT_HOT` | `1` | HybriMoE 逐层 CPU 关键路径感知热专家缓存再平衡 |
| `Q4E_TIER_A_DEDUP` | `0` | 低内存主机可选项：将 Tier-A 热专家冻结在显存中以节省约 3.6–3.9 GiB DDR5 |
| `Q4E_PROFILE` / `Q4E_PROF_DEC_OPS` | `0` | 微秒级性能剖析（`Q4E_PROFILE=1/2` 保留 CUDA Graph；`Q4E_PROF_DEC_OPS=1` 逐算子 CUDA Event 计时） |

---

## 目录结构

```text
.
├── CMakeLists.txt                # C++23 + CUDA sm_120a 构建配置
├── include/q4e/                  # 引擎核心头文件（engine, cuda_kernels, cpu_moe, dflash2, sam_lookup, ple_store, prefix_cache 等）
├── src/
│   ├── engine.cpp                # 核心异构调度器、CUDA Graph 捕获、弹性 KV、ADAPT_FETCH
│   ├── cuda_kernels.cu           # Dense/MoE/DeltaNet/QSA/HC/LoRA CUDA 内核
│   ├── dec_tc_kernels.cu         # Blackwell INT8 & 原生 NVFP4 Tensor Core 解码内核 + PDL
│   ├── vhead_kernels.cu          # Blackwell 1-bit vproxy 两阶段 LM Head 内核
│   ├── dflash2.cpp / _kernels.cu # DFlash 2 并行块扩散草稿器与 INT8-TC 短名单
│   ├── cpu_moe_avx512.cpp        # 7 核绑核 AVX-512 VNNI 冷专家计算池
│   ├── ple_store.cpp             # 零等待 mmap + 分条缓存 + mincore 两级预取 PLE 存储
│   ├── prefix_cache.cpp          # 内存 + NVMe 持久化前缀状态快照缓存
│   ├── chat_template.cpp         # 流式 <think> 思考与工具调用解析（OpenAI / Anthropic）
│   ├── q4e_server_main.cpp       # 双协议 HTTP/SSE 推理服务器
│   ├── q4e_pack_main.cpp         # GGUF -> .q4e 打包器与逐比特校验工具
│   └── q4e_verify_main.cpp       # CLI 推理、KL 门控评测与基准测试工具
├── tools/                        # BF16 稀疏拉取脚本、NVFP4/混合包构建器、Q3_K 镜像构建器
├── scripts/                      # 工具链环境脚本与生产服务启动脚本
├── bench/                        # 基准测试 Prompt、测试套件、运行脚本与硬件带宽微测工具
├── NEXT_PHASE_HANDOFF.md         # 详细架构蓝图与优化设计文档（中文）
├── P0_RESULTS.md                 # 跨层 L3 预取实验记录（中文）
└── P1P2_RESULTS.md               # Q3_K 冷专家镜像与 P2 NVFP4 KL 门控实验记录（中文）
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
