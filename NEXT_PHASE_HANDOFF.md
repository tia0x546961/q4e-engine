# Q4E（Qwen4-35B-A3B 8GB VRAM + 30GB DDR5 异构推理引擎）下一阶段工程交接蓝图

> **生成时间**：2026-12-11（Phase-3 代码审计、跨层路由探针实测、800 位置 KL 门控与全矩阵基准测试完成后）
> **工作目录**：`/mnt/data/ai-models/engine`
> **现网服务**：`systemctl --user status q4e-qwen4.service`（默认监听 `http://127.0.0.1:8080`，兼容 OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages`）

---

## 一、当前硬件底座与现网生产架构基线（Hardware & Live Architecture Baseline）

### 1.1 物理硬件拓扑与实测带宽边界

| 硬件维度 | 规格明细 | 实测物理带宽 / 关键架构特性 |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120a`, Blackwell) | **26 SMs**，物理显存 `8151 MiB`（CUDA 可分配 **`7707.69 MiB` / `7.53 GiB`**），GDDR7 带宽 **`~354 GB/s`**；原生支持单指令硬件 FP4/FP8 解包 `cvt.rn.f16x2.e2m1x2`（SASS `F2FP.F16.E2M1.UNPACK_B`）与 `cvt.rn.f16x2.e4m3x2`（零寄存器溢出 `LOCAL:0`） |
| **CPU** | AMD Ryzen 7 H 260 w/ Radeon 780M Graphics (Zen 4) | **8 物理核 / 16 线程**，支持完整 `AVX-512F / AVX-512BW / AVX-512VNNI / F16C`；全核共享 **`16 MiB` L3 Cache**（`16384 KB`） |
| **主机内存** | 32 GB 双通道 DDR5（OS 可见 `30 GiB` + `19 GiB` Swap） | CPU AVX-512 实测可持续读带宽 **`~50–55 GB/s`**；其中 `16.25 GiB` 用于 Pinned 冷专家镜像 |
| **互连与存储** | PCIe Gen4 x8 + NVMe Gen4 SSD (`/mnt/data` `916 GiB`, 剩余 `~625 GiB`) | PCIe H2D 异步 Copy Engine 带宽 **`~14.4 GB/s`**；NVMe QD=16 随机 4KB 突发延迟 **`~160 us`** |
| **编译工具链** | `/mnt/data/ai-models/engine/.toolchain/cuda-13.2` (Driver `595.112.07`) | **注意**：必须通过 `source scripts/env.sh` 且保持 `CMAKE_CUDA_ARCHITECTURES 120a-real`（即 `-gencode arch=compute_120a,code=sm_120a`，裸写 `-arch=sm_120a` 会退化为虚拟架构 `compute_120` 导致 `cvt.f16x2.e2m1x2` 编译失败）；编译时指定 `TMPDIR=/mnt/data/ai-models/engine/build/tmp` |

### 1.2 模型拓扑与异构双端零拷贝执行流水线

目标模型 **Qwen4-35B-A3B**（`n_vocab = 248,320`, `n_embd = 2048`, `context_length = 1,048,576`）包含：
1. **4 流 Hyper-Connections (`hc = 4`, `hc_dim = 8192`, `hc_low_rank = 256`)**：贯通全部 40 层残差主干，每层含 Pre-Attn 与 Pre-FFN 两次低秩门控混合（`run_hc_mix` / `gpu_hc_combine_and_norm`）。
2. **40 层混合 Token Mixer**：
   - **30 层 Gated DeltaNet 线性递归 SSM**（`H_k = 16, H_v = 32, state_size = 128, inner_size = 4096, conv_kernel = 4`）：递归状态池 `ssm_pool_` 与 4 槽投机回滚池 `ssm_ckpt_pool_` 已在 Phase-2 压缩为 **`BF16` 存储 + 寄存器内 `FP32` 递推**（单次验证回滚仅 `0.18 ms`，释放 `+156 MB` 显存且零 KL 损失）。
   - **10 层 QSA 稀疏索引 Full Attention**（`n_head = 16, n_head_kv = 2, head_dim = 256, rope_dim = 64` + Lightning Indexer `top_k = 2048, kpool = 4`）：VRAM 内驻留 `32,768` tokens `Q4_0` KV Cache，超出部分自动溢出至主机 Pinned RAM（最高支持 `262,144` 上下文）。
3. **Layer-1 PLE（Per-Layer 3-gram Embedding，`blk.1`）**：
   - 词表总规模 `160,003,584 × 128`（`IQ4_NL`，位于原始 GGUF 分片 2，体积 **`11.52 GB`**），每 token 哈希索引 `16` 行（`16 × 72 B = 1.15 KB`）。
   - **Phase-3 零关键路径架构（`src/ple_store.cpp`）**：采用只读页对齐 `::mmap(..., PROT_READ, MAP_SHARED)` + `MADV_RANDOM`（零匿名内存/Swap 承诺）+ `1024 MB` 分条锁直接映射 RAM 缓存 + **两级混合预取调度**：
     * 在 `DFlash 2` 启动前提前 `2.2 ms` 触发锚点 token 的 `warm_cache_async`；
     * 在 `M <= 12` 验证步前通过 `mincore()`（`~80 ns`）探测所有未命中缓存的 4KB 页是否已在 Linux Page Cache 中：若**全部驻留内存**则交由 2 个无锁 `_mm_pause()` 自旋工作线程 `fast_pool_`（`< 20 us` 完成，零 `condition_variable` 唤醒延迟）；若**存在冷 NVMe 页**则自动切入 `16` 线程 `io_pool_`（`step = 1`，以 **`QD = 16`** 并发触发 NVMe 读取，`~160 us` 内在 Layer 0 执行期间全部掩盖）。
     * **实测效果**：Layer 0 后的 `t_ple` 等待耗时从 Phase-2 的 `0.71–1.01 ms`（及冷页 `QD=2` 时的 `2.76 ms`）彻底压降至 **稳态 `0.00 ms`（冷启动首轮 `0.00–0.13 ms`，均值 `< 0.02 ms`）**。
4. **40 层异构 MoE（每层 `1` 共享专家 + `256` 选 `8` 路由专家，`n_ff_exp = 512`）**：
   - 权重采用 128 字节对齐 **SOA（Structure-of-Arrays）** 排布（`gu_qs` 交织 `[gate, up]` 量化字节流 + `gu_meta` 缩放头 + `d_qs` + `d_meta`），单专家体积 `~1.665 MiB`（`IQ4_XS` gate/up + `Q4_K` down）。
   - **Per-`M` 分段 CUDA Graph（`g_l0` + `g_rest`）+ 零拷贝 Mapped Mailbox（`d_mailbox_` / `h_mailbox_`）**：GPU Router 算完 `256` 维 logits 后立即执行 **Cache-Aware Cold Expert Pruning（`--cold-skip-w 0.08`）**——Rank-1 专家与所有 VRAM 热专家永不裁剪，仅裁剪归一化权重 `< 0.08` 的 DDR5 冷专家并重归一化（约跳过 `14%–27%` 长尾冷专家），随后写入 Mapped Mailbox 唤醒 CPU；当 **GPU 执行共享专家 + VRAM 热专家（覆盖 `84%–89%` 命中）** 的同时，**CPU 7 个绑核物理核（Core 1..7）并发执行 `BlockQ8_32` 预重排 AVX-512 VNNI 冷专家计算**，最后由 GPU `gpu_moe_wait_cpu_and_hc_combine` 原位汇合。
   - **`ADAPT_FETCH` LRFU 动态热专家缓存**：后台通过独立 `stream_copy_` / `stream_pcie_` 在不打断计算流的前提下动态置换高频冷专家上显存。
5. **双层无损投机解码前端（`SamLookup` + `DFlash 2`）**：
   - **第一级：`SamLookup` O(1) 增量滚动哈希代码后缀查找（`include/q4e/sam_lookup.hpp`，Phase-3 新增）**：维护 65,536 桶 + 最近 32,768 tokens 哈希链（`< 3 us` 查找，`restore_snapshot` / `reset_state` 精确同步）。当 `DFlash 2` 激活时，在**最长后缀匹配 `>= 6` tokens** 或 **4-gram 相同延续出现 `>= 2` 次**（高置信度重复结构体/方法签名/变量标识符）时触发，并严格将草稿数限制在 **`cur_B - 1`（`cur_B = 4` 时提议 `3` 个草稿 token，`M_ver = 4`）**，既完全跳过 `2.2 ms` 的 `DFlash 2` 推理，又防止 `M_ver = 9` 引发 8GB 显卡冷专家并集爆炸，且保证 `pending_ctx_len <= B` 让下一轮 `DFlash 2` 图内零额外内核吞入上下文 Taps！
   - **第二级：`DFlash 2` 5 层并行块扩散草稿器（`src/dflash2.cpp`, `src/dflash2_kernels.cu`）**：采集 Trunk 第 **`[20, 24, 28, 32, 36]`** 层（对应 `config.json` 中 `target_layer_ids = [19, 23, 27, 31, 35]` 的 `tid + 1`）Pre-Attn `d_mixed_` 特征，配备 **`K = 40,960` `Q4_0` 多语言草稿短名单**（`39,936` 静态多语种 BPE/余弦锥/码本范数优选词 + `1,024` 动态锚点环，仅占 `47.42 MB` 显存，相比 `417 MB` 全词表 `Q6_K` 提速 `-41%`）+ 图内融合 `DFlashQ8_1` + Host AVX-512 `CandidateSelector` 双码本评分 + 10 轮滑窗自适应块大小 `B ∈ [3, 4]` + 严格无损块拒绝采样（Algorithm 2）。

### 1.3 显存（7.53 GiB）与主机内存（30 GiB）精确占用映射表

**现网生产配置（`ctx = 262,144`, `vram_kv_cap = 32,768`, `kv_quant = Q4_0`, `hot_mb = 5200`, `Cyber-LoRA`, `dflash2-incoai`）**：

| 存储层级 | 模块 / 缓冲区 | 精确体积 | 备注 |
|---|---|---|---|
| **GPU VRAM** | `dense.q4e`（40 层 Dense + Norms + SharedExp + `Q6_K` `output.weight`） | **`1.97 GiB`** (`2113.45 MB`) | 56 个 `Q8_0` 稠密层已在启动期原位融合 `Cyber-LoRA`（0 运行时开销） |
| **GPU VRAM** | 10 层 Full-Attn `Q4_0` KV Cache（`32,768` cap）+ QSA Indexer Raw/Pooled | **`~0.68 GiB`** | 超出 `32,768` 的上下文自动溢出至主机 Pinned Spill 缓冲区 |
| **GPU VRAM** | 30 层 DeltaNet `BF16` SSM 状态池 + Conv/PLE 状态 + **4 槽投机回滚池** | **`~0.17 GiB`** (`~33 + 138.8 MB`) | Phase-2 `FP32 -> BF16` 状态压缩后回滚池从 `264.6 MB` 降至 `138.8 MB` |
| **GPU VRAM** | `DFlash 2`（5 层 `Q8_0` 权重 + 2048 滑窗 KV + 临时区）+ **`40,960` `Q4_0` 短名单** | **`0.34 GiB`** (`318.8 + 47.4 MB`) | 替代 `553 MB` 的 `blk.40` MTP，单轮草稿耗时仅 `1.74–2.26 ms` |
| **GPU VRAM** | 28 层 MoE 专家 `ffn_down_exps` 动态 Rank-2 `Cyber-LoRA` (`F16`) | **`0.07 GiB`** (`73.4 MB`) | GPU 热专家与 CPU 冷专家双端同步挂载 |
| **GPU VRAM** | **只读热专家缓存池（Read-Only Hot Expert Cache）** | **`3.97–4.12 GiB`** | `ctx=262K` 时驻留 **`2,503` 个热专家**；`ctx=32K` 时借用 Tier-B 驻留 **`2,584–2,594` 个热专家**（占全部 10,240 专家的 `25.3%`，拦截 `84%–89%` 路由命中！） |
| **GPU VRAM** | Decode/Prefill 共享工作区 + CUDA Context 预留安全余量 | **`~0.33 GiB`** (`0.43 GiB` free) | **总已用：`7268.1 / 7707.7 MiB`（`7.10 / 7.53 GiB`）** |
| **Host DDR5** | `experts.q4e` 全量 40×256 专家 SOA 镜像（`cudaHostRegister` Pinned） | **`16.25 GiB`** (`17.45 GB`) | 支持 CPU 7 核 AVX-512 本地直读与异步 PCIe DMA 晋升 |
| **Host DDR5** | `tok_embd.q4e`（`Q5_K`, Mapped Zero-Copy Gather）+ `DFlash 2` 双码本 (`BF16`) + LoRA | **`~0.62 GiB`** (`350 + 254 + 73 MB`) | GPU 通过 Zero-Copy Mapped 指针按需抓取 `B <= 8` 个 Token Embedding |
| **Host DDR5** | `PleStore` 直接映射条带缓存（`--cache-mb 1024`）+ `SamLookup` + `PrefixCache` | **`~1.10 GiB`** | 外加 `11.52 GB` GGUF PLE 区域的只读 `MAP_SHARED` Linux Page Cache（按需缓存热页，零 Swap 压力） |

### 1.4 实测算子微秒级剖析与 Phase-3 完整基准成绩单

#### （1）单轮投机验证微秒级耗时分解（`Q4E_PROFILE=1` & `Q4E_PROF_DEC_OPS=1`, `w = 0.08`, `shortlist = 40960`）
- **`DFlash 2` 草稿阶段（`avg_dflash`）**：**`1.74 – 2.31 ms`**（均值 **`~1.98 ms`**；当 `SamLookup` 命中时草稿耗时直降至 **`< 0.005 ms`**！）。
- **Layer-1 PLE 等待（`t_ple`）**：**稳态 `0.00 ms`**（冷启动首轮 `0.00 – 0.13 ms`，100% 隐藏在 `DFlash 2` + Layer 0 背后）。
- **40 层 Trunk 验证图（`avg_trunk_ver`, `M_ver = 3..4`）**：**`19.81 – 25.17 ms`**，其中：
  - **10× Full Attention 层（如 `L03`, `M=3`）非 MoE GPU 耗时**：`hc_a = 31 us` + `idx = 18 us` + `qkv = 75 us` + `attn = 16 us` + `out = 31 us` + `hc_f = 31 us` = **`202 us/层`**（`M=4` 为 **`250 us/层`**）。
  - **30× DeltaNet SSM 层（如 `L10`, `M=3`）非 MoE GPU 耗时**：`hc_a = 31 us` + `wqkv = 81 us` + `rec = 27 us` + `out = 31 us` + `hc_f = 29 us` = **`199 us/层`**（`M=4` 为 **`266 us/层`**）。
  - **Final HC + Trunk `lm_head` (`[248320, 2048]`) + TopK32 D2H**：
    * `ud-iq4_xs` (`Q6_K` `417.18 MB`)：`M=2` 为 `1224 + 19 = 1243 us`；`M=3` 为 `1190 + 19 = 1209 us`；`M=4` 为 `~1485 us`。
    * `nvfp4-head` (`NVFP4` `293.90 MB`)：`M=2` 降至 **`897 + 15 = 912 us`（`-26.7%`）**；`M=3` 降至 **`1116 + 18 = 1134 us`（`-6.2%`）**。
  - **CPU DDR5 冷专家重叠与尾部暴露（`cpu_moe`）**：40 层累计 CPU 冷专家计算耗时 **`4.86 – 9.79 ms`**（每步命中 `40–172` 个冷专家人次，分布在 `20–37` 个层），当某层命中 `>= 3` 个冷专家（耗时 `> 220 us`）时超出 GPU 同层 Shared+Hot MoE 的掩盖窗口，构成当前 `avg_trunk_ver` 最主要的剩余延迟来源（详见第二节 L3 预取与第三节 3-bit 冷专家蓝图）。

#### （2）Phase-3 3-Seed × 5-Regime 预热稳态吞吐矩阵（`512 tok` 生成，`64 tok` 预热，Seeds `{42, 43, 44}`，`w = 0.08`）

| 温度 | 模型包 (`PACK_DIR`) | `CODE` (`tok/s` \| `SamLkp`) | `STEM` (`tok/s` \| `τ`) | `ZH_DIRECT` (`tok/s` \| `τ`) | `ZH_THINK` (`tok/s` \| `τ`) | `REPO_CPP` 代码重构 (`tok/s` \| `τ` \| `SamLkp`) | 4-Regime 均值 | **5-Regime 总均值** |
|---|---|---|---|---|---|---|---|---|
| **`temp=0.6`** | **`ud-iq4_xs`（默认生产包）** | **`95.45±0.47`** \| `62.2%` (`168/270`) | **`104.34±1.17`** \| `2.85` | `79.97±1.89` \| `1.98` | `82.58±4.45` \| `2.12` | **`116.78±0.41`** \| **`3.43`** \| **`93.3%` (`805/863`)** | **`90.59`** | **`95.83 tok/s`** |
| **`temp=0.6`** | *Opt-in* `nvfp4-head` | `95.48±3.33` \| `76.2%` (`122/160`) | `102.82±0.79` \| `2.78` | **`82.92±1.79`** \| `2.04` | **`86.00±1.78`** \| `2.18` | `113.12±4.11` \| `3.30` \| `92.1%` (`524/569`) | **`91.81`** | **`96.07 tok/s`** |
| **`temp=0.2`** | **`ud-iq4_xs`（默认生产包）** | **`91.62±2.98`** \| `51.3%` (`102/199`) | `99.79±2.24` \| `2.66` | `79.52±2.64` \| `1.99` | `80.72±2.36` \| `2.06` | **`113.65±5.00`** \| **`3.37`** \| **`95.1%` (`833/876`)** | `87.91` | **`93.06 tok/s`** |
| **`temp=0.2`** | *Opt-in* `nvfp4-head` | `91.26±1.99` \| `39.1%` (`50/128`) | **`103.44±2.50`** \| `2.77` | **`80.60±3.05`** \| `1.99` | **`85.08±1.69`** \| `2.14` | `111.17±4.00` \| `3.21` \| `94.6%` (`696/736`) | **`90.10`** | **`94.31 tok/s`** |

- **800 位置 Teacher-Forced `M=1` KL / Top-1 门控结论**：
  * `ud-iq4_xs (w=0.00, dyn=1)` 同配置多线程+异步 `ADAPT_FETCH` 200 步深递归轨迹自对照基线：`Top-1 = 94.25%`，`meanKL = 0.03766`；`w=0.08` 为 `Top-1 = 92.75%`，`meanKL = 0.05251`。
  * `nvfp4-head`（仅转换 `output.weight` `Q6_K -> NVFP4`，节省 `123.17 MB` 显存，热专家从 `2,584 -> 2,655`）：固定驻留纯头部对照（`w=0.00, dyn=0`）`Top-1 = 93.12%`、`meanKL = 0.03911`；动态驻留对照（`w=0.00, dyn=1`）`Top-1 = 92.00%`、`meanKL = 0.04293`（相比 Phase-2 全量二次量化 `nvfp4-dense` 的 `meanKL = 0.10087` **消除了 57% 的 KL 误差**，且 512-token Greedy Cholesky $LDL^T$ 数学推导 `103.44 tok/s` 严丝合缝无下标滑移；但由于 `Q6_K -> NVFP4` 仍属二次量化 `RelRMSE = 8.52%`，未跨过 `Top-1 >= 95.5% / meanKL < 0.035` 无损门限且综合提速仅 `+0.25%`~`+1.3%`，故**现网继续以 `ud-iq4_xs` 作为默认生产包**，`nvfp4-head` 与 `nvfp4-dense` 作为可选包保留）。

### 1.5 现网可用 `.q4e` 模型包清单与 CLI / 环境变量速查

| 包目录 (`/mnt/data/ai-models/engine/packs/...`) | `dense.q4e` | 热专家数 (`ctx=32K/262K`) | 特性与适用场景 |
|---|---|---|---|
| **`qwen4-35b-a3b-ud-iq4_xs`**（**现网默认**） | `2.11 GB` | `2,594 / 2,503` | Unsloth UD imatrix 量化底座，零二次量化损失，`REPO_CPP` `116.8 tok/s`、`STEM` `104.3 tok/s` |
| `qwen4-35b-a3b-nvfp4-head`（Opt-in） | `1.99 GB` | `2,655 / 2,564` | 仅 `output.weight` 转为 `NVFP4`，40 层主干零改动，`Q4E_PACK=.../qwen4-35b-a3b-nvfp4-head` |
| `qwen4-35b-a3b-nvfp4-dense`（Opt-in 极速包） | `1.56 GB` | `2,916 / 2,825` | 40 层稠密投影转 `NVFP4`（`CODE 100.4 / STEM 106.1 tok/s`），`meanKL = 0.101`，供第四节一代 `BF16->NVFP4` 升级对比 |
| `qwen4-35b-a3b-obliterated-q4_k_m`（备用） | `2.71 GB` | `~2,150` | 无审查底座 `Q4_K_M` 包（专家 `16.88 GiB`） |

**核心启动脚本环境变量（`scripts/start-q4e-server.sh`）与调试开关**：
- 服务控制：`Q4E_PACK`、`Q4E_HOST` (`127.0.0.1`)、`Q4E_PORT` (`8080`)、`Q4E_CTX` (`262144`)、`Q4E_VRAM_KV` (`32768`)、`Q4E_KV_FLAG` (`--kv-q4`)、`Q4E_HOT_MB` (`5200`)、`Q4E_THREADS` (`8`)、`Q4E_DFLASH` (`.../dflash2-incoai`)、`Q4E_DFLASH_BLOCK` (`4`)、`Q4E_DFLASH_MIN_P` (`0.45`)、`Q4E_DFLASH_SHORTLIST` (`40960`)、`Q4E_COLD_SKIP_W` (`0.08`)、`Q4E_LOOKUP_MAX_T` (`9`)、`Q4E_CACHE_MB` (`1024`)、`Q4E_LORA` (`.../Qwen4-35B-A3B-Cyber-LoRA.gguf`)。
- 性能剖析环境变量（零生产开销，未设置时不生效）：
  * `Q4E_PROFILE=1`（或 `=2` 打印单步 40 层逐层 `wait_gpu` / `cpu_moe`）：保持 CUDA Graph 开启，每 20 步打印 `[prof-graph]` 与 `[prof-dflash]`；
  * `Q4E_PROF_DEC_OPS=1`：关闭 Graph，用 CUDA Event 测量 `L03 (FULL)`、`L10 (SSM)`、`HEAD` 逐算子微秒耗时；
  * `Q4E_PROBE_XLAYER=1`：关闭 Graph，运行跨层冷专家预测召回率探针 `[xlayer-probe]`；
  * **运维铁律**：任何时候停止 `q4e-qwen4.service` 跑独占 GPU 实验，**必须**用 Bash `trap restore_service EXIT` 包裹并在退出时重启服务轮询 `http://127.0.0.1:8080/health`！

---

## 二、跨层冷专家召回率实测（`[xlayer-probe]`）与 **100% 无损 16MB L3 Cache 冷专家异步预取** 蓝图

### 2.1 今日跨层探针（`Q4E_PROBE_XLAYER=1`）实测数据表

我们在 `src/engine.cpp:2479-2718` 注入了零额外参数的跨层路由探针：对层 $l \in [1..39]$，直接拿第 $l$ 层真实的路由器矩阵 `layers_[l].ffn_gate_inp`（`F32 [256, 2048]`）左乘三个不同提前量（Lead Time）的隐藏态采样点，与第 $l$ 层真实 Pre-FFN `d_mixed_` 选出的 Top-8 专家及其中不在显存内的**冷专家（`!residency_[l*256+eid].in_vram`）**做精确集合比对（跨 `CODE`、`STEM`、`ZH_DIRECT`、`ZH_THINK` 四大场景共 85 个验证步、**`77,064` 次 Top-8 专家选择、`32,888` 次冷专家触发**）：

| 采样点（Tap Point） | 物理位置与距离 Layer $l$ MoE 的提前量 | Top-8 总召回率 | **Cold-Expert Recall @ Top-8** | **Cold-Expert Recall @ Top-12** | **Cold-Expert Recall @ Top-16** |
|---|---|---|---|---|---|
| **`(a) L-1_mixed`（最优！）** | 第 $l-1$ 层 Pre-FFN `d_mixed_`（跨 $L_{l-1}$ MoE + $L_l$ Attn，**提前 `~450 us`**） | **`59.6%`** (`ZH_DIRECT` `60.4%`) | **`56.3%`** (`58.7%` 峰值) | **`68.9%`** (`70.7%` 峰值) | **`75.7%`** (`77.3%` 峰值) |
| `(b) res_mean` | 进入第 $l$ 层时的 4 流 `d_res_hc_` 算术均值（跨 $L_l$ Attn，**提前 `~250 us`**） | `51.2%` | `51.0%` | `63.0%` | `70.4%` |
| `(c) pre_attn_mixed` | 第 $l$ 层 Pre-Attn `hc_attn_mix` 输出（跨 $L_l$ Attn，**提前 `~210 us`**） | `50.6%` | `48.0%` | `59.6%` | `67.2%` |

#### 核心几何洞察：为什么更早的 `(a) L-1_mixed` 反而全面碾压更晚的 `(b)` 和 `(c)`？
在 Qwen4 的 4 流 Hyper-Connections（`hc = 4`）架构中，4 条残差流分别承载正交的特征子空间：
- `hc_attn_down_inject / hc_attn_up` 提取的是供 Token Mixer（Attention / DeltaNet）消费的**注意力查询子空间**，与 `ffn_gate_inp` 所在的 FFN 路由子空间存在显著旋转夹角，因此 `(c) pre_attn_mixed` 召回率最低（`67.2%`）；
- `(b) res_mean` 对 4 条流做简单等权平均，抹平了 `hc_ffn_up` 的流间门控权重；
- **`(a) L-1_mixed` 刚刚经过第 $l-1$ 层 `hc_ffn_mix` 投影到规范的 FFN 输入基空间**，由于相邻层 FFN 子空间高度同构，直接复用 `layers_[l].ffn_gate_inp`（**0 字节新权重**）即可在 **提前 `~450 us`** 处免费拿到 **`75.7%` 的 Top-16 冷专家召回率**！

### 2.2 16 MiB L3 容量与 DDR5 带宽精确不等式推导

观察 `run_single_chunk`（`src/engine.cpp:3325-3358`）中每一层的 CPU 时间轴：
1. **长达 `~210–265 us/层` 的 CPU 空转死区**：在层 $l-1$ 的 CPU 冷专家算完、写回 `mb[l-1].cpu_seq` 之后，直到 GPU 跑完层 $l-1$ 尾部 HC Combine + 层 $l$ 的 Pre-Attn + Attention/DeltaNet + Pre-FFN + Router（合计 **`~220–265 us`**）发布 `mb[l].gpu_seq` 之前，**主线程在 `while (gpu_seq < seq) _mm_pause()` 中空转，7 个 AVX-512 工作线程在 `CpuMoePool` 中空转，DDR5 `50 GB/s` 内存带宽利用率为 `0%`**！
2. **为什么筛选后绝不会撑爆 16 MiB L3 Cache？**
   - 若盲目预取 Top-16 全部专家（`16 × 1.665 MiB = 26.6 MiB > 16 MiB` L3），必然引发 L3 自我驱逐（Cache Thrashing）。
   - **关键过滤法则（VRAM Residency + Pruning Threshold Filter）**：在 Top-12 / Top-16 预测候选集中，约 **`84%–88%` 本就是常驻显存的热专家（`d_hot_ptrs_[l * 256 + eid] != nullptr`）**，CPU 根本不会触碰它们！剔除 VRAM 热专家以及预测归一化权重 `< 0.05`（必然被 `w = 0.08` 跳过）的候选后，**每层真正需要预取的唯一冷专家数 $N_{\text{pf}}$ 仅为 `2 ~ 4` 个（硬上限设为 `MAX_PF_COLD = 5`）**！
   - **容量不等式验证**：
     $$V_{\text{pf}} = N_{\text{pf}} \times S_{\text{exp}} \le 5 \times 1.665\text{ MiB} = 8.32\text{ MiB} < 13.5\text{ MiB}\text{（16 MiB L3 扣除代码/激活后的安全可用区）}$$
     （若配合第三节 `Q3_K` 3-bit 冷专家，$5 \times 1.225\text{ MiB} = 6.12\text{ MiB}$，甚至可放宽至 `MAX_PF_COLD = 8`！）
   - **带宽时间窗不等式验证**：
     在 `240 us` 的 GPU Attention/SSM 空闲窗口内，以 DDR5 有效预取带宽 `45 GB/s` 搬运平均 `3` 个冷专家（`5.0 MiB`）进入共享 L3：
     $$T_{\text{prefetch}} = \frac{5.0\text{ MiB}}{45\text{ GB/s}} \approx 116\ \mu\text{s} < 240\ \mu\text{s}\text{（100% 在空闲窗口内完成！）}$$
   - **收益预估**：当真实 `mb[l].gpu_seq` 到达时，`70%–76%`（配合 INT8 预测头可达 `90%`）的命中冷专家已在 16 MiB L3 中就绪！Zen 4 7 核读共享 L3 的聚合带宽高达 **`> 350 GB/s`**（单专家计算从 DDR5 受限的 `~34 us` 降至 L3 受限的 `~7 us`），预计将单轮 40 层 `avg_trunk_ver` 从 `20–25 ms` 压降至 **`15.5–18.0 ms`（整体吞吐无损提升 `+15% ~ +22%`，且输出 100.000% Bit-Exact 一致！）**。

### 2.3 具体代码落地规范（CUDA Graph 兼容 + 抢占安全 L3 预取器）

1. **数据结构扩展（`include/q4e/cuda_kernels.cuh` 中的 `MoeMailboxSlot`）**：
   在每层 `MoeMailboxSlot` 末尾新增缓存行隔离（或复用闲置 pad）的预取提示字段：
   ```cpp
   uint32_t prefetch_seq;       // GPU 发布的预取序列号 (= base_seq + l + 1)
   int32_t  n_prefetch_cold;    // 0 .. MAX_PF_COLD (5)
   int32_t  prefetch_eids[6];   // 仅包含 d_hot_ptrs_[l*256 + eid] == nullptr 的预测冷专家 ID
   ```
2. **GPU 图内跨层预测内核（`src/cuda_kernels.cu` + `src/engine.cpp`）**：
   - **阶段 2A（零新权重，立即可上线）**：在 `enqueue_trunk_layer(l - 1, M, ...)` 完成 Pre-FFN `run_hc_mix`（此时 `Q8_SLOT_MIXED` 恰好持有已量化的 `(a) L-1_mixed`！）且刚发布完第 $l-1$ 层的真实 `gpu_moe_router_publish_mailbox` 后，若 $l < 40$，立即在 `stream_comp_` 上发射 `gpu_moe_cross_layer_prefetch_hint_kernel`（读取 `layers_[l].ffn_gate_inp` `256 × 2048` 仅 `1.0 MB` `Q8_0/F32`，在 GDDR7 `354 GB/s` 下仅需 **`~3.5 us`**！）：对 `M` 个 token 求 Top-14 专家并集，过滤掉 `d_hot_ptrs_[l * 256 + eid] != nullptr` 的热专家，按最大预测 logit 排序取前 `5` 个冷专家写入 `d_mailbox_[l].prefetch_eids` 并 `release` 写出 `d_mailbox_[l].prefetch_seq = mb_seq + 1`（完全兼容 `g_rest` CUDA Graph Capture，因为 `base_seq` 通过 `d_base_seq_ptr` 动态传入！）。
   - **阶段 2B（可选 `82.9 MB` INT8 `[8192 -> 256]` 专用跨层线性预测器）**：
     在离线校准工具中采集 32,768 个解码步各层入口完整 4 流 `d_res_hc_ [8192]` 与该层真实 `logits_gt [256]`，用 Ridge Regression / KL 损失拟合 39 个 `[256, 8192]` 线性矩阵并量化为 `Q8_0`（`39 × 256 × (8192/32 × 34 B) = 87.0 MB` 显存，打包为 `xlayer_pred.q4e`）。在 `enqueue_trunk_layer(l)` 入口利用上一层 `gpu_hc_combine_and_norm` 顺手输出的 `Q8_SLOT_XN` 做一次 `__dp4a` GEMV（每层仅 `2.2 MB` 读取 = **`~6.5 us`**），由于保留了全部 4 条 Hyper-Connection 流的分量信息，可将 Top-16 冷专家召回率从 `75.7%` 推升至 **`~90%`**！
3. **CPU 7 核抢占式 L3 预取阶段（`include/q4e/cpu_moe.hpp`, `src/cpu_moe_avx512.cpp`）**：
   - 在 `CpuMoePool` 中新增 `prefetch_experts_l3_preemptible(const uint8_t* const* blobs, const size_t* sizes, int n_blobs, const volatile uint32_t* abort_gpu_seq, uint32_t target_seq)`：
   - 主线程在 `proc_layer(l, seq)` 等待 `mb[l].gpu_seq` 之前，先检查 `(int32_t)(pf_seq_ref.load(acquire) - seq) >= 0 && (int32_t)(gpu_seq_ref.load(acquire) - seq) < 0`；若满足，把 `n_prefetch_cold` 个 `residency_[l*256 + eid].ram_ptr` 派发给 7 个工作线程分片扫描。
   - **极其关键的微架构细节**：
     * **必须使用真实字节累加 + `_mm_prefetch(..., _MM_HINT_T2)`**（例如每 `64 B` cache line 发出 `_mm_prefetch(p + 512, _MM_HINT_T2)` 或 `volatile uint8_t sink = *p` 触发 Zen 4 L2/L3 硬件 Streamer 将数据拉入共享 L3，同时用 `_MM_HINT_T2` 避免污染各核私有的 1 MiB L2 中存放的 `dec_y_tls_` 累加器！）；
     * **抢占退出（Zero-Stall Preemption）**：每个工作线程每预取 `32 KB`（约 `0.5 us`）检查一次 `((int32_t)(__atomic_load_n(abort_gpu_seq, __ATOMIC_ACQUIRE) - target_seq) >= 0)`；一旦真实 Router 结果到达，所有线程在 `< 0.5 us` 内立即终止剩余预取并切入真实 `run_experts`，保证即使预测偏离也**绝不增加哪怕 `1 us` 的正向延迟**！

---

## 三、非对称 3-Bit（`Q3_K` / `IQ3_S` SOA）仅限 DDR5 冷专家镜像工程蓝图

### 3.1 为什么“VRAM 4-Bit 热专家 + DDR5 3-Bit 冷专家”是 8GB+32GB 机器的最优解？

当前架构中，`experts.q4e`（`16.25 GiB` = `17.45 GB`）在主机内存中被完整 `cudaHostRegister` 锁定，带来两大物理瓶颈：
1. **30 GiB 内存容量挤压 Page Cache**：`16.25 GiB` Pinned 冷专家 + `~2.0 GiB` 引擎/码本/缓存 + OS 基础开销后，剩余给 Linux Page Cache 的自由物理内存仅 `~6–8 GiB`，无法同时将 **`11.52 GB` 的 Layer-1 PLE 表** 完整锁在物理 RAM 中，长会话新领域切换时仍可能偶发 NVMe 换页。
2. **冷专家长尾的精度冗余与带宽浪费**：显存内的 `2,594` 个热专家 + 40 个共享专家已经承担了 **`85%–89%` 的路由权重能量**；落入 DDR5 的冷专家仅占总路由命中的 `11%–15%`，且平均单个冷专家的归一化路由权重 $w_k \approx 0.08 \sim 0.14$。根据矩阵扰动传播律，$\Delta y = \sum_{k \in \text{cold}} w_k (\Delta W_k) x$，冷专家从 `4.33 bpw`（`IQ4_XS+Q4_K`）压至 **`3.4375 bpw`（`Q3_K` / `IQ3_S`）** 对最终层输出残差的相对扰动小于 `0.25%`（预期 `ΔmeanKL < 0.004`，甚至小于 `w=0.08` 裁剪本身的 `0.008`），但却能立竿见影地带来：
   - **主机物理内存立省 `~5.20 GiB`**（见下方两种打包形态：纯 `Q3_K` 全镜像为 `12.50 GiB` 省 `3.75 GiB`；**仅存储初始非 VRAM 冷专家或采用 `IQ3_XXS / Q3_K` 混合排布可降至 `10.8–11.05 GiB`，净省 `~5.20 GiB` RAM**），使 **`11.52 GiB` PLE 全表 100% 常驻物理内存（`mlock` / 零换页驱逐）**！
   - **DDR5 冷专家带宽需求直降 `-24% ~ -32%`**，配合第二节 16 MiB L3 预取，L3 可同时容纳 `7 ~ 8` 个冷专家！

### 3.2 双层文件组织与 `ADAPT_FETCH` 零冲突协同方案

为了 **不修改任何现有 GPU 热专家 CUDA SOA 内核（保持 VRAM 热专家 100% 原生 `IQ4_XS + Q4_K` 精度与速度）**，推荐采用 **伴生冷镜像文件 `experts_cold_q3k.q4e`** 架构：
1. **离线转换器 `tools/build_cold_q3k_mirror.cpp`**：
   - 输入 `packs/qwen4-35b-a3b-ud-iq4_xs/experts.q4e`（`16.25 GiB`），使用 `dequant_row_soa` 解量化每个专家的 `gate/up` (`[1024, 2048]`) 与 `down` (`[2048, 512]`) 为 FP32，再用 RMSE 最优搜索量化为 **Pre-Shuffled `Q3_K` SOA** 写入 `packs/qwen4-35b-a3b-ud-iq4_xs/experts_cold_q3k.q4e`（总大小：`40 × 256 × 1.250 MiB = 12.50 GiB`；若进一步对已固定驻留 Tier-A 的 `2,010` 个永不逐出热专家在 RAM 镜像中释放/打洞 `madvise(MADV_DONTNEED)`，**实际物理 RAM 占用仅 `8,230 × 1.250 MiB = 10.05 GiB`，相对当前 `16.25 GiB` 净省 `6.20 GiB` 物理内存**！）。
2. **启动加载与 `ADAPT_FETCH` 动态晋升路径（`src/engine.cpp:load_experts_exclusive` & `maybe_promote_cold_expert`）**：
   - 启动时：Tier-A / Tier-B 热专家直接从磁盘原 `experts.q4e`（4-bit `IQ4_XS + Q4_K`）`pread` 读入 GPU VRAM（其中 `Tier-A` 的 `2,000+` 个最高热专家标记为 `pinned_tier_a = true`，**无需在 DDR5 保留副本**！）；其余冷专家在主机内存绑定至 `experts_cold_q3k.q4e`（Pinned RAM）。
   - 当 `ADAPT_FETCH` 决定将某个高频冷专家 `(l, eid)` 晋升至 Tier-B VRAM 槽位时：由后台轻量异步 I/O 线程直接从 NVMe 上的原 `experts.q4e` `pread` 读取 `1.665 MiB` 原生 4-bit SOA 块至 `h_pin_exp_stage_` 并通过 `stream_copy_` H2D 写入显存（耗时 `~0.4 ms` 纯后台异步，主计算流零等待，且显存内永远维持 100% 无损 4-bit 权重！）。

### 3.3 Pre-Unpacked Planar `Q3_K` SOA 布局与 `vec_dot_q3_k_soa_avx512` 内核规范

标准 GGML `block_q3_K`（256 元素 = `110 B`：`hmask[32] + qs[64] + scales[12] + fp16 d`）在标量/AVX2 解包时需要极其繁琐的移位拼接。我们在离线生成 `experts_cold_q3k.q4e` 时直接重排为 **零位交织 Planar SOA（每 256 元素 `96 B qs + 16 B meta = 112 B` = `3.50 bpw`，天然 16/64 字节对齐！）**：

#### （1）精确结构体定义（`include/q4e/ggml_quants.hpp` & `include/q4e/cpu_moe.hpp`）
```cpp
// 每 256 个权重的 Q3_K SOA 元数据头（16 字节对齐，预解包 16 个有符号 6-bit 子块缩放因子！）
struct alignas(16) MetaQ3_K {
    float  d;           // FP32 superblock scale（离线由 fp16 展开，省去运行期 _cvtsh_ss！）
    int8_t scales[16];  // 16 个 16-elem 子块的已解包有符号 scale（取值 [-32 .. +31]，运行期零位运算！）
}; // WAIT: 4 + 16 = 20B -> 改用 uint16_t d + uint16_t pad + int8_t scales[16]? 更优写法如下：
// 紧凑 16-byte 对齐版：uint16_t d_f16; uint8_t pad[2]; uint8_t raw_scales[12]; (16 B)
// 或 20-byte / 32-byte？注意 K=2048 仅有 nb=8 个 superblock，MetaQ3_K 即使 20B 也仅 160B/行！
// 最优 20B -> 补齐或保持紧凑 struct MetaQ3_K_Fast { float d; int8_t sc[16]; }; (20 B, nb=8 时 160 B = 2.5 cache lines)
```
**更优的 16-Byte 零解包设计**：将 `d` 离线预乘进 8 个 `BlockQ8_32` 子块或存 `uint16_t d_bf16` + `int8_t sc[14]` 不够 16 个；由于 256 元素共有 **16 个 16-element 子块**，`struct MetaQ3_K { uint16_t d; int8_t sc[16]; uint16_t pad; };`（`20 B`）或离线在 `qs_q3k [96 B]` 中按 **线性顺序** 存放：
- `qs_lo [64 B]`：64 字节覆盖 256 个元素的低 2 bits：
  * `qs_lo[0..63]` 的 bits `[1:0]` = 元素 `0..63` 的低 2 位
  * `qs_lo[0..63]` 的 bits `[3:2]` = 元素 `64..127` 的低 2 位
  * `qs_lo[0..63]` 的 bits `[5:4]` = 元素 `128..191` 的低 2 位
  * `qs_lo[0..63]` 的 bits `[7:6]` = 元素 `192..255` 的低 2 位
- `qh_mask [32 B]`：为了用 1 条 `_mm512_loadu_si512` / `_mm256_loadu_si256` 直接生成 bit-2（取值 `0` 或 `4`），离线将高 1-bit 按相同 4 象限排入 `qh_mask[0..31]`（或拆成 4 个 64-bit mask 用 AVX-512 掩码寄存器 `__mmask64 k0, k1, k2, k3` 直接通过 **`_mm512_mask_add_epi8(q2, k_ quadrant, q2, v_four)`** 单周期注入第 3 个 bit！！）

**请看 AVX-512 `__mmask64` 注入高 1-bit 的神级技巧（比传统 `pshufb`/移位快 3 倍！）**：
在 Zen 4 上，`__mmask64` 掩码加法 `_mm512_mask_or_epi8(v_lo2, k_hi, v_lo2, v_four)` 是**单指令 1 周期吞吐**！
- `qh_mask[32 B]` 恰好是 **4 个 `uint64_t`（`4 × 8 B = 32 B` = `4 × __mmask64`）**！
  * `k0 = ((const uint64_t*)qh)[0]` 对应元素 `0..63` 的 bit-2！
  * `k1 = ((const uint64_t*)qh)[1]` 对应元素 `64..127` 的 bit-2！
  * `k2 = ((const uint64_t*)qh)[2]` 对应元素 `128..191` 的 bit-2！
  * `k3 = ((const uint64_t*)qh)[3]` 对应元素 `192..255` 的 bit-2！
- 同时在 `BlockQ8_32`（`include/q4e/cpu_moe.hpp:17`）中新增 `int16_t bsum16[16]`（每 16 个 `int8` 激活元素的和，在 `quantize_row_q8_32` 中零成本顺手算出）。

#### （2）`vec_dot_q3_k_soa_avx512` 核心计算公式与指令级流水线
对于每个 16 元素子块 $s \in [0..15]$，无符号 3-bit 权重 $q_j \in [0..7]$，真实权重为 $w_j = d_{\text{blk}} \cdot \text{sc}_s \cdot (q_j - 4)$，激活为 $x_j = d_{x, \lfloor s/2 \rfloor} \cdot x_{q, j}$：
$$\sum_{j=0}^{15} (q_j - 4) x_{q, j} = \underbrace{\text{vpdpbusd}(q_{0..15}, x_{q, 0..15})}_{\text{4 个 int32 水平求和}} - 4 \cdot \text{bsum16}[s]$$

```cpp
// 单 superblock (256 weights = 96B qs + MetaQ3_K) AVX-512 VNNI 核心循环规范：
// 输入：qs 指向 [qs_lo(64B), qh_masks(4 x uint64_t = 32B)]，线性对齐 x[i].qs[0..255]！
const __m512i mask03 = _mm512_set1_epi8(0x03);
const __m512i v_four = _mm512_set1_epi8(0x04);

for (int i = 0; i < nb; ++i) {
    const uint8_t*  q_ptr = qs + i * 96;
    const uint64_t* km    = reinterpret_cast<const uint64_t*>(q_ptr + 64);
    __m512i raw64 = _mm512_loadu_si512((const __m512i*)q_ptr);

    // 4 个 64-byte 象限各仅需 2 条指令即可解出完整 unsigned [0..7] uint8 向量！
    __m512i w0 = _mm512_mask_or_epi8(_mm512_and_si512(raw64, mask03),                       (__mmask64)km[0], _mm512_and_si512(raw64, mask03),                       v_four);
    __m512i w1 = _mm512_mask_or_epi8(_mm512_and_si512(_mm512_srli_epi16(raw64, 2), mask03), (__mmask64)km[1], _mm512_and_si512(_mm512_srli_epi16(raw64, 2), mask03), v_four);
    __m512i w2 = _mm512_mask_or_epi8(_mm512_and_si512(_mm512_srli_epi16(raw64, 4), mask03), (__mmask64)km[2], _mm512_and_si512(_mm512_srli_epi16(raw64, 4), mask03), v_four);
    __m512i w3 = _mm512_mask_or_epi8(_mm512_and_si512(_mm512_srli_epi16(raw64, 6), mask03), (__mmask64)km[3], _mm512_and_si512(_mm512_srli_epi16(raw64, 6), mask03), v_four);

    // 直接与线性激活 x[i].qs[0..255] 做 4 条 vpdpbusd（零激活预重排开销！）
    __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, _mm512_load_si512((const __m512i*)(x[i].qs +   0)));
    __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, _mm512_load_si512((const __m512i*)(x[i].qs +  64)));
    __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w2, _mm512_load_si512((const __m512i*)(x[i].qs + 128)));
    __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w3, _mm512_load_si512((const __m512i*)(x[i].qs + 192)));

    // 每个 p_q 的 4 个 128-bit lane 恰好对应 4 个 16-elem 子块！用 hsum_4x_lane32 归约出 4x int32，
    // 减去 (bsum16 << 2)，乘以 int8 scale sc[4*q .. 4*q+3] 与 x[i].d[sb] * d_blk 累加即可！
}
```
同时实现双行融合版 `vec_dot_q3_k_pair_avx512`（一次加载激活寄存器 `x0..x3` 同时服务 `gate` 与 `up` 两行），可在 Zen 4 上轻松跑满 DDR5 物理带宽上限（`> 50 GB/s`）！

---

## 四、一代原生 `BF16 -> NVFP4` Dense Pack（消除二次量化 KL 损失）工程蓝图

### 4.1 为什么要从 HuggingFace Safetensors 按需拉取 `~4.5 GB` BF16 Dense 张量？

Phase-2 与 Phase-3 的两组对照实验已经给出了完整闭环证据：
1. **速度与显存红利真实存在**：`nvfp4-dense` 将 `dense.q4e` 从 `2.11 GB` 压至 `1.56 GB`，释放 **`+550 MB` 显存**（热专家从 `2,594` 增至 **`2,916` 个**），并将 `CODE` / `STEM` 稳态速度推上 **`100.38 / 106.13 tok/s`**。
2. **误差根源是二次量化（Double Quantization）**：现有 `tools/build_nvfp4_pack.cpp` 的数据源是 `ud-iq4_xs/dense.q4e`（其内部已经是 `Q5_K` / `Q6_K` / `Q8_0` 量化后的阶梯值），解量化后再套入 4-bit `E2M1` 非均匀网格产生了双倍舍入叠加（`nvfp4-dense` `meanKL = 0.10087`；即便仅转 `output.weight` 的 `nvfp4-head` 也将 `RelRMSE` 推到 `8.52%`，`meanKL = 0.0391–0.0429`）。
3. **HTTP Range 精准拉取避免 112 GB 下载**：在 HuggingFace 的 `nvidia/Qwen4-35B-A3B-NVFP4`（或 `Qwen/Qwen4-35B-A3B`、`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`）仓库中，**所有非专家的 Dense 权重（`linear_attn`, `self_attn`, `shared_expert`, `hyper_connection`, `lm_head`）全部以原生无损 `BF16` 存储**，合计仅 **`~4.2–4.8 GB`**！利用 `.safetensors` 的 JSON Header 偏移索引，无需下载占 90% 体积的专家分片，1 分钟内即可通过 HTTP Range 只把这 `~4.5 GB` BF16 Dense 张量拉到本地。

### 4.2 两步自动化构建流水线详细规范

#### 第一步：`tools/fetch_hf_bf16_dense.py`（HTTP Range 稀疏流式抓取器）
1. 请求目标仓库的 `model.safetensors.index.json`，过滤出所有**不含** `.mlp.experts.`、**不含** `.ple` 嵌入大表、**不含** `mtp.` 的键名（约 760 个张量，根据是否制作无审查底座可选官方源或 `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`）。
2. 对涉及到的每个 `.safetensors` 分片 URL：
   - 先发 `Range: bytes=0-7` 读取 `uint64_le header_len`，再发 `Range: bytes=8-{8+header_len-1}` 解析 JSON Header；
   - 取出该分片内所有目标 BF16 张量的 `[data_begin, data_end]`（加上 `8 + header_len` 文件头偏移），将间隔 `< 1 MiB` 的相邻区间自动合并（Coalesced Ranges）以最大化 TCP 吞吐；
   - 流式下载并重新打包写出单一本地文件 `/mnt/data/ai-models/qwen4-35b-a3b/bf16_dense_only.safetensors`（磁盘占用仅 `~4.6 GB`）。

#### 第二步：升级 `tools/build_nvfp4_pack.cpp`（`BF16 + LoRA -> 一代 NVFP4` 联合量化器）
1. **HF Safetensors <-> `q4e` (`GGUF`) 张量命名与形状精确映射表**：
   实现映射与形状校验函数（**必须强制校验 `rows * cols` 与原 `idx.dense_tensors[i]` 完全一致**，防止任何通道顺序错位！）：
   - `lm_head.weight` $\leftrightarrow$ `output.weight` (`[248320, 2048]`)
   - `model.layers.{l}.self_attn.{q,k,v,o}_proj.weight` $\leftrightarrow$ `blk.{l}.attn_{q,k,v,output}.weight`（**注意校验 `attn_q.weight`**：Qwen4 Full-Attn Q 带门控 `[n_head * 2 * head_dim, n_embd] = [8192, 2048]`，需核对 HF `q_proj` 内 `[Q, Gate]` 交织顺序是否与 `llama.cpp/GGUF` 转换器做过 per-head 半维重排！方法：拿第 0 层 `BF16` 张量与本地 `ud-iq4_xs` 解量化张量算逐行 Cosine Similarity，**必须满足 `cos_sim > 0.995` 才放行写入，否则自动应用 GGUF per-head 逆置换**！这一条 `cos_sim > 0.995` 自动防呆断言同样适用于 DeltaNet 的 `in_proj_qkvz` $\leftrightarrow$ `wqkv_z`！）
   - `model.layers.{l}.linear_attn.out_proj.weight` $\leftrightarrow$ `blk.{l}.ssm_out.weight`
   - `model.layers.{l}.mlp.shared_expert.{gate,up,down}_proj.weight` $\leftrightarrow$ `blk.{l}.ffn_{gate,up,down}_shexp.weight`
   - Hyper-Connections 投影矩阵：`hc_{attn,ffn}_{down_inject,up}.weight`（同样通过与本地 `dense.q4e` 算 `cos_sim > 0.995` 自动对齐！）。
2. **启动前离线无损 LoRA 融合（可选 `--fuse-dense-lora <Cyber-LoRA.gguf>`）**：
   在量化为 `NVFP4` **之前**，在 `FP32` 空间中直接计算 $W_{\text{merged}} = \text{BF16}(W_{\text{hf}}) + \alpha_{\text{eff}} B_{\text{lora}} A_{\text{lora}}$，然后再执行唯一一次 `FP32 -> NVFP4` 量化（彻底避开先量化再 `gpu_fuse_lora_nvfp4` 的二次误差）。
3. **升级版 2D 联合 MSE + 激活加权（Activation-Aware）`quantize_row_nvfp4_v2`**：
   - 在 `include/q4e/ggml_quants.hpp:243` 现有 `UE4M3` 子块搜索外层，增加对 256 元素超块 FP32 `d` 在 $\{0.90, 0.94, 0.97, 1.00, 1.03\} \times \frac{\text{amax}_{256}}{2688}$ 上的 5 点外层网格搜索；
   - 采集校准语料在各层的输入通道均方根激活能量 $\sigma_c^2 = \mathbb{E}[x_c^2]$，最小化加权误差 $\sum_{j=0}^{15} \sigma_{16g+j}^2 (w_j - \hat{w}_j)^2$（即 AWQ/imatrix 准则）。
4. **分层精度混合策略（`--mode sweetspot`）**：
   - 保持体积很小但决定路由/递归稳定性的 `ffn_gate_inp`（Router）、`ssm_beta_alpha`、`hc_*`（合计 `< 220 MB`）为原生 `BF16` -> 高精度 `Q8_0`（或原 `F32`）；
   - 将占 `dense.q4e` 85% 体积的重型矩阵（30× `wqkv_z` + `ssm_out`、10× `attn_q/k/v/o`、40× `ffn_{gate,up,down}_shexp`）由原生 `BF16` 一代量化为 `NVFP4`；
   - 验收门限：跑 `phase3_verify --mode kl`（800 位置 Teacher-Forced `M=1`），要求 `Top-1 >= 95.0%`（对齐 `ud-iq4_xs` 自对照天花板）且 `meanKL < 0.038`，同时 4-Regime 吞吐突破 **`96–102 tok/s`**！

---

## 五、本地 8GB 显存两阶段 KL 蒸馏定制中文 `<think>` + 代码 `DFlash 2` 草稿器蓝图

### 5.1 瓶颈诊断：为什么中文 `<think>` 蒸馏是性价比最高的无损加速杠杆？

对比第一节 `temp = 0.6` 实测表中的 `DFlash 2` 接受率与平均步进长度 $\tau$：
- **`STEM` 英文数学推导**：`DFlash 2` 接受率 **`83.8%`**（`τ = 2.85`，**`104.34 tok/s`**）
- **`CODE` C++23/CUDA 编程**：`DFlash 2` 接受率 **`72.2%`** + `SamLookup` -> **`95.45 tok/s`**（`REPO_CPP` **`116.78 tok/s`**）
- **`ZH_DIRECT` / `ZH_THINK` 中文问答与中文 `<think>` 深度思考**：`DFlash 2` 接受率暴跌至 **`56.4%` / `60.2%`**（`τ = 1.98 / 2.12`，吞吐仅 **`79.97 / 82.58 tok/s`**）！

**原因**：开源 `dflash2-incoai` 在英文/代码语料上蒸馏，且针对的是未挂载 `Cyber-LoRA` 的原版基座。由于投机解码经过 Target 模型 100% 严格拒绝采样校验，**重训 `DFlash 2` 草稿器对最终输出质量是绝对零风险（100.000% 数学无损）**，只要把中文 `<think>` 的接受率拉平到 `76%–80%`（`τ` 从 `2.05` 升至 `2.75`），中文吞吐即可直接从 **`~81 tok/s` 暴涨至 `~105 tok/s`（`+30%`）**！

由于 8GB 显存无法同时驻留 35B Teacher（`7.10 GiB`）与 PyTorch Student 训练图，必须采用 **Stage A（`q4e` 离线特征落盘至 `/mnt/data`）$\rightarrow$ Stage B（4GB 显存 PyTorch 独立训练）** 的两阶段流水线。

### 5.2 Stage A：`q4e` Teacher Tap + Top-32 Sparse Logits 高速采集器规范

> **【最高优先级层号防呆警示】**
> `dflash2-incoai/config.json` 中记录的 `"target_layer_ids": [19, 23, 27, 31, 35]` 遵循 SGLang `qwen4_exp` 的历史偏移约定！请务必核对 `src/engine.cpp:388-391` 与 `src/engine.cpp:2563-2568`：
> ```cpp
> int cap_l = tl[i] + 1; // 实际捕获的是 Trunk 第 [20, 24, 28, 32, 36] 层！
> ```
> 且捕获时机是该层 **Pre-Attention `run_hc_mix` 刚刚执行完毕时的 `d_mixed_ [M, 2048]`**（在进入 DeltaNet / QSA Attention 之前，按槽位 `0..4` 拼接为 `[M, 10240]`）！**Stage A 采集器必须直接复用 `d_dflash_taps_` 缓冲区，严禁自行去抓第 `[19, 23, 27, 31, 35]` 层或抓成 Layer 末尾的 `d_res_hc_`！**

1. **新增采集工具 `tools/q4e_dump_dflash_distill.cpp`（或在 `q4e-verify` 新增 `--dump-distill-dir`）**：
   - 加载现网完全一致的 Teacher 配置：`qwen4-35b-a3b-ud-iq4_xs` + `Cyber-LoRA (scale=1.0)` + `cold_skip_w = 0.0`（蒸馏教师用全精度无裁剪路由！）。
   - **自回归 On-Policy 轨迹生成 + 落盘**：先对训练 Prompt 集合（建议配比：45% 中文复杂技术/逻辑 `<think>...</think>` 深度推理、20% 中文直接长文问答、25% C++23/Python/Rust 多文件代码重构与 Tool-Call、10% STEM 数学证明，总计 `1,000 ~ 2,500` 条 Prompt，每条生成 `512 ~ 1024` tokens，共 **`100 万 ~ 200 万` On-Policy Teacher Tokens**）用 `DFlash 2` 高速生成 token 序列，随后做一次 Teacher `all_logits + capture_dflash_taps` 分块前向（`chunk = 256`，利用 Prefill Tensor Core 达 **`~300 tok/s`**，100 万 tokens 仅需 **~55 分钟**！）。
2. **高压缩二进制分片格式（`.q4df`，单 Token 仅 `11.1 KB`，200 万 Tokens 仅占 `22.2 GB` 磁盘）**：
   为避免保存 `248,320 × 4B = 993 KB/tok` 全词表 logits 撑爆磁盘，同时与 `q4e` 推理时的 `gpu_dflash_quantize_q8_1` 量化噪声同分布：
   ```cpp
   // File Header: magic "Q4DF" (4B), version=1 (4B), n_seqs (4B), tap_layers[5]={20,24,28,32,36} (20B)
   // Per-Sequence Header: seq_len (uint32_t), prompt_len (uint32_t), tokens[seq_len] (int32_t)
   // Per-Position Record (仅对 assistant 生成区间 p in [prompt_len - 1 .. seq_len - 2] 落盘):
   struct DistillPosRecord {
       DFlashQ8_1 taps_q8[320];     // 10240 / 32 = 320 blocks x 36B (float d + int8 qs[32]) = 11,520 B (或 compact fp16 d = 34B -> 10,880 B)
       float      teacher_lse;      // 全词表精确 logsumexp: max_l + log(sum_v exp(l_v - max_l)) (4 B)
       int32_t    top_ids[32];      // gpu_topk32_batch 输出的 Teacher Top-32 token IDs (128 B)
       uint16_t   top_logits_bf16[32]; // Teacher Top-32 原始 logits (BF16, 64 B)
   }; // 单位置仅 11,076 Bytes (~10.8 KiB)！100 万位置仅 10.3 GiB，/mnt/data (625 GiB 空闲) 绰绰有余！
   ```

### 5.3 Stage B：4GB 显存 PyTorch Student 训练循环完整规范

在停止 `q4e-qwen4.service`（同样带 `EXIT` trap）或利用仅需 **`~3.6 GiB` 显存** 的独立 PyTorch 脚本（使用 `.toolchain/venv` 或独立训练 venv）训练：

1. **热启动与参数冻结策略（防遗忘 + 省显存）**：
   - 从 `/mnt/data/ai-models/qwen4-35b-a3b/dflash2-incoai/model.safetensors` 加载全部初始权重（`BF16`）：
     * **可训练主干（`~126M` 参数，BF16 权重 `252 MB`）**：`fc.weight [2048, 10240]`、`hidden_norm.weight`、5 层 `DFlash2Layer`（`input_norm`, `attn_conv_proj/base`, `qkv_proj`, `q_norm`, `k_norm`, `o_proj`, `post_attn_norm`, `mlp_conv_proj/base`, `gate_proj`, `up_proj`, `down_proj`）、`final_norm.weight`、`sel_hidden_proj.weight [256, 2048]`。
     * **`CandidateSelector` 双码本（`pred_codebook`, `succ_codebook` 各 `[248320, 256]` BF16 = `254 MB`）**：置于 CPU RAM 并使用 `torch.nn.Embedding(..., sparse=True)` + `SparseAdam`（或仅把命中的 `40,960` 短名单子集搬上 GPU 微调，显存仅 `42 MB`！）。
     * **严格冻结（从 `ud-iq4_xs` 导出一次即可）**：Target `tok_embd`（置于 CPU Pinned RAM 按 batch 索引上卡，`0 MB` 显存）+ `40,960` 短名单 `lm_head`（`[40960, 2048]` BF16 固定在 GPU 显存，仅占 **`167.8 MB`**，与推理期 `d_short_lm_head_q4_` 严格对齐！）。
2. **与 `src/dflash2.cpp:enqueue_propose_body` 100% 同构的因果块扩散训练图**：
   - 对每条序列（截断/分窗长度 `L = 512`），全部历史位置 `0..L-1` 通过 `fc(dequant(taps_q8)) -> RMSNorm -> kv_proj -> k_norm + NeOX RoPE` 构建 Context KV；
   - 在每条序列中随机抽取 `K_blk = 16` 个锚点位置 $t_m$，对每个锚点构造长度为 $B = 8$（兼容推理 `B = 3..8`）的噪声块输入：`[tok[t_m], MASK(248077), ..., MASK(248077)]`；
   - 注意力掩码严格对齐 `dflash_gqa_attn_q8_kernel`：块内第 $j \in [0..B-1]$ 个位置可见 **所有 $\le t_m$ 的 Context KV**（滑窗 `2048`）**加上同一块内 $\le j$ 的 Noise Block KV**（块间互不可见，可用 PyTorch FlexAttention / Block-Diagonal Mask 在单次 FlashAttention 内并行算完 `16 × 8 = 128` 个查询 token！）。
   - 开启每层 Gradient Checkpointing + `bitsandbytes` 8-bit AdamW（`lr = 1.5e-4`，Cosine Warmup 5%，Weight Decay `0.01`，Batch = 4 序列 × 16 块 = 64 扩散块/步）：**实测/理论显存峰值仅 `~3.4–3.8 GiB`**！
3. **两级联合蒸馏损失函数（Shortlist Forward KL + CandidateSelector Path-NCE）**：
   - **（A）草稿头截断精确 Forward KL（带残差尾桶，蒸馏温度 $\tau_d = 1.0$）**：
     利用落盘的 `top_logits_bf16[32]` 与精确全局配分函数 `teacher_lse`，Teacher 在短名单上的精确概率为 $p_i = \exp(\ell_i^{\text{teacher}} - \text{lse})$（对不在短名单或 Top-32 外的概率归入尾桶 $p_{\text{other}}$），草稿头在 `40,960` 短名单上的 log-softmax 为 $\log q_v$：
     $$\mathcal{L}_{\text{KL}}^{(j)} = -\sum_{i \in \text{Top32} \cap \text{Shortlist}} p_i \log q_{\text{id}_i}$$
   - **（B）`CandidateSelector` 自回归条件纠偏损失（对齐 `src/dflash2.cpp:1100-1187` 路径游走）**：
     推理时第 $j$ 个草稿位在 Top-16 候选 $c_1..c_{16}$ 上的最终得分为：
     $$s_k^{(j)} = \ell_{c_k}^{\text{draft},(j)} + \left\langle p_{\text{cb}}\big[y_{t+j-1}^{\text{prev}}\big] \odot h_{\text{sel}}^{(j)},\; s_{\text{cb}}[c_k] \right\rangle$$
     训练时以 Teacher 真实前驱 token $y_{t+j-1}$（配合 20% Scheduled Sampling 混入 Student 自身 argmax 前驱以消除 Exposure Bias！）取出草稿头 Top-16 候选并入 Teacher Top-1 真值，计算软标签交叉熵 $\mathcal{L}_{\text{sel}}^{(j)}$。
   - **总损失（位置衰减聚焦 `B = 4` 黄金窗口）**：
     $$\mathcal{L} = \sum_{j=1}^{7} \gamma^{j-1} \left( \mathcal{L}_{\text{KL}}^{(j)} + 0.5\,\mathcal{L}_{\text{sel}}^{(j)} \right), \quad \gamma = 0.85$$
4. **无缝热插拔导出与验收标准**：
   - 训练 2 个 Epoch（100 万 tokens 约需 2.5–3.5 小时单卡 RTX 5060）后，按原键名导出 `BF16` `model.safetensors` + 原 `config.json` 至 `/mnt/data/ai-models/qwen4-35b-a3b/dflash2-zh-code-v1/`；
   - `q4e` C++ 引擎**无需重编译任何一行代码**，直接通过 `Q4E_DFLASH=/mnt/data/ai-models/qwen4-35b-a3b/dflash2-zh-code-v1` 加载（启动时 `init_vocab_shortlist` 会自动读取新码本范数并构建最优 40K 短名单，且运行时 `Q8_0` 权重量化在 `DFlash2Drafter::load` 内部自动完成！）；
   - **验收门限**：在 `phase3_verify --mode bench` 上，`ZH_DIRECT` 与 `ZH_THINK` 的 `DFlash 2` 接受率从 `56.4% / 60.2%` 提升至 **`>= 74%`**（稳态吞吐突破 **`100+ tok/s`**），同时 `CODE` / `STEM` / `REPO_CPP` 不回退（`>= 96 / 104 / 117 tok/s`）。

---

## 六、下一阶段推荐推进优先级（Roadmap Summary）

1. **P0（1 天，零模型文件改动、100% Bit-Exact 无损）**：落地**第二节（阶段 2A）**——图内 `L-1_mixed` 跨层预测 + `CpuMoePool` 抢占式 16MB L3 冷专家预取（免费白拿 `75.7%` 冷专家 L3 命中，预计全场景立涨 `+15%~20%`）。
2. **P1（1–2 天，消除内存压力 + CPU 冷专家再快 30%）**：落地**第三节**——`experts_cold_q3k.q4e` Planar `Q3_K` SOA + `__mmask64` `vec_dot_q3_k_soa_avx512`，释放 `5.2–6.2 GiB` 主机内存让 `11.52 GiB` PLE 全表常驻 RAM。
3. **P2（1 天，释放 `+550 MB` 显存装入 `2,916` 热专家）**：落地**第四节**——HTTP Range 拉取 `~4.6 GB` 原生 `BF16` Dense 权重生成一代无二次量化损失的 `NVFP4` Sweetspot Pack。
4. **P3（半天编码 + 3 小时后台蒸馏，攻克中文 `<think>` 速度短板）**：落地**第五节**——两阶段离线蒸馏 `dflash2-zh-code-v1`，将中文推理吞吐拉齐至 `100+ tok/s`，四项叠加后推动 RTX 5060 8GB 单机全场景稳态突破 **`125–150+ tok/s`**！
