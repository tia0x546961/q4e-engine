# P1 + P2 实测结论（2026-12-12）

> 原 Claude Code 会话在 P1 量化器调优中途因 API 402 中断；本文件为收尾记录。

## 落地内容

| 项 | 位置 | 状态 |
|---|---|---|
| P1 Planar Q3_K 冷专家镜像（CPU 冷专家 3-bit，省 ~5.6–6.0 GiB DDR5） | `tools/build_cold_q3k_mirror.cpp`、`include/q4e/ggml_quants.hpp`、`src/cpu_moe_avx512.cpp`、`src/engine.cpp` | **默认关闭**，`--cold-q3k` 开启（`Q4E_NO_COLD_Q3K=1` 强制关闭） |
| P2 原生 BF16 → NVFP4 Dense（Sweetspot：Q6_K head / Sweetspot-Head：NVFP4 head） | `tools/fetch_hf_bf16_dense.py`、`tools/build_nvfp4_pack.cpp`、`src/packer.cpp` | 打包成功，**未切为生产包** |
| BF16 源权重 | `/mnt/data/ai-models/qwen4-35b-a3b/bf16_dense_only.safetensors`（4.4 GB） | 已下载 |
| 生成的包 | `packs/qwen4-35b-a3b-nvfp4-sweetspot{,-head}`，`experts_cold_q3k.q4e`（14.6 GB，三个包硬链接共用） | 保留在磁盘 |

## 800 位置 Teacher-Forced KL 质量门（参考 = ud-iq4_xs 4-bit 冷专家，dynamic-hot，LoRA）

| 配置 | Dense VRAM | Cold RAM | VRAM 热专家槽 | Top-1 | meanKL | maxKL |
|---|---|---|---|---|---|---|
| ud-iq4_xs 自对照（噪声底） | 1.97 GiB | 16.25 GiB | 2831 | 94.00% | **0.0407** | 4.40 |
| P1：ud-iq4_xs + Q3_K 冷 | 1.97 GiB | 10.65 GiB | 2831 | 88.50% | 0.1687 | 4.24 |
| P2：Sweetspot（Q6_K head） | 1.61 GiB | 16.25 GiB | 3058 | 89.50% | 0.1087 | 3.31 |
| P2 + P1 | 1.61 GiB | 10.35 GiB | 3058 | 87.12% | 0.1960 | 7.28 |
| P2：Sweetspot-Head（NVFP4 head） | 1.49 GiB | 16.25 GiB | 3130 | 89.25% | 0.1142 | 4.49 |
| P2-Head + P1 | 1.49 GiB | 10.25 GiB | 3130 | 84.88% | 0.2116 | 8.02 |

## 结论

- **P1 与 P2 全部未通过质量门**（交接目标 meanKL < 0.038；自对照噪声底 0.041）。
  - P2 原生 BF16→NVFP4 并未把 KL 修到 <0.038（预估错误），仍为 0.109–0.114，Top-1 掉约 4.5 个点。HF 权重分析显示 DeltaNet `in_proj_qkv` / `out_proj` 峰度 50–79，16 元素 crest factor 高达 4.0，E2M1 网格对这些离群值吃亏明显；官方 NVFP4 配置也只量化 experts。
  - P1 3-bit 冷专家代价 KL ×4，Top-1 -5.5 点。
- 显存/内存收益是真实的（P2 多 +227~299 热专家槽；P1 省 ~5.6–6 GiB DDR5），但吞吐未在质量门之前测量。
- **生产保持 `ud-iq4_xs` + 4-bit 冷专家不变。** 中断前的会话在构建时把 P1 设为默认开启，且 `ud-iq4_xs` 包里已有镜像文件，导致 10:20 重启后的生产服务实际跑的是 Q3_K 冷专家（KL 0.169）。收尾时已改为默认关闭并重启服务。

## 未完成 / 后续可选

- `quantize_row_q3_k_planar_soa` 已改为全 int8 比例 + 符号翻转网格（离线 RelRMSE 估计 18.3% → ~13.9%），**但磁盘上的 `experts_cold_q3k.q4e` 是用旧量化器生成的，新量化器未经 KL 验证**。如需验证：重跑 `build/build_cold_q3k_mirror`，再用 `--cold-q3k` 跑 KL。预期仍难达到 0.04 级别。
- P2 可行的改进方向：DeltaNet `attn_qkv_gate` / `ssm_out` 保持 Q8_0/Q6_K，只把低峰度投影转 NVFP4（混合精度），再测 KL。
- 若确定放弃：可删除 `experts_cold_q3k.q4e`（14.6 GB）、两个 sweetspot 包（各约 1.6 GB dense，其余为硬链接）和 BF16 源文件（4.4 GB）。
