# P0 实测结论：跨层冷专家 L3 预取（2026-12-12）

## 落地内容（默认关闭，`Q4E_XLAYER_PF=1` 开启）

| 组件 | 位置 | 说明 |
|---|---|---|
| `MoeMailboxSlot` 扩展 | `include/q4e/cuda_kernels.cuh` | `prefetch_seq / n_prefetch_cold / prefetch_eids[5]`（独立 cache line） |
| 跨层 hint 内核 | `src/cuda_kernels.cu` | 图内精确 Top-16（O(n) rank）+ top-16 重归一化权重 `>=0.05` + 热专家过滤，`st.release.sys` 发布 |
| 预测源 | `src/engine.cpp`（`Q4E_XLAYER_PF_SRC`） | `mixed`（默认，层 l 的 router 矩阵 × 层 l-1 的 `d_mixed_`）；`prev`（复用 l-1 真实 logits，实测无效，recall≈1%） |
| 抢占式 L3 预取 | `include/q4e/cpu_moe.hpp`, `src/cpu_moe_avx512.cpp` | phase 7，7 个 worker 分片，16KB abort 粒度；`Q4E_XLAYER_PF_MODE=hint|touch` |
| 调度接线 | `src/engine.cpp` `proc_layer` | 在 `gpu_seq` 自旋窗口内派发，GPU 真值到达后 `finish_l3_prefetch()` |
| 可调参数 | 环境变量 | `Q4E_XLAYER_PF_N`（0..5）、`Q4E_XLAYER_PF_MODE`；`Q4E_PROFILE=1` 输出 `[pf]` |

## 正确性

- 预取与 hint 只**读取**模型状态，写独立缓冲区 `d_xlayer_logits_` 与 note mailbox 新字段，不改变任何算术路径；`Q4E_XLAYER_PF` 未设置时代码路径与 Phase-3 完全一致。
- 修复了一个真实段错误：CPU 分片预取曾用“全局偏移”索引单个 blob，第 2 个及之后 blob 越界读未映射页。已改为 blob 相对偏移。

## 预测质量（复测原 `[xlayer-probe]`，zh_think+code 单步 800 位置）

- 蓝图 (a) `L-1_mixed` 冷专家 recall@8/12/16 = **49.2% / 61.3% / 68.9%**（与交接文档 56.3/68.9/75.7 同量级，略低）
- 实现侧（top-5 冷专家 + weight 0.05 过滤）：`hitPred` 25–50%，`recall` 41–67%
- `prev` 预测源冷专家 recall ≈ **1%**，不可用

## 吞吐实测（贪心 + `--no-dynamic-hot`，5 场景，AR M=1）

| 场景 | P0 off | P0 mixed | Δ |
|---|---|---|---|
| code | 64.24 | 61.61 | -4.1% |
| stem | 59.85 | 58.89 | -1.6% |
| zh_direct | 66.86 | 65.39 | -2.2% |
| zh_think | 62.24 | 63.19 | +1.5% |
| repo_cpp | 61.05 | 63.99 | +4.8% |
| **均值** | **62.85** | **62.61** | **-0.4%** |

单 prompt 受控扫描（AR，`Q4E_PROFILE=1` 的 15 个 20 步窗口均值）：

| 配置 | tot | wait_gpu | cpu_moe |
|---|---|---|---|
| off | 15.1–16.0 ms | 9.5 ms | 4.9 ms |
| hint-only (`N=0`) | 15.95 ms | 9.53 ms | 4.88 ms |
| `N=2`（hint 模式） | 15.84 ms | 9.57 ms | 4.93 ms |
| `N=5`（hint 模式） | 16.35 ms | 9.54 ms | 5.27 ms |
| `N=5`（`touch` 模式） | 15.62 ms | 10.04 ms | **4.21 ms** |

- `touch` 模式确实降低冷专家 CPU 时间（`cpu_moe` -14%），单专家约 51µs → 39µs。
- 但整步时间几乎不变：**`wait_gpu ≈ 9.5–10 ms` 主导，`cpu_moe ≈ 4–5 ms` 本来就藏在 GPU 窗口之下**，CPU 不是关键路径。
- DFlash 投机路径的端到端 A/B 噪声 ±30%（跨进程初始热专家/浮点归约顺序导致 token 序列分叉），无法用于小效应判定。

## 结论

P0 机制（跨层预测 + 抢占式 L3 预取）**功能正确、无正确性风险**，但在当前配置下**端到端收益 ≈ 0 ~ -0.4%**，远低于交接文档预估的 +15%~+20%。原因是该预估假设冷专家计算是每步关键路径；实测中 8GB 显卡上的 40 层 Trunk（~15 ms）才是瓶颈，CPU 冷专家（~4–5 ms）大部分已被掩盖。

**建议**：P0 代码保留但默认关闭；下一阶段优先做能直接缩短 GPU 关键路径的 **P2（原生 BF16→NVFP4 Dense/Head，释放 ~550 MB 显存 + lm_head 快 27%）**，或 P1（纯内存收益）。若仍想榨取 P0，可继续做：Q8_0 router 影子副本（省 ~0.2 ms/步）、`touch` 设为默认、仅在冷专家数超阈值时预取。
