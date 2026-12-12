#include "q4e/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<std::string> build_calibration_corpus() {
    return {
        // 1. C++23 / CUDA systems coding
        "<|im_start|>system\nYou are an expert systems programmer.<|im_end|>\n"
        "<|im_start|>user\nWrite a lock-free SPSC ring buffer in C++23 with std::atomic_ref and cache-line padding, plus a CUDA kernel that sums a float array using warp shuffles.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nLet's design a clean single-producer single-consumer ring buffer with power-of-two capacity and acquire-release memory ordering.\n</think>\n\n"
        "```cpp\n#include <atomic>\n#include <cstddef>\n#include <new>\n#include <vector>\n\n"
        "template <typename T, size_t Capacity>\nrequires ((Capacity & (Capacity - 1)) == 0)\n"
        "class SpscRingBuffer {\n"
        "    alignas(64) std::atomic<size_t> head_{0};\n"
        "    alignas(64) std::atomic<size_t> tail_{0};\n"
        "    T buf_[Capacity];\n"
        "public:\n"
        "    bool try_push(const T& item) {\n"
        "        size_t h = head_.load(std::memory_order_relaxed);\n"
        "        size_t next = (h + 1) & (Capacity - 1);\n"
        "        if (next == tail_.load(std::memory_order_acquire)) return false;\n"
        "        buf_[h] = item;\n"
        "        head_.store(next, std::memory_order_release);\n"
        "        return true;\n"
        "    }\n"
        "    bool try_pop(T& out) {\n"
        "        size_t t = tail_.load(std::memory_order_relaxed);\n"
        "        if (t == head_.load(std::memory_order_acquire)) return false;\n"
        "        out = buf_[t];\n"
        "        tail_.store((t + 1) & (Capacity - 1), std::memory_order_release);\n"
        "        return true;\n"
        "    }\n};\n```\n<|im_end|>\n",

        // 2. Python / TypeScript agentic tool calling & debugging
        "<|im_start|>system\nYou have access to tools: bash, read_file, edit_file, grep.<|im_end|>\n"
        "<|im_start|>user\nInspect src/server.ts, fix the SSE streaming bug where chunks are buffered instead of flushed, and write a pytest integration test.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nI should first read src/server.ts to inspect the response headers and write calls.\n</think>\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>src/server.ts</parameter>\n<parameter=start_line>1</parameter>\n<parameter=end_line>120</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nexport async function handleChat(req: Request, res: Response) {\n  res.setHeader('Content-Type', 'text/event-stream');\n  for await (const delta of streamModel(req.body)) {\n    res.write(`data: ${JSON.stringify(delta)}\\n\\n`);\n  }\n  res.end();\n}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\nMissing Cache-Control: no-cache, Connection: keep-alive, X-Accel-Buffering: no, and res.flushHeaders().\n</think>\n"
        "<tool_call>\n<function=edit_file>\n<parameter=path>src/server.ts</parameter>\n<parameter=target>res.setHeader('Content-Type', 'text/event-stream');</parameter>\n<parameter=replacement>res.setHeader('Content-Type', 'text/event-stream');\n  res.setHeader('Cache-Control', 'no-cache');\n  res.setHeader('Connection', 'keep-alive');\n  res.flushHeaders();</parameter>\n</function>\n</tool_call><|im_end|>\n",

        // 3. Chinese technical architecture + reasoning
        "<|im_start|>user\n请详细解释 MoE 混合专家模型在 8GB 显存显卡与 32GB 内存异构推理时的瓶颈：为什么 Decode 阶段是显存与 DDR5 带宽受限，而 Prefill 阶段可以通过按专家分组分桶和双缓冲异步 DMA 跑满 GPU 算力？<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n需要从计算访存比（Arithmetic Intensity）、PCIe Gen4 x8 带宽、DDR5 内存带宽与 GDDR7 带宽四个维度展开分析。\n</think>\n\n"
        "在 8GB 显存（RTX 5060 GDDR7, ~354 GB/s）与 32GB DDR5 内存（~55 GB/s）的异构推理中，Decode 与 Prefill 的物理瓶颈完全不同：\n"
        "1. **Decode 阶段（M=1）**：每个 token 仅做向量-矩阵乘法（GEMV），算术强度约为 1 FLOP/Byte，属于纯访存带宽受限。此时如果把冷专家通过 PCIe（仅 14.4 GB/s）搬到 GPU，反而比直接在 CPU AVX-512 本地读 DDR5（~50 GB/s）慢 3 倍以上。因此最优策略是 **GPU 算 Dense + 共享专家 + 显存热专家** 与 **CPU 7 核 AVX-512 VNNI 算内存冷专家** 严格零拷贝并行。\n"
        "2. **Prefill 阶段（M=64~512）**：多个 token 同时命中同一个冷专家时，将该专家权重通过 PCIe DMA 搬运一次（1.7 MB），即可在 GPU 上一次性完成所有命中 token 的矩阵乘，有效带宽被命中次数放大 10~30 倍，彻底掩盖 PCIe 延迟。<|im_end|>\n",

        // 4. Python algorithms + JSON + Shell scripting
        "<|im_start|>user\nImplement a B-tree index in Python with type hints and explain git rebase vs merge for a monorepo CI pipeline.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nLet's write a clean, concise implementation and practical CI guidance.\n</think>\n\n"
        "```python\nfrom __future__ import annotations\nfrom dataclasses import dataclass, field\nfrom typing import Generic, TypeVar\n\nK = TypeVar('K')\nV = TypeVar('V')\n\n@dataclass\nclass BTreeNode(Generic[K, V]):\n    leaf: bool = True\n    keys: list[K] = field(default_factory=list)\n    values: list[V] = field(default_factory=list)\n    children: list[BTreeNode[K, V]] = field(default_factory=list)\n\ndef binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```\n"
        "For monorepo CI: use `git rebase --onto main` on short-lived feature branches to keep bisect history linear, and squash-merge PRs after green checks.<|im_end|>\n",

        // 5. Rust + Linux kernel / networking + SQL
        "<|im_start|>user\nWrite an async Rust TCP echo server using tokio, a PostgreSQL recursive CTE query for org hierarchy, and a bash one-liner to inspect NUMA memory bandwidth.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nProvide idiomatic tokio::net::TcpListener loop, WITH RECURSIVE SQL, and numactl/perf commands.\n</think>\n\n"
        "```rust\nuse tokio::io::{AsyncReadExt, AsyncWriteExt};\nuse tokio::net::TcpListener;\n\n#[tokio::main]\nasync fn main() -> std::io::Result<()> {\n    let listener = TcpListener::bind(\"127.0.0.1:8080\").await?;\n    loop {\n        let (mut socket, _) = listener.accept().await?;\n        tokio::spawn(async move {\n            let mut buf = [0u8; 4096];\n            while let Ok(n) = socket.read(&mut buf).await {\n                if n == 0 { break; }\n                if socket.write_all(&buf[..n]).await.is_err() { break; }\n            }\n        });\n    }\n}\n```\n"
        "```sql\nWITH RECURSIVE org AS (\n  SELECT id, manager_id, name, 0 AS depth FROM employees WHERE manager_id IS NULL\n  UNION ALL\n  SELECT e.id, e.manager_id, e.name, o.depth + 1 FROM employees e JOIN org o ON e.manager_id = o.id\n)\nSELECT * FROM org ORDER BY depth, id;\n```\n<|im_end|>\n"
    };
}

int main(int argc, char** argv) {
    q4e::EngineOptions opts;
    opts.pack_dir = "/mnt/data/ai-models/engine/packs/qwen4-35b-a3b-ud-iq4_xs";
    opts.profile_path = ""; // auto-load <pack_dir>/expert_heat.q4e if present!
    opts.max_ctx = 8192;
    opts.vram_kv_cap = 8192;
    opts.kv_quant = 1;
    opts.hot_vram_mb = 5200;
    opts.enable_mtp = false;
    opts.mtp_draft_k = 2;

    std::string prompt = "<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    int max_tokens = 32;
    float temperature = 0.0f;
    std::string dump_logits_path;
    std::string calibrate_out;
    bool debug = false;
    bool step_by_step = false;
    bool warmup = false;
    std::string bench_suite;
    std::string bench_out;
    int  bench_reps = 3;
    uint64_t seed = 42;
    std::string kl_dump_path;
    std::string kl_eval_path;
    std::string kl_suite_path;
    int kl_steps = 200;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) opts.pack_dir = argv[++i];
        else if (a == "--profile" && i + 1 < argc) opts.profile_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) {
            std::ifstream pf(argv[++i]);
            prompt.assign((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
        }
        else if (a == "--ctx" && i + 1 < argc) opts.max_ctx = std::atoi(argv[++i]);
        else if (a == "--vram-kv" && i + 1 < argc) opts.vram_kv_cap = std::atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temperature = std::strtof(argv[++i], nullptr);
        else if (a == "--hot-mb" && i + 1 < argc) opts.hot_vram_mb = std::atoi(argv[++i]);
        else if (a == "--kv-q8") opts.kv_quant = 1;
        else if (a == "--kv-q4") opts.kv_quant = 2;
        else if (a == "--kv-f16") opts.kv_quant = 0;
        else if (a == "--mtp") opts.enable_mtp = true;
        else if (a == "--no-mtp") { opts.enable_mtp = false; opts.mtp_draft_k = 0; }
        else if (a == "--mtp-k" && i + 1 < argc) { opts.enable_mtp = true; opts.mtp_draft_k = std::atoi(argv[++i]); }
        else if (a == "--mtp-min-p" && i + 1 < argc) opts.mtp_min_p = std::strtof(argv[++i], nullptr);
        else if (a == "--dflash" && i + 1 < argc) { opts.dflash_dir = argv[++i]; opts.enable_mtp = false; }
        else if (a == "--dflash-block" && i + 1 < argc) opts.dflash_block = std::atoi(argv[++i]);
        else if (a == "--dflash-min-p" && i + 1 < argc) opts.dflash_min_p = std::strtof(argv[++i], nullptr);
        else if (a == "--dflash-adaptive") opts.dflash_adaptive = true;
        else if (a == "--no-dflash-adaptive") opts.dflash_adaptive = false;
        else if (a == "--dflash-shortlist" && i + 1 < argc) opts.dflash_shortlist = std::atoi(argv[++i]);
        else if (a == "--cold-skip-w" && i + 1 < argc) opts.cold_skip_min_w = std::strtof(argv[++i], nullptr);
        else if (a == "--lookup-max-t" && i + 1 < argc) opts.lookup_max_t = std::atoi(argv[++i]);
        else if (a == "--lora" && i + 1 < argc) opts.lora_gguf_path = argv[++i];
        else if (a == "--lora-scale" && i + 1 < argc) opts.lora_scale = std::strtof(argv[++i], nullptr);
        else if (a == "--cvec" && i + 1 < argc) opts.cvec_gguf_path = argv[++i];
        else if (a == "--cvec-scale" && i + 1 < argc) opts.cvec_scale = std::strtof(argv[++i], nullptr);
        else if (a == "--dynamic-hot") opts.enable_dynamic_hot = true;
        else if (a == "--no-dynamic-hot") opts.enable_dynamic_hot = false;
        else if (a == "--cold-q3k") opts.use_cold_q3k = true;
        else if (a == "--no-cold-q3k") opts.use_cold_q3k = false;
        else if (a == "--threads" && i + 1 < argc) opts.cpu_threads = std::atoi(argv[++i]);
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--calibrate" && i + 1 < argc) calibrate_out = argv[++i];
        else if (a == "--debug") debug = true;
        else if (a == "--step-by-step") step_by_step = true;
        else if (a == "--warmup") warmup = true;
        else if (a == "--force-gpu-moe") opts.force_gpu_moe = true;
        else if (a == "--no-mailbox") opts.use_mapped_sync = false;
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--bench" && i + 1 < argc) bench_suite = argv[++i];
        else if (a == "--bench-reps" && i + 1 < argc) bench_reps = std::atoi(argv[++i]);
        else if (a == "--bench-out" && i + 1 < argc) bench_out = argv[++i];
        else if (a == "--kl-dump" && i + 1 < argc) kl_dump_path = argv[++i];
        else if (a == "--kl-eval" && i + 1 < argc) kl_eval_path = argv[++i];
        else if (a == "--kl-suite" && i + 1 < argc) kl_suite_path = argv[++i];
        else if (a == "--kl-steps" && i + 1 < argc) kl_steps = std::max(1, std::atoi(argv[++i]));
    }

    try {
        q4e::Qwen4Engine eng;
        eng.load(opts);
        eng.set_debug_layer_norms(debug);
        (void)seed;

        // ---- 800-Position Teacher-Forced M=1 Top-1 & Forward-KL Quality Gate ----
        if (!kl_dump_path.empty() || !kl_eval_path.empty()) {
            const int V = (int)eng.config().n_vocab;
            constexpr int TOPK = 64;
            struct KlPosRef {
                float   lse;
                int32_t top_ids[TOPK];
                float   top_logits[TOPK];
            };
            std::vector<std::string> prompt_files;
            if (!kl_suite_path.empty()) {
                std::ifstream sf(kl_suite_path);
                if (!sf) { fprintf(stderr, "FATAL: cannot open kl suite %s\n", kl_suite_path.c_str()); return 1; }
                std::string line;
                while (std::getline(sf, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                    if (line.empty() || line[0] == '#') continue;
                    std::vector<std::string> f;
                    std::stringstream ss(line);
                    std::string tok;
                    while (std::getline(ss, tok, '|')) f.push_back(tok);
                    if (f.size() >= 6 && prompt_files.size() < 4) prompt_files.push_back(f[5]);
                }
            } else {
                prompt_files = {
                    "/mnt/data/ai-models/engine/bench/prompts/code.txt",
                    "/mnt/data/ai-models/engine/bench/prompts/stem.txt",
                    "/mnt/data/ai-models/engine/bench/prompts/zh_direct.txt",
                    "/mnt/data/ai-models/engine/bench/prompts/zh_think.txt",
                };
            }

            if (!kl_dump_path.empty()) {
                std::ofstream out(kl_dump_path, std::ios::binary);
                if (!out) { fprintf(stderr, "FATAL: cannot create %s\n", kl_dump_path.c_str()); return 1; }
                uint32_t magic = 0x4B4C3634u; // "KL64"
                uint32_t n_seq = (uint32_t)prompt_files.size();
                out.write(reinterpret_cast<const char*>(&magic), 4);
                out.write(reinterpret_cast<const char*>(&n_seq), 4);
                std::vector<float> lg(V);
                std::vector<int32_t> idx(V);
                for (int i = 0; i < V; ++i) idx[i] = i;
                int total_pos = 0;

                for (const auto& pfile : prompt_files) {
                    std::ifstream pf(pfile);
                    std::string ptxt((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
                    auto p_ids = eng.tokenizer().encode(ptxt, true);
                    eng.reset_state();
                    q4e::SamplingParams gp; gp.temperature = 0.0f; gp.max_tokens = kl_steps;
                    auto gen = eng.generate(p_ids, gp);
                    uint32_t plen = (uint32_t)p_ids.size();
                    uint32_t glen = (uint32_t)gen.size();
                    out.write(reinterpret_cast<const char*>(&plen), 4);
                    out.write(reinterpret_cast<const char*>(p_ids.data()), plen * 4);
                    out.write(reinterpret_cast<const char*>(&glen), 4);
                    out.write(reinterpret_cast<const char*>(gen.data()), glen * 4);

                    // Teacher-forced M=1 forward along identical trajectory
                    eng.reset_state();
                    eng.forward_tokens(p_ids.data(), (int)p_ids.size(), lg.data());
                    for (uint32_t s = 0; s < glen; ++s) {
                        if (s > 0) eng.decode_one(gen[s - 1], lg.data());
                        float mx = lg[0];
                        for (int v = 1; v < V; ++v) if (lg[v] > mx) mx = lg[v];
                        double esum = 0.0;
                        for (int v = 0; v < V; ++v) esum += std::exp((double)lg[v] - (double)mx);
                        KlPosRef rec{};
                        rec.lse = (float)((double)mx + std::log(esum));
                        std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(),
                                          [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
                        for (int k = 0; k < TOPK; ++k) {
                            rec.top_ids[k]    = idx[k];
                            rec.top_logits[k] = lg[idx[k]];
                        }
                        out.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
                        total_pos++;
                    }
                }
                printf("[kl-dump] Saved %d teacher-forced M=1 reference positions to %s\n", total_pos, kl_dump_path.c_str());
                return 0;
            } else {
                std::ifstream in(kl_eval_path, std::ios::binary);
                if (!in) { fprintf(stderr, "FATAL: cannot open %s\n", kl_eval_path.c_str()); return 1; }
                uint32_t magic = 0, n_seq = 0;
                in.read(reinterpret_cast<char*>(&magic), 4);
                in.read(reinterpret_cast<char*>(&n_seq), 4);
                if (magic != 0x4B4C3634u) { fprintf(stderr, "FATAL: bad KL64 magic\n"); return 1; }

                std::vector<float> lg(V);
                int total_pos = 0, top1_match = 0;
                double sum_kl = 0.0, max_kl = 0.0;
                for (uint32_t si = 0; si < n_seq; ++si) {
                    uint32_t plen = 0, glen = 0;
                    in.read(reinterpret_cast<char*>(&plen), 4);
                    std::vector<int32_t> p_ids(plen);
                    in.read(reinterpret_cast<char*>(p_ids.data()), plen * 4);
                    in.read(reinterpret_cast<char*>(&glen), 4);
                    std::vector<int32_t> gen(glen);
                    in.read(reinterpret_cast<char*>(gen.data()), glen * 4);

                    eng.reset_state();
                    eng.forward_tokens(p_ids.data(), (int)p_ids.size(), lg.data());
                    for (uint32_t s = 0; s < glen; ++s) {
                        if (s > 0) eng.decode_one(gen[s - 1], lg.data());
                        KlPosRef ref{};
                        in.read(reinterpret_cast<char*>(&ref), sizeof(ref));

                        int best_v = 0;
                        float mx = lg[0];
                        for (int v = 1; v < V; ++v) {
                            if (lg[v] > mx) { mx = lg[v]; best_v = v; }
                        }
                        if (best_v == ref.top_ids[0]) top1_match++;

                        double q_esum = 0.0;
                        for (int v = 0; v < V; ++v) q_esum += std::exp((double)lg[v] - (double)mx);
                        double q_lse = (double)mx + std::log(q_esum);

                        double p_mass = 0.0, q_mass = 0.0, kl = 0.0;
                        for (int k = 0; k < TOPK; ++k) {
                            int id = ref.top_ids[k];
                            double log_p = (double)ref.top_logits[k] - (double)ref.lse;
                            double p = std::exp(log_p);
                            double log_q = (double)lg[id] - q_lse;
                            double q = std::exp(log_q);
                            p_mass += p;
                            q_mass += q;
                            if (p > 1e-15) kl += p * (log_p - log_q);
                        }
                        double p_rem = std::max(0.0, 1.0 - p_mass);
                        double q_rem = std::max(1e-15, 1.0 - q_mass);
                        if (p_rem > 1e-12) kl += p_rem * std::log(p_rem / q_rem);
                        if (kl < 0.0) kl = 0.0;
                        sum_kl += kl;
                        if (kl > max_kl) max_kl = kl;
                        total_pos++;
                    }
                }
                printf("[kl-eval] positions=%d | Top-1=%.2f%% (%d/%d) | meanKL=%.5f | maxKL=%.4f\n",
                       total_pos, 100.0 * (double)top1_match / std::max(1, total_pos),
                       top1_match, total_pos, sum_kl / std::max(1, total_pos), max_kl);
                return 0;
            }
        }

        // ---- In-process A/B bench suite: load model ONCE, sweep prompts x reps ----
        if (!bench_suite.empty()) {
            struct BenchRow {
                std::string name; float temp = 0.6f; int warmup = 64; int max_tok = 512;
                uint64_t seed = 42; std::string prompt_file;
            };
            std::vector<BenchRow> rows;
            {
                std::ifstream bf(bench_suite);
                if (!bf) { fprintf(stderr, "FATAL: cannot open bench suite %s\n", bench_suite.c_str()); return 1; }
                std::string line;
                while (std::getline(bf, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                    if (line.empty() || line[0] == '#') continue;
                    std::vector<std::string> f;
                    std::stringstream ss(line);
                    std::string tok;
                    while (std::getline(ss, tok, '|')) f.push_back(tok);
                    if (f.size() < 6) { fprintf(stderr, "[bench] skip malformed line: %s\n", line.c_str()); continue; }
                    BenchRow r;
                    r.name        = f[0];
                    r.temp        = std::strtof(f[1].c_str(), nullptr);
                    r.warmup      = std::atoi(f[2].c_str());
                    r.max_tok     = std::atoi(f[3].c_str());
                    r.seed        = std::strtoull(f[4].c_str(), nullptr, 10);
                    r.prompt_file = f[5];
                    rows.push_back(r);
                }
            }
            if (rows.empty()) { fprintf(stderr, "FATAL: empty bench suite\n"); return 1; }

            struct Agg { std::string name; std::vector<double> tps; std::vector<double> acc; };
            std::vector<Agg> aggs(rows.size());

            for (size_t ri = 0; ri < rows.size(); ++ri) {
                const BenchRow& r = rows[ri];
                aggs[ri].name = r.name;
                std::ifstream pf(r.prompt_file);
                if (!pf) { fprintf(stderr, "FATAL: cannot open prompt %s\n", r.prompt_file.c_str()); return 1; }
                std::string prompt_text((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
                for (int rep = 0; rep < bench_reps; ++rep) {
                    eng.reset_state();
                    auto ids = eng.tokenizer().encode(prompt_text, true);
                    if (r.warmup > 0) {
                        q4e::SamplingParams wp;
                        wp.temperature = 0.0f;
                        wp.max_tokens  = r.warmup;
                        wp.seed        = r.seed;
                        (void)eng.generate(ids, wp);
                        eng.reset_state();
                    }
                    q4e::SamplingParams sp;
                    sp.temperature = r.temp;
                    sp.max_tokens  = r.max_tok;
                    sp.seed        = r.seed;
                    q4e::StepTiming st{};
                    (void)eng.generate(ids, sp, &st);
                    double tps = st.decode_ms > 0.0 ? (double)st.decode_tokens / (st.decode_ms * 1e-3) : 0.0;
                    double pre_tps = st.prefill_ms > 0.0 ? (double)st.prefill_tokens / (st.prefill_ms * 1e-3) : 0.0;
                    double acc = st.mtp_drafts ? 100.0 * (double)st.mtp_accepted / (double)st.mtp_drafts : 0.0;
                    fprintf(stderr,
                            "[bench] name=%-10s temp=%.2f rep=%d seed=%llu prompt=%d prefill=%d@%.1ftps decode=%d@%.2fms tokps=%.2f accept=%.1f%% lookup=%llu/%llu coldskip=%.1f%%\n",
                            r.name.c_str(), (double)r.temp, rep, (unsigned long long)r.seed,
                            (int)ids.size(), st.prefill_tokens, pre_tps,
                            st.decode_tokens, st.decode_ms, tps, acc,
                            (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafts,
                            (st.cpu_expert_hits + st.cold_skipped) > 0
                                ? 100.0 * (double)st.cold_skipped / (double)(st.cpu_expert_hits + st.cold_skipped) : 0.0);
                    fflush(stderr);
                    aggs[ri].tps.push_back(tps);
                    if (st.mtp_drafts) aggs[ri].acc.push_back(acc);
                }
            }

            std::ofstream bout;
            if (!bench_out.empty()) {
                bout.open(bench_out);
                bout << "name,mean_tokps,std_tokps,mean_accept\n";
            }
            printf("\n[bench-summary]\n");
            for (const auto& a : aggs) {
                double mean = 0.0, sd = 0.0;
                for (double v : a.tps) mean += v;
                if (!a.tps.empty()) mean /= (double)a.tps.size();
                for (double v : a.tps) sd += (v - mean) * (v - mean);
                if (a.tps.size() > 1) sd = std::sqrt(sd / (double)(a.tps.size() - 1));
                double am = 0.0;
                for (double v : a.acc) am += v;
                if (!a.acc.empty()) am /= (double)a.acc.size();
                printf("  %-10s tokps=%.2f ± %.2f | accept=%.1f%%\n", a.name.c_str(), mean, sd, am);
                if (bout) bout << a.name << "," << mean << "," << sd << "," << am << "\n";
            }
            fflush(stdout);
            return 0;
        }

        if (!calibrate_out.empty()) {
            auto corpus = build_calibration_corpus();
            eng.reset_expert_hits();
            int total_toks = 0;
            for (size_t ci = 0; ci < corpus.size(); ++ci) {
                eng.reset_state();
                auto ids = eng.tokenizer().encode(corpus[ci], true);
                printf("[calibrate] Sample %zu/%zu: %zu tokens...\n", ci + 1, corpus.size(), ids.size());
                eng.forward_tokens(ids.data(), (int)ids.size(), nullptr);
                total_toks += (int)ids.size();
            }
            // Also generate 128 decode tokens across two coding/Chinese prompts to capture real decode routing!
            q4e::SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens = 128;
            for (const char* p : {
                "<|im_start|>user\nWrite a Python async HTTP client with exponential backoff retry and type hints.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "<|im_start|>user\n请用中文简述 B+树 与 LSM-Tree 在 SSD 上的写放大差异。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            }) {
                eng.reset_state();
                auto ids = eng.tokenizer().encode(p, true);
                auto gen = eng.generate(ids, sp);
                total_toks += (int)(ids.size() + gen.size());
            }
            printf("[calibrate] Total tokens profiled: %d\n", total_toks);
            eng.save_expert_heat_profile(calibrate_out);
            return 0;
        }

        auto ids = eng.tokenizer().encode(prompt, true);
        printf("[prompt] %zu tokens:", ids.size());
        for (size_t i = 0; i < std::min<size_t>(ids.size(), 20); ++i) printf(" %d", ids[i]);
        printf("\n");

        if (!dump_logits_path.empty()) {
            std::vector<float> logits(eng.config().n_vocab);
            if (step_by_step) {
                for (size_t i = 0; i < ids.size(); ++i) {
                    eng.decode_one(ids[i], (i + 1 == ids.size()) ? logits.data() : nullptr);
                }
            } else {
                eng.forward_tokens(ids.data(), (int)ids.size(), logits.data());
            }
            std::ofstream os(dump_logits_path, std::ios::binary);
            os.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));

            std::vector<std::pair<float, int32_t>> top;
            top.reserve(logits.size());
            for (int i = 0; i < (int)logits.size(); ++i) top.emplace_back(logits[i], i);
            std::partial_sort(top.begin(), top.begin() + 10, top.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            printf("[logits] Top-10 next tokens:\n");
            for (int i = 0; i < 10; ++i) {
                printf("  #%d id=%6d logit=%8.4f text='%s'\n",
                       i + 1, top[i].second, top[i].first,
                       eng.tokenizer().decode_token(top[i].second).c_str());
            }
            eng.reset_state();
        }

        if (warmup) {
            q4e::SamplingParams wsp;
            wsp.temperature = temperature;
            wsp.max_tokens  = 64;
            (void)eng.generate(ids, wsp);
            eng.reset_state();
        }

        q4e::SamplingParams sp;
        sp.temperature = temperature;
        sp.max_tokens = max_tokens;
        q4e::StepTiming st{};

        printf("[output] ");
        fflush(stdout);
        auto out = eng.generate(ids, sp, &st, [&](int32_t tid) {
            printf("%s", eng.tokenizer().decode_token(tid).c_str());
            fflush(stdout);
            return true;
        });
        printf("\n");

        uint64_t total_routed = st.gpu_expert_hits + st.cpu_expert_hits + st.cold_skipped;
        double hit_pct = (total_routed > 0)
            ? 100.0 * (double)st.gpu_expert_hits / (double)total_routed : 0.0;
        printf("[stats] prefill=%d tok in %.1f ms (%.1f tok/s) | decode=%d tok in %.1f ms (%.2f tok/s) | VRAM expert hit=%.1f%%",
               st.prefill_tokens, st.prefill_ms,
               st.prefill_ms > 0 ? st.prefill_tokens / (st.prefill_ms * 1e-3) : 0.0,
               st.decode_tokens, st.decode_ms,
               st.decode_ms > 0 ? st.decode_tokens / (st.decode_ms * 1e-3) : 0.0,
               hit_pct);
        if (opts.cold_skip_min_w > 0.0f || st.cold_skipped > 0) {
            uint64_t total_cold = st.cpu_expert_hits + st.cold_skipped;
            printf(" | Cold skip=%llu/%llu (%.1f%%)",
                   (unsigned long long)st.cold_skipped, (unsigned long long)total_cold,
                   total_cold > 0 ? (100.0 * (double)st.cold_skipped / (double)total_cold) : 0.0);
        }
        if (st.mtp_drafts > 0) {
            printf(" | %s accept=%llu/%llu (%.1f%%)",
                   eng.has_dflash2() ? "DFlash2" : "MTP",
                   (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafts,
                   100.0 * (double)st.mtp_accepted / (double)st.mtp_drafts);
        }
        if (eng.has_dflash2() && opts.dflash_adaptive) {
            uint64_t tot_b = 0;
            for (int b = 2; b <= 8; ++b) tot_b += st.b_hist[b];
            if (tot_b > 0) {
                printf(" | Adaptive B=");
                bool first = true;
                for (int b = 2; b <= 8; ++b) {
                    if (st.b_hist[b] > 0) {
                        printf("%sB%d:%llu", first ? "" : ",", b, (unsigned long long)st.b_hist[b]);
                        first = false;
                    }
                }
            }
        }
        if (st.lookup_drafts > 0) {
            printf(" | Lookup accept=%llu/%llu (%.1f%%)",
                   (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafts,
                   100.0 * (double)st.lookup_accepted / (double)st.lookup_drafts);
        }
        printf("\n");
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    return 0;
}
