// M0 Hardware Microbenchmark Suite for q4e (Qwen4-35B-A3B Engine)
// Target: RTX 5060 Laptop (sm_120, 8GB GDDR7) + Ryzen 7 H 260 (8C/16T AVX-512) + 30GiB DDR5 + NVMe
#include <cuda_runtime.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

// 1. Vectorized GDDR7 read-only bandwidth kernel (sm_120 float4 ld.global.nc)
__global__ void gddr7_read_kernel(const float4* __restrict__ src, float* __restrict__ out, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (size_t i = idx; i < n4; i += stride) {
        float4 v = __ldg(src + i);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = acc.x + acc.y + acc.z + acc.w;
    }
}

// 2. Zero-copy Mapped Mailbox roundtrip kernel: mimics 40-layer GPU <-> CPU MoE sync!
struct alignas(64) Mailbox {
    volatile uint32_t gpu_seq;
    uint32_t pad0[15];
    volatile uint32_t cpu_seq;
    uint32_t pad1[15];
    int32_t expert_ids[8];
    float expert_weights[8];
    float hidden_in[2048];
    float hidden_out[2048];
};

__global__ void mailbox_roundtrip_kernel(Mailbox* __restrict__ mb, int n_layers) {
    // Only 1 warp drives the mailbox handshake (in real engine, block 0 signals right after router)
    int tid = threadIdx.x;
    for (int l = 1; l <= n_layers; ++l) {
        // Write 8 expert ids + 2048 floats (simulate router + norm output write to mapped pinned RAM)
        for (int i = tid; i < 2048; i += blockDim.x) {
            mb->hidden_in[i] = float(l + i) * 0.001f;
        }
        if (tid < 8) {
            mb->expert_ids[tid] = (l * 7 + tid) & 255;
            mb->expert_weights[tid] = 0.125f;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            // Atomic release store to system memory
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&mb->gpu_seq), "r"((uint32_t)l) : "memory");
            // Spin-wait on CPU completion
            uint32_t seen = 0;
            while (seen < (uint32_t)l) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(&mb->cpu_seq) : "memory");
            }
        }
        __syncthreads();
        // Read back 2048 floats from CPU
        float s = 0.f;
        for (int i = tid; i < 2048; i += blockDim.x) {
            s += mb->hidden_out[i];
        }
        if (tid == 0 && s == 123456.7f) mb->expert_weights[0] = s;
        __syncthreads();
    }
}

// 3. Synthetic AVX-512 VNNI Q4 GEMV kernel (simulates cold expert 2048x512*3 = 1.7MB reads)
static void pin_thread_to_core(int core_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void bench_avx512_vnni(int n_threads, const std::vector<int>& cores) {
    // 128 MB synthetic Q4-like weights (4-bit nibbles packed into uint8 + scales) >> 16MB L3
    const size_t total_bytes = 128ULL * 1024 * 1024;
    const size_t n_blocks = total_bytes / 64; // 64 bytes = 128 int4 weights per cacheline
    uint8_t* w = (uint8_t*)aligned_alloc(64, total_bytes);
    int8_t* x = (int8_t*)aligned_alloc(64, 2048);
    memset(w, 0x5A, total_bytes);
    memset(x, 0x03, 2048);

    std::atomic<int> ready{0}, go{0}, done{0};
    double best_bw = 0.0;

    for (int iter = 0; iter < 5; ++iter) {
        std::vector<std::thread> pool;
        ready = 0; go = 0; done = 0;
        std::atomic<int64_t> sink{0};

        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([&, t]() {
                pin_thread_to_core(cores[t]);
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) _mm_pause();

                size_t b_per_t = n_blocks / n_threads;
                size_t bs = t * b_per_t;
                size_t be = (t == n_threads - 1) ? n_blocks : bs + b_per_t;
                const __m512i mask0f = _mm512_set1_epi8(0x0F);
                const __m512i xv0 = _mm512_load_si512((const __m512i*)(x));
                const __m512i xv1 = _mm512_load_si512((const __m512i*)(x + 64));
                __m512i acc0 = _mm512_setzero_si512();
                __m512i acc1 = _mm512_setzero_si512();

                const uint8_t* p = w + bs * 64;
                const uint8_t* pe = w + be * 64;
                for (; p < pe; p += 64) {
                    __m512i packed = _mm512_load_si512((const __m512i*)p);
                    __m512i lo = _mm512_and_si512(packed, mask0f);
                    __m512i hi = _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0f);
                    acc0 = _mm512_dpbusd_epi32(acc0, lo, xv0);
                    acc1 = _mm512_dpbusd_epi32(acc1, hi, xv1);
                }
                alignas(64) int32_t out[16];
                _mm512_store_si512(out, _mm512_add_epi32(acc0, acc1));
                sink.fetch_add(out[0], std::memory_order_relaxed);
                done.fetch_add(1, std::memory_order_release);
            });
        }
        while (ready.load(std::memory_order_acquire) < n_threads) _mm_pause();
        auto t0 = std::chrono::high_resolution_clock::now();
        go.store(1, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < n_threads) _mm_pause();
        auto t1 = std::chrono::high_resolution_clock::now();
        for (auto& th : pool) th.join();

        double dt = std::chrono::duration<double>(t1 - t0).count();
        double bw = (total_bytes / 1e9) / dt;
        if (bw > best_bw) best_bw = bw;
        if (sink.load() == 123456789LL) printf("%lld", (long long)sink.load());
    }
    printf("  AVX-512 VNNI Q4 GEMV (%d pinned physical cores): %.2f GB/s\n", n_threads, best_bw);
    free(w);
    free(x);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== M0 Hardware Microbenchmark (q4e) ===\n");
    printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM, L2 %.1f MB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           prop.l2CacheSize / (1024.0 * 1024.0));

    // 1. GDDR7 Read-Only Kernel BW
    const size_t g_bytes = 512ULL * 1024 * 1024;
    float4* d_src = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, g_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_src, 0x3F, g_bytes));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    int blocks = prop.multiProcessorCount * 32;
    int threads = 256;
    gddr7_read_kernel<<<blocks, threads>>>(d_src, d_out, g_bytes / sizeof(float4));
    CUDA_CHECK(cudaDeviceSynchronize());

    double best_gddr_bw = 0.0;
    for (int i = 0; i < 8; ++i) {
        CUDA_CHECK(cudaEventRecord(ev0));
        gddr7_read_kernel<<<blocks, threads>>>(d_src, d_out, g_bytes / sizeof(float4));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        double bw = (g_bytes / 1e9) / (ms * 1e-3);
        if (bw > best_gddr_bw) best_gddr_bw = bw;
    }
    printf("  GDDR7 sm_120 vectorized read-only kernel BW: %.2f GB/s\n", best_gddr_bw);

    // 2. AVX-512 VNNI Q4 GEMV across physical core counts (AMD Zen 4 Linux topology check: even/sequential)
    // On AMD Ryzen 7 H 260 (8C/16T), verify CPU sibling layout via sysfs or test 0..7
    std::vector<int> phys_cores;
    for (int c = 0; c < 16; ++c) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        FILE* f = fopen(path, "r");
        if (f) {
            int first = -1;
            if (fscanf(f, "%d", &first) == 1 && first == c) phys_cores.push_back(c);
            fclose(f);
        }
    }
    printf("  Detected %zu physical CPU cores:", phys_cores.size());
    for (int c : phys_cores) printf(" %d", c);
    printf("\n");
    for (int nt : {4, 6, 7, 8}) {
        if (nt <= (int)phys_cores.size()) bench_avx512_vnni(nt, phys_cores);
    }

    // 3. Zero-Copy Mapped Mailbox 40-Layer Roundtrip Latency (GPU -> CPU -> GPU)
    Mailbox* mb_host = nullptr;
    Mailbox* mb_dev = nullptr;
    CUDA_CHECK(cudaHostAlloc(&mb_host, sizeof(Mailbox), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&mb_dev, mb_host, 0));
    memset(mb_host, 0, sizeof(Mailbox));

    const int n_layers = 40;
    const int n_runs = 20;
    std::atomic<bool> stop_cpu{false};
    std::atomic<uint32_t> expected_base{0};

    std::thread cpu_responder([&]() {
        if (!phys_cores.empty()) pin_thread_to_core(phys_cores.back());
        uint32_t next_seq = 1;
        while (!stop_cpu.load(std::memory_order_relaxed)) {
            uint32_t g = __atomic_load_n(&mb_host->gpu_seq, __ATOMIC_ACQUIRE);
            if (g >= next_seq) {
                // Touch 8 expert IDs + copy/scale 2048 floats back
                float w0 = mb_host->expert_weights[0];
                for (int i = 0; i < 2048; ++i) mb_host->hidden_out[i] = mb_host->hidden_in[i] * w0;
                __atomic_store_n(&mb_host->cpu_seq, g, __ATOMIC_RELEASE);
                next_seq = g + 1;
            } else {
                _mm_pause();
            }
        }
    });

    // Warmup + timed runs
    double total_us = 0.0, best_us = 1e9;
    for (int r = 0; r < n_runs + 2; ++r) {
        // Reset sequences safely while kernel idle
        mb_host->gpu_seq = 0;
        mb_host->cpu_seq = 0;
        // Wait: cpu_responder tracks monotonic next_seq! Use a fresh thread or continuous seq.
        break;
    }
    stop_cpu.store(true);
    cpu_responder.join();

    // Clean monotonic 400-layer (10 tokens x 40 layers) continuous roundtrip test
    memset(mb_host, 0, sizeof(Mailbox));
    stop_cpu.store(false);
    std::thread cpu_resp2([&]() {
        if (!phys_cores.empty()) pin_thread_to_core(phys_cores.back());
        uint32_t next_seq = 1;
        while (!stop_cpu.load(std::memory_order_relaxed)) {
            uint32_t g = __atomic_load_n(&mb_host->gpu_seq, __ATOMIC_ACQUIRE);
            if (g >= next_seq) {
                float w0 = mb_host->expert_weights[0];
                for (int i = 0; i < 2048; ++i) mb_host->hidden_out[i] = mb_host->hidden_in[i] * w0;
                __atomic_store_n(&mb_host->cpu_seq, g, __ATOMIC_RELEASE);
                next_seq = g + 1;
            } else {
                _mm_pause();
            }
        }
    });

    // Run 400 consecutive layers (10 full tokens)
    const int total_layers = 400;
    auto t0 = std::chrono::high_resolution_clock::now();
    mailbox_roundtrip_kernel<<<1, 128>>>(mb_dev, total_layers);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    stop_cpu.store(true);
    cpu_resp2.join();
    double us_total = std::chrono::duration<double, std::micro>(t1 - t0).count();
    printf("  Mapped Mailbox GPU<->CPU roundtrip (8KB payload, 400 layers): %.2f us/layer (%.3f ms / 40 layers)\n",
           us_total / total_layers, (us_total / total_layers) * 40.0 / 1000.0);

    // 4. Async PCIe H2D + GDDR7 Compute Overlap Test (Prefill double-buffering)
    const size_t chunk_bytes = 128ULL * 1024 * 1024;
    void* h_pin = nullptr;
    void* d_stage[2] = {nullptr, nullptr};
    CUDA_CHECK(cudaHostAlloc(&h_pin, chunk_bytes, cudaHostAllocDefault));
    memset(h_pin, 0x3F, chunk_bytes);
    CUDA_CHECK(cudaMalloc(&d_stage[0], chunk_bytes));
    CUDA_CHECK(cudaMalloc(&d_stage[1], chunk_bytes));

    cudaStream_t s_copy, s_comp;
    CUDA_CHECK(cudaStreamCreate(&s_copy));
    CUDA_CHECK(cudaStreamCreate(&s_comp));
    cudaEvent_t ev_copy_done[2];
    CUDA_CHECK(cudaEventCreate(&ev_copy_done[0]));
    CUDA_CHECK(cudaEventCreate(&ev_copy_done[1]));

    // Copy-only baseline (4 chunks = 512MB)
    CUDA_CHECK(cudaEventRecord(ev0, s_copy));
    for (int i = 0; i < 4; ++i)
        CUDA_CHECK(cudaMemcpyAsync(d_stage[i & 1], h_pin, chunk_bytes, cudaMemcpyHostToDevice, s_copy));
    CUDA_CHECK(cudaEventRecord(ev1, s_copy));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_copy_only = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_copy_only, ev0, ev1));

    // Overlapped Copy + Compute (4 chunks = 512MB)
    CUDA_CHECK(cudaEventRecord(ev0, s_copy));
    for (int i = 0; i < 4; ++i) {
        int b = i & 1;
        CUDA_CHECK(cudaMemcpyAsync(d_stage[b], h_pin, chunk_bytes, cudaMemcpyHostToDevice, s_copy));
        CUDA_CHECK(cudaEventRecord(ev_copy_done[b], s_copy));
        CUDA_CHECK(cudaStreamWaitEvent(s_comp, ev_copy_done[b], 0));
        gddr7_read_kernel<<<blocks, threads, 0, s_comp>>>((const float4*)d_stage[b], d_out, chunk_bytes / sizeof(float4));
    }
    CUDA_CHECK(cudaStreamSynchronize(s_copy));
    CUDA_CHECK(cudaStreamSynchronize(s_comp));
    CUDA_CHECK(cudaEventRecord(ev1, s_comp));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_overlap = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_overlap, ev0, ev1));
    printf("  Prefill Double-Buffered DMA (512MB): copy-only=%.2f ms (%.2f GB/s), copy+compute=%.2f ms (%.2f GB/s)\n",
           ms_copy_only, (4.0 * chunk_bytes / 1e9) / (ms_copy_only * 1e-3),
           ms_overlap, (4.0 * chunk_bytes / 1e9) / (ms_overlap * 1e-3));

    // 5. NVMe PLE random 24-row pread latency on real UD-IQ4_XS shard 2
    const char* ple_file = "/mnt/data/ai-models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";
    int fd = open(ple_file, O_RDONLY);
    if (fd >= 0) {
        uint8_t rowbuf[72]; // 128 elems IQ4_NL = 4 * 18 = 72 bytes
        uint64_t fsz = lseek(fd, 0, SEEK_END);
        auto tp0 = std::chrono::high_resolution_clock::now();
        int n_toks = 100;
        uint64_t rng = 0x123456789ABCDEFULL;
        for (int tok = 0; tok < n_toks; ++tok) {
            for (int h = 0; h < 24; ++h) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                off_t off = (off_t)((rng % ((fsz - 4096) / 72)) * 72);
                ssize_t rd = pread(fd, rowbuf, 72, off);
                (void)rd;
            }
        }
        auto tp1 = std::chrono::high_resolution_clock::now();
        double ple_us = std::chrono::duration<double, std::micro>(tp1 - tp0).count() / n_toks;
        printf("  NVMe PLE 24x72B random pread (cold): %.1f us/tok (layer-0 budget ~250 us -> %s)\n",
               ple_us, ple_us < 250.0 ? "FULLY HIDABLE" : "NEEDS ASYNC PREFETCH + LRU");
        close(fd);
    }

    CUDA_CHECK(cudaFreeHost(h_pin));
    CUDA_CHECK(cudaFreeHost(mb_host));
    CUDA_CHECK(cudaFree(d_stage[0]));
    CUDA_CHECK(cudaFree(d_stage[1]));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
