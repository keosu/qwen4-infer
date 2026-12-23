// What HIP gets out of this GPU, for comparison with the Vulkan numbers
// (engine/tools/bench_bandwidth):
//   1. device properties (CUs, LDS per workgroup, wave size)
//   2. streaming read bandwidth (the same kernel shape as shaders/bench_read.comp)
//   3. 256 small reads as separate launches (per-launch cost; decode runs ~1000 dispatches per token)
//   4. launch overhead of empty kernels: stream vs graph replay
//   5. WMMA f16 peak (16x16x16, independent accumulator chains)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        hipError_t e_ = (x);                                                                       \
        if (e_ != hipSuccess) {                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

__global__ void read_kernel(const uint4* __restrict__ src, uint32_t* dst, uint32_t off, uint32_t count) {
    uint32_t stride = gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 v = src[off + i];
        acc.x ^= v.x, acc.y ^= v.y, acc.z ^= v.z, acc.w ^= v.w;
    }
    uint32_t v = acc.x ^ acc.y ^ acc.z ^ acc.w;
    if (v == 0x9e3779b9u) dst[blockIdx.x] = v;
}

__global__ void empty_kernel(uint32_t* dst) {
    if (threadIdx.x == 999999) dst[0] = 1;
}

__global__ void wmma_loop(float* out, int iters) {
    half16 a, b;
    for (int i = 0; i < 16; ++i) a[i] = (_Float16)(threadIdx.x * 0.001f + i), b[i] = (_Float16)(i * 0.01f);
    float8 c[4] = {};
    for (int it = 0; it < iters; ++it)
#pragma unroll
        for (int j = 0; j < 4; ++j) c[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[j]);
    float s = 0;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 8; ++i) s += c[j][i];
    if (s == 12345.f) out[threadIdx.x] = s;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    hipDeviceProp_t p;
    CHECK(hipGetDeviceProperties(&p, 0));
    std::printf("%s (%s): %d CUs (WGPs), wave %d, LDS %zu B per workgroup / %zu per CU, %d MHz\n", p.name, p.gcnArchName,
                p.multiProcessorCount, p.warpSize, p.sharedMemPerBlock, p.maxSharedMemoryPerMultiProcessor,
                p.clockRate / 1000);

    const size_t kBytes = 1ull << 30;
    const uint32_t kVec4 = (uint32_t)(kBytes / 16);
    uint4* src;
    uint32_t* dst;
    CHECK(hipMalloc(&src, kBytes));
    CHECK(hipMalloc(&dst, 1 << 20));
    CHECK(hipMemset(src, 0x5a, kBytes));
    hipEvent_t e0, e1;
    CHECK(hipEventCreate(&e0));
    CHECK(hipEventCreate(&e1));
    auto elapsed = [&] {
        CHECK(hipEventSynchronize(e1));
        float ms;
        CHECK(hipEventElapsedTime(&ms, e0, e1));
        return ms / 1e3;
    };

    double best = 0;
    for (int wg : {256, 1024})
        for (int groups : {1024, 4096}) {
            std::vector<double> t;
            for (int r = 0; r < 7; ++r) {
                CHECK(hipEventRecord(e0));
                read_kernel<<<groups, wg>>>(src, dst, 0, kVec4);
                CHECK(hipEventRecord(e1));
                t.push_back(elapsed());
            }
            best = std::max(best, kBytes / median(t) / 1e9);
        }
    std::printf("streaming read of 1 GiB: %.1f GB/s\n", best);

    std::printf("256 small reads, back to back:\n");
    for (uint32_t bytes : {64u << 10, 256u << 10, 2u << 20}) {
        const uint32_t vec4 = bytes / 16, groups = std::max(16u, std::min(1024u, vec4 / 256 / 4));
        std::vector<double> runs;
        for (int r = 0; r < 5; ++r) {
            CHECK(hipEventRecord(e0));
            for (int i = 0; i < 256; ++i)
                read_kernel<<<groups, 256>>>(src, dst, (uint32_t)((uint64_t)i * vec4 % (kVec4 - vec4)), vec4);
            CHECK(hipEventRecord(e1));
            runs.push_back(elapsed());
        }
        const double t = median(runs);
        std::printf("  %8u bytes: %6.1f GB/s, %5.2f us per launch\n", bytes, (double)bytes * 256 / t / 1e9, t / 256 * 1e6);
    }

    hipStream_t s;
    CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    for (int warm = 0; warm < 2; ++warm) {
        auto c0 = std::chrono::steady_clock::now();
        CHECK(hipEventRecord(e0, s));
        for (int i = 0; i < 1000; ++i) empty_kernel<<<1, 64, 0, s>>>(dst);
        CHECK(hipEventRecord(e1, s));
        const double gpu = elapsed();
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
        if (warm) std::printf("1000 empty kernels on a stream: %.2f us each (GPU), %.2f us (wall)\n", gpu * 1e3, wall * 1e3);
    }
    hipGraph_t g;
    hipGraphExec_t ge;
    CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    for (int i = 0; i < 1000; ++i) empty_kernel<<<1, 64, 0, s>>>(dst);
    CHECK(hipStreamEndCapture(s, &g));
    CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int warm = 0; warm < 3; ++warm) {
        auto c0 = std::chrono::steady_clock::now();
        CHECK(hipEventRecord(e0, s));
        CHECK(hipGraphLaunch(ge, s));
        CHECK(hipEventRecord(e1, s));
        const double gpu = elapsed();
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
        if (warm == 2) std::printf("the same as a graph: %.2f us each (GPU), %.2f us (wall)\n", gpu * 1e3, wall * 1e3);
    }

    const int iters = 4096, blocks = 256, threads = 256;
    wmma_loop<<<blocks, threads>>>((float*)dst, iters);
    CHECK(hipEventRecord(e0));
    wmma_loop<<<blocks, threads>>>((float*)dst, iters);
    CHECK(hipEventRecord(e1));
    const double t = elapsed();
    std::printf("WMMA f16 16x16x16: %.1f TFLOPS\n", (double)blocks * (threads / 32) * iters * 4 * 8192 / t / 1e12);
    return 0;
}
