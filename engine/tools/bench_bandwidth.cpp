// Measures what the GPU can actually read from memory, which bounds decode
// speed (bytes per token / GB/s = seconds per token).
//
//   1. Large streaming read (1 GiB) for each memory kind, workgroup size,
//      subgroup size and grid size -> best achievable GB/s.
//   2. Many small reads (sizes typical of one MoE expert matrix) issued as
//      separate dispatches with a barrier between them -> per-dispatch cost.
#include "vk/commands.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace vkc;

struct Push {
    uint32_t offset_vec4, count_vec4;
};

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    Context ctx = Context::create();
    ctx.print_memory_budget();

    const VkDeviceSize kBytes = 1ull << 30;  // 1 GiB, far larger than any cache
    const uint32_t kVec4 = (uint32_t)(kBytes / 16);
    const int kReps = 7;

    Buffer dst = Buffer::create(ctx, 1 << 20, MemKind::DeviceLocal);
    DescriptorPool dpool = DescriptorPool::create(ctx, 64, 128);
    Recorder rec = Recorder::create(ctx, 1024);

    std::printf("\n[1] streaming read of 1 GiB (median of %d)\n", kReps);
    std::printf("%-13s %5s %4s %7s %9s\n", "memory", "wg", "sg", "groups", "GB/s");
    double best = 0;
    for (MemKind kind : {MemKind::DeviceLocal, MemKind::Host, MemKind::HostCached}) {
        Buffer src = Buffer::create(ctx, kBytes, kind);
        std::memset(src.mapped, 0x5a, kBytes);
        for (uint32_t sg : {32u, 64u}) {
            for (uint32_t wg : {64u, 256u, 1024u}) {
                Pipeline p = Pipeline::create(ctx, {"bench_read.spv", 2, sizeof(Push), {wg}, sg});
                VkDescriptorSet set = dpool.bind(ctx, p, {&src, &dst});
                for (uint32_t groups : {256u, 1024u, 4096u}) {
                    Push pc{0, kVec4};
                    rec.begin(ctx);
                    for (int r = 0; r < kReps; ++r) {
                        rec.dispatch(p, set, &pc, groups);
                        rec.barrier();
                        rec.timestamp("rep");
                    }
                    rec.end();
                    rec.submit_and_wait(ctx);
                    double gbs = kBytes / median(rec.read_intervals(ctx)) / 1e9;
                    best = std::max(best, gbs);
                    std::printf("%-13s %5u %4u %7u %9.1f\n", mem_kind_name(kind), wg, sg, groups, gbs);
                }
                p.destroy(ctx);
            }
        }
        src.destroy(ctx);
    }
    std::printf("best streaming read: %.1f GB/s (theoretical LPDDR5X-7500 x128: 120 GB/s)\n", best);

    // ---- [2] many small dispatches --------------------------------------
    std::printf("\n[2] 256 small reads as separate dispatches (barrier after each)\n");
    std::printf("%10s %12s %14s\n", "bytes", "GB/s", "us/dispatch");
    Buffer src = Buffer::create(ctx, kBytes, MemKind::DeviceLocal);
    std::memset(src.mapped, 0x5a, kBytes);
    Pipeline p = Pipeline::create(ctx, {"bench_read.spv", 2, sizeof(Push), {256}, 64});
    VkDescriptorSet set = dpool.bind(ctx, p, {&src, &dst});
    for (uint32_t bytes : {64u << 10, 256u << 10, 512u << 10, 2u << 20, 8u << 20}) {
        const int n = 256;
        uint32_t vec4 = bytes / 16;
        uint32_t groups = std::max(16u, std::min(1024u, vec4 / 256 / 4));
        std::vector<double> runs;
        for (int r = 0; r < 5; ++r) {
            rec.begin(ctx);
            for (int i = 0; i < n; ++i) {
                // walk through different memory so nothing stays in cache
                Push pc{(uint32_t)((uint64_t)i * vec4 % (kVec4 - vec4)), vec4};
                rec.dispatch(p, set, &pc, groups);
                rec.barrier();
            }
            rec.timestamp("all");
            rec.end();
            rec.submit_and_wait(ctx);
            runs.push_back(rec.read_intervals(ctx)[0]);
        }
        double t = median(runs);
        std::printf("%10u %12.1f %14.2f\n", bytes, (double)bytes * n / t / 1e9, t / n * 1e6);
    }

    p.destroy(ctx);
    src.destroy(ctx);
    dst.destroy(ctx);
    rec.destroy(ctx);
    dpool.destroy(ctx);
    ctx.destroy();
    return 0;
}
