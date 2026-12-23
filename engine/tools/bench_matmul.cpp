// Speed of the batched (prefill) matmul kernels on the model's shapes: the MoE
// expert matmuls grouped by expert (a 1024-token chunk, every token routed to
// 8 of 256 experts at random) and the dense matmuls. Weights are random bytes
// with a small f16 scale (timing does not depend on the values).
//
// Usage: bench_matmul [type-filter]
#include "model/quant.h"
#include "model/repack.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>

using namespace vkc;
using gguf::Type;

namespace {

struct Shape {
    Type type;
    uint32_t K, N;
    enum Kind { Dense, GateUp, Down } kind;
    const char* what;
};

constexpr uint32_t kT = 1024, kUsed = 8, kExperts = 256;

// Every token picks kUsed distinct experts; returns groups = offs[kExperts + 1]
// then the assignment list ordered by expert (the layout moe_group.comp writes).
std::vector<uint32_t> random_groups(std::mt19937& rng, uint32_t& max_items) {
    std::vector<uint32_t> ids(kT * kUsed);
    std::vector<uint32_t> p(kExperts);
    for (uint32_t t = 0; t < kT; ++t) {
        for (uint32_t i = 0; i < kExperts; ++i) p[i] = i;
        for (uint32_t s = 0; s < kUsed; ++s) {
            std::swap(p[s], p[s + rng() % (kExperts - s)]);
            ids[t * kUsed + s] = p[s];
        }
    }
    std::vector<uint32_t> groups(kExperts + 1 + kT * kUsed), cnt(kExperts);
    for (uint32_t id : ids) cnt[id]++;
    uint32_t run = 0;
    max_items = 0;
    for (uint32_t e = 0; e < kExperts; ++e) {
        groups[e] = run;
        run += cnt[e];
        max_items = std::max(max_items, cnt[e]);
        cnt[e] = 0;
    }
    groups[kExperts] = run;
    for (uint32_t a = 0; a < kT * kUsed; ++a) groups[kExperts + 1 + groups[ids[a]] + cnt[ids[a]]++] = a;
    return groups;
}

}  // namespace

int run(int argc, char** argv) {
    const std::string filter = argc > 1 ? argv[1] : "";
    const std::vector<Shape> shapes = {
        {Type::IQ3_S, 2048, 512, Shape::GateUp, "expert gate+up"},
        {Type::IQ3_S, 512, 2048, Shape::Down, "expert down"},
        {Type::IQ3_XXS, 2048, 512, Shape::GateUp, "expert gate+up"},
        {Type::IQ3_XXS, 512, 2048, Shape::Down, "expert down"},
        {Type::IQ2_S, 2048, 512, Shape::GateUp, "expert gate+up"},
        {Type::IQ2_S, 512, 2048, Shape::Down, "expert down"},
        {Type::IQ4_XS, 2048, 12288, Shape::Dense, "GDN qkvz"},
        {Type::Q5_K, 4096, 2048, Shape::Dense, "GDN out"},
        {Type::Q8_0, 2048, 512, Shape::Dense, "shared gate/up"},
    };

    Context ctx = Context::create();
    qwen4::Matvec mv;
    mv.init(ctx);
    DescriptorPool pool = DescriptorPool::create(ctx, 4096, 20480);
    Recorder rec = Recorder::create(ctx, 64);
    std::mt19937 rng(7);
    uint32_t max_items = 0;
    const std::vector<uint32_t> g = random_groups(rng, max_items);
    Buffer groups = Buffer::create(ctx, g.size() * 4, MemKind::DeviceLocal);
    std::memcpy(groups.mapped, g.data(), g.size() * 4);

    std::printf("%u tokens, MoE: %u of %u experts per token (at most %u tokens per expert), %s\n", kT, kUsed,
                kExperts, max_items, mv.coop() ? "cooperative matrices" : "fp32 tiled");
    std::printf("%-8s %-16s %6s %6s %9s %9s %8s %8s\n", "type", "use", "K", "N", "MB", "ms", "TFLOPS", "GB/s");
    for (const Shape& s : shapes) {
        const char* tname = gguf::type_info(s.type).name;
        if (!filter.empty() && filter != tname) continue;
        const uint32_t n_mats = s.kind == Shape::Dense ? 1 : s.kind == Shape::GateUp ? 2 * kExperts : kExperts;
        const uint64_t mat_bytes = qwen4::packed_row_bytes(s.type, s.K) * s.N;
        Buffer w = Buffer::create(ctx, mat_bytes * n_mats, MemKind::DeviceLocal);
        auto* p = static_cast<uint32_t*>(w.mapped);
        for (uint64_t i = 0; i < w.size / 4; ++i) p[i] = rng() & 0x3BFF3BFFu;  // small finite f16 values
        const uint32_t x_rows = s.kind == Shape::Down ? kT * kUsed : kT;
        const uint32_t y_rows = s.kind == Shape::Dense ? kT : kT * kUsed;
        Buffer x = Buffer::create(ctx, (uint64_t)x_rows * s.K * 4, MemKind::DeviceLocal);
        auto* xf = static_cast<float*>(x.mapped);
        for (uint64_t i = 0; i < (uint64_t)x_rows * s.K; ++i) xf[i] = (float)(rng() % 2001) / 1000.0f - 1.0f;
        Buffer y = Buffer::create(ctx, (uint64_t)y_rows * s.N * 4, MemKind::DeviceLocal);

        const uint64_t expert_bytes = s.kind == Shape::Dense ? mat_bytes : mat_bytes * kExperts;
        const qwen4::QMatrix m{s.type, s.K, s.N, BufferRange(w, 0, expert_bytes), (uint32_t)mat_bytes};
        const qwen4::QMatrix up{s.type, s.K, s.N, BufferRange(w, expert_bytes, expert_bytes), (uint32_t)mat_bytes};
        const int reps = 10;
        rec.begin(ctx);
        for (int r = 0; r < reps; ++r) {
            if (s.kind == Shape::Dense) mv.record_matmul(ctx, rec, pool, m, kT, x, 0, s.K, y, 0, s.N);
            else if (s.kind == Shape::GateUp)
                mv.record_matmul_grouped(ctx, rec, pool, m, &up, groups, kT, kExperts, kUsed, x, s.K, false, y, s.N);
            else mv.record_matmul_grouped(ctx, rec, pool, m, nullptr, groups, kT, kExperts, kUsed, x, s.K, true, y, s.N);
            rec.barrier();
            rec.timestamp("rep");
        }
        rec.end();
        rec.submit_and_wait(ctx);
        auto t = rec.read_intervals(ctx);
        std::sort(t.begin(), t.end());
        const double sec = t[t.size() / 2];
        const double rows_x_tokens = (double)s.N * (s.kind == Shape::Dense ? kT : kT * kUsed);
        const double flops = 2.0 * s.K * rows_x_tokens * (s.kind == Shape::GateUp ? 2 : 1);
        const double bytes = (double)mat_bytes * n_mats;
        std::printf("%-8s %-16s %6u %6u %9.1f %9.3f %8.2f %8.1f\n", tname, s.what, s.K, s.N, bytes / 1e6, sec * 1e3,
                    flops / sec / 1e12, bytes / sec / 1e9);
        w.destroy(ctx);
        x.destroy(ctx);
        y.destroy(ctx);
    }
    groups.destroy(ctx);
    mv.destroy(ctx);
    pool.destroy(ctx);
    rec.destroy(ctx);
    ctx.destroy();
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
