// Bandwidth of each matvec kernel on the shapes used by the model.
// Weights are random bytes (fine for timing: every bit pattern decodes).
//
// Usage: bench_matvec [type-filter]
#include "model/quant.h"
#include "model/repack.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>

using namespace vkc;
using gguf::Type;

struct Shape {
    Type type;
    uint32_t K, N, slots;  // slots > 0: expert-id variant with that many experts selected
    const char* what;
};

int run(int argc, char** argv) {
    const std::string filter = argc > 1 ? argv[1] : "";
    const std::vector<Shape> shapes = {
        {Type::IQ4_XS, 2048, 12288, 0, "GDN qkvz"},
        {Type::Q4_K, 4096, 2048, 0, "GDN out"},
        {Type::Q5_K, 4096, 2048, 0, "GDN out"},
        {Type::Q6_K, 2048, 65536, 0, "LM head (part)"},
        {Type::Q8_0, 8192, 260, 0, "hc down"},
        {Type::Q8_0, 256, 8192, 0, "hc up"},
        {Type::Q8_0, 2048, 512, 0, "shared gate/up"},
        {Type::F32, 2048, 256, 0, "router"},
        {Type::BF16, 2048, 512, 0, "attn k/v"},
        {Type::IQ2_XXS, 2048, 512, 8, "expert gate/up"},
        {Type::IQ2_XS, 2048, 512, 8, "expert gate/up"},
        {Type::IQ2_S, 2048, 512, 8, "expert gate/up"},
        {Type::IQ3_XXS, 2048, 512, 8, "expert gate/up"},
        {Type::IQ3_S, 2048, 512, 8, "expert gate/up"},
        {Type::IQ1_M, 2048, 512, 8, "expert gate/up"},
        {Type::IQ3_S, 512, 2048, 8, "expert down"},
        {Type::IQ3_XXS, 512, 2048, 8, "expert down"},
        {Type::IQ2_S, 512, 2048, 8, "expert down"},
    };

    Context ctx = Context::create();
    qwen4::Matvec mv;
    mv.init(ctx);
    DescriptorPool pool = DescriptorPool::create(ctx, 4096, 20480);
    Recorder rec = Recorder::create(ctx, 64);
    std::mt19937 rng(1);

    std::printf("%-8s %-16s %6s %6s %5s %9s %9s %8s\n", "type", "use", "K", "N", "slots", "MB read", "us", "GB/s");
    for (const Shape& s : shapes) {
        const char* tname = gguf::type_info(s.type).name;
        if (!filter.empty() && filter != tname) continue;
        const uint32_t n_mats = s.slots ? 64 : 1;  // experts in the stacked tensor
        const uint64_t mat_bytes = qwen4::packed_row_bytes(s.type, s.K) * s.N;
        Buffer w = Buffer::create(ctx, mat_bytes * n_mats, MemKind::DeviceLocal);
        auto* p = static_cast<uint32_t*>(w.mapped);
        for (uint64_t i = 0; i < w.size / 4; ++i) p[i] = rng() & 0x3BFF3BFFu;  // small finite f16 values
        Buffer x = Buffer::create(ctx, (uint64_t)s.K * 4 * std::max(1u, s.slots), MemKind::DeviceLocal);
        std::memset(x.mapped, 0, x.size);
        Buffer y = Buffer::create(ctx, (uint64_t)s.N * 4 * std::max(1u, s.slots), MemKind::DeviceLocal);
        Buffer ids = Buffer::create(ctx, 64, MemKind::DeviceLocal);
        for (uint32_t i = 0; i < 16; ++i) ids.data<uint32_t>()[i] = (i * 7) % n_mats;

        qwen4::QMatrix m{s.type, s.K, s.N, BufferRange(w), (uint32_t)mat_bytes};
        const int reps = 20;
        rec.begin(ctx);
        for (int r = 0; r < reps; ++r) {
            if (s.slots) mv.record_id(ctx, rec, pool, m, ids, 0, s.slots, x, 0, s.K, y, 0, s.N);
            else mv.record(ctx, rec, pool, m, x, 0, y, 0);
            rec.barrier();
            rec.timestamp("rep");
        }
        rec.end();
        rec.submit_and_wait(ctx);
        auto t = rec.read_intervals(ctx);
        std::sort(t.begin(), t.end());
        const double sec = t[t.size() / 2];
        const double bytes = (double)mat_bytes * std::max(1u, s.slots);
        std::printf("%-8s %-16s %6u %6u %5u %9.2f %9.1f %8.1f\n", tname, s.what, s.K, s.N, s.slots,
                    bytes / 1e6, sec * 1e6, bytes / sec / 1e9);
        w.destroy(ctx);
        x.destroy(ctx);
        y.destroy(ctx);
        ids.destroy(ctx);
    }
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
