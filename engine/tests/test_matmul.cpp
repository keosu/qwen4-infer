// Batched matmul kernels (prefill) vs the per-token matvec kernels (already
// validated against gguf-py), on real tensors of every weight type:
//   plain:     Y[t] = W X[t]
//   grouped:   2 identical "experts", every token routed to both (slot 0 / 1)
//   gate+up:   one expert, gate = up = W stored back to back: silu(W x) * (W x)
//
// Usage: test_matmul MODEL-00001.gguf reference/golden/matvec
#include "model/quant.h"
#include "model/repack.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

using namespace vkc;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: test_matmul MODEL.gguf GOLDEN_DIR\n");
        return 2;
    }
    gguf::File model({argv[1]});
    Context ctx = Context::create();
    ctx.print_cooperative_matrix_properties();
    qwen4::Matvec mv;
    mv.init(ctx);
    DescriptorPool pool = DescriptorPool::create(ctx, 1024, 8192);
    Recorder rec = Recorder::create(ctx);
    std::mt19937 rng(3);
    const uint32_t T = 70, n_used = 2;  // > one token tile

    std::ifstream manifest(std::string(argv[2]) + "/manifest.txt");
    int fails = 0;
    std::printf("%-8s %-30s %6s %6s %10s %10s %10s %10s\n", "type", "tensor", "rows", "K", "plain", "grouped",
                "gate+up", "matvec x4");
    for (std::string line; std::getline(manifest, line);) {
        std::istringstream ss(line);
        std::string type, name, xf, yf;
        int expert;
        uint32_t first, rows, K;
        ss >> type >> name >> expert >> first >> rows >> K >> xf >> yf;
        const gguf::Tensor& t = model.tensor(name);
        const uint64_t row_bytes = gguf::row_bytes(t.type, K);
        const uint64_t expert_bytes = expert >= 0 ? t.dims[1] * row_bytes * (uint64_t)expert : 0;
        std::vector<uint8_t> raw(rows * row_bytes);
        model.read(t, raw.data(), expert_bytes + first * row_bytes, rows * row_bytes);
        const uint64_t mat = qwen4::packed_row_bytes(t.type, K) * rows;

        // the matrix twice, back to back (expert 0 / expert 1, or gate / up)
        Buffer w = Buffer::create(ctx, 2 * mat, MemKind::DeviceLocal);
        const uint64_t nblk = rows * K / gguf::type_info(t.type).block_elems;
        qwen4::repack_blocks(t.type, raw.data(), static_cast<uint8_t*>(w.mapped), nblk);
        std::memcpy(static_cast<char*>(w.mapped) + mat, w.mapped, mat);

        Buffer x = Buffer::create(ctx, (uint64_t)T * K * 4, MemKind::DeviceLocal);
        for (uint32_t i = 0; i < T * K; ++i) x.data<float>()[i] = std::normal_distribution<float>(0, 1)(rng);
        Buffer y_ref = Buffer::create(ctx, (uint64_t)T * rows * 4, MemKind::HostCached);
        Buffer y_mm = Buffer::create(ctx, (uint64_t)T * rows * 4, MemKind::HostCached);
        Buffer y_g = Buffer::create(ctx, (uint64_t)T * n_used * rows * 4, MemKind::HostCached);
        Buffer y_gu = Buffer::create(ctx, (uint64_t)T * n_used * rows * 4, MemKind::HostCached);
        const uint32_t n_mt = 4;  // small-batch matvec: the first 4 tokens, weights read once
        Buffer y_mt = Buffer::create(ctx, (uint64_t)n_mt * rows * 4, MemKind::HostCached);
        // groups: offs {0, T, 2T}, then expert 0's assignments (slot 0), expert 1's (slot 1)
        Buffer groups = Buffer::create(ctx, (3 + T * n_used) * 4, MemKind::DeviceLocal);
        uint32_t* g = groups.data<uint32_t>();
        g[0] = 0, g[1] = T, g[2] = 2 * T;
        for (uint32_t i = 0; i < T; ++i) g[3 + i] = i * n_used + 0, g[3 + T + i] = i * n_used + 1;
        // gate+up: a single expert (gate = first copy, up = second copy) gets every assignment
        Buffer groups1 = Buffer::create(ctx, (2 + T * n_used) * 4, MemKind::DeviceLocal);
        uint32_t* g1 = groups1.data<uint32_t>();
        g1[0] = 0, g1[1] = T * n_used;
        for (uint32_t a = 0; a < T * n_used; ++a) g1[2 + a] = a;

        qwen4::QMatrix m{t.type, K, rows, BufferRange(w, 0, mat), (uint32_t)mat};
        qwen4::QMatrix up{t.type, K, rows, BufferRange(w, mat, mat), (uint32_t)mat};
        qwen4::QMatrix both{t.type, K, rows, BufferRange(w), (uint32_t)mat};
        rec.begin(ctx);
        for (uint32_t i = 0; i < T; ++i) mv.record(ctx, rec, pool, m, x, i * K, y_ref, i * rows);
        mv.record_matmul(ctx, rec, pool, m, T, x, 0, K, y_mm, 0, rows);
        mv.record_matmul_grouped(ctx, rec, pool, both, nullptr, groups, T, 2, n_used, x, K, false, y_g, rows);
        mv.record_matmul_grouped(ctx, rec, pool, m, &up, groups1, T * n_used, 1, n_used, x, K, false, y_gu, rows);
        mv.record(ctx, rec, pool, m, x, 0, y_mt, 0, n_mt, K, rows);
        rec.end();
        rec.submit_and_wait(ctx);

        double e_mm = 0, e_g = 0, e_gu = 0, e_mt = 0, scale = 0, scale_gu = 0;
        for (uint32_t i = 0; i < T; ++i)
            for (uint32_t r = 0; r < rows; ++r) {
                const float ref = y_ref.data<float>()[i * rows + r];
                const float gu = ref / (1.0f + std::exp(-ref)) * ref;
                scale = std::max(scale, (double)std::fabs(ref));
                scale_gu = std::max(scale_gu, (double)std::fabs(gu));
                e_mm = std::max(e_mm, (double)std::fabs(y_mm.data<float>()[i * rows + r] - ref));
                if (i < n_mt) e_mt = std::max(e_mt, (double)std::fabs(y_mt.data<float>()[i * rows + r] - ref));
                for (uint32_t sl = 0; sl < n_used; ++sl) {
                    e_g = std::max(e_g, (double)std::fabs(y_g.data<float>()[(i * n_used + sl) * rows + r] - ref));
                    e_gu = std::max(e_gu, (double)std::fabs(y_gu.data<float>()[(i * n_used + sl) * rows + r] - gu));
                }
            }
        e_mm /= scale, e_g /= scale, e_gu /= scale_gu, e_mt /= scale;
        const double tol = mv.coop() ? 2e-3 : 1e-4;  // cooperative matrices take f16 inputs
        const bool ok = e_mm < tol && e_g < tol && e_gu < tol && e_mt < 1e-4;
        fails += !ok;
        std::printf("%-8s %-30s %6u %6u %10.1e %10.1e %10.1e %10.1e %s\n", type.c_str(), name.c_str(), rows, K, e_mm,
                    e_g, e_gu, e_mt, ok ? "ok" : "FAIL");
        for (Buffer* b : {&w, &x, &y_ref, &y_mm, &y_g, &y_gu, &y_mt, &groups, &groups1}) b->destroy(ctx);
    }
    mv.destroy(ctx);
    pool.destroy(ctx);
    rec.destroy(ctx);
    ctx.destroy();
    std::printf("%s\n", fails ? "SOME MATMUL TESTS FAILED" : "batched matmul matches the per-token matvec");
    return fails ? 1 : 0;
}
