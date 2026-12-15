// Checks every quantized matvec kernel against vectors produced by
// reference/gen_matvec_tests.py (y = dequant(W) @ x in float64 via gguf-py).
//
// Usage: test_matvec MODEL-00001.gguf reference/golden/matvec
#include "model/quant.h"
#include "model/repack.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

using namespace vkc;

static std::vector<float> read_floats(const std::string& path, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4)))
        throw std::runtime_error("cannot read " + path);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: test_matvec MODEL.gguf GOLDEN_DIR\n");
        return 2;
    }
    gguf::File model({argv[1]});
    const std::string dir = argv[2];

    Context ctx = Context::create();
    qwen4::Matvec mv;
    mv.init(ctx);
    DescriptorPool pool = DescriptorPool::create(ctx, 64, 256);
    Recorder rec = Recorder::create(ctx);

    std::ifstream manifest(dir + "/manifest.txt");
    std::string line;
    int failures = 0;
    std::printf("%-8s %-32s %6s %6s %12s %s\n", "type", "tensor", "rows", "K", "max rel err", "");
    while (std::getline(manifest, line)) {
        std::istringstream ss(line);
        std::string type, name, xf, yf;
        int expert;
        uint32_t first, rows, K;
        ss >> type >> name >> expert >> first >> rows >> K >> xf >> yf;
        const gguf::Tensor& t = model.tensor(name);
        const uint64_t row_bytes = gguf::row_bytes(t.type, K);
        const uint64_t expert_bytes = expert >= 0 ? t.dims[1] * row_bytes * (uint64_t)expert : 0;

        // read the raw ggml rows, then repack into the GPU layout
        std::vector<uint8_t> raw(rows * row_bytes);
        model.read(t, raw.data(), expert_bytes + first * row_bytes, rows * row_bytes);
        const uint64_t packed = qwen4::packed_row_bytes(t.type, K) * rows;
        Buffer w = Buffer::create(ctx, packed, MemKind::DeviceLocal);
        qwen4::repack_blocks(t.type, raw.data(), static_cast<uint8_t*>(w.mapped),
                             rows * K / gguf::type_info(t.type).block_elems);
        auto xv = read_floats(dir + "/" + xf, K);
        auto yv = read_floats(dir + "/" + yf, rows);
        Buffer x = Buffer::create(ctx, K * 4, MemKind::DeviceLocal);
        Buffer y = Buffer::create(ctx, rows * 4, MemKind::HostCached);
        std::memcpy(x.mapped, xv.data(), K * 4);
        std::memset(y.mapped, 0, rows * 4);

        qwen4::QMatrix m{t.type, K, rows, BufferRange(w)};
        rec.begin(ctx);
        mv.record(ctx, rec, pool, m, x, 0, y, 0);
        rec.end();
        rec.submit_and_wait(ctx);

        double max_err = 0, max_ref = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            max_err = std::max(max_err, (double)std::fabs(y.data<float>()[i] - yv[i]));
            max_ref = std::max(max_ref, (double)std::fabs(yv[i]));
        }
        const double rel = max_err / std::max(max_ref, 1e-12);
        const bool ok = rel < 1e-4;
        failures += !ok;
        std::printf("%-8s %-32s %6u %6u %12.2e %s\n", type.c_str(), name.c_str(), rows, K, rel,
                    ok ? "ok" : "FAIL");

        // Expert-id variant: the matrix sits in expert slot 1 (slot 0 is zeros);
        // two slots both select expert 1 and share x -> both outputs must match.
        {
            const uint64_t mat = packed;
            Buffer w2 = Buffer::create(ctx, 2 * mat, MemKind::DeviceLocal);
            std::memset(w2.mapped, 0, mat);
            std::memcpy(static_cast<char*>(w2.mapped) + mat, w.mapped, mat);
            Buffer ids = Buffer::create(ctx, 8, MemKind::DeviceLocal);
            ids.data<uint32_t>()[0] = ids.data<uint32_t>()[1] = 1;
            Buffer y2 = Buffer::create(ctx, 2 * rows * 4, MemKind::HostCached);
            qwen4::QMatrix me{t.type, K, rows, BufferRange(w2), (uint32_t)mat};
            rec.begin(ctx);
            mv.record_id(ctx, rec, pool, me, ids, 0, 2, x, 0, 0, y2, 0, rows);
            rec.end();
            rec.submit_and_wait(ctx);
            double err2 = 0;
            for (uint32_t i = 0; i < 2 * rows; ++i)
                err2 = std::max(err2, (double)std::fabs(y2.data<float>()[i] - yv[i % rows]));
            const double rel2 = err2 / std::max(max_ref, 1e-12);
            const bool ok2 = rel2 < 1e-4;
            failures += !ok2;
            std::printf("%-8s %-32s %6u %6u %12.2e %s\n", (type + "_id").c_str(), name.c_str(), rows,
                        K, rel2, ok2 ? "ok" : "FAIL");
            w2.destroy(ctx);
            ids.destroy(ctx);
            y2.destroy(ctx);
        }
        w.destroy(ctx);
        x.destroy(ctx);
        y.destroy(ctx);
    }

    mv.destroy(ctx);
    pool.destroy(ctx);
    rec.destroy(ctx);
    ctx.destroy();
    std::printf("%s\n", failures ? "SOME TESTS FAILED" : "all matvec kernels match the reference");
    return failures ? 1 : 0;
}
