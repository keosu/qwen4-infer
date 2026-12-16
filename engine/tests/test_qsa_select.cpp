// qsa_select.comp vs a CPU reference (stable descending sort of block scores,
// first max_blocks blocks, then the incomplete tail), on score distributions
// with many exact zeros and ties.
#include "vk/commands.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

using namespace vkc;

struct Push { uint32_t kpool, max_blocks; };

int main() {
    Context ctx = Context::create();
    const uint32_t kpool = 4, max_blocks = 512, max_ctx = 65536;
    Pipeline p = Pipeline::create(ctx, {"qsa_select.spv", 4, sizeof(Push), {}, 64});
    Buffer scores = Buffer::create(ctx, max_ctx / kpool * 4, MemKind::DeviceLocal);
    Buffer list = Buffer::create(ctx, (max_blocks + 1) * kpool * 4, MemKind::HostCached);
    Buffer count = Buffer::create(ctx, 16, MemKind::HostCached);
    Buffer params = Buffer::create(ctx, 16, MemKind::DeviceLocal);
    DescriptorPool pool = DescriptorPool::create(ctx, 4, 16);
    VkDescriptorSet set = pool.bind(ctx, p, {scores, list, count, params});
    Recorder rec = Recorder::create(ctx);
    std::mt19937 rng(42);

    int fails = 0;
    for (uint32_t n_tok : {5u, 2051u, 2052u, 2055u, 5003u, 40001u, 65535u}) {
        for (int dist = 0; dist < 3; ++dist) {
            const uint32_t n_blocks = n_tok / kpool;
            std::vector<float> s(n_blocks);
            for (auto& v : s) {
                const float u = std::uniform_real_distribution<float>(0, 1)(rng);
                v = dist == 0 ? u                                     // distinct
                  : dist == 1 ? (u < 0.7f ? 0.0f : u)                 // mostly zeros
                              : (float)(int)(u * 8) / 8.0f;           // heavy ties
            }
            std::memcpy(scores.mapped, s.data(), s.size() * 4);
            params.data<uint32_t>()[0] = n_tok - 1;
            params.data<uint32_t>()[1] = n_tok;
            Push pc{kpool, max_blocks};
            rec.begin(ctx);
            rec.dispatch(p, set, &pc, 1);
            rec.end();
            rec.submit_and_wait(ctx);

            // CPU reference
            std::vector<uint32_t> want;
            if (n_blocks <= max_blocks) {
                want.resize(n_tok);
                std::iota(want.begin(), want.end(), 0u);
            } else {
                std::vector<uint32_t> idx(n_blocks);
                std::iota(idx.begin(), idx.end(), 0u);
                std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return s[a] > s[b]; });
                idx.resize(max_blocks);
                std::sort(idx.begin(), idx.end());
                for (uint32_t b : idx)
                    for (uint32_t j = 0; j < kpool; ++j) want.push_back(b * kpool + j);
                for (uint32_t t = n_blocks * kpool; t < n_tok; ++t) want.push_back(t);
            }
            const uint32_t got_n = count.data<uint32_t>()[0];
            std::vector<uint32_t> got(list.data<uint32_t>(), list.data<uint32_t>() + std::min<uint32_t>(got_n, (uint32_t)want.size()));
            const bool ok = got_n == want.size() && got == want;
            fails += !ok;
            std::printf("n_tok %6u dist %d: %u positions %s\n", n_tok, dist, got_n, ok ? "ok" : "MISMATCH");
        }
    }
    p.destroy(ctx);
    for (Buffer* b : {&scores, &list, &count, &params}) b->destroy(ctx);
    pool.destroy(ctx);
    rec.destroy(ctx);
    ctx.destroy();
    std::printf("%s\n", fails ? "SELECTION TESTS FAILED" : "block selection matches the CPU reference");
    return fails ? 1 : 0;
}
