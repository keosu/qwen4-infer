// Speed and correctness of the HIP MoE matmuls (moe_matmul.hip) for IQ3_S / IQ3_XXS
// on the shapes of a 1024-token prefill chunk (random weights, every token routed
// to 8 of 256 experts at random: the same setup as engine/tools/bench_matmul), for
// several tile shapes (NW waves x 16 rows, NTG groups of 16 tokens); checked
// against a CPU dequantization. Usage: bench_moe [iq3_s|iq3_xxs]
#define QWEN4_MOE_NO_ENTRIES
#include "moe_matmul.hip"
#include "../../engine/src/model/iq_tables.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        hipError_t e_ = (x);                                                                       \
        if (e_ != hipSuccess) {                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

template <class F, int NW, int NTG, bool GU>
__global__ void __launch_bounds__(NW * 32) kern(MoeArgs a) { moe_mm<F, NW, NTG, GU>(a); }

static float f16f(uint16_t h) {
    _Float16 v;
    std::memcpy(&v, &h, 2);
    return (float)v;
}
static uint32_t ksign_h(uint32_t s7) { return s7 | ((__builtin_popcount(s7) & 1u) << 7); }

static void deq(bool xxs, const uint8_t* blk, float* out) {
    const float d = f16f(*(const uint16_t*)blk);
    for (int s = 0; s < 8; ++s) {
        if (!xxs) {
            const uint32_t nib = (blk[108 + s / 2] >> (4 * (s & 1))) & 0xF;
            const float db = d * (1 + 2 * nib);
            const uint8_t* qs = blk + 4 + 8 * s;
            const uint32_t qh = blk[68 + s];
            const uint8_t* signs = blk + 76 + 4 * s;
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = qwen4::iq::iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
                const uint32_t g2 = qwen4::iq::iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
                for (int j = 0; j < 4; ++j) {
                    out[s * 32 + l * 8 + j] = db * ((g1 >> (8 * j)) & 0xFF) * ((signs[l] >> j) & 1 ? -1.f : 1.f);
                    out[s * 32 + l * 8 + 4 + j] = db * ((g2 >> (8 * j)) & 0xFF) * ((signs[l] >> (4 + j)) & 1 ? -1.f : 1.f);
                }
            }
        } else {
            uint32_t a;
            std::memcpy(&a, blk + 68 + 4 * s, 4);
            const float db = d * (0.5f + (a >> 28)) * 0.5f;
            const uint8_t* q = blk + 4 + 8 * s;
            for (int l = 0; l < 4; ++l) {
                const uint32_t sg = ksign_h((a >> (7 * l)) & 127);
                const uint32_t g1 = qwen4::iq::iq3xxs_grid[q[2 * l]], g2 = qwen4::iq::iq3xxs_grid[q[2 * l + 1]];
                for (int j = 0; j < 4; ++j) {
                    out[s * 32 + l * 8 + j] = db * ((g1 >> (8 * j)) & 0xFF) * ((sg >> j) & 1 ? -1.f : 1.f);
                    out[s * 32 + l * 8 + 4 + j] = db * ((g2 >> (8 * j)) & 0xFF) * ((sg >> (4 + j)) & 1 ? -1.f : 1.f);
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    const std::string fmt = argc > 1 ? argv[1] : "iq3_s";
    const bool xxs = fmt == "iq3_xxs";
    const uint32_t bb = xxs ? 100 : 112;
    const uint32_t T = 1024, n_used = 8, n_expert = 256;
    std::mt19937 rng(7);
    std::vector<uint32_t> ids(T * n_used);
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<uint32_t> p(n_expert);
        for (uint32_t i = 0; i < n_expert; ++i) p[i] = i;
        for (uint32_t s = 0; s < n_used; ++s) {
            std::swap(p[s], p[s + rng() % (n_expert - s)]);
            ids[t * n_used + s] = p[s];
        }
    }
    std::vector<uint32_t> groups(n_expert + 1 + T * n_used), cnt(n_expert);
    for (uint32_t id : ids) cnt[id]++;
    uint32_t run_ = 0, max_items = 0;
    for (uint32_t e = 0; e < n_expert; ++e) groups[e] = run_, run_ += cnt[e], max_items = std::max(max_items, cnt[e]), cnt[e] = 0;
    groups[n_expert] = run_;
    for (uint32_t as = 0; as < T * n_used; ++as) groups[n_expert + 1 + groups[ids[as]] + cnt[ids[as]]++] = as;

    uint32_t *dgroups, *dgrid;
    CHECK(hipMalloc(&dgroups, groups.size() * 4));
    CHECK(hipMemcpy(dgroups, groups.data(), groups.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&dgrid, 512 * 4));
    CHECK(hipMemcpy(dgrid, xxs ? (const void*)qwen4::iq::iq3xxs_grid : (const void*)qwen4::iq::iq3s_grid, xxs ? 1024 : 2048, hipMemcpyHostToDevice));
    hipEvent_t e0, e1;
    CHECK(hipEventCreate(&e0));
    CHECK(hipEventCreate(&e1));

    for (int gu = 1; gu >= 0; --gu) {
        const uint32_t K = gu ? 2048 : 512, N = gu ? 512 : 2048;
        const uint32_t row_bytes = K / 256 * bb, mat_bytes = row_bytes * N;
        const size_t wbytes = (size_t)mat_bytes * n_expert * (gu ? 2 : 1);
        std::vector<uint8_t> w(wbytes);
        for (size_t i = 0; i + 4 <= wbytes; i += 4) {
            uint32_t v = rng();
            std::memcpy(&w[i], &v, 4);
        }
        for (size_t b = 0; b < wbytes / bb; ++b) {
            uint16_t d = 0x1c00 + (rng() & 0x3ff);
            std::memcpy(&w[b * bb], &d, 2);
            w[b * bb + 2] = w[b * bb + 3] = 0;
        }
        const uint32_t x_rows = gu ? T : T * n_used;
        std::vector<float> x((size_t)x_rows * K);
        for (auto& v : x) v = std::normal_distribution<float>(0, 1)(rng);
        uint8_t* dw;
        float *dx, *dy;
        CHECK(hipMalloc(&dw, wbytes));
        CHECK(hipMalloc(&dx, x.size() * 4));
        CHECK(hipMalloc(&dy, (size_t)T * n_used * N * 4));
        CHECK(hipMemcpy(dw, w.data(), wbytes, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        MoeArgs a{(uint64_t)dw, (uint64_t)dx, (uint64_t)dy, (uint64_t)dgroups, (uint64_t)dgrid, K, N, K, N, mat_bytes, n_used,
                  gu ? 0u : 1u, (uint32_t)(mat_bytes * n_expert), n_expert};
        const double flops = 2.0 * T * n_used * K * N * (gu ? 2 : 1);
        std::printf("%s %s: max %u tokens per expert\n", fmt.c_str(), gu ? "gate+up" : "down", max_items);
        auto bench = [&](auto k, const char* name, uint32_t BM, uint32_t BN, uint32_t zbound) {
            dim3 grid((N + BM - 1) / BM, n_expert, (zbound + BN - 1) / BN);
            std::vector<float> t;
            for (int r = 0; r < 9; ++r) {
                CHECK(hipEventRecord(e0));
                k<<<grid, BM * 2>>>(a);
                CHECK(hipEventRecord(e1));
                CHECK(hipEventSynchronize(e1));
                float ms;
                CHECK(hipEventElapsedTime(&ms, e0, e1));
                t.push_back(ms);
            }
            std::sort(t.begin(), t.end());
            std::printf("  %-14s z<=%4u: %7.3f ms  %5.2f TFLOPS\n", name, zbound, t[4], flops / t[4] / 1e9);
        };
#define B(NW, NTG)                                                                                              \
    if (xxs) {                                                                                                  \
        auto k = gu ? kern<Iq3Xxs, NW, NTG, true> : kern<Iq3Xxs, NW, NTG, false>;                               \
        bench(k, "NW" #NW " NTG" #NTG, 16 * NW, 16 * NTG, max_items);                                           \
        bench(k, "NW" #NW " NTG" #NTG, 16 * NW, 16 * NTG, T);                                                   \
    } else {                                                                                                    \
        auto k = gu ? kern<Iq3S, NW, NTG, true> : kern<Iq3S, NW, NTG, false>;                                   \
        bench(k, "NW" #NW " NTG" #NTG, 16 * NW, 16 * NTG, max_items);                                           \
        bench(k, "NW" #NW " NTG" #NTG, 16 * NW, 16 * NTG, T);                                                   \
    }
        B(8, 2) B(8, 4) B(16, 4) B(4, 4)
        std::vector<float> y((size_t)T * n_used * N);
        CHECK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
        double max_err = 0, max_ref = 0;
        std::vector<float> wr(K), ur(K);
        for (uint32_t as = 0; as < T * n_used; as += 97) {
            const uint32_t e = ids[as];
            const float* xr = x.data() + (size_t)(gu ? as / n_used : as) * K;
            for (uint32_t row = 0; row < N; row += 7) {
                const uint8_t* p = w.data() + (size_t)e * mat_bytes + (size_t)row * row_bytes;
                for (uint32_t b = 0; b < K / 256; ++b) deq(xxs, p + b * bb, wr.data() + b * 256);
                double g = 0, u = 0;
                for (uint32_t k = 0; k < K; ++k) g += (double)wr[k] * xr[k];
                if (gu) {
                    for (uint32_t b = 0; b < K / 256; ++b) deq(xxs, p + (size_t)mat_bytes * n_expert + b * bb, ur.data() + b * 256);
                    for (uint32_t k = 0; k < K; ++k) u += (double)ur[k] * xr[k];
                    g = g / (1 + std::exp(-g)) * u;
                }
                max_ref = std::max(max_ref, std::fabs(g));
                max_err = std::max(max_err, std::fabs(g - y[(size_t)as * N + row]));
            }
        }
        std::printf("  check: rel err %.2e %s\n", max_err / max_ref, max_err / max_ref < 2e-3 ? "ok" : "FAIL");
        CHECK(hipFree(dw));
        CHECK(hipFree(dx));
        CHECK(hipFree(dy));
    }
    return 0;
}
