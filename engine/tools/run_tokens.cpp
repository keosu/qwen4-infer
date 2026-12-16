// Feeds a list of token ids through the engine, then continues greedily, and
// prints the top-5 next tokens (id, log-prob) at every step plus GPU time.
// With --dump FILE, intermediate checkpoints of every step are written to
// FILE (raw float32) and FILE.idx (name step offset count), for comparison
// with the Python reference (reference/compare_engine.py).
//
// Usage: run_tokens MODEL.gguf NGRAM.gguf --tokens 760,6511,314 [--gen 8] [--dump out.bin] [--profile]
#include "model/qwen4.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: run_tokens MODEL.gguf NGRAM.gguf --tokens a,b,c [--gen N] [--dump FILE]\n");
        return 2;
    }
    std::vector<int32_t> tokens;
    int gen = 8;
    std::string dump;
    bool profile = false;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tokens" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            for (std::string t; std::getline(ss, t, ',');) tokens.push_back(std::stoi(t));
        } else if (a == "--gen" && i + 1 < argc) {
            gen = std::stoi(argv[++i]);
        } else if (a == "--profile") {
            profile = true;
        } else if (a == "--dump" && i + 1 < argc) {
            dump = argv[++i];
        }
    }

    qwen4::Model model(argv[1], argv[2], 2048, !dump.empty(), profile);
    const int n_vocab = model.config().n_vocab;
    std::ofstream dbin, didx;
    if (!dump.empty()) {
        dbin.open(dump, std::ios::binary);
        didx.open(dump + ".idx");
    }

    std::vector<int32_t> feed = tokens;
    double total_ms = 0, total_host = 0, total_wall = 0;
    int steps = 0;
    for (size_t i = 0; i < feed.size() && i < tokens.size() + gen; ++i) {
        const float* logits = model.step(feed[i]);
        total_ms += model.last_step_gpu_ms();
        total_host += model.last_step_host_ms();
        total_wall += model.last_step_wall_ms();
        ++steps;
        if (!dump.empty()) {
            for (const auto& cp : model.checkpoints()) {
                didx << cp.name << " " << i << " " << dbin.tellp() << " " << cp.count << "\n";
                dbin.write(reinterpret_cast<const char*>(model.debug_data(cp)), (std::streamsize)cp.count * 4);
            }
            didx << "result_output " << i << " " << dbin.tellp() << " " << n_vocab << "\n";
            dbin.write(reinterpret_cast<const char*>(logits), (std::streamsize)n_vocab * 4);
        }
        if (i + 1 < tokens.size()) continue;  // still feeding the prompt

        // log-softmax top-5
        const float mx = *std::max_element(logits, logits + n_vocab);
        double z = 0;
        for (int v = 0; v < n_vocab; ++v) z += std::exp((double)logits[v] - mx);
        const double lz = std::log(z) + mx;
        std::vector<int> idx(n_vocab);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        std::printf("step %zu (pos %u, %.1f ms):", i, model.n_past() - 1, model.last_step_gpu_ms());
        for (int k = 0; k < 5; ++k) std::printf("  %d (%.3f)", idx[k], logits[idx[k]] - lz);
        std::printf("\n");
        if (feed.size() < tokens.size() + gen) feed.push_back(idx[0]);
    }
    std::printf("generated:");
    for (size_t i = tokens.size(); i < feed.size(); ++i) std::printf(" %d", feed[i]);
    std::printf("\nmean GPU time per step: %.1f ms\n", total_ms / std::max(steps, 1));
    std::printf("mean step() wall time: %.1f ms (CPU input prep %.2f ms)\n", total_wall / std::max(steps, 1),
                total_host / std::max(steps, 1));
    model.print_profile();  // per-stage breakdown of the last step (with --profile)
    return 0;
}
