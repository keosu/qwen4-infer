// Feeds a list of token ids through the engine, then continues greedily, and
// prints the top-5 next tokens (id, log-prob) at every step plus GPU time.
// With --dump FILE, intermediate checkpoints of every step are written to
// FILE (raw float32) and FILE.idx (name step offset count), for comparison
// with the Python reference (reference/compare_engine.py).
//
// Usage: run_tokens MODEL.gguf NGRAM.gguf --tokens 760,6511,314 [--gen 8] [--dump out.bin] [--profile]
//        [--ctx N] [--text-file prompt.txt] [--prefill]
// --prefill feeds the prompt with Model::prefill (batched) instead of step().
// --mtp N generates greedily with speculative decoding (N MTP drafts per round)
// and reports tok/s and the draft acceptance rate.
#include "host/speculative.h"
#include "host/tokenizer.h"
#include "model/qwen4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>

static int run(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: run_tokens MODEL.gguf NGRAM.gguf --tokens a,b,c [--gen N] [--dump FILE]\n");
        return 2;
    }
    std::vector<int32_t> tokens;
    int gen = 8;
    std::string dump;
    bool profile = false, prefill = false;
    size_t max_tokens = 0;  // truncate the prompt
    int mtp = -1;           // speculative decoding with N drafts (-1: off)
    uint32_t ctx = 32768;
    std::string text_file;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tokens" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            for (std::string t; std::getline(ss, t, ',');) tokens.push_back(std::stoi(t));
        } else if (a == "--gen" && i + 1 < argc) {
            gen = std::stoi(argv[++i]);
        } else if (a == "--ctx" && i + 1 < argc) {
            ctx = (uint32_t)std::stoul(argv[++i]);
        } else if (a == "--text-file" && i + 1 < argc) {
            text_file = argv[++i];
        } else if (a == "--max-tokens" && i + 1 < argc) {
            max_tokens = std::stoul(argv[++i]);
        } else if (a == "--mtp" && i + 1 < argc) {
            mtp = std::stoi(argv[++i]);
        } else if (a == "--prefill") {
            prefill = true;
        } else if (a == "--profile") {
            profile = true;
        } else if (a == "--dump" && i + 1 < argc) {
            dump = argv[++i];
        }
    }

    if (!text_file.empty()) {  // tokenize a UTF-8 text file with the engine's tokenizer
        gguf::File vocab({argv[1]});
        qwen4::Tokenizer tok(vocab);
        std::ifstream in(text_file, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        tokens = tok.encode(text);
        std::printf("%s: %zu tokens\n", text_file.c_str(), tokens.size());
    }
    if (max_tokens && tokens.size() > max_tokens) tokens.resize(max_tokens);
    qwen4::Model model(argv[1], argv[2], ctx, !dump.empty(), profile, mtp >= 0);
    const int n_vocab = model.config().n_vocab;

    if (mtp >= 0) {  // greedy speculative decoding
        const float* logits = model.prefill(tokens);
        qwen4::Speculator spec(model);
        std::vector<int32_t> out{qwen4::argmax(logits, n_vocab)};
        const auto t0 = std::chrono::steady_clock::now();
        while ((int)out.size() < gen) {
            const qwen4::SpecRound r = spec.round(
                out.back(), mtp, [&](const float* l) { return qwen4::argmax(l, n_vocab); },
                [](int32_t) { return false; });
            model.keep(1 + r.accepted);
            out.insert(out.end(), r.fed.begin() + 1, r.fed.begin() + 1 + r.accepted);
            out.push_back(r.next);
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        out.resize(gen);
        std::printf("generated:");
        for (int32_t t : out) std::printf(" %d", t);
        std::printf("\nmtp %d: %d tokens in %.2f s = %.1f tok/s | %lld rounds, acceptance %.0f%% (%lld/%lld drafts)\n",
                    mtp, gen, s, (gen - 1) / s, (long long)spec.rounds, 100 * spec.acceptance(),
                    (long long)spec.accepted, (long long)spec.drafted);
        std::printf("per round: draft %.1f ms, verify %.1f ms, sample %.2f ms\n", spec.draft_ms / spec.rounds,
                    spec.verify_ms / spec.rounds, spec.sample_ms / spec.rounds);
        model.print_profile();
        return 0;
    }
    std::ofstream dbin, didx;
    if (!dump.empty()) {
        dbin.open(dump, std::ios::binary);
        didx.open(dump + ".idx");
    }

    std::vector<int32_t> feed = tokens;
    double total_ms = 0, total_host = 0, total_wall = 0;
    int steps = 0;
    const float* prefill_logits = nullptr;
    size_t start = 0;
    if (prefill) {
        const auto t0 = std::chrono::steady_clock::now();
        prefill_logits = model.prefill(tokens);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("prefill: %zu tokens in %.0f ms (%.1f tok/s)\n", tokens.size(), ms, tokens.size() * 1e3 / ms);
        const auto& st = model.last_prefill_stats();
        std::printf("  recording %.0f ms, inputs (embeddings + PLE rows) %.0f ms, GPU %.0f ms\n", st.record_ms,
                    st.inputs_ms, st.gpu_ms);
        start = tokens.size() - 1;
    }
    for (size_t i = start; i < feed.size() && i < tokens.size() + gen; ++i) {
        const float* logits = prefill_logits ? prefill_logits : model.step(feed[i]);
        prefill_logits = nullptr;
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
    if (prefill && profile) std::printf("\nlast prefill chunk:"), model.print_profile(true);
    model.print_profile();  // per-stage breakdown of the last step (with --profile)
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
