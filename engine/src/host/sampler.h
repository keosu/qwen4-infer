// Token sampling: greedy, or temperature + top-k + top-p (nucleus).
// Qwen4's recommended thinking-mode defaults: temperature 1.0, top-k 20, top-p 0.95.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace qwen4 {

struct SamplerParams {
    float temperature = 1.0f;  // <= 0: greedy
    int top_k = 20;            // <= 0: no top-k cut
    float top_p = 0.95f;       // >= 1: no nucleus cut
    uint64_t seed = 0;         // 0: random seed
};

class Sampler {
public:
    explicit Sampler(SamplerParams p = {});
    int32_t sample(const float* logits, int n_vocab);
    const SamplerParams& params() const { return p_; }

private:
    SamplerParams p_;
    std::mt19937_64 rng_;
    std::vector<std::pair<float, int32_t>> cand_;  // scratch: (logit, id)
};

}  // namespace qwen4
