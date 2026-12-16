#include "host/sampler.h"

#include <algorithm>
#include <cmath>

namespace qwen4 {

Sampler::Sampler(SamplerParams p) : p_(p), rng_(p.seed ? p.seed : std::random_device{}()) {}

int32_t Sampler::sample(const float* logits, int n_vocab) {
    if (p_.temperature <= 0.0f)  // greedy
        return (int32_t)(std::max_element(logits, logits + n_vocab) - logits);

    // top-k candidates, highest logit first
    const int k = (p_.top_k > 0 && p_.top_k < n_vocab) ? p_.top_k : n_vocab;
    cand_.resize(n_vocab);
    for (int i = 0; i < n_vocab; ++i) cand_[i] = {logits[i], (int32_t)i};
    std::partial_sort(cand_.begin(), cand_.begin() + k, cand_.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand_.resize(k);

    // softmax with temperature
    const float mx = cand_[0].first;
    double sum = 0;
    std::vector<double> prob(k);
    for (int i = 0; i < k; ++i) {
        prob[i] = std::exp((cand_[i].first - mx) / p_.temperature);
        sum += prob[i];
    }
    // nucleus: keep the smallest prefix with cumulative probability >= top_p
    int keep = k;
    if (p_.top_p < 1.0f) {
        double cum = 0;
        for (int i = 0; i < k; ++i) {
            cum += prob[i] / sum;
            if (cum >= p_.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double total = 0;
    for (int i = 0; i < keep; ++i) total += prob[i];
    double r = std::uniform_real_distribution<double>(0.0, total)(rng_);
    for (int i = 0; i < keep; ++i) {
        r -= prob[i];
        if (r <= 0) return cand_[i].second;
    }
    return cand_[keep - 1].second;
}

}  // namespace qwen4
