#include "host/speculative.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <tuple>

namespace qwen4 {

int32_t argmax(const float* v, int n) { return (int32_t)(std::max_element(v, v + n) - v); }

std::pair<int32_t, float> top1(const float* logits, int n) {
    const int32_t best = argmax(logits, n);
    const float m = logits[best];
    double z = 0;
    for (int i = 0; i < n; ++i) z += std::exp((double)(logits[i] - m));
    return {best, (float)(1.0 / z)};
}

SpecRound Speculator::round(int32_t pending, int n_draft, const std::function<int32_t(const float*)>& sample,
                            const std::function<bool(int32_t)>& is_stop) {
    const int V = model_.config().n_vocab;
    n_draft = std::clamp(n_draft, 0, (int)Model::kMaxVerify - 1);
    using clock = std::chrono::steady_clock;
    auto ms = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t0 = clock::now();
    SpecRound r;
    r.fed.push_back(pending);
    if (n_draft > 0 && !is_stop(pending)) {
        auto [d, p] = top1(model_.draft(pending), V);
        while (p >= min_prob_) {
            r.fed.push_back(d);
            if ((int)r.fed.size() > n_draft || is_stop(d)) break;
            std::tie(d, p) = top1(model_.draft_next(d), V);
        }
        if (r.fed.size() == 1) ++skipped;
    }
    const auto t1 = clock::now();
    const float* logits = model_.verify(r.fed.data(), (uint32_t)r.fed.size());
    const auto t2 = clock::now();
    for (size_t i = 0; i < r.fed.size(); ++i) {
        const int32_t t = sample(logits + i * (size_t)V);
        if (i + 1 < r.fed.size() && t == r.fed[i + 1]) {
            ++r.accepted;
            continue;
        }
        r.next = t;
        break;
    }
    draft_ms += ms(t0, t1), verify_ms += ms(t1, t2), sample_ms += ms(t2, clock::now());
    ++rounds;
    drafted += (int64_t)r.fed.size() - 1;
    accepted += r.accepted;
    return r;
}

}  // namespace qwen4
