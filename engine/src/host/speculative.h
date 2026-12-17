// Speculative decoding with the model's own multi-token-prediction (MTP) layer.
//
// One round, with `pending` = the next token, sampled from the trunk but not
// fed yet:
//   1. the MTP layer drafts d1..dn greedily, each from the previous one;
//   2. the trunk verifies [pending, d1..dn] in one pass (weights read once);
//   3. at each position the trunk's token is sampled from the verify logits,
//      and drafts are accepted while they match it ("sample and match": the
//      output keeps exactly the trunk's distribution, at any temperature).
// A draft whose MTP probability is below `min_prob` is not verified (nor
// continued): a likely-wrong draft would only make the verify pass longer.
//
// The caller emits `pending` and the accepted drafts, tells the model how many
// of the verified tokens to keep (Model::keep: all of them up to the first
// rejected draft, or fewer if it stops early) and continues with `next`.
#pragma once

#include "model/qwen4.h"

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace qwen4 {

int32_t argmax(const float* v, int n);
// argmax and its softmax probability
std::pair<int32_t, float> top1(const float* logits, int n);

struct SpecRound {
    std::vector<int32_t> fed;   // pending, then the drafts: the verified tokens
    int accepted = 0;           // drafts accepted: fed[1 .. accepted]
    int32_t next = -1;          // the trunk's token after them (not fed)
};

class Speculator {
public:
    explicit Speculator(Model& model, float min_prob = 0.0f) : model_(model), min_prob_(min_prob) {}

    // n_draft: 0 .. Model::kMaxVerify - 1. `sample` picks the trunk's token
    // from a row of logits; drafting stops after a token for which `is_stop` holds.
    SpecRound round(int32_t pending, int n_draft, const std::function<int32_t(const float*)>& sample,
                    const std::function<bool(int32_t)>& is_stop);

    int64_t rounds = 0, drafted = 0, accepted = 0, skipped = 0;  // statistics (skipped: no confident draft)
    double draft_ms = 0, verify_ms = 0, sample_ms = 0;
    double acceptance() const { return drafted ? (double)accepted / drafted : 0.0; }

private:
    Model& model_;
    float min_prob_;
};

}  // namespace qwen4
