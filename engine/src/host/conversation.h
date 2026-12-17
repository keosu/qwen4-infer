// Stateless chat requests (OpenAI style: every request carries the whole
// conversation) on top of a stateful model.
//
// The model keeps one token sequence in its state; it cannot be rewound (the
// Gated DeltaNet layers hold a recurrent state). For a new request we render
// the conversation into tokens with Qwen4's chat template and
//   - if the model's current tokens are a prefix: feed only the new tokens,
//   - otherwise: reset the model and feed everything.
// Assistant turns this server generated are rendered with the exact tokens it
// generated (the template would re-render them from text, trimmed, which
// usually differs and would force a full recompute every turn).
#pragma once

#include "host/sampler.h"
#include "host/tokenizer.h"
#include "model/qwen4.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace qwen4 {

struct Message {
    std::string role;       // system | developer | user | assistant
    std::string content;
    std::string reasoning;  // assistant only (reasoning_content)
};

struct GenerateResult {
    std::string content, reasoning;
    std::string finish_reason;  // "stop" | "length" | "cancelled"
    int prompt_tokens = 0;      // tokens in the rendered prompt
    int prompt_fed = 0;         // of those, actually processed (the rest was reused)
    int completion_tokens = 0;
    double prompt_seconds = 0, generate_seconds = 0;
    int drafted = 0, accepted = 0;  // speculative decoding: MTP drafts proposed / accepted
};

class Conversation {
public:
    Conversation(Model& model, const Tokenizer& tok);
    // Speculative decoding with the model's MTP layer: drafts per verify pass
    // (0 = off; needs a model loaded with its MTP layer).
    void set_draft(int n) { n_draft_ = n; }
    // drafts below this MTP probability are not verified
    void set_draft_min_prob(float p) { min_prob_ = p; }

    // Renders `messages` (+ generation prompt), brings the model to that state,
    // then generates. on_text(text, is_reasoning) streams complete UTF-8 text;
    // returning false (e.g. the client went away) stops the generation.
    GenerateResult generate(const std::vector<Message>& messages, const std::string& effort, Sampler& sampler,
                            int max_tokens, const std::function<bool(const std::string&, bool)>& on_text);

private:
    std::vector<int32_t> render(const std::vector<Message>& messages, const std::string& effort) const;

    Model& model_;
    const Tokenizer& tok_;
    int32_t im_end_, end_of_text_, think_end_;
    int n_draft_ = 1;
    float min_prob_ = 0.0f;
    std::vector<int32_t> ctx_;  // tokens currently in the model state
    // (trimmed reasoning, trimmed content) -> exact tokens of that assistant turn
    std::map<std::pair<std::string, std::string>, std::vector<int32_t>> generated_;
    // Cancelled turns (client disconnected): the client holds a prefix of the
    // text, missing the last token or two the server generated before noticing.
    struct Cancelled {
        std::string reasoning, content;  // trimmed, as generated
        std::vector<int32_t> tokens;
    };
    std::vector<Cancelled> cancelled_;   // most recent last
    const std::vector<int32_t>* find_cancelled(const std::string& reasoning, const std::string& content) const;
};

}  // namespace qwen4
