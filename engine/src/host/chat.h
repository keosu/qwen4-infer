// Multi-turn chat on top of Model + Tokenizer, following Qwen4's chat template
// (text-only, no tools):
//
//   <|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n
//   [<|im_start|>system\n{system prompt}<|im_end|>\n]
//   <|im_start|>user\n{message}<|im_end|>\n
//   <|im_start|>assistant\n<think>{reasoning}</think>{reply}<|im_end|>\n   (earlier turns)
//   <|im_start|>assistant\n<think>[</think> if effort == off]                (generation prompt)
//
// The context is kept between turns: each new turn only feeds its own tokens
// (the model's generated tokens stay in the context exactly as generated).
#pragma once

#include "host/sampler.h"
#include "host/tokenizer.h"
#include "model/qwen4.h"

#include <functional>
#include <string>

namespace qwen4 {

struct ChatStats {
    int prompt_tokens = 0, generated_tokens = 0;
    double prompt_seconds = 0, generate_seconds = 0;
    bool context_full = false;
};

class ChatSession {
public:
    // effort: "xhigh", "high", "low" or "off" (thinking disabled).
    ChatSession(Model& model, const Tokenizer& tok, std::string effort = "low",
                std::string system_prompt = "");

    // Streams the assistant reply. on_text(text, is_reasoning) gets UTF-8 text
    // as it is generated (complete characters only).
    ChatStats send(const std::string& user_message, Sampler& sampler, int max_tokens,
                   const std::function<void(const std::string&, bool)>& on_text);

    void reset();  // forget the conversation (the effort applies from the next turn)
    void set_effort(const std::string& effort) { effort_ = effort; }
    const std::string& effort() const { return effort_; }

private:
    const float* feed(const std::vector<int32_t>& tokens, ChatStats& st);

    Model& model_;
    const Tokenizer& tok_;
    std::string effort_, system_;
    int32_t im_end_, end_of_text_, think_end_;
    bool started_ = false;
};

}  // namespace qwen4
