#include "host/chat.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace qwen4 {

namespace {
double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Length of the longest prefix of `s` made of complete UTF-8 characters.
size_t complete_utf8_prefix(const std::string& s) {
    size_t i = 0, ok = 0;
    while (i < s.size()) {
        const uint8_t c = (uint8_t)s[i];
        const size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (i + len > s.size()) break;
        i += len;
        ok = i;
    }
    return ok;
}
}  // namespace

ChatSession::ChatSession(Model& model, const Tokenizer& tok, std::string effort, std::string system_prompt)
    : model_(model), tok_(tok), effort_(std::move(effort)), system_(std::move(system_prompt)) {
    im_end_ = tok_.id_of("<|im_end|>");
    end_of_text_ = tok_.id_of("<|endoftext|>");
    think_end_ = tok_.id_of("</think>");
    if (im_end_ < 0 || think_end_ < 0) throw std::runtime_error("tokenizer lacks chat special tokens");
}

void ChatSession::reset() {
    model_.reset();
    started_ = false;
}

const float* ChatSession::feed(const std::vector<int32_t>& tokens, ChatStats& st) {
    const double t0 = now_s();
    const float* logits = nullptr;
    const size_t room = model_.max_ctx() - model_.n_past();
    if (tokens.size() > room) st.context_full = true;
    const size_t n = std::min(tokens.size(), room);
    if (n > 0) logits = model_.prefill(std::vector<int32_t>(tokens.begin(), tokens.begin() + n));  // batched
    st.prompt_tokens += (int)tokens.size();
    st.prompt_seconds += now_s() - t0;
    return logits;
}

ChatStats ChatSession::send(const std::string& user_message, Sampler& sampler, int max_tokens,
                            const std::function<void(const std::string&, bool)>& on_text) {
    ChatStats st;
    std::string prompt;
    if (!started_) {
        prompt += "<|im_start|>system\nReasoning effort is set to " + effort_ + ".<|im_end|>\n";
        if (!system_.empty()) prompt += "<|im_start|>system\n" + system_ + "<|im_end|>\n";
        started_ = true;
    }
    prompt += "<|im_start|>user\n" + user_message + "<|im_end|>\n<|im_start|>assistant\n<think>";
    if (effort_ == "off") prompt += "</think>";

    const float* logits = feed(tok_.encode(prompt), st);
    bool reasoning = effort_ != "off";
    std::string pending;  // bytes not yet forming complete UTF-8 characters
    const double t0 = now_s();
    while (logits && !st.context_full && st.generated_tokens < max_tokens) {
        const int32_t id = sampler.sample(logits, (int)tok_.vocab_size());
        ++st.generated_tokens;
        if (id == im_end_ || id == end_of_text_) {
            // close the turn in the context, as the template does after <|im_end|>
            feed({id}, st);
            feed(tok_.encode("\n"), st);
            break;
        }
        if (id == think_end_) {
            reasoning = false;
        } else {
            pending += tok_.piece(id);
            const size_t n = complete_utf8_prefix(pending);
            if (n) {
                on_text(pending.substr(0, n), reasoning);
                pending.erase(0, n);
            }
        }
        if (model_.n_past() >= model_.max_ctx()) {
            st.context_full = true;
            break;
        }
        logits = model_.step(id);
    }
    if (!pending.empty()) on_text(pending, reasoning);
    st.generate_seconds = now_s() - t0;
    return st;
}

}  // namespace qwen4
