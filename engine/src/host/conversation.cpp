#include "host/conversation.h"

#include "host/speculative.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace qwen4 {

namespace {
double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string trim(const std::string& s) {
    const char* ws = " \t\r\n";
    const size_t b = s.find_first_not_of(ws);
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(ws) - b + 1);
}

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

// A cancelled turn whose generated text extends the client's copy by at most
// a few tokens' worth of bytes.
const std::vector<int32_t>* Conversation::find_cancelled(const std::string& reasoning, const std::string& content) const {
    if (reasoning.empty() && content.empty()) return nullptr;
    const size_t kSlack = 64;  // bytes the client may be missing
    for (auto it = cancelled_.rbegin(); it != cancelled_.rend(); ++it) {
        if (it->reasoning.size() < reasoning.size() || it->content.size() < content.size()) continue;
        const bool prefix = it->reasoning.compare(0, reasoning.size(), reasoning) == 0 &&
                            it->content.compare(0, content.size(), content) == 0;
        const size_t missing = (it->reasoning.size() - reasoning.size()) + (it->content.size() - content.size());
        if (prefix && missing <= kSlack) return &it->tokens;
    }
    return nullptr;
}

Conversation::Conversation(Model& model, const Tokenizer& tok) : model_(model), tok_(tok) {
    im_end_ = tok_.id_of("<|im_end|>");
    end_of_text_ = tok_.id_of("<|endoftext|>");
    think_end_ = tok_.id_of("</think>");
    if (im_end_ < 0 || think_end_ < 0) throw std::runtime_error("tokenizer lacks chat special tokens");
}

std::vector<int32_t> Conversation::render(const std::vector<Message>& messages, const std::string& effort) const {
    auto append = [](std::vector<int32_t>& out, const std::vector<int32_t>& t) { out.insert(out.end(), t.begin(), t.end()); };
    std::vector<int32_t> out = tok_.encode("<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n");
    for (const Message& m : messages) {
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (role == "system" || role == "user") {
            append(out, tok_.encode("<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n"));
        } else if (role == "assistant") {
            auto it = generated_.find({trim(m.reasoning), trim(m.content)});
            const std::vector<int32_t>* cut = it == generated_.end() ? find_cancelled(trim(m.reasoning), trim(m.content))
                                                                     : nullptr;
            if (it != generated_.end()) {
                append(out, it->second);  // exactly what we generated earlier
            } else if (cut) {
                append(out, *cut);  // a turn stopped by the client: what we generated, incl. its unsent tail
            } else {
                const std::string reasoning = trim(m.reasoning);
                std::string text = "<|im_start|>assistant\n<think>";
                text += (effort == "off" && reasoning.empty()) ? "</think>" : reasoning + "</think>";
                append(out, tok_.encode(text + trim(m.content) + "<|im_end|>\n"));
            }
        } else {
            throw std::runtime_error("unsupported message role: " + m.role);
        }
    }
    append(out, tok_.encode(effort == "off" ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>"));
    return out;
}

GenerateResult Conversation::generate(const std::vector<Message>& messages, const std::string& effort,
                                      Sampler& sampler, int max_tokens,
                                      const std::function<bool(const std::string&, bool)>& on_text) {
    GenerateResult r;
    const std::vector<int32_t> prompt = render(messages, effort);
    r.prompt_tokens = (int)prompt.size();

    // reuse the model state if it is a prefix of the new prompt
    const bool reusable = ctx_.size() <= prompt.size() && std::equal(ctx_.begin(), ctx_.end(), prompt.begin());
    if (!reusable) {
        model_.reset();
        ctx_.clear();
    }
    if (prompt.size() >= model_.max_ctx())
        throw std::runtime_error("prompt (" + std::to_string(prompt.size()) + " tokens) exceeds the context");

    const double t0 = now_s();
    if (ctx_.size() == prompt.size()) {  // nothing new to feed (identical request): start over
        model_.reset();
        ctx_.clear();
    }
    const std::vector<int32_t> fresh(prompt.begin() + (std::ptrdiff_t)ctx_.size(), prompt.end());
    const float* logits = model_.prefill(fresh);  // batched
    ctx_.insert(ctx_.end(), fresh.begin(), fresh.end());
    r.prompt_fed = (int)fresh.size();
    r.prompt_seconds = now_s() - t0;

    // the assistant turn's exact tokens, from the generation prompt on
    const size_t turn_start = prompt.size() - tok_.encode(effort == "off" ? "<|im_start|>assistant\n<think></think>"
                                                                           : "<|im_start|>assistant\n<think>").size();
    // Emits one sampled token: a stop token ends the turn, </think> switches from
    // reasoning to the answer, text goes out in complete UTF-8 pieces. Returns
    // false when the generation ends with this token (stop, cancelled, length).
    bool reasoning = effort != "off";
    std::string pending;
    bool cancelled = false;
    r.finish_reason = "length";
    auto emit = [&](int32_t id) {
        ++r.completion_tokens;
        if (id == im_end_ || id == end_of_text_) {
            r.finish_reason = "stop";
            return false;
        }
        if (id == think_end_) {
            reasoning = false;
        } else {
            pending += tok_.piece(id);
            const size_t n = complete_utf8_prefix(pending);
            if (n) {
                const std::string text = pending.substr(0, n);
                (reasoning ? r.reasoning : r.content) += text;
                cancelled = !on_text(text, reasoning);
                pending.erase(0, n);
            }
        }
        return !cancelled && r.completion_tokens < max_tokens;
    };
    auto feed = [&](int32_t id) {  // a stop token goes into the context as <|im_end|>
        const int32_t t = id == end_of_text_ ? im_end_ : id;
        const float* l = model_.step(t);
        ctx_.push_back(t);
        return l;
    };
    // positions left for generated tokens (room is kept for <|im_end|>\n)
    auto room = [&] { return (int)model_.max_ctx() - (int)model_.n_past() - 2; };
    const int V = (int)tok_.vocab_size();

    const double t1 = now_s();
    if (model_.has_mtp() && n_draft_ > 0) {
        // speculative decoding: the MTP layer drafts, the trunk verifies
        // [next, drafts] in one pass; every emitted token is also fed
        Speculator spec(model_, min_prob_);
        int32_t next = sampler.sample(logits, V);
        for (;;) {
            const bool go = emit(next);
            if (room() < 1) break;
            if (!go) {
                feed(next);
                break;
            }
            const int n_draft = std::max(0, std::min({n_draft_, max_tokens - r.completion_tokens, room() - 1}));
            const SpecRound sr = spec.round(
                next, n_draft, [&](const float* l) { return sampler.sample(l, V); },
                [&](int32_t t) { return t == im_end_ || t == end_of_text_; });
            uint32_t kept = 1;  // `next`, then the accepted drafts while they may be emitted
            bool more = true;
            for (int i = 1; i <= sr.accepted && more; ++i, ++kept) more = emit(sr.fed[i]);
            model_.keep(kept);
            ctx_.insert(ctx_.end(), sr.fed.begin(), sr.fed.begin() + kept);
            if (!more) break;
            next = sr.next;
        }
        r.drafted = (int)spec.drafted;
        r.accepted = (int)spec.accepted;
    } else {
        for (;;) {
            const int32_t id = sampler.sample(logits, V);
            const bool go = emit(id);
            if (room() < 1) break;
            logits = feed(id);
            if (!go) break;
        }
    }
    if (cancelled) r.finish_reason = "cancelled";
    if (!pending.empty() && !cancelled) (reasoning ? r.reasoning : r.content) += pending, on_text(pending, reasoning);
    if (r.finish_reason != "stop" && model_.n_past() + 1 < model_.max_ctx()) {
        model_.step(im_end_);  // close the turn so the context stays well formed
        ctx_.push_back(im_end_);
    }
    for (int32_t t : tok_.encode("\n")) {  // the template's newline after <|im_end|>
        if (model_.n_past() >= model_.max_ctx()) break;
        model_.step(t);
        ctx_.push_back(t);
    }
    r.generate_seconds = now_s() - t1;

    std::vector<int32_t> turn(ctx_.begin() + turn_start, ctx_.end());
    if (r.finish_reason == "cancelled") {
        cancelled_.push_back({trim(r.reasoning), trim(r.content), turn});
        if (cancelled_.size() > 8) cancelled_.erase(cancelled_.begin());
    }
    generated_[{trim(r.reasoning), trim(r.content)}] = std::move(turn);
    return r;
}

}  // namespace qwen4
