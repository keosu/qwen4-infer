#include "host/tokenizer.h"

#include "host/unicode_tables.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace qwen4 {

// ---------------------------------------------------------------------------
// UTF-8 and Unicode categories
// ---------------------------------------------------------------------------
namespace {

std::vector<uint32_t> utf8_decode(const std::string& s) {
    std::vector<uint32_t> cps;
    for (size_t i = 0; i < s.size();) {
        const uint8_t c = (uint8_t)s[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (i + len > s.size()) len = 1;
        uint32_t cp = len == 1 ? c : c & (0x7F >> len);
        for (int k = 1; k < len; ++k) cp = (cp << 6) | ((uint8_t)s[i + k] & 0x3F);
        cps.push_back(cp);
        i += len;
    }
    return cps;
}

std::string utf8_encode(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s += (char)cp;
    } else if (cp < 0x800) {
        s += (char)(0xC0 | (cp >> 6));
        s += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        s += (char)(0xE0 | (cp >> 12));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    } else {
        s += (char)(0xF0 | (cp >> 18));
        s += (char)(0x80 | ((cp >> 12) & 0x3F));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    }
    return s;
}

template <size_t N>
bool in_table(const unicode::Range (&t)[N], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < t[mid].lo) hi = mid;
        else if (cp > t[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

bool is_letter(uint32_t c) { return c < 0x80 ? ((c | 32) - 'a' < 26) : in_table(unicode::kLetter, c); }
bool is_mark(uint32_t c) { return c >= 0x300 && in_table(unicode::kMark, c); }
bool is_number(uint32_t c) { return c < 0x80 ? (c - '0' < 10) : in_table(unicode::kNumber, c); }
bool is_space(uint32_t c) {  // the whitespace set llama.cpp uses for \s
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
           c == 0x3000;
}
bool is_newline(uint32_t c) { return c == '\r' || c == '\n'; }
bool is_letter_or_mark(uint32_t c) { return is_letter(c) || is_mark(c); }
// [^\s\p{L}\p{M}\p{N}] : "punctuation" in the regex sense
bool is_other(uint32_t c) { return !is_space(c) && !is_letter(c) && !is_mark(c) && !is_number(c); }

// ---------------------------------------------------------------------------
// The pre-tokenizer: returns [begin, end) code point ranges.
// Each alternative is tried in order at the current position, like the regex.
// ---------------------------------------------------------------------------
std::vector<std::pair<size_t, size_t>> pre_tokenize(const std::vector<uint32_t>& c) {
    std::vector<std::pair<size_t, size_t>> out;
    const size_t n = c.size();
    auto lower = [](uint32_t x) { return x < 0x80 ? (x | 32) : x; };
    size_t i = 0;
    while (i < n) {
        size_t end = 0;
        // 1. contractions: 's 't 're 've 'm 'll 'd (ASCII case-insensitive)
        if (c[i] == '\'' && i + 1 < n) {
            const uint32_t a = lower(c[i + 1]), b = i + 2 < n ? lower(c[i + 2]) : 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') end = i + 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) end = i + 3;
        }
        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!end) {
            size_t j = i;
            const bool prefix_ok = !is_newline(c[i]) && !is_letter(c[i]) && !is_number(c[i]);
            if (prefix_ok && i + 1 < n && is_letter_or_mark(c[i + 1])) j = i + 1;
            if (is_letter_or_mark(c[j])) {
                while (j < n && is_letter_or_mark(c[j])) ++j;
                end = j;
            }
        }
        // 3. \p{N}
        if (!end && is_number(c[i])) end = i + 1;
        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (!end) {
            size_t j = i;
            if (c[j] == ' ' && j + 1 < n && is_other(c[j + 1])) ++j;
            if (is_other(c[j])) {
                while (j < n && is_other(c[j])) ++j;
                while (j < n && is_newline(c[j])) ++j;
                end = j;
            }
        }
        // 5-7. whitespace runs
        if (!end && is_space(c[i])) {
            size_t e = i;
            while (e < n && is_space(c[e])) ++e;
            size_t last_nl = SIZE_MAX;
            for (size_t k = i; k < e; ++k)
                if (is_newline(c[k])) last_nl = k;
            if (last_nl != SIZE_MAX) end = last_nl + 1;           // \s*[\r\n]+
            else if (e == n) end = e;                             // \s+(?!\S) at the end
            else if (e - i >= 2) end = e - 1;                     // \s+(?!\S): leave one space
            else end = e;                                         // \s+
        }
        if (!end) end = i + 1;  // unreachable in practice: every char falls into some class
        out.emplace_back(i, end);
        i = end;
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------
Tokenizer::Tokenizer(const gguf::File& f) {
    tokens_ = f.strs("tokenizer.ggml.tokens");
    for (int64_t t : f.i64s("tokenizer.ggml.token_type")) types_.push_back((int32_t)t);
    token_id_.reserve(tokens_.size());
    for (size_t i = 0; i < tokens_.size(); ++i) token_id_.emplace(tokens_[i], (int32_t)i);
    const auto& merges = f.strs("tokenizer.ggml.merges");
    merge_rank_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) merge_rank_.emplace(merges[i], (int32_t)i);
    for (size_t i = 0; i < tokens_.size(); ++i)
        if (types_[i] == 3 || types_[i] == 4) specials_.emplace_back(tokens_[i], (int32_t)i);
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    // GPT-2 byte alphabet: printable bytes map to themselves, the rest to 256+n.
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        const uint32_t cp = printable ? (uint32_t)b : 256u + (uint32_t)n++;
        byte_char_[b] = utf8_encode(cp);
        char_byte_[cp] = (uint8_t)b;
    }
}

int32_t Tokenizer::id_of(const std::string& s) const {
    auto it = token_id_.find(s);
    return it == token_id_.end() ? -1 : it->second;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    if (!parse_special) {
        encode_text(text, out);
        return out;
    }
    size_t start = 0, i = 0;
    while (i < text.size()) {
        bool matched = false;
        if (text[i] == '<') {
            for (const auto& [s, id] : specials_) {
                if (text.compare(i, s.size(), s) == 0) {
                    encode_text(text.substr(start, i - start), out);
                    out.push_back(id);
                    i += s.size();
                    start = i;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++i;
    }
    encode_text(text.substr(start), out);
    return out;
}

void Tokenizer::encode_text(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    const auto cps = utf8_decode(text);
    for (const auto& [b, e] : pre_tokenize(cps)) {
        std::string bytes;
        for (size_t k = b; k < e; ++k) bytes += utf8_encode(cps[k]);
        bpe(bytes, out);
    }
}

void Tokenizer::bpe(const std::string& piece_bytes, std::vector<int32_t>& out) const {
    // map bytes to the GPT-2 alphabet; one symbol per byte
    std::vector<std::string> sym;
    std::string word;
    for (unsigned char ch : piece_bytes) {
        sym.push_back(byte_char_[ch]);
        word += byte_char_[ch];
    }
    if (auto it = token_id_.find(word); it != token_id_.end()) {  // ignore_merges: whole piece is a token
        out.push_back(it->second);
        return;
    }
    // GPT-2 BPE: repeatedly merge every occurrence of the lowest-ranked pair
    while (sym.size() > 1) {
        int32_t best = INT32_MAX;
        for (size_t k = 0; k + 1 < sym.size(); ++k) {
            auto it = merge_rank_.find(sym[k] + " " + sym[k + 1]);
            if (it != merge_rank_.end()) best = std::min(best, it->second);
        }
        if (best == INT32_MAX) break;
        std::vector<std::string> next;
        for (size_t k = 0; k < sym.size(); ++k) {
            if (k + 1 < sym.size()) {
                auto it = merge_rank_.find(sym[k] + " " + sym[k + 1]);
                if (it != merge_rank_.end() && it->second == best) {
                    next.push_back(sym[k] + sym[k + 1]);
                    ++k;
                    continue;
                }
            }
            next.push_back(sym[k]);
        }
        sym.swap(next);
    }
    for (const auto& s : sym) {
        auto it = token_id_.find(s);
        if (it != token_id_.end()) {
            out.push_back(it->second);
        } else {  // should not happen with a complete byte-level vocabulary
            for (uint32_t cp : utf8_decode(s)) out.push_back(token_id_.at(utf8_encode(cp)));
        }
    }
}

std::string Tokenizer::piece(int32_t id) const {
    if (id < 0 || (size_t)id >= tokens_.size()) return {};
    if (is_special(id)) return tokens_[id];
    std::string bytes;
    for (uint32_t cp : utf8_decode(tokens_[id])) {
        auto it = char_byte_.find(cp);
        if (it != char_byte_.end()) bytes += (char)it->second;
    }
    return bytes;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string s;
    for (int32_t id : ids) s += piece(id);
    return s;
}

}  // namespace qwen4
