// Byte-level BPE tokenizer for Qwen4 (GGUF tokenizer.ggml.model = "gpt2",
// pre = "qwen4"), mirroring llama.cpp:
//   1. special tokens (<|im_start|>, <think>, ...) are matched literally,
//   2. the remaining text is split by the Qwen 3.5 pre-tokenizer regex
//        (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
//        |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ |\p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//        |\s*[\r\n]+ |\s+(?!\S) |\s+
//      (implemented by hand, alternative by alternative, in tokenizer.cpp),
//   3. every piece's bytes are mapped to the GPT-2 byte alphabet and, unless
//      the whole piece is a vocabulary entry ("ignore_merges"), merged by BPE.
#pragma once

#include "gguf/gguf.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

class Tokenizer {
public:
    explicit Tokenizer(const gguf::File& f);

    // Text (UTF-8) -> token ids. With parse_special, special-token strings in
    // the text become their ids; otherwise they are tokenized as plain text.
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    // Raw bytes of one token (special tokens give their literal text).
    std::string piece(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    bool is_special(int32_t id) const { return types_[id] == 3 || types_[id] == 4; }
    int32_t id_of(const std::string& special) const;  // exact match of a token string, -1 if absent
    size_t vocab_size() const { return tokens_.size(); }

private:
    void encode_text(const std::string& text, std::vector<int32_t>& out) const;
    void bpe(const std::string& piece_bytes, std::vector<int32_t>& out) const;

    std::vector<std::string> tokens_;  // vocabulary in the GPT-2 byte alphabet
    std::vector<int32_t> types_;       // 1 normal, 3 control, 4 user-defined, 5 unused
    std::unordered_map<std::string, int32_t> token_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;  // "left right" -> rank
    std::vector<std::pair<std::string, int32_t>> specials_; // longest first
    std::array<std::string, 256> byte_char_;               // byte -> UTF-8 of its alphabet char
    std::unordered_map<uint32_t, uint8_t> char_byte_;      // alphabet code point -> byte
};

}  // namespace qwen4
