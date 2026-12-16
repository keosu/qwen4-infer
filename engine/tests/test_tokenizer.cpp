// Checks the tokenizer against llama.cpp (reference/gen_tokenizer_tests.py):
// exact token ids for every case, and decode(encode(text)) == text.
//
// Usage: test_tokenizer MODEL-00001.gguf reference/golden/tokenizer_cases.txt
#include "host/tokenizer.h"

#include <cstdio>
#include <fstream>
#include <sstream>

static std::string from_hex(const std::string& h) {
    std::string s;
    for (size_t i = 0; i + 1 < h.size(); i += 2) s += (char)std::stoi(h.substr(i, 2), nullptr, 16);
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: test_tokenizer MODEL.gguf CASES.txt\n");
        return 2;
    }
    gguf::File f({argv[1]});
    qwen4::Tokenizer tok(f);
    std::ifstream in(argv[2]);
    int fails = 0, n = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        const size_t tab = line.find('\t');
        const std::string text = from_hex(line.substr(0, tab));
        std::vector<int32_t> want;
        std::stringstream ss(line.substr(tab + 1));
        for (std::string t; std::getline(ss, t, ',');) want.push_back(std::stoi(t));

        const auto got = tok.encode(text);
        const bool ids_ok = got == want;
        const bool round_ok = tok.decode(got) == text;
        ++n;
        if (!ids_ok || !round_ok) {
            ++fails;
            std::printf("FAIL (%s%s): %s\n  want:", ids_ok ? "" : "ids ", round_ok ? "" : "roundtrip",
                        text.substr(0, 60).c_str());
            for (int32_t id : want) std::printf(" %d", id);
            std::printf("\n  got: ");
            for (int32_t id : got) std::printf(" %d", id);
            std::printf("\n");
        }
    }
    std::printf("%d/%d cases match llama.cpp\n", n - fails, n);
    return fails ? 1 : 0;
}
