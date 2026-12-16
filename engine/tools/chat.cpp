// Interactive chat with Qwen4 in the terminal.
//
// Usage: chat MODEL.gguf NGRAM.gguf [--effort low|high|xhigh|off] [--temp T]
//             [--top-k K] [--top-p P] [--seed S] [--max-tokens N] [--system TEXT]
// Commands while chatting: /reset, /effort <level>, /quit
#include "host/chat.h"

#include <windows.h>

#include <cstdio>
#include <iostream>
#include <string>

namespace {

// One line of UTF-8 text from the console (ReadConsoleW, so non-ASCII input
// works regardless of the console code page) or from a redirected stdin.
bool read_line(std::string& out) {
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (!GetConsoleMode(in, &mode)) return (bool)std::getline(std::cin, out);
    std::wstring w;
    wchar_t buf[512];
    for (;;) {
        DWORD n = 0;
        if (!ReadConsoleW(in, buf, 512, &n, nullptr) || n == 0) return false;
        w.append(buf, n);
        if (!w.empty() && w.back() == L'\n') break;
    }
    while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r')) w.pop_back();
    const int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    out.assign(len, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), out.data(), len, nullptr, nullptr);
    return true;
}

const char* kGray = "\x1b[90m";
const char* kReset = "\x1b[0m";

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: chat MODEL.gguf NGRAM.gguf [--effort low|high|xhigh|off] [--temp T] [--top-k K]\n"
                    "            [--top-p P] [--seed S] [--max-tokens N] [--system TEXT]\n");
        return 2;
    }
    SetConsoleOutputCP(CP_UTF8);
    {  // enable ANSI colors
        HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode;
        if (GetConsoleMode(out, &mode)) SetConsoleMode(out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }

    std::string effort = "low", system;
    qwen4::SamplerParams sp;
    int max_tokens = 1500;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--effort") effort = v;
        else if (a == "--temp") sp.temperature = std::stof(v);
        else if (a == "--top-k") sp.top_k = std::stoi(v);
        else if (a == "--top-p") sp.top_p = std::stof(v);
        else if (a == "--seed") sp.seed = std::stoull(v);
        else if (a == "--max-tokens") max_tokens = std::stoi(v);
        else if (a == "--system") system = v;
    }

    try {
        qwen4::Model model(argv[1], argv[2]);
        gguf::File vocab_file({argv[1]});
        qwen4::Tokenizer tok(vocab_file);
        qwen4::ChatSession chat(model, tok, effort, system);
        qwen4::Sampler sampler(sp);

        std::printf("\nQwen4 chat (effort %s, context %u tokens). /reset /effort <level> /quit\n",
                    effort.c_str(), model.max_ctx());
        for (;;) {
            std::printf("\n> ");
            std::fflush(stdout);
            std::string line;
            if (!read_line(line) || line == "/quit") break;
            if (line.empty()) continue;
            if (line == "/reset") {
                chat.reset();
                std::printf("(conversation cleared)\n");
                continue;
            }
            if (line.rfind("/effort ", 0) == 0) {
                chat.set_effort(line.substr(8));
                chat.reset();
                std::printf("(effort = %s, conversation cleared)\n", chat.effort().c_str());
                continue;
            }
            bool in_reasoning = false;
            auto st = chat.send(line, sampler, max_tokens, [&](const std::string& text, bool reasoning) {
                if (reasoning != in_reasoning) {
                    std::fputs(reasoning ? kGray : kReset, stdout);
                    if (!reasoning) std::fputs("\n", stdout);
                    in_reasoning = reasoning;
                }
                std::fputs(text.c_str(), stdout);
                std::fflush(stdout);
            });
            std::printf("%s\n[%d prompt tokens %.1f tok/s | %d generated %.1f tok/s | context %u/%u]\n", kReset,
                        st.prompt_tokens, st.prompt_tokens / std::max(st.prompt_seconds, 1e-9),
                        st.generated_tokens, st.generated_tokens / std::max(st.generate_seconds, 1e-9),
                        model.n_past(), model.max_ctx());
            if (st.context_full) std::printf("(context full: use /reset)\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
