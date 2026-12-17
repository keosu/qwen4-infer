// OpenAI-compatible HTTP server + a small web chat UI.
//
//   GET  /                      chat page (engine/web/index.html, embedded at build time)
//   GET  /v1/models             model list
//   GET  /props                 model name, context size, tokens in the model state
//   POST /v1/chat/completions   messages, stream, max_tokens, temperature, top_p,
//                               top_k, seed, reasoning_effort (xhigh|high|low|off)
//
// One request at a time (single user); the conversation state is reused across
// requests when the new conversation extends the previous one (host/conversation.h).
// A streaming request whose client disconnects stops generating.
//
// Usage: server MODEL.gguf NGRAM.gguf [--port 8090] [--host 127.0.0.1] [--ctx 32768] [--mtp 1]
//   --mtp N: speculative decoding with N drafts of the model's MTP layer per
//            verify pass (0: off, the MTP layer is then not loaded)
#include "host/conversation.h"
#include "host/json.h"
#include "web_ui_data.h"  // generated from engine/web/index.html (cmake/embed.cmake)

#include <winsock2.h>
#include <ws2tcpip.h>

#include <chrono>
#include <cstdio>
#include <string>

#pragma comment(lib, "ws2_32.lib")

using namespace qwen4;

namespace {

struct Request {
    std::string method, path, body;
};

bool send_all(SOCKET s, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        const int n = send(s, data.data() + sent, (int)(data.size() - sent), 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

bool read_request(SOCKET s, Request& req) {
    std::string buf;
    char tmp[8192];
    size_t header_end;
    while ((header_end = buf.find("\r\n\r\n")) == std::string::npos) {
        const int n = recv(s, tmp, sizeof tmp, 0);
        if (n <= 0) return false;
        buf.append(tmp, n);
    }
    const std::string head = buf.substr(0, header_end);
    const size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
    req.method = head.substr(0, sp1);
    req.path = head.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t length = 0;
    std::string lower = head;
    for (char& c : lower) c = (char)tolower((unsigned char)c);
    const size_t cl = lower.find("content-length:");
    if (cl != std::string::npos) length = (size_t)std::stoull(head.substr(cl + 15));
    req.body = buf.substr(header_end + 4);
    while (req.body.size() < length) {
        const int n = recv(s, tmp, sizeof tmp, 0);
        if (n <= 0) return false;
        req.body.append(tmp, n);
    }
    return true;
}

std::string response(int code, const std::string& type, const std::string& body) {
    const char* status = code == 200 ? "OK" : code == 204 ? "No Content" : code == 404 ? "Not Found" : "Bad Request";
    return "HTTP/1.1 " + std::to_string(code) + " " + status + "\r\nContent-Type: " + type +
           "\r\nContent-Length: " + std::to_string(body.size()) +
           "\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n" + body;
}

std::string error_json(const std::string& msg) {
    return "{\"error\":{\"message\":" + json::quote(msg) + ",\"type\":\"invalid_request_error\"}}";
}

// message content may be a string or an array of {type: "text", text: ...} parts
std::string text_of(const json::Value& v) {
    if (v.is_string()) return v.str;
    std::string out;
    if (v.is_array())
        for (const auto& part : v.arr)
            if (part.get_string("type") == "text") out += part.get_string("text");
    return out;
}

struct Server {
    Model& model;
    const Tokenizer& tok;
    Conversation conv;
    int request_id = 0;

    void chat_completions(SOCKET s, const std::string& body) {
        json::Value req;
        try {
            req = json::parse(body);
        } catch (const std::exception& e) {
            send_all(s, response(400, "application/json", error_json(e.what())));
            return;
        }
        std::vector<Message> messages;
        for (const auto& m : req["messages"].arr) {
            Message msg{m.get_string("role"), text_of(m["content"]), m.get_string("reasoning_content")};
            if (msg.reasoning.empty()) msg.reasoning = m.get_string("reasoning");
            messages.push_back(msg);
        }
        const bool stream = req.get_bool("stream", false);
        std::string effort = req.get_string("reasoning_effort", "high");
        if (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off") effort = "high";
        if (!req.get_bool("enable_thinking", true)) effort = "off";
        SamplerParams sp;
        sp.temperature = (float)req.get_number("temperature", 1.0);
        sp.top_p = (float)req.get_number("top_p", 0.95);
        sp.top_k = (int)req.get_number("top_k", 20);
        sp.seed = (uint64_t)req.get_number("seed", 0);
        Sampler sampler(sp);
        const int max_tokens = (int)req.get_number("max_tokens", req.get_number("max_completion_tokens", 4096));

        const std::string id = "chatcmpl-" + std::to_string(++request_id);
        const std::string created = std::to_string(std::chrono::duration_cast<std::chrono::seconds>(
                                                       std::chrono::system_clock::now().time_since_epoch())
                                                       .count());
        auto chunk = [&](const std::string& delta, const std::string& finish, const std::string& extra) {
            return "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created +
                   ",\"model\":\"qwen4\",\"choices\":[{\"index\":0,\"delta\":{" + delta + "},\"finish_reason\":" +
                   (finish.empty() ? "null" : json::quote(finish)) + "}]" + extra + "}\n\n";
        };
        if (stream) {
            send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
            send_all(s, chunk("\"role\":\"assistant\"", "", ""));
        }
        GenerateResult r;
        try {
            r = conv.generate(messages, effort, sampler, max_tokens, [&](const std::string& text, bool reasoning) {
                if (!stream) return true;
                return send_all(s, chunk(std::string(reasoning ? "\"reasoning_content\":" : "\"content\":") +
                                             json::quote(text), "", ""));  // false: client gone -> stop
            });
        } catch (const std::exception& e) {
            if (stream) send_all(s, "data: " + error_json(e.what()) + "\n\n");
            else send_all(s, response(400, "application/json", error_json(e.what())));
            return;
        }
        const std::string usage = ",\"usage\":{\"prompt_tokens\":" + std::to_string(r.prompt_tokens) +
                                  ",\"completion_tokens\":" + std::to_string(r.completion_tokens) +
                                  ",\"total_tokens\":" + std::to_string(r.prompt_tokens + r.completion_tokens) + "}";
        char timings[256];
        std::snprintf(timings, sizeof timings,
                      ",\"timings\":{\"prompt_n\":%d,\"prompt_per_second\":%.2f,\"predicted_n\":%d,\"predicted_per_second\":%.2f}",
                      r.prompt_fed, r.prompt_fed / std::max(r.prompt_seconds, 1e-9), r.completion_tokens,
                      r.completion_tokens / std::max(r.generate_seconds, 1e-9));
        std::printf("[%s] prompt %d (fed %d, %.1f tok/s), generated %d (%.1f tok/s), %s", id.c_str(),
                    r.prompt_tokens, r.prompt_fed, r.prompt_fed / std::max(r.prompt_seconds, 1e-9),
                    r.completion_tokens, r.completion_tokens / std::max(r.generate_seconds, 1e-9),
                    r.finish_reason.c_str());
        if (r.drafted) std::printf(", MTP drafts accepted %d/%d (%.0f%%)", r.accepted, r.drafted, 100.0 * r.accepted / r.drafted);
        std::printf("\n");
        if (stream) {
            send_all(s, chunk("", r.finish_reason, usage + timings));
            send_all(s, "data: [DONE]\n\n");
        } else {
            std::string msg = "{\"role\":\"assistant\",\"content\":" + json::quote(r.content);
            if (!r.reasoning.empty()) msg += ",\"reasoning_content\":" + json::quote(r.reasoning);
            msg += "}";
            send_all(s, response(200, "application/json",
                                 "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" + created +
                                     ",\"model\":\"qwen4\",\"choices\":[{\"index\":0,\"message\":" + msg +
                                     ",\"finish_reason\":" + json::quote(r.finish_reason) + "}]" + usage + timings + "}"));
        }
    }

    void handle(SOCKET s) {
        Request req;
        if (!read_request(s, req)) return;
        if (req.method == "OPTIONS") send_all(s, response(204, "text/plain", ""));
        else if (req.method == "GET" && (req.path == "/" || req.path == "/index.html"))
            send_all(s, response(200, "text/html; charset=utf-8",
                                 std::string(reinterpret_cast<const char*>(kWebUi), kWebUi_size)));
        else if (req.method == "GET" && req.path == "/props")
            send_all(s, response(200, "application/json",
                                 "{\"model\":\"Qwen4-35B-A3B\",\"n_ctx\":" + std::to_string(model.max_ctx()) +
                                     ",\"n_past\":" + std::to_string(model.n_past()) + "}"));
        else if (req.method == "GET" && req.path == "/v1/models")
            send_all(s, response(200, "application/json",
                                 "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4\",\"object\":\"model\",\"owned_by\":\"local\"}]}"));
        else if (req.method == "POST" && req.path == "/v1/chat/completions") chat_completions(s, req.body);
        else send_all(s, response(404, "application/json", error_json("not found: " + req.path)));
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: server MODEL.gguf NGRAM.gguf [--port 8090] [--host 127.0.0.1] [--ctx 32768] [--mtp 1]\n");
        return 2;
    }
    int port = 8090;
    std::string host = "127.0.0.1";
    uint32_t ctx = 32768;
    int mtp = 1;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--port") port = std::stoi(argv[i + 1]);
        else if (a == "--host") host = argv[i + 1];
        else if (a == "--ctx") ctx = (uint32_t)std::stoul(argv[i + 1]);
        else if (a == "--mtp") mtp = std::stoi(argv[i + 1]);
    }
    try {
        Model model(argv[1], argv[2], ctx, false, false, mtp > 0);
        gguf::File vocab_file({argv[1]});
        Tokenizer tok(vocab_file);
        Server server{model, tok, Conversation(model, tok)};
        server.conv.set_draft(model.has_mtp() ? mtp : 0);
        if (const char* e = std::getenv("QWEN4_MTP_MIN_PROB")) server.conv.set_draft_min_prob((float)std::atof(e));
        if (model.has_mtp()) std::printf("speculative decoding: %d MTP draft(s) per step\n", mtp);

        WSADATA wsa;
        WSAStartup(MAKEWORD(2, 2), &wsa);
        SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((u_short)port);
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (bind(ls, (sockaddr*)&addr, sizeof addr) != 0 || listen(ls, 16) != 0) {
            std::fprintf(stderr, "cannot listen on %s:%d\n", host.c_str(), port);
            return 1;
        }
        std::printf("listening on http://%s:%d  (web UI: /, API: /v1/chat/completions)\n", host.c_str(), port);
        std::fflush(stdout);
        for (;;) {
            SOCKET s = accept(ls, nullptr, nullptr);
            if (s == INVALID_SOCKET) continue;
            // streamed tokens are small writes, sometimes back to back (speculative
            // decoding): without TCP_NODELAY, Nagle + delayed ACKs stall them ~200 ms
            const BOOL nodelay = TRUE;
            setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof nodelay);
            server.handle(s);
            shutdown(s, SD_SEND);
            closesocket(s);
            std::fflush(stdout);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
