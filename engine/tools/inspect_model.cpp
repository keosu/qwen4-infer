// Prints the model config and a per-type / per-category breakdown of the
// weights, including bytes read per decoded token (cross-check with
// D:\tools\gguf_bytes_per_token.py: ~2.39 GB).
#include "gguf/gguf.h"
#include "model/config.h"

#include <cstdio>
#include <map>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: inspect_model MODEL-00001.gguf [NGRAM.gguf]\n");
        return 1;
    }
    std::vector<std::string> paths(argv + 1, argv + argc);
    gguf::File f(paths);
    auto cfg = qwen4::Config::from_gguf(f);
    cfg.print();

    std::map<std::string, std::pair<uint64_t, uint64_t>> by_type;  // type -> (count, bytes)
    double per_token = 0;
    for (const auto& [name, t] : f.tensors()) {
        auto& e = by_type[gguf::type_info(t.type).name];
        e.first++;
        e.second += t.bytes;
        bool lookup = name == "token_embd.weight" || name.find("per_layer_token_embd") != std::string::npos;
        bool mtp = name.rfind("blk." + std::to_string(cfg.n_layer) + ".", 0) == 0;
        if (lookup || mtp) continue;
        bool routed = name.find("_exps.") != std::string::npos;
        per_token += routed ? (double)t.bytes * cfg.n_expert_used / cfg.n_expert : (double)t.bytes;
    }
    std::printf("\n%-8s %6s %10s\n", "type", "count", "GB");
    for (const auto& [type, e] : by_type)
        std::printf("%-8s %6llu %10.2f\n", type.c_str(), (unsigned long long)e.first, e.second / 1e9);
    std::printf("bytes read per decoded token: %.3f GB\n", per_token / 1e9);
    return 0;
}
