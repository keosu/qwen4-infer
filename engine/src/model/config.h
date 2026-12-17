// Qwen4-35B-A3B ("qwen4exp") hyper-parameters, read from GGUF metadata.
// Mirrors reference/model.py `Config`.
#pragma once

#include "gguf/gguf.h"

#include <cstdint>
#include <vector>

namespace qwen4 {

struct Config {
    // trunk
    int n_embd = 0;          // 2048
    int n_layer = 0;         // 40 (the MTP layer blk.40 is excluded)
    int n_nextn = 0;         // MTP layers after the trunk (blk.40): 1
    int n_vocab = 0;         // 248320
    float eps = 1e-6f;
    int hc = 0;              // hyper-connection streams (4)
    int hc_lr = 0;           // hyper-connection low rank (256)
    std::vector<bool> recurrent;  // per layer: true = Gated DeltaNet, false = QSA

    // Gated DeltaNet
    int gdn_hk = 0, gdn_hv = 0;   // key heads (16), value heads (32)
    int gdn_dk = 0, gdn_dv = 0;   // 128, 128
    int conv_k = 0;               // short conv kernel (4)
    int gdn_key_dim() const { return gdn_hk * gdn_dk; }
    int gdn_val_dim() const { return gdn_hv * gdn_dv; }
    int gdn_conv_dim() const { return 2 * gdn_key_dim() + gdn_val_dim(); }

    // Qwen Sparse Attention
    int n_head = 0, n_head_kv = 0, head_dim = 0;  // 16, 2, 256
    int n_rot = 0;                                 // 64
    float rope_base = 0;                           // 1e7
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0; // 4, 128, 2048
    int kpool = 0;                                 // tokens per indexer block (4)

    // MoE
    int n_expert = 0, n_expert_used = 0, n_ff_expert = 0, n_ff_shared = 0;

    // PLE n-gram embedding
    int ple_layer = -1;
    int ple_ngram = 0, ple_heads_per_ngram = 0, ple_conv_k = 0, ple_dim = 0;
    int64_t ple_eos = 0;
    std::vector<int64_t> ple_mult, ple_offsets, ple_vocab;
    int ple_heads() const { return (ple_ngram - 1) * ple_heads_per_ngram; }

    static Config from_gguf(const gguf::File& f);
    void print() const;
};

}  // namespace qwen4
