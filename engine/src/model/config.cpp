#include "model/config.h"

#include <algorithm>
#include <cstdio>

namespace qwen4 {

Config Config::from_gguf(const gguf::File& f) {
    const std::string a = "qwen4exp.";
    Config c;
    c.n_embd = (int)f.i64(a + "embedding_length");
    c.n_nextn = (int)f.i64(a + "nextn_predict_layers");
    c.n_layer = (int)f.i64(a + "block_count") - c.n_nextn;
    c.n_vocab = (int)f.tensor("token_embd.weight").dims[1];
    c.eps = (float)f.f64(a + "attention.layer_norm_rms_epsilon");
    c.hc = (int)f.i64(a + "hyper_connection.count");
    c.hc_lr = (int)f.i64(a + "hyper_connection.low_rank");
    auto rec = f.bools(a + "attention.recurrent_layers");
    c.recurrent.assign(rec.begin(), rec.begin() + c.n_layer);

    c.gdn_hk = (int)f.i64(a + "ssm.group_count");
    c.gdn_hv = (int)f.i64(a + "ssm.time_step_rank");
    c.gdn_dk = (int)f.i64(a + "ssm.state_size");
    c.gdn_dv = (int)(f.i64(a + "ssm.inner_size") / c.gdn_hv);
    c.conv_k = (int)f.i64(a + "ssm.conv_kernel");

    c.n_head = (int)f.i64(a + "attention.head_count");
    c.n_head_kv = (int)f.i64(a + "attention.head_count_kv");
    c.head_dim = (int)f.i64(a + "attention.key_length");
    c.n_rot = (int)f.i64(a + "rope.dimension_count");
    c.rope_base = (float)f.f64(a + "rope.freq_base");
    c.idx_heads = (int)f.i64(a + "attention.indexer.head_count");
    c.idx_dim = (int)f.i64(a + "attention.indexer.key_length");
    c.idx_top_k = (int)f.i64(a + "attention.indexer.top_k");
    auto ratios = f.i64s(a + "attention.compress_ratios");
    c.kpool = (int)*std::max_element(ratios.begin(), ratios.end());

    c.n_expert = (int)f.i64(a + "expert_count");
    c.n_expert_used = (int)f.i64(a + "expert_used_count");
    c.n_ff_expert = (int)f.i64(a + "expert_feed_forward_length");
    c.n_ff_shared = (int)f.i64(a + "expert_shared_feed_forward_length");

    c.ple_layer = (int)f.i64s(a + "ple.layers").at(0);
    c.ple_ngram = (int)f.i64(a + "ple.ngram_size");
    c.ple_heads_per_ngram = (int)f.i64(a + "ple.heads_per_ngram");
    c.ple_conv_k = (int)f.i64(a + "ple.conv_kernel");
    c.ple_dim = (int)f.i64(a + "embedding_length_per_layer_input");
    c.ple_eos = f.i64(a + "ple.eos_token_id");
    c.ple_mult = f.i64s(a + "ple.layer_multipliers");
    c.ple_offsets = f.i64s(a + "ple.head_offsets");
    c.ple_vocab = f.i64s(a + "ple.head_vocab_sizes");
    return c;
}

void Config::print() const {
    int n_qsa = (int)std::count(recurrent.begin(), recurrent.end(), false);
    std::printf("qwen4: %d layers (%d GDN + %d QSA), d=%d, vocab=%d, hc=%dx(lr %d)\n", n_layer,
                n_layer - n_qsa, n_qsa, n_embd, n_vocab, hc, hc_lr);
    std::printf("  GDN: %d k-heads / %d v-heads, %dx%d state, conv %d\n", gdn_hk, gdn_hv, gdn_dk,
                gdn_dv, conv_k);
    std::printf("  QSA: %d heads / %d kv, dim %d, rope %d @ %.0f, indexer %dx%d top-%d pool %d\n",
                n_head, n_head_kv, head_dim, n_rot, rope_base, idx_heads, idx_dim, idx_top_k, kpool);
    std::printf("  MoE: %d experts, top-%d, ff %d (+shared %d)\n", n_expert, n_expert_used,
                n_ff_expert, n_ff_shared);
    std::printf("  PLE: layer %d, %d-gram, %d heads x %d, conv %d, eos %lld\n", ple_layer, ple_ngram,
                ple_heads(), ple_dim, ple_conv_k, (long long)ple_eos);
}

}  // namespace qwen4
