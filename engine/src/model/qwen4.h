// Qwen4-35B-A3B decoder on Vulkan.
//
// All passes share one recording routine (record_pass), the same kernels and
// the same model state (recurrent state, KV / indexer caches):
//   - step(token) / verify(tokens): up to kMaxVerify tokens with matvec kernels
//     that read every weight once for all of them; logits for every token.
//     verify() keeps per-token snapshots of the recurrent state, so keep(k) can
//     drop the tokens after the k-th (speculative decoding).
//   - prefill(tokens): a prompt in chunks of up to kPrefillChunk tokens with
//     batched matmul kernels (MoE tokens grouped by expert); logits of the last.
//   - draft(): the model's multi-token-prediction layer (MTP, blk.40) proposes
//     the token after a given one from the trunk's last hidden state; its own KV
//     cache is kept up to date as the trunk advances.
// Every pass is recorded once (per token count) and replayed. Per-token inputs
// (embeddings, PLE n-gram rows, position) are written by the CPU before each
// submit; everything else stays on the GPU. Mirrors reference/model.py.
#pragma once

#include "host/row_reader.h"
#include "model/config.h"
#include "model/quant.h"
#include "model/weights.h"

#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace qwen4 {

struct Checkpoint {
    std::string name;   // reference trace name, e.g. "hc_mixed-3"
    uint64_t offset;    // byte offset in the debug buffer
    uint32_t count;     // floats
};

class Model {
public:
    static constexpr uint32_t kPrefillChunk = 1024;  // tokens per prefill pass
    static constexpr uint32_t kMaxVerify = 4;        // tokens per verify pass (1 + drafts)

    // `max_ctx`: context length (KV / indexer caches). Beyond the indexer's
    // top-k tokens, attention runs over the selected blocks (sparse).
    // `debug`: also record copies of intermediate values (see checkpoints()).
    // `profile`: timestamp every stage of each pass; print_profile().
    // `mtp`: load the MTP layer (speculative decoding with draft()).
    Model(const std::string& model_path, const std::string& ngram_path, uint32_t max_ctx = 32768,
          bool debug = false, bool profile = false, bool mtp = true);
    ~Model();

    const Config& config() const { return cfg_; }

    // Feeds one token; returns the n_vocab logits for the next token.
    const float* step(int32_t token);
    // Feeds many tokens at once (batched); returns the logits after the last one.
    const float* prefill(const std::vector<int32_t>& tokens);
    void reset();
    uint32_t n_past() const { return (uint32_t)tokens_.size(); }
    uint32_t max_ctx() const { return max_ctx_; }
    // most positions one query attends to: indexer top-k + an incomplete block
    uint32_t max_selected() const { return (uint32_t)(cfg_.idx_top_k + cfg_.kpool); }

    // ---- speculative decoding --------------------------------------------------
    bool has_mtp() const { return mtp_layer_ >= 0; }
    // Feeds T <= kMaxVerify tokens; returns T rows of n_vocab logits (row t:
    // the next token after tokens[t]).
    const float* verify(const int32_t* tokens, uint32_t T);
    // Keeps the first k (1..T) tokens of the last verify(), as if only those had
    // been fed.
    void keep(uint32_t k);
    // MTP draft: `next` is the token at position n_past() (sampled, not yet fed).
    // Returns the MTP layer's logits for the token after it. (It first catches
    // the MTP layer up on the fed tokens it has not seen.)
    const float* draft(int32_t next);
    // Continues a draft: logits for the token after `tok`, which follows the
    // token of the previous draft() / draft_next() call.
    const float* draft_next(int32_t tok);

    // Debug mode: intermediate values of the last step.
    const std::vector<Checkpoint>& checkpoints() const { return checkpoints_; }
    const float* debug_data(const Checkpoint& c) const;

    double last_step_gpu_ms() const { return last_gpu_ms_; }
    double last_step_host_ms() const { return last_host_ms_; }   // CPU input preparation
    double last_step_wall_ms() const { return last_wall_ms_; }   // whole step() call
    // where the time of the last prefill() went (wall clock, ms)
    struct PrefillStats { double record_ms = 0, inputs_ms = 0, gpu_ms = 0; };
    const PrefillStats& last_prefill_stats() const { return prefill_stats_; }
    // per-stage GPU time of the last decode step (or the last prefill chunk)
    void print_profile(bool prefill = false) const;

private:
    struct Layer;
    struct Kernels;
    struct Acts;    // activations of one pass (sized for its token count)
    struct State;   // model state shared by all passes
    struct Pass {   // a recorded command buffer (+ its descriptor sets)
        vkc::DescriptorPool pool;
        vkc::Recorder rec;
        std::vector<uint64_t> prof_bytes;    // weight bytes per profiled interval
        std::vector<double> intervals;       // seconds per interval of the last run
    };
    // What a pass computes.
    enum class Out { None, Last, All };   // logits: none / of the last token / of every token
    struct PassSpec {
        uint32_t T = 1;
        bool gemm = false;    // batched matmuls (prefill) instead of the small-batch matvec
        bool mtp = false;     // the MTP layer instead of the 40-layer trunk
        Out out = Out::All;
        bool chain = false;   // MTP: input h = its own previous output instead of the trunk's
        auto key() const { return std::make_tuple(T, gemm, mtp, (int)out, chain); }
    };

    void load_weights(bool mtp);
    void load_layer(int il, Layer& L);
    void create_state();
    std::unique_ptr<Acts> create_acts(uint32_t T, bool logits);
    void destroy_acts(Acts& a);
    void record_pass(Pass& pass, Acts& a, const PassSpec& spec);
    Pass& pass(const PassSpec& spec);   // recorded on first use
    Acts& acts_for(const PassSpec& spec);   // small-batch or prefill activations
    void run_pass(const PassSpec& spec);
    static uint32_t prefill_piece(size_t left);  // tokens in the next prefill pass
    // embeddings + PLE rows of toks[0..T) into a.res / a.ple_emb (appends them
    // to tokens_ on the way: PLE hashing needs the history)
    void write_inputs(Acts& a, const int32_t* toks, uint32_t T);
    // MTP inputs: embeddings of toks[0..T) into a.mtp_e, first position pos0
    void write_mtp_inputs(Acts& a, const int32_t* toks, uint32_t T, uint32_t pos0);
    void ple_rows(int64_t* rows) const;
    // runs the MTP layer over fed positions [mtp_done_, end) (no logits)
    void mtp_catch_up(uint32_t end);

    Config cfg_;
    uint32_t max_ctx_;
    bool debug_;
    bool profile_;
    std::unique_ptr<gguf::File> file_;
    vkc::Context ctx_;
    std::unique_ptr<WeightStore> weights_;
    Matvec mv_;
    std::vector<Layer> layers_;     // trunk, then the MTP layer (if loaded)
    int mtp_layer_ = -1;            // index in layers_
    uint32_t out_hc_norm_ = 0;
    QMatrix out_hc_down_, out_hc_up_, output_;

    std::unique_ptr<Kernels> k_;
    std::unique_ptr<State> st_;
    std::unique_ptr<Acts> dec_, pre_;   // small batches (<= kMaxVerify) / prefill chunks
    std::map<std::tuple<uint32_t, bool, bool, int, bool>, Pass> passes_;
    std::map<uint32_t, Pass> keep_;     // restore the recurrent state to snapshot k-1
    const Pass* last_decode_ = nullptr;
    const Pass* last_prefill_ = nullptr;
    PrefillStats prefill_stats_;
    std::vector<Checkpoint> checkpoints_;

    std::vector<int32_t> tokens_;
    uint32_t verify_base_ = 0, verify_T_ = 0;   // last verify(): first position, tokens
    uint32_t mtp_done_ = 0;                     // positions [0, mtp_done_) are in the MTP KV cache
    uint32_t mtp_pos_ = 0;                      // position of the last draft token
    std::vector<uint16_t> embd_raw_;  // scratch: BF16 token embedding rows
    std::vector<uint16_t> ple_raw_;   // scratch: BF16 PLE n-gram rows
    std::unique_ptr<RowReader> model_rows_, ngram_rows_;  // parallel row reads
    double last_gpu_ms_ = 0, last_host_ms_ = 0, last_wall_ms_ = 0;
};

}  // namespace qwen4
