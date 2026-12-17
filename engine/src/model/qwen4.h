// Qwen4-35B-A3B decoder on Vulkan.
//
// Two kinds of passes share one recording routine (record_pass), the same
// kernels and the same model state (recurrent state, KV / indexer caches):
//   - step(token):      one token; recorded once, replayed every token; matvec
//                       kernels (weights streamed once per token).
//   - prefill(tokens):  a prompt in chunks of up to kPrefillChunk tokens;
//                       batched matmul kernels (weights read once per chunk),
//                       MoE tokens grouped by expert; one recorded pass per
//                       piece size (full chunks, multiples of 64, powers of two).
// Per-token inputs (token embeddings, PLE n-gram rows, position) are written by
// the CPU into host-visible buffers before each submit; everything else stays
// on the GPU. Mirrors reference/model.py `Qwen4.step`.
#pragma once

#include "host/row_reader.h"
#include "model/config.h"
#include "model/quant.h"
#include "model/weights.h"

#include <map>
#include <memory>
#include <string>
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

    // `max_ctx`: context length (KV / indexer caches). Beyond the indexer's
    // top-k tokens, attention runs over the selected blocks (sparse).
    // `debug`: also record copies of intermediate values (see checkpoints()).
    // `profile`: timestamp every stage of each pass; print_profile().
    Model(const std::string& model_path, const std::string& ngram_path, uint32_t max_ctx = 32768,
          bool debug = false, bool profile = false);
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

    // Debug mode: intermediate values of the last step.
    const std::vector<Checkpoint>& checkpoints() const { return checkpoints_; }
    const float* debug_data(const Checkpoint& c) const;

    // where the time of the last prefill() went (wall clock, ms)
    struct PrefillStats { double record_ms = 0, inputs_ms = 0, gpu_ms = 0; };
    const PrefillStats& last_prefill_stats() const { return prefill_stats_; }
    double last_step_gpu_ms() const { return last_gpu_ms_; }
    double last_step_host_ms() const { return last_host_ms_; }   // CPU input preparation
    double last_step_wall_ms() const { return last_wall_ms_; }   // whole step() call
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

    void load_weights();
    void create_state();
    std::unique_ptr<Acts> create_acts(uint32_t T);
    void destroy_acts(Acts& a);
    void record_pass(Pass& pass, Acts& a, uint32_t T, bool decode);
    static uint32_t prefill_piece(size_t left);  // tokens in the next prefill pass
    Pass& prefill_pass(uint32_t T);
    // embeddings + PLE rows of tokens[first .. first+T) into a.res / a.ple_emb
    // (appends them to tokens_ on the way: PLE hashing needs the history)
    void write_inputs(Acts& a, const int32_t* toks, uint32_t T);
    void ple_rows(int64_t* rows) const;

    Config cfg_;
    uint32_t max_ctx_;
    bool debug_;
    bool profile_;
    std::unique_ptr<gguf::File> file_;
    vkc::Context ctx_;
    std::unique_ptr<WeightStore> weights_;
    Matvec mv_;
    std::vector<Layer> layers_;
    uint32_t out_hc_norm_ = 0;
    QMatrix out_hc_down_, out_hc_up_, output_;

    std::unique_ptr<Kernels> k_;
    std::unique_ptr<State> st_;
    std::unique_ptr<Acts> dec_, pre_;        // decode (T = 1) / prefill (T = kPrefillChunk)
    Pass decode_;
    std::map<uint32_t, Pass> prefill_;       // by piece size (see prefill_piece)
    const Pass* last_prefill_ = nullptr;
    PrefillStats prefill_stats_;
    std::vector<Checkpoint> checkpoints_;

    std::vector<int32_t> tokens_;
    std::vector<uint16_t> embd_raw_;  // scratch: BF16 token embedding rows
    std::vector<uint16_t> ple_raw_;   // scratch: BF16 PLE n-gram rows
    std::unique_ptr<RowReader> model_rows_, ngram_rows_;  // parallel row reads
    double last_gpu_ms_ = 0, last_host_ms_ = 0, last_wall_ms_ = 0;
};

}  // namespace qwen4
