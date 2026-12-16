// Qwen4-35B-A3B decoder on Vulkan: one token per step.
//
// The whole step (40 layers + output head) is recorded once into a single
// command buffer and replayed for every token. Per-token inputs are written by
// the CPU into host-visible buffers before each submit:
//   - the token embedding, copied into the 4 hyper-connection streams,
//   - the PLE n-gram embedding rows (hashed on the CPU, read from the table file),
//   - params = { pos, n_tokens }.
// Everything else (routing, attention, recurrent state) stays on the GPU.
//
// Mirrors reference/model.py `Qwen4.step`.
#pragma once

#include "host/row_reader.h"
#include "model/config.h"
#include "model/quant.h"
#include "model/weights.h"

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
    // `max_ctx`: context length (KV / indexer caches). Beyond the indexer's
    // top-k tokens, attention runs over the selected blocks (sparse).
    // `debug`: also record copies of intermediate values (see checkpoints()).
    // `profile`: timestamp every stage; print_profile() after a step.
    Model(const std::string& model_path, const std::string& ngram_path, uint32_t max_ctx = 32768,
          bool debug = false, bool profile = false);
    ~Model();

    const Config& config() const { return cfg_; }

    // Feeds one token; returns pointer to the n_vocab logits for the next token.
    const float* step(int32_t token);
    void reset();
    uint32_t n_past() const { return (uint32_t)tokens_.size(); }
    uint32_t max_ctx() const { return max_ctx_; }
    // most positions one query attends to: indexer top-k + an incomplete block
    uint32_t max_selected() const { return (uint32_t)(cfg_.idx_top_k + cfg_.kpool); }

    // Debug mode: intermediate values of the last step.
    const std::vector<Checkpoint>& checkpoints() const { return checkpoints_; }
    const float* debug_data(const Checkpoint& c) const;

    double last_step_gpu_ms() const { return last_gpu_ms_; }
    double last_step_host_ms() const { return last_host_ms_; }   // CPU input preparation
    double last_step_wall_ms() const { return last_wall_ms_; }   // whole step() call
    void print_profile() const;

private:
    struct Layer;
    void load_weights();
    void create_buffers();
    void record();
    void ple_rows(int64_t* rows) const;

    Config cfg_;
    uint32_t max_ctx_;
    bool debug_;
    bool profile_;
    std::vector<uint64_t> prof_bytes_;   // weight bytes per profiled interval
    std::vector<double> last_intervals_;
    std::unique_ptr<gguf::File> file_;
    vkc::Context ctx_;
    std::unique_ptr<WeightStore> weights_;
    Matvec mv_;
    std::vector<Layer> layers_;
    // output head
    uint32_t out_hc_norm_ = 0;
    QMatrix out_hc_down_, out_hc_up_, output_;

    struct Kernels;
    std::unique_ptr<Kernels> k_;
    struct Buffers;
    std::unique_ptr<Buffers> b_;
    vkc::DescriptorPool pool_;
    vkc::Recorder rec_;
    std::vector<Checkpoint> checkpoints_;

    std::vector<int32_t> tokens_;
    std::vector<uint16_t> embd_row_;  // scratch for the BF16 token embedding row
    std::vector<uint16_t> ple_raw_;   // scratch for the BF16 PLE n-gram rows
    std::unique_ptr<RowReader> model_rows_, ngram_rows_;  // parallel row reads
    double last_gpu_ms_ = 0, last_host_ms_ = 0, last_wall_ms_ = 0;
};

}  // namespace qwen4
