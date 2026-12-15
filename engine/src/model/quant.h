// Quantized matrix-vector kernels: one compute pipeline per ggml type (and per
// rows-per-workgroup choice and plain / expert-id variant), plus the shared IQ
// codebook buffer.
#pragma once

#include "gguf/gguf.h"
#include "vk/commands.h"

#include <map>
#include <tuple>

namespace qwen4 {

// A weight matrix (N rows x K columns) stored in ggml format inside a buffer.
// For stacked MoE experts, `data` covers all experts and `expert_stride` is
// the byte size of one expert matrix.
struct QMatrix {
    gguf::Type type = gguf::Type::F32;
    uint32_t K = 0, N = 0;
    vkc::BufferRange data;
    uint32_t expert_stride = 0;
};

class Matvec {
public:
    void init(const vkc::Context& ctx);
    void destroy(const vkc::Context& ctx);

    // y[y_off .. y_off+N) = W x[x_off .. x_off+K)
    void record(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                const QMatrix& w, const vkc::BufferRange& x, uint32_t x_off,
                const vkc::BufferRange& y, uint32_t y_off);

    // MoE: for slot s in [0, n_slots): expert e = ids[ids_off + s];
    //   y[y_off + s*y_stride ..] = W_e x[x_off + s*x_stride ..]   (x_stride 0 = shared x)
    void record_id(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                   const QMatrix& w, const vkc::BufferRange& ids, uint32_t ids_off, uint32_t n_slots,
                   const vkc::BufferRange& x, uint32_t x_off, uint32_t x_stride,
                   const vkc::BufferRange& y, uint32_t y_off, uint32_t y_stride);

    const vkc::Buffer& grids() const { return grids_; }
    static std::string shader_for(gguf::Type t, bool with_ids);  // e.g. "matvec_iq3_s_id.spv"

private:
    const vkc::Pipeline& pipeline(const vkc::Context& ctx, gguf::Type t, uint32_t rows, bool ids);
    vkc::Buffer grids_;
    std::map<std::tuple<gguf::Type, uint32_t, bool>, vkc::Pipeline> pipelines_;
};

}  // namespace qwen4
