// Quantized matrix-vector kernels: one compute pipeline per ggml type (and per
// rows-per-workgroup choice), plus the shared IQ codebook buffer.
#pragma once

#include "gguf/gguf.h"
#include "vk/commands.h"

#include <map>
#include <utility>

namespace qwen4 {

// A weight matrix (N rows x K columns) stored in ggml format inside a buffer.
struct QMatrix {
    gguf::Type type = gguf::Type::F32;
    uint32_t K = 0, N = 0;
    vkc::BufferRange data;  // N * row_bytes bytes
};

class Matvec {
public:
    void init(const vkc::Context& ctx);
    void destroy(const vkc::Context& ctx);

    // Records y[y_off .. y_off+N) = W x[x_off .. x_off+K).
    void record(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                const QMatrix& w, const vkc::BufferRange& x, uint32_t x_off,
                const vkc::BufferRange& y, uint32_t y_off);

    const vkc::Buffer& grids() const { return grids_; }
    static const char* shader_for(gguf::Type t);  // e.g. "matvec_iq3_s.spv"

private:
    const vkc::Pipeline& pipeline(const vkc::Context& ctx, gguf::Type t, uint32_t rows);
    vkc::Buffer grids_;
    std::map<std::pair<gguf::Type, uint32_t>, vkc::Pipeline> pipelines_;
};

}  // namespace qwen4
