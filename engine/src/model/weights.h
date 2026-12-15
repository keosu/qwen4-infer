// Weight storage on the GPU.
//
// Tensors are packed into 1 GiB arena buffers (Vulkan caps one allocation at
// 2 GiB on this driver). Arenas are taken from the device-local heap while the
// driver's memory budget allows it (keeping a safety margin), then from the
// host heap; on this APU both are the same LPDDR5X, device-local is ~8% faster.
//
// Weights are copied in with plain file reads straight into the mapped arena
// memory; the model file is never mapped as a whole.
//
// Small parameters that kernels read directly (norm weights, conv weights,
// ssm_a, dt_bias, ...) are converted to float32 into one `aux` buffer and
// addressed by float offset.
#pragma once

#include "gguf/gguf.h"
#include "model/quant.h"

#include <deque>
#include <string>
#include <vector>

namespace qwen4 {

class WeightStore {
public:
    WeightStore(const vkc::Context& ctx, const gguf::File& file) : ctx_(ctx), file_(file) {}
    ~WeightStore();

    // Raw ggml bytes of a tensor as a matvec operand (K = dims[0], N = dims[1]).
    // 3-D tensors are stacked experts: N = dims[1], expert_stride = one expert.
    QMatrix matrix(const std::string& name);
    // Two tensors placed back to back in one arena (for fused kernels such as
    // the MoE gate+up matvec).
    std::pair<QMatrix, QMatrix> matrix_pair(const std::string& a, const std::string& b);

    // Float32 copy of a small tensor in the aux buffer; returns its float offset.
    uint32_t aux(const std::string& name);
    // Uploads the aux buffer (call once, after all aux() calls).
    void finish_aux();
    const vkc::Buffer& aux_buffer() const { return aux_buf_; }

    void print_summary() const;

private:
    vkc::BufferRange alloc(uint64_t bytes);
    QMatrix load_into(const gguf::Tensor& t, vkc::BufferRange range);

    const vkc::Context& ctx_;
    const gguf::File& file_;
    struct Arena {
        vkc::Buffer buf;
        uint64_t used = 0;
    };
    // deque: QMatrix ranges point at arena buffers, so their addresses must stay put
    std::deque<Arena> arenas_;
    std::vector<float> aux_host_;
    vkc::Buffer aux_buf_;
    uint64_t bytes_device_ = 0, bytes_host_ = 0;
};

}  // namespace qwen4
