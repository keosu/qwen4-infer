// Quantized matrix-vector kernels: one compute pipeline per ggml type (and per
// rows-per-workgroup choice and plain / expert-id variant), plus the shared IQ
// codebook buffer.
#pragma once

#include "gguf/gguf.h"
#include "vk/commands.h"

#include <map>
#include <tuple>
#include <utility>
#include <vector>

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
    // T > 1 (small batches, <= 8): tokens t at x_off + t*x_tok / y_off + t*y_tok,
    // the weights are read once for all of them.
    void record(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                const QMatrix& w, const vkc::BufferRange& x, uint32_t x_off,
                const vkc::BufferRange& y, uint32_t y_off, uint32_t T = 1, uint32_t x_tok = 0, uint32_t y_tok = 0);

    // MoE: for slot s in [0, n_slots): expert e = ids[ids_off + s];
    //   y[y_off + s*y_stride ..] = W_e x[x_off + (s/x_group)*x_stride ..]   (x_stride 0 = shared x)
    void record_id(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                   const QMatrix& w, const vkc::BufferRange& ids, uint32_t ids_off, uint32_t n_slots,
                   const vkc::BufferRange& x, uint32_t x_off, uint32_t x_stride,
                   const vkc::BufferRange& y, uint32_t y_off, uint32_t y_stride, uint32_t x_group = 1);

    // Fused MoE gate+up: `gate` and `up` are stacked expert matrices of the same
    // type stored back to back (up.data starts right after gate.data in the same
    // buffer). For slot s: y[s*N + r] = silu(gate_e[r] . x) * (up_e[r] . x), with
    // x at (s / x_group) * x_stride (default: one shared x).
    void record_gate_up(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                        const QMatrix& gate, const QMatrix& up, const vkc::BufferRange& ids,
                        uint32_t n_slots, const vkc::BufferRange& x, const vkc::BufferRange& y,
                        uint32_t x_stride = 0, uint32_t x_group = 1);

    // ---- batched (prompt prefill) --------------------------------------------
    // Y[y_off + t*y_stride ..] = W X[x_off + t*x_stride ..]  for t < T
    void record_matmul(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                       const QMatrix& w, uint32_t T, const vkc::BufferRange& x, uint32_t x_off,
                       uint32_t x_stride, const vkc::BufferRange& y, uint32_t y_off, uint32_t y_stride);
    // MoE with tokens grouped by expert: `groups` = offs[n_expert+1] then the
    // assignment list (a = token*n_used + slot) ordered by expert. X row of a is
    // a (x_per_assignment) or a / n_used; Y row is a. With `up` (adjacent to
    // `w`, same shape) the output is silu(w.x) * (up.x). `max_items`: bound on
    // the assignments of one expert (= tokens in the chunk).
    void record_matmul_grouped(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                               const QMatrix& w, const QMatrix* up, const vkc::BufferRange& groups,
                               uint32_t max_items, uint32_t n_expert, uint32_t n_used, const vkc::BufferRange& x,
                               uint32_t x_stride, bool x_per_assignment, const vkc::BufferRange& y,
                               uint32_t y_stride);

    const vkc::Buffer& grids() const { return grids_; }
    enum class Variant { Plain, Ids, GateUp, MM, MMId, MMGateUp };
    // e.g. "matvec_iq3_s_id.spv"; `coop`: cooperative-matrix matmul ("_mmc*");
    // `direct`: the MoE matmul decoding into the matrices ("_mmd*", matmul_direct.glsl)
    static std::string shader_for(gguf::Type t, Variant v, bool coop = false, bool direct = false);
    // formats with a matmul_direct.glsl variant (dequant16): the build compiles them for these
    static bool has_direct(gguf::Type t);
    bool coop() const { return coop_; }  // batched matmuls on cooperative matrices (WMMA)

private:
    // Tile shape of a batched matmul: a workgroup covers bm rows x bn tokens;
    // `spec` = the shader's specialization constants.
    struct MMShape {
        uint32_t bm, bn;
        bool coop;
        std::vector<uint32_t> spec;
        bool direct = false;  // matmul_direct.glsl (subgroup size 32)
    };
    MMShape mm_shape(gguf::Type t, Variant v, uint32_t K, uint32_t N, uint32_t T) const;
    // `nt`: tokens per dispatch of the matvec variants (spec constant NT)
    const vkc::Pipeline& pipeline(const vkc::Context& ctx, gguf::Type t, Variant v, const MMShape* mm = nullptr,
                                  uint32_t nt = 1);
    vkc::Buffer grids_;
    bool coop_ = false;
    bool direct_ = false;  // MoE matmuls with matmul_direct.glsl where the format has it
    std::map<std::tuple<gguf::Type, Variant, bool, bool, std::vector<uint32_t>>, vkc::Pipeline> pipelines_;
};

}  // namespace qwen4
