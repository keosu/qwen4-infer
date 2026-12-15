#include "model/quant.h"

#include "iq_grid_layout.h"
#include "model/iq_tables.h"

#include <algorithm>
#include <cstring>

namespace qwen4 {

namespace {
constexpr uint32_t kSubgroup = 64;  // one wave64 subgroup per workgroup

struct Push {
    uint32_t K, N, w_offset, x_offset, y_offset;
};

void put64(uint32_t* dst, const uint64_t* src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[2 * i] = (uint32_t)src[i];
        dst[2 * i + 1] = (uint32_t)(src[i] >> 32);
    }
}
}  // namespace

const char* Matvec::shader_for(gguf::Type t) {
    using gguf::Type;
    switch (t) {
        case Type::F32: return "matvec_f32.spv";
        case Type::BF16: return "matvec_bf16.spv";
        case Type::Q8_0: return "matvec_q8_0.spv";
        case Type::Q4_K: return "matvec_q4_k.spv";
        case Type::Q5_K: return "matvec_q5_k.spv";
        case Type::Q6_K: return "matvec_q6_k.spv";
        case Type::IQ4_XS: return "matvec_iq4_xs.spv";
        case Type::IQ2_XXS: return "matvec_iq2_xxs.spv";
        case Type::IQ2_XS: return "matvec_iq2_xs.spv";
        case Type::IQ2_S: return "matvec_iq2_s.spv";
        case Type::IQ3_XXS: return "matvec_iq3_xxs.spv";
        case Type::IQ3_S: return "matvec_iq3_s.spv";
        case Type::IQ1_M: return "matvec_iq1_m.spv";
        default: break;
    }
    throw std::runtime_error(std::string("no matvec kernel for ") + gguf::type_info(t).name);
}

void Matvec::init(const vkc::Context& ctx) {
    grids_ = vkc::Buffer::create(ctx, GRID_WORDS * 4, vkc::MemKind::DeviceLocal);
    auto* g = grids_.data<uint32_t>();
    std::memset(g, 0, GRID_WORDS * 4);
    for (int i = 0; i < 128; ++i) g[GRID_KSIGNS + i] = iq::ksigns_iq2xs[i];
    put64(g + GRID_IQ2XXS, iq::iq2xxs_grid, 256);
    put64(g + GRID_IQ2XS, iq::iq2xs_grid, 512);
    put64(g + GRID_IQ2S, iq::iq2s_grid, 1024);
    std::memcpy(g + GRID_IQ3XXS, iq::iq3xxs_grid, sizeof(iq::iq3xxs_grid));
    std::memcpy(g + GRID_IQ3S, iq::iq3s_grid, sizeof(iq::iq3s_grid));
    for (int i = 0; i < 16; ++i) g[GRID_KVALUES_IQ4NL + i] = (uint32_t)(int32_t)iq::kvalues_iq4nl[i];
    put64(g + GRID_IQ1S, iq::iq1s_grid, 2048);
}

void Matvec::destroy(const vkc::Context& ctx) {
    for (auto& [k, p] : pipelines_) p.destroy(ctx);
    pipelines_.clear();
    grids_.destroy(ctx);
}

const vkc::Pipeline& Matvec::pipeline(const vkc::Context& ctx, gguf::Type t, uint32_t rows) {
    auto key = std::make_pair(t, rows);
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    vkc::PipelineDesc d{shader_for(t), 4, sizeof(Push), {kSubgroup, rows}, kSubgroup};
    return pipelines_.emplace(key, vkc::Pipeline::create(ctx, d)).first->second;
}

void Matvec::record(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                    const QMatrix& w, const vkc::BufferRange& x, uint32_t x_off,
                    const vkc::BufferRange& y, uint32_t y_off) {
    // Enough rows per workgroup that the 64 threads have >= 2 sub-blocks each.
    const uint32_t subs = w.K / 32;
    const uint32_t rows = std::clamp(2 * kSubgroup / std::max(subs, 1u), 1u, 8u);
    const vkc::Pipeline& p = pipeline(ctx, w.type, rows);
    VkDescriptorSet set = pool.bind(ctx, p, {w.data, x, y, vkc::BufferRange(grids_)});
    Push pc{w.K, w.N, 0, x_off, y_off};
    rec.dispatch(p, set, &pc, (w.N + rows - 1) / rows);
}

}  // namespace qwen4
