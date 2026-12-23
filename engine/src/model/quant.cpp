#include "model/quant.h"

#include "iq_grid_layout.h"
#include "model/iq_tables.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace qwen4 {

namespace {
constexpr uint32_t kWorkgroup = 256;  // threads per workgroup (shaders/matvec_main.glsl)
constexpr uint32_t kSubgroup = 64;    // wave64
constexpr uint32_t kMaxMultiTokens = 8;  // NT of the small-batch matvec

// Must match `Push` in shaders/matvec_head.glsl.
struct Push {
    uint32_t K, N, w_offset, x_offset, y_offset;
    uint32_t expert_stride, ids_offset, x_stride, y_stride;
    uint32_t up_offset;
    uint32_t x_group = 1;      // MoE: slots sharing one x row
    uint32_t x_tok = 0, y_tok = 0;  // NT > 1: token strides
};

// Must match `PushMM` in shaders/matmul_main.glsl.
struct PushMM {
    uint32_t K, N, T, x_offset, x_stride, y_offset, y_stride;
    uint32_t expert_stride, n_used, x_per_assignment, up_offset, n_expert;
};

// IEEE half bits of a small integer value (|v| < 2048, exactly representable).
uint16_t half_of_int(int v) {
    if (v == 0) return 0;
    const uint16_t sign = v < 0 ? 0x8000 : 0;
    uint32_t a = (uint32_t)(v < 0 ? -v : v);
    int e = 0;
    while ((a >> e) > 1) ++e;                     // a = 1.m * 2^e
    const uint32_t mant = (a << (10 - e)) & 0x3FF;  // exact for e <= 10
    return (uint16_t)(sign | ((e + 15) << 10) | mant);
}

void put64(uint32_t* dst, const uint64_t* src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[2 * i] = (uint32_t)src[i];
        dst[2 * i + 1] = (uint32_t)(src[i] >> 32);
    }
}

// Rows per thread (x reuse): one value for dense matvecs, one for the MoE
// variants; QWEN4_MV_ROWS_DENSE / QWEN4_MV_ROWS_MOE override them for tuning.
uint32_t env_or(const char* name, uint32_t def) {
    const char* e = std::getenv(name);
    return e ? (uint32_t)std::atoi(e) : def;
}
uint32_t rows_per_thread(Matvec::Variant v) {
    static const uint32_t dense = env_or("QWEN4_MV_ROWS_DENSE", 2);
    static const uint32_t moe = env_or("QWEN4_MV_ROWS_MOE", 1);
    return v == Matvec::Variant::Plain ? dense : moe;
}
// Batched matmul (tiled GEMM, matmul_main.glsl): each thread computes TM rows
// x TN tokens, a workgroup 16*TM rows x 16*TN tokens. Dense (MM) and MoE
// (MMId / MMGateUp: few tokens per expert) differ;
// QWEN4_MM_{ROWS,TILE}_{DENSE,MOE} override them for tuning.
uint32_t mm_rows(Matvec::Variant v) {
    static const uint32_t dense = env_or("QWEN4_MM_ROWS_DENSE", 4), moe = env_or("QWEN4_MM_ROWS_MOE", 4);
    return v == Matvec::Variant::MM ? dense : moe;
}
uint32_t mm_tile(Matvec::Variant v) {
    static const uint32_t dense = env_or("QWEN4_MM_TILE_DENSE", 4), moe = env_or("QWEN4_MM_TILE_MOE", 2);
    return v == Matvec::Variant::MM ? dense : moe;
}
void check_mm_k(uint32_t K) {
    if (K % 32) throw std::runtime_error("matmul: K=" + std::to_string(K) + " not a multiple of 32");
}

// Cooperative-matrix matmul (matmul_coop.glsl): spec {SG_M, TMT, TNT}, a
// workgroup covers 16*TMT*SG_M rows x 16*TNT*(4/SG_M) tokens. Must fit the
// 32 KB of shared memory: (BM [x2 with gate+up] + BN) * 144 B + 4 KB.
// QWEN4_MMC_{DENSE,MOE,GU}="sg_m,tmt,tnt" override the defaults for tuning.
struct CoopCfg { uint32_t sg_m, tmt, tnt; };
uint32_t coop_bm(CoopCfg c) { return 16 * c.tmt * c.sg_m; }
uint32_t coop_bn(CoopCfg c) { return 16 * c.tnt * (4 / c.sg_m); }
CoopCfg env_cfg(const char* name, CoopCfg def) {
    const char* e = std::getenv(name);
    CoopCfg c = def;
    if (e && std::sscanf(e, "%u,%u,%u", &c.sg_m, &c.tmt, &c.tnt) != 3) c = def;
    return c;
}

// MoE matmul decoding into the cooperative matrices (matmul_direct.glsl): spec
// {NSG, NTG, 32 * NSG}, a workgroup covers 16*NSG rows x 16*NTG assignments.
// QWEN4_MMD_{GU,DOWN}="nsg,ntg" override the defaults for tuning.
struct DirectCfg { uint32_t nsg, ntg; };
DirectCfg direct_cfg(bool gate_up) {
    static const auto get = [](const char* name, DirectCfg def) {
        const char* e = std::getenv(name);
        DirectCfg c = def;
        if (e && std::sscanf(e, "%u,%u", &c.nsg, &c.ntg) != 2) c = def;
        return c;
    };
    static const DirectCfg gu = get("QWEN4_MMD_GU", {8, 4}), down = get("QWEN4_MMD_DOWN", {8, 4});
    return gate_up ? gu : down;
}

// matmul_direct.glsl writes decoded weights into cooperative-matrix elements:
// it relies on the driver's (implementation-defined) element layout, which
// coop_layout.comp checks once.
bool coop_layout_ok(const vkc::Context& ctx) {
    vkc::Pipeline p = vkc::Pipeline::create(ctx, {"coop_layout.spv", 1, 0, {}, 32});
    vkc::Buffer out = vkc::Buffer::create(ctx, 4, vkc::MemKind::HostCached);
    vkc::DescriptorPool pool = vkc::DescriptorPool::create(ctx, 1, 1);
    vkc::Recorder rec = vkc::Recorder::create(ctx);
    *out.data<uint32_t>() = 0;
    rec.begin(ctx);
    rec.dispatch(p, pool.bind(ctx, p, {out}), nullptr, 1);
    rec.end();
    rec.submit_and_wait(ctx);
    const bool ok = *out.data<uint32_t>() == 1;
    rec.destroy(ctx);
    pool.destroy(ctx);
    out.destroy(ctx);
    p.destroy(ctx);
    return ok;
}

// One thread per 32-element sub-block and ROWS rows: a workgroup covers
// (256 / (K/32)) * ROWS rows. K/32 must be a power of two <= 256.
uint32_t rows_per_workgroup(uint32_t K, uint32_t rows_per_thr) {
    const uint32_t subs = K / 32;
    if (K % 32 || subs == 0 || subs > kWorkgroup || (subs & (subs - 1)))
        throw std::runtime_error("matvec: K=" + std::to_string(K) + " not supported");
    return kWorkgroup / subs * rows_per_thr;
}
}  // namespace

bool Matvec::has_direct(gguf::Type t) { return t == gguf::Type::IQ3_S || t == gguf::Type::IQ3_XXS; }

std::string Matvec::shader_for(gguf::Type t, Variant v, bool coop, bool direct) {
    using gguf::Type;
    const char* base = nullptr;
    switch (t) {
        case Type::F32: base = "matvec_f32"; break;
        case Type::BF16: base = "matvec_bf16"; break;
        case Type::Q8_0: base = "matvec_q8_0"; break;
        case Type::Q4_K: base = "matvec_q4_k"; break;
        case Type::Q5_K: base = "matvec_q5_k"; break;
        case Type::Q6_K: base = "matvec_q6_k"; break;
        case Type::IQ4_XS: base = "matvec_iq4_xs"; break;
        case Type::IQ2_XXS: base = "matvec_iq2_xxs"; break;
        case Type::IQ2_XS: base = "matvec_iq2_xs"; break;
        case Type::IQ2_S: base = "matvec_iq2_s"; break;
        case Type::IQ3_XXS: base = "matvec_iq3_xxs"; break;
        case Type::IQ3_S: base = "matvec_iq3_s"; break;
        case Type::IQ1_M: base = "matvec_iq1_m"; break;
        default:
            throw std::runtime_error(std::string("no matvec kernel for ") + gguf::type_info(t).name);
    }
    switch (v) {
        case Variant::Plain: return std::string(base) + ".spv";
        case Variant::Ids: return std::string(base) + "_id.spv";
        case Variant::GateUp: return std::string(base) + "_gu.spv";
        case Variant::MM: return std::string(base) + (coop ? "_mmc.spv" : "_mm.spv");
        case Variant::MMId: return std::string(base) + (direct ? "_mmd_id.spv" : coop ? "_mmc_id.spv" : "_mm_id.spv");
        case Variant::MMGateUp: return std::string(base) + (direct ? "_mmd_gu.spv" : coop ? "_mmc_gu.spv" : "_mm_gu.spv");
    }
    return {};
}

void Matvec::init(const vkc::Context& ctx) {
    coop_ = ctx.coopmat_f16;
    // MoE matmuls with matmul_direct.glsl if the GPU has the cooperative-matrix
    // layout it relies on; QWEN4_NO_DIRECT=1 uses matmul_coop.glsl (comparisons)
    direct_ = coop_ && ctx.subgroup_min <= 32 && !env_or("QWEN4_NO_DIRECT", 0);
    if (direct_ && !coop_layout_ok(ctx)) {
        std::printf("cooperative matrices: unexpected element layout, MoE matmuls without matmul_direct.glsl\n");
        direct_ = false;
    }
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
    for (int b = 0; b < 256; ++b)
        g[GRID_IQ4NL_PAIRS + b] = half_of_int(iq::kvalues_iq4nl[b & 15]) |
                                  ((uint32_t)half_of_int(iq::kvalues_iq4nl[b >> 4]) << 16);
}

void Matvec::destroy(const vkc::Context& ctx) {
    for (auto& [k, p] : pipelines_) p.destroy(ctx);
    pipelines_.clear();
    grids_.destroy(ctx);
}

Matvec::MMShape Matvec::mm_shape(gguf::Type t, Variant v, uint32_t K, uint32_t N, uint32_t T) const {
    if (direct_ && v != Variant::MM && has_direct(t) && K % 128 == 0) {
        const DirectCfg d = direct_cfg(v == Variant::MMGateUp);
        return {16 * d.nsg, 16 * d.ntg, true, {d.nsg, d.ntg, 32 * d.nsg}, true};
    }
    if (coop_ && K % 64 == 0) {
        CoopCfg c{};
        if (v == Variant::MM) {
            // the largest tile that still gives the GPU enough workgroups
            static const CoopCfg dense = env_cfg("QWEN4_MMC_DENSE", {2, 4, 2});
            const CoopCfg options[] = {dense, {2, 2, 2}, {1, 2, 1}, {1, 1, 1}};
            for (const CoopCfg& o : options) {
                c = o;
                if (((N + coop_bm(o) - 1) / coop_bm(o)) * ((T + coop_bn(o) - 1) / coop_bn(o)) >= 128) break;
            }
        } else if (v == Variant::MMId) {
            static const CoopCfg moe = env_cfg("QWEN4_MMC_MOE", {2, 2, 1});
            c = moe;
        } else {
            static const CoopCfg gu = env_cfg("QWEN4_MMC_GU", {4, 1, 2});
            c = gu;
        }
        return {coop_bm(c), coop_bn(c), true, {c.sg_m, c.tmt, c.tnt}};
    }
    check_mm_k(K);
    uint32_t tm = mm_rows(v), tn = mm_tile(v);
    if (v == Variant::MM) {  // few rows (e.g. 8192 -> 260): smaller token tiles for more workgroups
        const uint32_t row_tiles = (N + 16 * tm - 1) / (16 * tm);
        while (tn > 1 && row_tiles * ((T + 16 * tn - 1) / (16 * tn)) < 128) tn /= 2;
    }
    return {16 * tm, 16 * tn, false, {tm, tn}};
}

const vkc::Pipeline& Matvec::pipeline(const vkc::Context& ctx, gguf::Type t, Variant v, const MMShape* mm,
                                      uint32_t nt) {
    const bool coop = mm && mm->coop, direct = mm && mm->direct;
    const std::vector<uint32_t> spec = mm ? mm->spec : std::vector<uint32_t>{rows_per_thread(v), nt};
    auto key = std::make_tuple(t, v, coop, direct, spec);
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    const uint32_t n_buf = v == Variant::Plain || v == Variant::MM ? 4u : mm ? 6u : 5u;
    vkc::PipelineDesc d{shader_for(t, v, coop, direct), n_buf,
                        mm ? (uint32_t)sizeof(PushMM) : (uint32_t)sizeof(Push), spec, direct ? 32u : kSubgroup};
    return pipelines_.emplace(key, vkc::Pipeline::create(ctx, d)).first->second;
}

void Matvec::record(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                    const QMatrix& w, const vkc::BufferRange& x, uint32_t x_off,
                    const vkc::BufferRange& y, uint32_t y_off, uint32_t T, uint32_t x_tok, uint32_t y_tok) {
    if (T > kMaxMultiTokens) throw std::runtime_error("matvec: at most 8 tokens per dispatch");
    const uint32_t rows = rows_per_workgroup(w.K, rows_per_thread(Variant::Plain));
    const vkc::Pipeline& p = pipeline(ctx, w.type, Variant::Plain, nullptr, T);
    VkDescriptorSet set = pool.bind(ctx, p, {w.data, x, y, vkc::BufferRange(grids_)});
    Push pc{w.K, w.N, 0, x_off, y_off, 0, 0, 0, 0, 0, 1, x_tok, y_tok};
    rec.dispatch(p, set, &pc, (w.N + rows - 1) / rows);
}

void Matvec::record_id(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                       const QMatrix& w, const vkc::BufferRange& ids, uint32_t ids_off, uint32_t n_slots,
                       const vkc::BufferRange& x, uint32_t x_off, uint32_t x_stride,
                       const vkc::BufferRange& y, uint32_t y_off, uint32_t y_stride, uint32_t x_group) {
    const uint32_t rows = rows_per_workgroup(w.K, rows_per_thread(Variant::Ids));
    const vkc::Pipeline& p = pipeline(ctx, w.type, Variant::Ids);
    VkDescriptorSet set = pool.bind(ctx, p, {w.data, x, y, vkc::BufferRange(grids_), ids});
    Push pc{w.K, w.N, 0, x_off, y_off, w.expert_stride, ids_off, x_stride, y_stride, 0, x_group};
    rec.dispatch(p, set, &pc, (w.N + rows - 1) / rows, n_slots);
}

void Matvec::record_gate_up(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                            const QMatrix& gate, const QMatrix& up, const vkc::BufferRange& ids,
                            uint32_t n_slots, const vkc::BufferRange& x, const vkc::BufferRange& y,
                            uint32_t x_stride, uint32_t x_group) {
    if (gate.type != up.type || gate.K != up.K || gate.N != up.N || gate.data.buffer != up.data.buffer ||
        up.data.offset != gate.data.offset + gate.data.size || gate.K / 32 > kSubgroup)
        throw std::runtime_error("record_gate_up: gate/up must be same-shaped, adjacent, K <= 2048");
    const uint32_t rows = rows_per_workgroup(gate.K, rows_per_thread(Variant::GateUp));
    const vkc::Pipeline& p = pipeline(ctx, gate.type, Variant::GateUp);
    const vkc::BufferRange both(*gate.data.buffer, gate.data.offset, gate.data.size + up.data.size);
    VkDescriptorSet set = pool.bind(ctx, p, {both, x, y, vkc::BufferRange(grids_), ids});
    Push pc{gate.K, gate.N, 0, 0, 0, gate.expert_stride, 0, x_stride, gate.N, (uint32_t)gate.data.size, x_group};
    rec.dispatch(p, set, &pc, (gate.N + rows - 1) / rows, n_slots);
}

void Matvec::record_matmul(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                           const QMatrix& w, uint32_t T, const vkc::BufferRange& x, uint32_t x_off,
                           uint32_t x_stride, const vkc::BufferRange& y, uint32_t y_off, uint32_t y_stride) {
    const MMShape sh = mm_shape(w.type, Variant::MM, w.K, w.N, T);
    const uint32_t bm = sh.bm, bn = sh.bn;
    const vkc::Pipeline& p = pipeline(ctx, w.type, Variant::MM, &sh);
    VkDescriptorSet set = pool.bind(ctx, p, {w.data, x, y, vkc::BufferRange(grids_)});
    PushMM pc{w.K, w.N, T, x_off, x_stride, y_off, y_stride, 0, 0, 0, 0, 0};
    rec.dispatch(p, set, &pc, (w.N + bm - 1) / bm, (T + bn - 1) / bn);
}

void Matvec::record_matmul_grouped(const vkc::Context& ctx, vkc::Recorder& rec, vkc::DescriptorPool& pool,
                                   const QMatrix& w, const QMatrix* up, const vkc::BufferRange& groups,
                                   uint32_t max_items, uint32_t n_expert, uint32_t n_used, const vkc::BufferRange& x,
                                   uint32_t x_stride, bool x_per_assignment, const vkc::BufferRange& y,
                                   uint32_t y_stride) {
    const MMShape sh = mm_shape(w.type, up ? Variant::MMGateUp : Variant::MMId, w.K, w.N, max_items);
    const uint32_t bm = sh.bm, bn = sh.bn;
    uint32_t up_offset = 0;
    vkc::BufferRange wr = w.data;
    if (up) {
        if (up->type != w.type || up->data.buffer != w.data.buffer || up->data.offset != w.data.offset + w.data.size)
            throw std::runtime_error("record_matmul_grouped: up must follow gate");
        up_offset = (uint32_t)w.data.size;
        wr = vkc::BufferRange(*w.data.buffer, w.data.offset, w.data.size + up->data.size);
    }
    const vkc::Pipeline& p = pipeline(ctx, w.type, up ? Variant::MMGateUp : Variant::MMId, &sh);
    VkDescriptorSet set = pool.bind(ctx, p, {wr, x, y, vkc::BufferRange(grids_), groups, groups});
    PushMM pc{w.K, w.N, 0, 0, x_stride, 0, y_stride, w.expert_stride, n_used, x_per_assignment ? 1u : 0u,
              up_offset, n_expert};
    rec.dispatch(p, set, &pc, (w.N + bm - 1) / bm, n_expert, (max_items + bn - 1) / bn);
}

}  // namespace qwen4
