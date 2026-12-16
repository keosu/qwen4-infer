#include "model/qwen4.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <tuple>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace qwen4 {

using vkc::Buffer;
using vkc::BufferRange;
using vkc::MemKind;
using vkc::Pipeline;

// ---------------------------------------------------------------------------
// per-layer weights
// ---------------------------------------------------------------------------
struct Model::Layer {
    bool recurrent = true;
    // hyper-connection mixers (attention / ffn)
    uint32_t hc_attn_norm = 0, hc_ffn_norm = 0;
    QMatrix hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up;
    // Gated DeltaNet
    QMatrix qkvz, ba, ssm_out;
    uint32_t conv_w = 0, dt_bias = 0, ssm_a = 0, ssm_norm = 0;
    // Qwen Sparse Attention
    QMatrix wq, wk, wv, wo;
    uint32_t q_norm = 0, k_norm = 0;
    QMatrix idx_k, idx_q;                 // lightning indexer projections
    uint32_t idx_k_norm = 0, idx_q_norm = 0;
    // MoE
    QMatrix router, sh_gate, gate_exps, up_exps, down_exps, gate_sh, up_sh, down_sh;
    // PLE n-gram injection (one layer only)
    bool ple = false;
    QMatrix ple_key, ple_value;
    uint32_t ple_nk = 0, ple_nq = 0, ple_nc = 0, ple_cw = 0;
};

// ---------------------------------------------------------------------------
// kernels (push-constant structs mirror the shaders)
// ---------------------------------------------------------------------------
struct PushRms { uint32_t n, in_off, w_off, w_stride, out_off; float eps; };
struct PushLowRank { uint32_t lr, hc; };
struct PushHcPre { uint32_t n, hc; };
struct PushHcPost { uint32_t n, hc, inj_off; };
struct PushConv { uint32_t dim, w_off; };
struct PushRecur { uint32_t hk, hv, dk, dv, key_dim, z_off, dt_off, a_off, norm_off; float eps; };
struct PushQsaPrep { uint32_t head_dim, n_head, n_kv, n_rot, qn_off, kn_off; float rope_base, eps; };
struct PushQsaAttn { uint32_t head_dim, n_head, n_kv; };
struct PushQsaIndex { uint32_t dim, heads, kpool, n_rot, kn_off, qn_off; float rope_base, eps; };
struct PushQsaScore { uint32_t dim, heads, kpool, max_blocks; };
struct PushQsaSelect { uint32_t kpool, max_blocks; };
struct PushRoute { uint32_t n_expert, n_used; };
struct PushN { uint32_t n; };
struct PushCombine { uint32_t n, n_used; };
struct PushPle { uint32_t n, hc, nk_off, nq_off, nc_off, cw_off, K, D, ring; float eps; };

struct Model::Kernels {
    Pipeline rmsnorm, hc_lowrank, hc_pre, hc_post, gdn_conv, gdn_recur, qsa_prep, qsa_index, qsa_score,
        qsa_select, qsa_attn, moe_route, swiglu, moe_combine, ple_mix;

    Kernels(const vkc::Context& c, uint32_t max_sel) {
        auto mk = [&](const char* shader, uint32_t nbuf, uint32_t push, std::vector<uint32_t> spec = {}) {
            return Pipeline::create(c, {shader, nbuf, push, std::move(spec), 64});
        };
        rmsnorm = mk("rmsnorm.spv", 3, sizeof(PushRms));
        hc_lowrank = mk("hc_lowrank.spv", 1, sizeof(PushLowRank));
        hc_pre = mk("hc_pre.spv", 3, sizeof(PushHcPre));
        hc_post = mk("hc_post.spv", 3, sizeof(PushHcPost));
        gdn_conv = mk("gdn_conv.spv", 4, sizeof(PushConv));
        gdn_recur = mk("gdn_recur.spv", 6, sizeof(PushRecur));
        qsa_prep = mk("qsa_prep.spv", 8, sizeof(PushQsaPrep));
        qsa_index = mk("qsa_index.spv", 7, sizeof(PushQsaIndex));
        qsa_score = mk("qsa_score.spv", 4, sizeof(PushQsaScore));
        qsa_select = mk("qsa_select.spv", 4, sizeof(PushQsaSelect));
        qsa_attn = mk("qsa_attn.spv", 7, sizeof(PushQsaAttn), {max_sel});
        moe_route = mk("moe_route.spv", 3, sizeof(PushRoute));
        swiglu = mk("swiglu.spv", 3, sizeof(PushN));
        moe_combine = mk("moe_combine.spv", 5, sizeof(PushCombine));
        ple_mix = mk("ple_mix.spv", 6, sizeof(PushPle));
    }
    void destroy(const vkc::Context& c) {
        for (Pipeline* p : {&rmsnorm, &hc_lowrank, &hc_pre, &hc_post, &gdn_conv, &gdn_recur, &qsa_prep,
                            &qsa_index, &qsa_score, &qsa_select, &qsa_attn, &moe_route, &swiglu, &moe_combine,
                            &ple_mix})
            p->destroy(c);
    }
};

// ---------------------------------------------------------------------------
// activations and state
// ---------------------------------------------------------------------------
struct Model::Buffers {
    // trunk
    Buffer res, xn, lo, gate, x, y;
    // GDN scratch
    Buffer qkvz, ba, conv, gdn_o;
    // QSA scratch
    Buffer qg, kin, vin, qout, attn;
    Buffer idx_kr, idx_qr, qidx, scores, sel_list, sel_count;  // indexer + block selection
    // MoE scratch
    Buffer router, sg, ids, wts, ge, ue, he, de, shg, shu, shh, sho;
    // PLE
    Buffer ple_emb, ple_key, ple_val, ple_hist;
    // output, per-step inputs, debug
    Buffer logits, logits_host, params, debug;
    // recurrent / attention state per layer
    std::vector<Buffer> conv_state, ssm_state, kcache, vcache, idx_raw, idx_pooled;

    std::vector<Buffer*> all() {
        std::vector<Buffer*> v{&res, &xn, &lo, &gate, &x, &y, &qkvz, &ba, &conv, &gdn_o, &qg, &kin, &vin,
                               &qout, &attn, &idx_kr, &idx_qr, &qidx, &scores, &sel_list, &sel_count, &router, &sg, &ids, &wts, &ge, &ue, &he, &de, &shg, &shu,
                               &shh, &sho, &ple_emb, &ple_key, &ple_val, &ple_hist, &logits, &logits_host, &params,
                               &debug};
        for (auto* list : {&conv_state, &ssm_state, &kcache, &vcache, &idx_raw, &idx_pooled})
            for (auto& b : *list) v.push_back(&b);
        return v;
    }
};

namespace {
constexpr uint32_t kPleRing = 16;  // >= (ple_conv_k - 1) * ple_ngram + 1

Buffer f32_buffer(const vkc::Context& c, uint64_t n, MemKind kind = MemKind::DeviceLocal) {
    Buffer b = Buffer::create(c, std::max<uint64_t>(n, 4) * 4, kind);
    std::memset(b.mapped, 0, b.size);
    return b;
}
}  // namespace

// ---------------------------------------------------------------------------
// construction
// ---------------------------------------------------------------------------
Model::Model(const std::string& model_path, const std::string& ngram_path, uint32_t max_ctx, bool debug,
             bool profile)
    : max_ctx_(max_ctx), debug_(debug), profile_(profile) {
    file_ = std::make_unique<gguf::File>(std::vector<std::string>{model_path, ngram_path});
    cfg_ = Config::from_gguf(*file_);
    if (max_ctx_ % cfg_.kpool) throw std::runtime_error("max_ctx must be a multiple of the indexer block size");
    ctx_ = vkc::Context::create();
    mv_.init(ctx_);
    k_ = std::make_unique<Kernels>(ctx_, max_selected());
    embd_row_.resize(cfg_.n_embd);
    ple_raw_.resize((size_t)cfg_.ple_heads() * cfg_.ple_dim);
    model_rows_ = std::make_unique<RowReader>(model_path);
    ngram_rows_ = std::make_unique<RowReader>(ngram_path);

    auto t0 = std::chrono::steady_clock::now();
    load_weights();
    std::printf("loaded weights in %.1f s\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    weights_->print_summary();
    create_buffers();
    pool_ = vkc::DescriptorPool::create(ctx_, 8192, 49152);
    rec_ = vkc::Recorder::create(ctx_, profile_ ? 4096 : 4);
    record();
    ctx_.print_memory_budget();
}

Model::~Model() {
    vkDeviceWaitIdle(ctx_.device);
    rec_.destroy(ctx_);
    pool_.destroy(ctx_);
    for (Buffer* b : b_->all()) b->destroy(ctx_);
    k_->destroy(ctx_);
    mv_.destroy(ctx_);
    weights_.reset();
    ctx_.destroy();
}

void Model::load_weights() {
    weights_ = std::make_unique<WeightStore>(ctx_, *file_);
    WeightStore& w = *weights_;
    layers_.resize(cfg_.n_layer);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        Layer& L = layers_[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        std::printf("\rloading layer %d/%d", il + 1, cfg_.n_layer);
        std::fflush(stdout);
        L.recurrent = cfg_.recurrent[il];
        L.hc_attn_norm = w.aux(p + "hc_attn_norm.weight");
        L.hc_ffn_norm = w.aux(p + "hc_ffn_norm.weight");
        L.hc_attn_down = w.matrix(p + "hc_attn_down_inject.weight");
        L.hc_attn_up = w.matrix(p + "hc_attn_up.weight");
        L.hc_ffn_down = w.matrix(p + "hc_ffn_down_inject.weight");
        L.hc_ffn_up = w.matrix(p + "hc_ffn_up.weight");
        if (L.recurrent) {
            L.qkvz = w.matrix(p + "attn_qkv_gate.weight");
            L.ba = w.matrix(p + "ssm_beta_alpha.weight");
            L.ssm_out = w.matrix(p + "ssm_out.weight");
            L.conv_w = w.aux(p + "ssm_conv1d.weight");
            L.dt_bias = w.aux(p + "ssm_dt.bias");
            L.ssm_a = w.aux(p + "ssm_a");
            L.ssm_norm = w.aux(p + "ssm_norm.weight");
        } else {
            L.wq = w.matrix(p + "attn_q.weight");
            L.wk = w.matrix(p + "attn_k.weight");
            L.wv = w.matrix(p + "attn_v.weight");
            L.wo = w.matrix(p + "attn_output.weight");
            L.q_norm = w.aux(p + "attn_q_norm.weight");
            L.k_norm = w.aux(p + "attn_k_norm.weight");
            L.idx_k = w.matrix(p + "indexer.k_proj.weight");
            L.idx_q = w.matrix(p + "indexer.q_proj.weight");
            L.idx_k_norm = w.aux(p + "indexer.k_norm.weight");
            L.idx_q_norm = w.aux(p + "indexer.q_norm.weight");
        }
        L.router = w.matrix(p + "ffn_gate_inp.weight");
        L.sh_gate = w.matrix(p + "ffn_gate_inp_shexp.weight");
        L.gate_sh = w.matrix(p + "ffn_gate_shexp.weight");
        L.up_sh = w.matrix(p + "ffn_up_shexp.weight");
        L.down_sh = w.matrix(p + "ffn_down_shexp.weight");
        if (il == cfg_.ple_layer) {
            L.ple = true;
            L.ple_key = w.matrix(p + "ple_key.weight");
            L.ple_value = w.matrix(p + "ple_value.weight");
            L.ple_nk = w.aux(p + "ple_norm_key.weight");
            L.ple_nq = w.aux(p + "ple_norm_query.weight");
            L.ple_nc = w.aux(p + "ple_norm_conv.weight");
            L.ple_cw = w.aux(p + "ple_conv1d.weight");
        }
    }
    out_hc_norm_ = w.aux("output_hc_norm.weight");
    out_hc_down_ = w.matrix("output_hc_down.weight");
    out_hc_up_ = w.matrix("output_hc_up.weight");
    output_ = w.matrix("output.weight");

    // Routed experts last: every token reads all dense weights above but only
    // 8/256 of the experts, so if device-local memory runs out it is the
    // experts that spill to the (slightly slower) host heap.
    for (int il = 0; il < cfg_.n_layer; ++il) {
        Layer& L = layers_[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        std::printf("\rloading experts %d/%d", il + 1, cfg_.n_layer);
        std::fflush(stdout);
        std::tie(L.gate_exps, L.up_exps) = w.matrix_pair(p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight");
        L.down_exps = w.matrix(p + "ffn_down_exps.weight");
    }
    std::printf("\n");
    w.finish_aux();
}

void Model::create_buffers() {
    const Config& c = cfg_;
    b_ = std::make_unique<Buffers>();
    Buffers& b = *b_;
    const uint64_t n = c.n_embd, hcn = (uint64_t)c.hc * n;
    b.res = f32_buffer(ctx_, hcn);
    b.xn = f32_buffer(ctx_, hcn);
    b.lo = f32_buffer(ctx_, c.hc_lr + c.hc);
    b.gate = f32_buffer(ctx_, hcn);
    b.x = f32_buffer(ctx_, n);
    b.y = f32_buffer(ctx_, n);
    b.qkvz = f32_buffer(ctx_, c.gdn_conv_dim() + c.gdn_val_dim());
    b.ba = f32_buffer(ctx_, 2 * c.gdn_hv);
    b.conv = f32_buffer(ctx_, c.gdn_conv_dim());
    b.gdn_o = f32_buffer(ctx_, c.gdn_val_dim());
    b.qg = f32_buffer(ctx_, (uint64_t)c.n_head * 2 * c.head_dim);
    b.kin = f32_buffer(ctx_, (uint64_t)c.n_head_kv * c.head_dim);
    b.vin = f32_buffer(ctx_, (uint64_t)c.n_head_kv * c.head_dim);
    b.qout = f32_buffer(ctx_, (uint64_t)c.n_head * c.head_dim);
    b.attn = f32_buffer(ctx_, (uint64_t)c.n_head * c.head_dim);
    b.idx_kr = f32_buffer(ctx_, c.idx_dim);
    b.idx_qr = f32_buffer(ctx_, (uint64_t)c.idx_heads * c.idx_dim);
    b.qidx = f32_buffer(ctx_, (uint64_t)c.idx_heads * c.idx_dim);
    b.scores = f32_buffer(ctx_, max_ctx_ / c.kpool);
    b.sel_list = f32_buffer(ctx_, max_selected());
    b.sel_count = f32_buffer(ctx_, 1);
    b.router = f32_buffer(ctx_, c.n_expert);
    b.sg = f32_buffer(ctx_, 1);
    b.ids = f32_buffer(ctx_, c.n_expert_used);
    b.wts = f32_buffer(ctx_, c.n_expert_used);
    b.ge = f32_buffer(ctx_, (uint64_t)c.n_expert_used * c.n_ff_expert);
    b.ue = f32_buffer(ctx_, (uint64_t)c.n_expert_used * c.n_ff_expert);
    b.he = f32_buffer(ctx_, (uint64_t)c.n_expert_used * c.n_ff_expert);
    b.de = f32_buffer(ctx_, (uint64_t)c.n_expert_used * n);
    b.shg = f32_buffer(ctx_, c.n_ff_shared);
    b.shu = f32_buffer(ctx_, c.n_ff_shared);
    b.shh = f32_buffer(ctx_, c.n_ff_shared);
    b.sho = f32_buffer(ctx_, n);
    b.ple_emb = f32_buffer(ctx_, (uint64_t)c.ple_heads() * c.ple_dim);
    b.ple_key = f32_buffer(ctx_, hcn);
    b.ple_val = f32_buffer(ctx_, n);
    b.ple_hist = f32_buffer(ctx_, kPleRing * hcn);
    // The LM head writes device-local memory (fast for the GPU); a copy into a
    // CPU-cached buffer at the end of the step makes reading it fast for the CPU
    // (device-local memory is uncached / write-combined from the CPU side).
    b.logits = f32_buffer(ctx_, c.n_vocab);
    b.logits_host = f32_buffer(ctx_, c.n_vocab, MemKind::HostCached);
    b.params = f32_buffer(ctx_, 4);
    for (const Layer& L : layers_) {
        if (L.recurrent) {
            b.conv_state.push_back(f32_buffer(ctx_, (uint64_t)(c.conv_k - 1) * c.gdn_conv_dim()));
            b.ssm_state.push_back(f32_buffer(ctx_, (uint64_t)c.gdn_hv * c.gdn_dk * c.gdn_dv));
        } else {
            // per-position caches live in the host heap: attention reads only the
            // selected <= 2052 positions per step, and the device heap holds the weights
            const uint64_t kv_bytes = (uint64_t)max_ctx_ * c.n_head_kv * c.head_dim * 2;  // f16
            b.kcache.push_back(Buffer::create(ctx_, kv_bytes, MemKind::Host));
            b.vcache.push_back(Buffer::create(ctx_, kv_bytes, MemKind::Host));
            b.idx_raw.push_back(Buffer::create(ctx_, (uint64_t)max_ctx_ * c.idx_dim * 4, MemKind::Host));
            b.idx_pooled.push_back(Buffer::create(ctx_, (uint64_t)max_ctx_ / c.kpool * c.idx_dim * 4, MemKind::Host));
        }
    }
    // debug: room for every checkpoint of one step
    const uint64_t per_layer = 2 * n + n + 2 * hcn + n;  // 2x hc_mixed, block out, 2x hc_combine, ffn out
    b.debug = f32_buffer(ctx_, debug_ ? c.n_layer * per_layer + n : 1, MemKind::HostCached);
}

void Model::reset() {
    tokens_.clear();
    // only the recurrent state needs clearing: KV / indexer caches are written
    // position by position before they are read
    for (auto* list : {&b_->conv_state, &b_->ssm_state})
        for (auto& buf : *list) std::memset(buf.mapped, 0, buf.size);
    std::memset(b_->ple_hist.mapped, 0, b_->ple_hist.size);
}

// ---------------------------------------------------------------------------
// recording the decode step
// ---------------------------------------------------------------------------
void Model::record() {
    const Config& c = cfg_;
    Buffers& b = *b_;
    Kernels& K = *k_;
    const uint32_t n = c.n_embd, hc = c.hc, hcn = hc * n;
    const float eps = c.eps;

    rec_.begin(ctx_);
    uint64_t pending = 0;  // weight bytes read since the last barrier (profiling)
    auto bar = [&](const char* label) {
        rec_.barrier();
        if (profile_) {
            rec_.timestamp(label);
            prof_bytes_.push_back(pending);
        }
        pending = 0;
    };
    auto run = [&](const Pipeline& p, std::vector<BufferRange> bufs, const auto& push, uint32_t gx) {
        rec_.dispatch(p, pool_.bind(ctx_, p, bufs), &push, gx);
    };
    auto mv = [&](const QMatrix& w, const Buffer& x, const Buffer& y) {
        mv_.record(ctx_, rec_, pool_, w, x, 0, y, 0);
        pending += w.data.size;
    };
    auto mv_id = [&](const QMatrix& w, uint32_t used, const Buffer& x, uint32_t x_stride, const Buffer& y,
                     uint32_t y_stride) {
        mv_.record_id(ctx_, rec_, pool_, w, b.ids, 0, used, x, 0, x_stride, y, 0, y_stride);
        pending += (uint64_t)used * w.expert_stride;
    };
    uint64_t dbg = 0;
    auto checkpoint = [&](const std::string& name, const Buffer& src, uint32_t count) {
        if (!debug_) return;
        rec_.copy(BufferRange(src, 0, (VkDeviceSize)count * 4), b.debug, dbg);
        checkpoints_.push_back({name, dbg, count});
        dbg += (uint64_t)count * 4;
    };

    // Hyper-connection mix: xn = per-stream rmsnorm(res); x = mixed block input; lo[lr..] = inject
    auto hc_mix = [&](uint32_t norm_off, const QMatrix& down, const QMatrix& up) {
        run(K.rmsnorm, {b.res, weights_->aux_buffer(), b.xn}, PushRms{n, 0, norm_off, n, 0, eps}, hc);
        bar("hc.norm");
        mv(down, b.xn, b.lo);
        bar("hc.down");
        run(K.hc_lowrank, {b.lo}, PushLowRank{(uint32_t)c.hc_lr, hc}, 1);
        bar("hc.lowrank");
        mv(up, b.lo, b.gate);
        bar("hc.up");
        run(K.hc_pre, {b.xn, b.gate, b.x}, PushHcPre{n, hc}, (n + 255) / 256);
        bar("hc.pre");
    };
    auto hc_combine = [&] {
        run(K.hc_post, {b.res, b.y, b.lo}, PushHcPost{n, hc, (uint32_t)c.hc_lr}, (hcn + 255) / 256);
        bar("hc.post");
    };

    int gdn_i = 0, qsa_i = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        const Layer& L = layers_[il];
        const std::string sfx = "-" + std::to_string(il);

        if (L.ple) {
            mv(L.ple_key, b.ple_emb, b.ple_key);
            mv(L.ple_value, b.ple_emb, b.ple_val);
            bar("ple.proj");
            run(K.ple_mix, {b.res, b.ple_key, b.ple_val, weights_->aux_buffer(), b.ple_hist, b.params},
                PushPle{n, hc, L.ple_nk, L.ple_nq, L.ple_nc, L.ple_cw, (uint32_t)c.ple_conv_k,
                        (uint32_t)c.ple_ngram, kPleRing, eps},
                hc);
            bar("ple.mix");
        }

        // ---- attention block -------------------------------------------------
        hc_mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up);
        checkpoint("hc_mixed" + sfx, b.x, n);
        if (L.recurrent) {
            mv(L.qkvz, b.x, b.qkvz);
            mv(L.ba, b.x, b.ba);
            bar("gdn.proj");
            run(K.gdn_conv, {b.qkvz, weights_->aux_buffer(), b.conv_state[gdn_i], b.conv},
                PushConv{(uint32_t)c.gdn_conv_dim(), L.conv_w}, (c.gdn_conv_dim() + 255) / 256);
            bar("gdn.conv");
            run(K.gdn_recur,
                {b.conv, b.ba, b.qkvz, b.ssm_state[gdn_i], weights_->aux_buffer(), b.gdn_o},
                PushRecur{(uint32_t)c.gdn_hk, (uint32_t)c.gdn_hv, (uint32_t)c.gdn_dk, (uint32_t)c.gdn_dv,
                          (uint32_t)c.gdn_key_dim(), (uint32_t)c.gdn_conv_dim(), L.dt_bias, L.ssm_a,
                          L.ssm_norm, eps},
                c.gdn_hv);
            bar("gdn.recur");
            mv(L.ssm_out, b.gdn_o, b.y);
            bar("gdn.out");
            checkpoint("linear_attn_out" + sfx, b.y, n);
            ++gdn_i;
        } else {
            mv(L.wq, b.x, b.qg);
            mv(L.wk, b.x, b.kin);
            mv(L.wv, b.x, b.vin);
            mv(L.idx_k, b.x, b.idx_kr);
            mv(L.idx_q, b.x, b.idx_qr);
            bar("qsa.proj");
            run(K.qsa_prep,
                {b.qg, b.kin, b.vin, weights_->aux_buffer(), b.qout, b.kcache[qsa_i], b.vcache[qsa_i], b.params},
                PushQsaPrep{(uint32_t)c.head_dim, (uint32_t)c.n_head, (uint32_t)c.n_head_kv, (uint32_t)c.n_rot,
                            L.q_norm, L.k_norm, c.rope_base, eps},
                c.n_head + 2 * c.n_head_kv);
            run(K.qsa_index,
                {b.idx_kr, b.idx_qr, weights_->aux_buffer(), b.idx_raw[qsa_i], b.idx_pooled[qsa_i], b.qidx, b.params},
                PushQsaIndex{(uint32_t)c.idx_dim, (uint32_t)c.idx_heads, (uint32_t)c.kpool, (uint32_t)c.n_rot,
                             L.idx_k_norm, L.idx_q_norm, c.rope_base, eps},
                1);
            bar("qsa.prep");
            const uint32_t max_blocks = (uint32_t)(c.idx_top_k / c.kpool);
            run(K.qsa_score, {b.qidx, b.idx_pooled[qsa_i], b.scores, b.params},
                PushQsaScore{(uint32_t)c.idx_dim, (uint32_t)c.idx_heads, (uint32_t)c.kpool, max_blocks},
                (max_ctx_ / c.kpool + 255) / 256);
            bar("qsa.score");
            run(K.qsa_select, {b.scores, b.sel_list, b.sel_count, b.params},
                PushQsaSelect{(uint32_t)c.kpool, max_blocks}, 1);
            bar("qsa.select");
            run(K.qsa_attn, {b.qout, b.kcache[qsa_i], b.vcache[qsa_i], b.qg, b.attn, b.sel_list, b.sel_count},
                PushQsaAttn{(uint32_t)c.head_dim, (uint32_t)c.n_head, (uint32_t)c.n_head_kv}, c.n_head);
            bar("qsa.attn");
            mv(L.wo, b.attn, b.y);
            bar("qsa.out");
            checkpoint("attn_output" + sfx, b.y, n);
            ++qsa_i;
        }
        hc_combine();
        checkpoint("hc_combine" + sfx, b.res, hcn);

        // ---- MoE block -------------------------------------------------------
        hc_mix(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up);
        checkpoint("hc_mixed" + sfx, b.x, n);
        const uint32_t used = c.n_expert_used, ff = c.n_ff_expert;
        mv(L.router, b.x, b.router);
        // The F32 router runs alone: overlapped with the shared-expert matvecs
        // the whole stage was ~1 ms/token slower (measured).
        if (!std::getenv("QWEN4_NO_ROUTER_BARRIER")) rec_.barrier();
        mv(L.sh_gate, b.x, b.sg);
        mv(L.gate_sh, b.x, b.shg);
        mv(L.up_sh, b.x, b.shu);
        bar("moe.router+shexp");
        run(K.moe_route, {b.router, b.ids, b.wts}, PushRoute{(uint32_t)c.n_expert, used}, 1);
        run(K.swiglu, {b.shg, b.shu, b.shh}, PushN{(uint32_t)c.n_ff_shared}, (c.n_ff_shared + 255) / 256);
        bar("moe.route");
        mv_.record_gate_up(ctx_, rec_, pool_, L.gate_exps, L.up_exps, b.ids, used, b.x, b.he);  // silu(g)*u
        pending += 2ull * used * L.gate_exps.expert_stride;
        mv(L.down_sh, b.shh, b.sho);
        bar("moe.gate_up");
        mv_id(L.down_exps, used, b.he, ff, b.de, n);
        bar("moe.down");
        run(K.moe_combine, {b.de, b.wts, b.sho, b.sg, b.y}, PushCombine{n, used}, (n + 255) / 256);
        bar("moe.combine");
        checkpoint("ffn_out" + sfx, b.y, n);
        hc_combine();
        checkpoint("hc_combine" + sfx, b.res, hcn);
    }

    // ---- output head: final hyper-connection mixer (no inject) + LM head -----
    run(K.rmsnorm, {b.res, weights_->aux_buffer(), b.xn}, PushRms{n, 0, out_hc_norm_, n, 0, eps}, hc);
    bar("out.norm");
    mv(out_hc_down_, b.xn, b.lo);
    bar("out.down");
    run(K.hc_lowrank, {b.lo}, PushLowRank{(uint32_t)c.hc_lr, hc}, 1);
    bar("out.lowrank");
    mv(out_hc_up_, b.lo, b.gate);
    bar("out.up");
    run(K.hc_pre, {b.xn, b.gate, b.x}, PushHcPre{n, hc}, (n + 255) / 256);
    bar("out.pre");
    checkpoint("result_norm", b.x, n);
    mv(output_, b.x, b.logits);
    rec_.barrier();
    rec_.copy(BufferRange(b.logits), b.logits_host, 0);
    if (profile_) {
        rec_.timestamp("out.lm_head");
        prof_bytes_.push_back(pending);
    } else {
        rec_.timestamp("step");
    }
    rec_.end();
}

// ---------------------------------------------------------------------------
// per-token host work
// ---------------------------------------------------------------------------
void Model::ple_rows(int64_t* rows) const {
    const Config& c = cfg_;
    int64_t ctxv[8];
    ctxv[0] = tokens_.back();
    bool cut = false;
    for (int s = 1; s < c.ple_ngram; ++s) {
        const int64_t t = (int64_t)tokens_.size() > s ? tokens_[tokens_.size() - 1 - s] : -1;
        cut = cut || t < 0 || t == c.ple_eos;
        ctxv[s] = cut ? c.ple_eos : t;
    }
    for (int ng = 2; ng <= c.ple_ngram; ++ng) {
        uint64_t mixed = (uint64_t)ctxv[0] * (uint64_t)c.ple_mult[0];
        for (int j = 1; j < ng; ++j) mixed ^= (uint64_t)ctxv[j] * (uint64_t)c.ple_mult[j];
        for (int g = 0; g < c.ple_heads_per_ngram; ++g) {
            const int h = (ng - 2) * c.ple_heads_per_ngram + g;
            rows[h] = (int64_t)(mixed % (uint64_t)c.ple_vocab[h]) + c.ple_offsets[h];
        }
    }
}

const float* Model::step(int32_t token) {
    const auto t_start = std::chrono::steady_clock::now();
    const Config& c = cfg_;
    Buffers& b = *b_;
    if (tokens_.size() >= max_ctx_) throw std::runtime_error("context full");
    tokens_.push_back(token);
    const uint32_t pos = (uint32_t)tokens_.size() - 1;
    b.params.data<uint32_t>()[0] = pos;
    b.params.data<uint32_t>()[1] = pos + 1;

    // token embedding row + the PLE n-gram rows (all 16 read in parallel)
    const gguf::Tensor& emb = file_->tensor("token_embd.weight");
    const gguf::Tensor& table = file_->tensor("per_layer_token_embd.weight");
    model_rows_->read({{emb.offset + (uint64_t)token * c.n_embd * 2, (uint32_t)c.n_embd * 2, embd_row_.data()}});
    int64_t rows[32];
    ple_rows(rows);
    std::vector<RowReader::Request> reqs;
    for (int h = 0; h < c.ple_heads(); ++h)
        reqs.push_back({table.offset + (uint64_t)rows[h] * c.ple_dim * 2, (uint32_t)c.ple_dim * 2,
                        ple_raw_.data() + (size_t)h * c.ple_dim});
    ngram_rows_->read(reqs);

    // BF16 -> F32 into the host-visible input buffers
    auto bf16 = [](uint16_t v) {
        const uint32_t u = (uint32_t)v << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    float* res = b.res.data<float>();
    for (int i = 0; i < c.n_embd; ++i) res[i] = bf16(embd_row_[i]);
    for (int s = 1; s < c.hc; ++s) std::memcpy(res + (size_t)s * c.n_embd, res, (size_t)c.n_embd * 4);
    float* pe = b.ple_emb.data<float>();
    for (size_t i = 0; i < ple_raw_.size(); ++i) pe[i] = bf16(ple_raw_[i]);

    const auto t_inputs = std::chrono::steady_clock::now();
    rec_.submit_and_wait(ctx_, last_gpu_ms_);
    last_host_ms_ = std::chrono::duration<double, std::milli>(t_inputs - t_start).count();
    last_wall_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    last_intervals_ = rec_.read_intervals(ctx_);
    last_gpu_ms_ = 0;
    for (double t : last_intervals_) last_gpu_ms_ += t * 1e3;
    return b.logits_host.data<float>();
}

void Model::print_profile() const {
    if (!profile_ || last_intervals_.empty()) return;
    struct Agg { double ms = 0; uint64_t bytes = 0; int count = 0; };
    std::map<std::string, Agg> agg;
    const auto& labels = rec_.timestamp_labels;
    for (size_t i = 0; i < last_intervals_.size(); ++i) {
        Agg& a = agg[labels[i + 1]];
        a.ms += last_intervals_[i] * 1e3;
        a.bytes += prof_bytes_[i];
        a.count++;
    }
    std::vector<std::pair<std::string, Agg>> rows(agg.begin(), agg.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    std::printf("\n%-18s %8s %6s %10s %8s %7s\n", "stage", "ms", "%", "weights MB", "GB/s", "count");
    for (const auto& [name, a] : rows)
        std::printf("%-18s %8.2f %5.1f%% %10.1f %8.1f %7d\n", name.c_str(), a.ms, 100 * a.ms / last_gpu_ms_,
                    a.bytes / 1e6, a.ms > 0 ? a.bytes / (a.ms * 1e6) : 0.0, a.count);
    std::printf("%-18s %8.2f\n", "total", last_gpu_ms_);
}

const float* Model::debug_data(const Checkpoint& cp) const {
    return reinterpret_cast<const float*>(static_cast<const char*>(b_->debug.mapped) + cp.offset);
}

}  // namespace qwen4
