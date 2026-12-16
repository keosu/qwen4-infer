#include "model/qwen4.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>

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
// kernels (push-constant structs mirror the shaders). Every kernel handles a
// chunk of tokens (token = workgroup y, or an inner loop); decode is T = 1.
// ---------------------------------------------------------------------------
struct PushRms { uint32_t n, in_off, w_off, w_stride, out_off, w_period; float eps; };
struct PushLowRank { uint32_t lr, hc; };
struct PushHcPre { uint32_t n, hc; };
struct PushHcPost { uint32_t n, hc, inj_off, lo_stride; };
struct PushConv { uint32_t dim, w_off, in_stride; };
struct PushConvState { uint32_t dim, in_stride, T; };
struct PushRecur {
    uint32_t hk, hv, dk, dv, key_dim, dt_off, a_off;
    float eps;
    uint32_t T, conv_dim;
};
struct PushGdnNorm { uint32_t hv, dv, z_off, z_stride, norm_off; float eps; };
struct PushQsaPrep { uint32_t head_dim, n_head, n_kv, n_rot, qn_off, kn_off; float rope_base, eps; };
struct PushQsaIndex { uint32_t dim, heads, n_rot, qn_off; float rope_base, eps; };
struct PushQsaPool { uint32_t dim, kpool, n_rot, kn_off, T; float rope_base, eps; };
struct PushQsaScore { uint32_t dim, heads, kpool, max_blocks, score_stride; };
struct PushQsaSelect { uint32_t kpool, max_blocks, score_stride, list_stride; };
struct PushQsaAttn { uint32_t head_dim, n_head, n_kv, list_stride; };
struct PushRoute { uint32_t n_expert, n_used; };
struct PushGroup { uint32_t n_assign, n_expert; };
struct PushN { uint32_t n; };
struct PushCombine { uint32_t n, n_used; };
struct PushPleGate { uint32_t n, hc, nk_off, nq_off, nc_off, ring; float eps; };
struct PushPleConv { uint32_t row, cw_off, K, D, ring; };

struct Model::Kernels {
    Pipeline rmsnorm, hc_lowrank, hc_pre, hc_post, gdn_conv, gdn_conv_state, gdn_recur, gdn_norm, qsa_prep, qsa_index,
        qsa_pool, qsa_score, qsa_select, qsa_attn, moe_route, moe_group, swiglu, moe_combine, ple_gate, ple_conv;

    Kernels(const vkc::Context& c, uint32_t max_sel) {
        auto mk = [&](const char* shader, uint32_t nbuf, uint32_t push, std::vector<uint32_t> spec = {}) {
            return Pipeline::create(c, {shader, nbuf, push, std::move(spec), 64});
        };
        rmsnorm = mk("rmsnorm.spv", 3, sizeof(PushRms));
        hc_lowrank = mk("hc_lowrank.spv", 1, sizeof(PushLowRank));
        hc_pre = mk("hc_pre.spv", 3, sizeof(PushHcPre));
        hc_post = mk("hc_post.spv", 3, sizeof(PushHcPost));
        gdn_conv = mk("gdn_conv.spv", 4, sizeof(PushConv));
        gdn_conv_state = mk("gdn_conv_state.spv", 2, sizeof(PushConvState));
        gdn_recur = mk("gdn_recur.spv", 5, sizeof(PushRecur));
        gdn_norm = mk("gdn_norm.spv", 3, sizeof(PushGdnNorm));
        qsa_prep = mk("qsa_prep.spv", 8, sizeof(PushQsaPrep));
        qsa_index = mk("qsa_index.spv", 6, sizeof(PushQsaIndex));
        qsa_pool = mk("qsa_pool.spv", 4, sizeof(PushQsaPool));
        qsa_score = mk("qsa_score.spv", 4, sizeof(PushQsaScore));
        qsa_select = mk("qsa_select.spv", 4, sizeof(PushQsaSelect));
        qsa_attn = mk("qsa_attn.spv", 7, sizeof(PushQsaAttn), {max_sel});
        moe_route = mk("moe_route.spv", 3, sizeof(PushRoute));
        moe_group = mk("moe_group.spv", 2, sizeof(PushGroup));
        swiglu = mk("swiglu.spv", 3, sizeof(PushN));
        moe_combine = mk("moe_combine.spv", 5, sizeof(PushCombine));
        ple_gate = mk("ple_gate.spv", 7, sizeof(PushPleGate));
        ple_conv = mk("ple_conv.spv", 5, sizeof(PushPleConv));
    }
    void destroy(const vkc::Context& c) {
        for (Pipeline* p : {&rmsnorm, &hc_lowrank, &hc_pre, &hc_post, &gdn_conv, &gdn_conv_state, &gdn_recur, &gdn_norm,
                            &qsa_prep, &qsa_index, &qsa_pool, &qsa_score, &qsa_select, &qsa_attn, &moe_route,
                            &moe_group, &swiglu, &moe_combine, &ple_gate, &ple_conv})
            p->destroy(c);
    }
};

// ---------------------------------------------------------------------------
// buffers
// ---------------------------------------------------------------------------
// Activations of one pass, token-major ([t][...]), sized for T tokens.
struct Model::Acts {
    uint32_t T = 0;
    Buffer res, xn, lo, gate, x, y;                                    // trunk
    Buffer qkvz, ba, conv, gdn_o;                                      // GDN
    Buffer qg, kin, vin, qout, attn, idx_kr, idx_qr, qidx, scores, sel_list, sel_count;  // QSA
    Buffer router, sg, ids, wts, groups, he, de, shg, shu, shh, sho;   // MoE
    Buffer ple_emb, ple_key, ple_val, ple_gated;                       // PLE
    Buffer params;                                                     // { first position }
    Buffer logits, logits_host, debug;                                 // decode only

    std::vector<Buffer*> all() {
        return {&res, &xn, &lo, &gate, &x, &y, &qkvz, &ba, &conv, &gdn_o, &qg, &kin, &vin, &qout, &attn,
                &idx_kr, &idx_qr, &qidx, &scores, &sel_list, &sel_count, &router, &sg, &ids, &wts, &groups, &he,
                &de, &shg, &shu, &shh, &sho, &ple_emb, &ple_key, &ple_val, &ple_gated, &params, &logits,
                &logits_host, &debug};
    }
};

// Model state shared by all passes.
struct Model::State {
    std::vector<Buffer> conv_state, ssm_state;                 // per GDN layer
    std::vector<Buffer> kcache, vcache, idx_raw, idx_pooled;   // per QSA layer
    Buffer ple_hist;
    std::vector<Buffer*> all() {
        std::vector<Buffer*> v{&ple_hist};
        for (auto* list : {&conv_state, &ssm_state, &kcache, &vcache, &idx_raw, &idx_pooled})
            for (auto& b : *list) v.push_back(&b);
        return v;
    }
};

namespace {
// PLE history ring: >= prefill chunk + (conv_k - 1) * ngram_size positions
constexpr uint32_t kPleRing = Model::kPrefillChunk + 64;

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
    if (cfg_.gdn_dk != 128 || cfg_.gdn_dv != 128) throw std::runtime_error("gdn_recur.comp assumes 128x128 states");
    if (kPleRing < kPrefillChunk + (uint32_t)((cfg_.ple_conv_k - 1) * cfg_.ple_ngram))
        throw std::runtime_error("PLE ring too small for the prefill chunk");
    ctx_ = vkc::Context::create();
    mv_.init(ctx_);
    k_ = std::make_unique<Kernels>(ctx_, max_selected());
    model_rows_ = std::make_unique<RowReader>(model_path);
    ngram_rows_ = std::make_unique<RowReader>(ngram_path);

    auto t0 = std::chrono::steady_clock::now();
    load_weights();
    std::printf("loaded weights in %.1f s\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    weights_->print_summary();
    create_state();
    dec_ = create_acts(1);
    pre_ = create_acts(kPrefillChunk);
    decode_.pool = vkc::DescriptorPool::create(ctx_, 4096, 24576);
    decode_.rec = vkc::Recorder::create(ctx_, profile_ ? 4096 : 4);
    record_pass(decode_, *dec_, 1, true);
    for (uint32_t T = 2; T <= kPrefillChunk; T = T < 64 ? 2 * T : T + 64) prefill_pass(T);  // all piece sizes
    ctx_.print_memory_budget();
}

Model::~Model() {
    vkDeviceWaitIdle(ctx_.device);
    for (auto* p : {&decode_}) p->rec.destroy(ctx_), p->pool.destroy(ctx_);
    for (auto& [T, p] : prefill_) p.rec.destroy(ctx_), p.pool.destroy(ctx_);
    destroy_acts(*dec_);
    destroy_acts(*pre_);
    for (Buffer* b : st_->all()) b->destroy(ctx_);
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

void Model::create_state() {
    const Config& c = cfg_;
    st_ = std::make_unique<State>();
    State& s = *st_;
    for (const Layer& L : layers_) {
        if (L.recurrent) {
            s.conv_state.push_back(f32_buffer(ctx_, (uint64_t)(c.conv_k - 1) * c.gdn_conv_dim()));
            s.ssm_state.push_back(f32_buffer(ctx_, (uint64_t)c.gdn_hv * c.gdn_dk * c.gdn_dv));
        } else {
            // per-position caches live in the host heap: attention reads only the
            // selected <= 2052 positions per token, and the device heap holds the weights
            const uint64_t kv_bytes = (uint64_t)max_ctx_ * c.n_head_kv * c.head_dim * 2;  // f16
            s.kcache.push_back(Buffer::create(ctx_, kv_bytes, MemKind::Host));
            s.vcache.push_back(Buffer::create(ctx_, kv_bytes, MemKind::Host));
            s.idx_raw.push_back(Buffer::create(ctx_, (uint64_t)max_ctx_ * c.idx_dim * 4, MemKind::Host));
            s.idx_pooled.push_back(Buffer::create(ctx_, (uint64_t)max_ctx_ / c.kpool * c.idx_dim * 4, MemKind::Host));
        }
    }
    s.ple_hist = f32_buffer(ctx_, (uint64_t)kPleRing * c.hc * c.n_embd);
}

std::unique_ptr<Model::Acts> Model::create_acts(uint32_t T) {
    const Config& c = cfg_;
    auto a = std::make_unique<Acts>();
    a->T = T;
    const uint64_t n = c.n_embd, hcn = (uint64_t)c.hc * n, used = c.n_expert_used;
    a->res = f32_buffer(ctx_, T * hcn);
    a->xn = f32_buffer(ctx_, T * hcn);
    a->lo = f32_buffer(ctx_, T * (uint64_t)(c.hc_lr + c.hc));
    a->gate = f32_buffer(ctx_, T * hcn);
    a->x = f32_buffer(ctx_, T * n);
    a->y = f32_buffer(ctx_, T * n);
    a->qkvz = f32_buffer(ctx_, T * (uint64_t)(c.gdn_conv_dim() + c.gdn_val_dim()));
    a->ba = f32_buffer(ctx_, T * 2ull * c.gdn_hv);
    a->conv = f32_buffer(ctx_, T * (uint64_t)c.gdn_conv_dim());
    a->gdn_o = f32_buffer(ctx_, T * (uint64_t)c.gdn_val_dim());
    a->qg = f32_buffer(ctx_, T * (uint64_t)c.n_head * 2 * c.head_dim);
    a->kin = f32_buffer(ctx_, T * (uint64_t)c.n_head_kv * c.head_dim);
    a->vin = f32_buffer(ctx_, T * (uint64_t)c.n_head_kv * c.head_dim);
    a->qout = f32_buffer(ctx_, T * (uint64_t)c.n_head * c.head_dim);
    a->attn = f32_buffer(ctx_, T * (uint64_t)c.n_head * c.head_dim);
    a->idx_kr = f32_buffer(ctx_, T * (uint64_t)c.idx_dim);
    a->idx_qr = f32_buffer(ctx_, T * (uint64_t)c.idx_heads * c.idx_dim);
    a->qidx = f32_buffer(ctx_, T * (uint64_t)c.idx_heads * c.idx_dim);
    a->scores = f32_buffer(ctx_, T * (uint64_t)(max_ctx_ / c.kpool));
    a->sel_list = f32_buffer(ctx_, T * (uint64_t)max_selected());
    a->sel_count = f32_buffer(ctx_, T);
    a->router = f32_buffer(ctx_, T * (uint64_t)c.n_expert);
    a->sg = f32_buffer(ctx_, T);
    a->ids = f32_buffer(ctx_, T * used);
    a->wts = f32_buffer(ctx_, T * used);
    a->groups = f32_buffer(ctx_, c.n_expert + 1 + T * used);
    a->he = f32_buffer(ctx_, T * used * c.n_ff_expert);
    a->de = f32_buffer(ctx_, T * used * n);
    a->shg = f32_buffer(ctx_, T * (uint64_t)c.n_ff_shared);
    a->shu = f32_buffer(ctx_, T * (uint64_t)c.n_ff_shared);
    a->shh = f32_buffer(ctx_, T * (uint64_t)c.n_ff_shared);
    a->sho = f32_buffer(ctx_, T * n);
    a->ple_emb = f32_buffer(ctx_, T * (uint64_t)c.ple_heads() * c.ple_dim);
    a->ple_key = f32_buffer(ctx_, T * hcn);
    a->ple_val = f32_buffer(ctx_, T * n);
    a->ple_gated = f32_buffer(ctx_, T * hcn);
    a->params = f32_buffer(ctx_, 4);
    if (T == 1) {
        // The LM head writes device-local memory (fast for the GPU); a copy into a
        // CPU-cached buffer at the end of the pass makes reading it fast for the CPU.
        a->logits = f32_buffer(ctx_, c.n_vocab);
        a->logits_host = f32_buffer(ctx_, c.n_vocab, MemKind::HostCached);
        const uint64_t per_layer = 2 * n + n + 2 * hcn + n;  // checkpoints of one layer
        a->debug = f32_buffer(ctx_, debug_ ? c.n_layer * per_layer + n : 1, MemKind::HostCached);
    }
    return a;
}

void Model::destroy_acts(Acts& a) {
    for (Buffer* b : a.all())
        if (b->buffer) b->destroy(ctx_);
}

void Model::reset() {
    tokens_.clear();
    // only the recurrent state needs clearing: KV / indexer caches and the PLE
    // history are written position by position before they are read
    for (auto* list : {&st_->conv_state, &st_->ssm_state})
        for (auto& buf : *list) std::memset(buf.mapped, 0, buf.size);
}

// ---------------------------------------------------------------------------
// recording a pass over T tokens (decode: T = 1, matvec kernels)
// ---------------------------------------------------------------------------
void Model::record_pass(Pass& pass, Acts& a, uint32_t T, bool decode) {
    const Config& c = cfg_;
    State& s = *st_;
    Kernels& K = *k_;
    vkc::Recorder& rec = pass.rec;
    const uint32_t n = c.n_embd, hc = c.hc, hcn = hc * n, lo_stride = c.hc_lr + c.hc;
    const uint32_t used = c.n_expert_used, ff = c.n_ff_expert;
    const uint32_t max_blocks = (uint32_t)(c.idx_top_k / c.kpool), score_stride = max_ctx_ / c.kpool;
    if (c.head_dim != 256 || c.n_head != 8 * c.n_head_kv) throw std::runtime_error("qsa_attn.comp assumes head_dim 256, 8 q heads per kv head");
    const float eps = c.eps;
    const bool prof = profile_;
    const BufferRange aux = weights_->aux_buffer();

    rec.begin(ctx_);
    uint64_t pending = 0;  // weight bytes read since the last barrier (profiling)
    auto bar = [&](const char* label) {
        rec.barrier();
        if (prof) {
            rec.timestamp(label);
            pass.prof_bytes.push_back(pending);
        }
        pending = 0;
    };
    auto run = [&](const Pipeline& p, std::vector<BufferRange> bufs, const auto& push, uint32_t gx, uint32_t gy = 1) {
        rec.dispatch(p, pass.pool.bind(ctx_, p, bufs), &push, gx, gy);
    };
    // y[t] = W x[t] for the pass's T tokens (matvec for one token, else batched)
    auto proj = [&](const QMatrix& w, const Buffer& x, const Buffer& y, uint32_t x_stride = 0, uint32_t y_stride = 0) {
        if (decode) mv_.record(ctx_, rec, pass.pool, w, x, 0, y, 0);
        else mv_.record_matmul(ctx_, rec, pass.pool, w, T, x, 0, x_stride ? x_stride : w.K, y, 0, y_stride ? y_stride : w.N);
        pending += w.data.size;
    };
    uint64_t dbg = 0;
    auto checkpoint = [&](const std::string& name, const Buffer& src, uint32_t count) {
        if (!decode || !debug_) return;
        rec.copy(BufferRange(src, 0, (VkDeviceSize)count * 4), a.debug, dbg);
        checkpoints_.push_back({name, dbg, count});
        dbg += (uint64_t)count * 4;
    };

    // Hyper-connection mix: xn = per-stream rmsnorm(res); x = mixed block input; lo[t][lr..] = inject
    auto hc_mix = [&](uint32_t norm_off, const QMatrix& down, const QMatrix& up) {
        run(K.rmsnorm, {a.res, aux, a.xn}, PushRms{n, 0, norm_off, n, 0, hc, eps}, T * hc);
        bar("hc.norm");
        proj(down, a.xn, a.lo, 0, lo_stride);
        bar("hc.down");
        run(K.hc_lowrank, {a.lo}, PushLowRank{(uint32_t)c.hc_lr, hc}, 1, T);
        bar("hc.lowrank");
        proj(up, a.lo, a.gate, lo_stride, 0);
        bar("hc.up");
        run(K.hc_pre, {a.xn, a.gate, a.x}, PushHcPre{n, hc}, (n + 255) / 256, T);
        bar("hc.pre");
    };
    auto hc_combine = [&] {
        run(K.hc_post, {a.res, a.y, a.lo}, PushHcPost{n, hc, (uint32_t)c.hc_lr, lo_stride}, (hcn + 255) / 256, T);
        bar("hc.post");
    };

    int gdn_i = 0, qsa_i = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        const Layer& L = layers_[il];
        const std::string sfx = "-" + std::to_string(il);

        if (L.ple) {
            proj(L.ple_key, a.ple_emb, a.ple_key);
            proj(L.ple_value, a.ple_emb, a.ple_val);
            bar("ple.proj");
            run(K.ple_gate, {a.res, a.ple_key, a.ple_val, aux, s.ple_hist, a.ple_gated, a.params},
                PushPleGate{n, hc, L.ple_nk, L.ple_nq, L.ple_nc, kPleRing, eps}, hc, T);
            bar("ple.gate");
            run(K.ple_conv, {a.res, a.ple_gated, aux, s.ple_hist, a.params},
                PushPleConv{hcn, L.ple_cw, (uint32_t)c.ple_conv_k, (uint32_t)c.ple_ngram, kPleRing},
                (hcn + 255) / 256, T);
            bar("ple.conv");
        }

        // ---- attention block -------------------------------------------------
        hc_mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up);
        checkpoint("hc_mixed" + sfx, a.x, n);
        if (L.recurrent) {
            const uint32_t conv_dim = c.gdn_conv_dim(), qkvz_dim = conv_dim + c.gdn_val_dim();
            proj(L.qkvz, a.x, a.qkvz);
            proj(L.ba, a.x, a.ba);
            bar("gdn.proj");
            run(K.gdn_conv, {a.qkvz, aux, s.conv_state[gdn_i], a.conv}, PushConv{conv_dim, L.conv_w, qkvz_dim},
                (conv_dim + 255) / 256, T);
            bar("gdn.conv");
            run(K.gdn_conv_state, {a.qkvz, s.conv_state[gdn_i]}, PushConvState{conv_dim, qkvz_dim, T},
                (conv_dim + 255) / 256);
            run(K.gdn_recur, {a.conv, a.ba, s.ssm_state[gdn_i], aux, a.gdn_o},
                PushRecur{(uint32_t)c.gdn_hk, (uint32_t)c.gdn_hv, (uint32_t)c.gdn_dk, (uint32_t)c.gdn_dv,
                          (uint32_t)c.gdn_key_dim(), L.dt_bias, L.ssm_a, eps, T, conv_dim},
                c.gdn_hv * (c.gdn_dv / 32));
            bar("gdn.recur");
            run(K.gdn_norm, {a.gdn_o, a.qkvz, aux},
                PushGdnNorm{(uint32_t)c.gdn_hv, (uint32_t)c.gdn_dv, conv_dim, qkvz_dim, L.ssm_norm, eps}, c.gdn_hv, T);
            bar("gdn.norm");
            proj(L.ssm_out, a.gdn_o, a.y);
            bar("gdn.out");
            checkpoint("linear_attn_out" + sfx, a.y, n);
            ++gdn_i;
        } else {
            proj(L.wq, a.x, a.qg);
            proj(L.wk, a.x, a.kin);
            proj(L.wv, a.x, a.vin);
            proj(L.idx_k, a.x, a.idx_kr);
            proj(L.idx_q, a.x, a.idx_qr);
            bar("qsa.proj");
            run(K.qsa_prep, {a.qg, a.kin, a.vin, aux, a.qout, s.kcache[qsa_i], s.vcache[qsa_i], a.params},
                PushQsaPrep{(uint32_t)c.head_dim, (uint32_t)c.n_head, (uint32_t)c.n_head_kv, (uint32_t)c.n_rot,
                            L.q_norm, L.k_norm, c.rope_base, eps},
                c.n_head + 2 * c.n_head_kv, T);
            run(K.qsa_index, {a.idx_kr, a.idx_qr, aux, s.idx_raw[qsa_i], a.qidx, a.params},
                PushQsaIndex{(uint32_t)c.idx_dim, (uint32_t)c.idx_heads, (uint32_t)c.n_rot, L.idx_q_norm,
                             c.rope_base, eps},
                1, T);
            bar("qsa.prep");
            run(K.qsa_pool, {s.idx_raw[qsa_i], aux, s.idx_pooled[qsa_i], a.params},
                PushQsaPool{(uint32_t)c.idx_dim, (uint32_t)c.kpool, (uint32_t)c.n_rot, L.idx_k_norm, T,
                            c.rope_base, eps},
                T / c.kpool + 1);
            bar("qsa.pool");
            run(K.qsa_score, {a.qidx, s.idx_pooled[qsa_i], a.scores, a.params},
                PushQsaScore{(uint32_t)c.idx_dim, (uint32_t)c.idx_heads, (uint32_t)c.kpool, max_blocks, score_stride},
                (score_stride + 255) / 256, T);
            bar("qsa.score");
            run(K.qsa_select, {a.scores, a.sel_list, a.sel_count, a.params},
                PushQsaSelect{(uint32_t)c.kpool, max_blocks, score_stride, max_selected()}, T);
            bar("qsa.select");
            run(K.qsa_attn, {a.qout, s.kcache[qsa_i], s.vcache[qsa_i], a.qg, a.attn, a.sel_list, a.sel_count},
                PushQsaAttn{(uint32_t)c.head_dim, (uint32_t)c.n_head, (uint32_t)c.n_head_kv, max_selected()},
                c.n_head_kv, T);
            bar("qsa.attn");
            proj(L.wo, a.attn, a.y);
            bar("qsa.out");
            checkpoint("attn_output" + sfx, a.y, n);
            ++qsa_i;
        }
        hc_combine();
        checkpoint("hc_combine" + sfx, a.res, hcn);

        // ---- MoE block -------------------------------------------------------
        hc_mix(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up);
        checkpoint("hc_mixed" + sfx, a.x, n);
        proj(L.router, a.x, a.router);
        // The F32 router runs alone: overlapped with the shared-expert matvecs
        // the decode stage was ~1 ms/token slower (measured).
        if (!std::getenv("QWEN4_NO_ROUTER_BARRIER")) rec.barrier();
        proj(L.sh_gate, a.x, a.sg, 0, 1);
        proj(L.gate_sh, a.x, a.shg);
        proj(L.up_sh, a.x, a.shu);
        bar("moe.router+shexp");
        run(K.moe_route, {a.router, a.ids, a.wts}, PushRoute{(uint32_t)c.n_expert, used}, T);
        run(K.swiglu, {a.shg, a.shu, a.shh}, PushN{T * (uint32_t)c.n_ff_shared}, (T * c.n_ff_shared + 255) / 256);
        bar("moe.route");
        if (decode) {
            mv_.record_gate_up(ctx_, rec, pass.pool, L.gate_exps, L.up_exps, a.ids, used, a.x, a.he);  // silu(g)*u
            pending += 2ull * used * L.gate_exps.expert_stride;
            proj(L.down_sh, a.shh, a.sho);
            bar("moe.gate_up");
            mv_.record_id(ctx_, rec, pass.pool, L.down_exps, a.ids, 0, used, a.he, 0, ff, a.de, 0, n);
            pending += (uint64_t)used * L.down_exps.expert_stride;
            bar("moe.down");
        } else {  // group the chunk's tokens by expert, then batched expert matmuls
            run(K.moe_group, {a.ids, a.groups}, PushGroup{T * used, (uint32_t)c.n_expert}, 1);
            bar("moe.group");
            mv_.record_matmul_grouped(ctx_, rec, pass.pool, L.gate_exps, &L.up_exps, a.groups, T, c.n_expert, used,
                                      a.x, n, false, a.he, ff);
            pending += L.gate_exps.data.size + L.up_exps.data.size;  // upper bound: all experts
            proj(L.down_sh, a.shh, a.sho);
            bar("moe.gate_up");
            mv_.record_matmul_grouped(ctx_, rec, pass.pool, L.down_exps, nullptr, a.groups, T, c.n_expert, used, a.he,
                                      ff, true, a.de, n);
            pending += L.down_exps.data.size;
            bar("moe.down");
        }
        run(K.moe_combine, {a.de, a.wts, a.sho, a.sg, a.y}, PushCombine{n, used}, (n + 255) / 256, T);
        bar("moe.combine");
        checkpoint("ffn_out" + sfx, a.y, n);
        hc_combine();
        checkpoint("hc_combine" + sfx, a.res, hcn);
    }

    // ---- output head for the last token: final hyper-connection mixer + LM head.
    // Runs on the decode buffers (one token), reading the pass's last residual row.
    Acts& d = *dec_;
    run(K.rmsnorm, {a.res, aux, d.xn}, PushRms{n, (T - 1) * hcn, out_hc_norm_, n, 0, hc, eps}, hc);
    bar("out.norm");
    mv_.record(ctx_, rec, pass.pool, out_hc_down_, d.xn, 0, d.lo, 0);
    pending += out_hc_down_.data.size;
    bar("out.down");
    run(K.hc_lowrank, {d.lo}, PushLowRank{(uint32_t)c.hc_lr, hc}, 1);
    bar("out.lowrank");
    mv_.record(ctx_, rec, pass.pool, out_hc_up_, d.lo, 0, d.gate, 0);
    pending += out_hc_up_.data.size;
    bar("out.up");
    run(K.hc_pre, {d.xn, d.gate, d.x}, PushHcPre{n, hc}, (n + 255) / 256);
    bar("out.pre");
    checkpoint("result_norm", d.x, n);
    mv_.record(ctx_, rec, pass.pool, output_, d.x, 0, d.logits, 0);
    pending += output_.data.size;
    rec.barrier();
    rec.copy(BufferRange(d.logits), d.logits_host, 0);
    if (prof) {
        rec.timestamp("out.lm_head");
        pass.prof_bytes.push_back(pending);
    } else {
        rec.timestamp("pass");
    }
    rec.end();
}

// Prompts are fed in pieces of a few fixed sizes (each size is one recorded
// pass): full chunks, then multiples of 64, then powers of two.
uint32_t Model::prefill_piece(size_t left) {
    if (left >= kPrefillChunk) return kPrefillChunk;
    if (left >= 64) return (uint32_t)(left / 64 * 64);
    uint32_t p = 1;
    while (p * 2 <= left) p *= 2;
    return p;
}

Model::Pass& Model::prefill_pass(uint32_t T) {
    auto it = prefill_.find(T);
    if (it != prefill_.end()) return it->second;
    Pass& p = prefill_[T];
    p.pool = vkc::DescriptorPool::create(ctx_, 4096, 24576);
    p.rec = vkc::Recorder::create(ctx_, profile_ ? 4096 : 4);
    record_pass(p, *pre_, T, false);
    return p;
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

void Model::write_inputs(Acts& a, const int32_t* toks, uint32_t T) {
    const Config& c = cfg_;
    if (tokens_.size() + T > max_ctx_) throw std::runtime_error("context full");
    a.params.data<uint32_t>()[0] = (uint32_t)tokens_.size();  // position of the first token

    // all embedding rows + all PLE n-gram rows, read in parallel
    const gguf::Tensor& emb = file_->tensor("token_embd.weight");
    const gguf::Tensor& table = file_->tensor("per_layer_token_embd.weight");
    const uint32_t heads = (uint32_t)c.ple_heads(), dim = (uint32_t)c.ple_dim;
    embd_raw_.resize((size_t)T * c.n_embd);
    ple_raw_.resize((size_t)T * heads * dim);
    std::vector<RowReader::Request> emb_reqs, ple_reqs;
    for (uint32_t t = 0; t < T; ++t) {
        emb_reqs.push_back({emb.offset + (uint64_t)toks[t] * c.n_embd * 2, (uint32_t)c.n_embd * 2,
                            embd_raw_.data() + (size_t)t * c.n_embd});
        tokens_.push_back(toks[t]);  // the PLE hash of token t needs the tokens before it
        int64_t rows[32];
        ple_rows(rows);
        for (uint32_t h = 0; h < heads; ++h)
            ple_reqs.push_back({table.offset + (uint64_t)rows[h] * dim * 2, dim * 2,
                                ple_raw_.data() + ((size_t)t * heads + h) * dim});
    }
    model_rows_->read(emb_reqs);
    ngram_rows_->read(ple_reqs);

    // BF16 -> F32 into the host-visible input buffers
    auto bf16 = [](uint16_t v) {
        const uint32_t u = (uint32_t)v << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    const size_t hcn = (size_t)c.hc * c.n_embd;
    for (uint32_t t = 0; t < T; ++t) {
        float* res = a.res.data<float>() + t * hcn;
        for (int i = 0; i < c.n_embd; ++i) res[i] = bf16(embd_raw_[(size_t)t * c.n_embd + i]);
        for (int s = 1; s < c.hc; ++s) std::memcpy(res + (size_t)s * c.n_embd, res, (size_t)c.n_embd * 4);
    }
    float* pe = a.ple_emb.data<float>();
    for (size_t i = 0; i < (size_t)T * heads * dim; ++i) pe[i] = bf16(ple_raw_[i]);
}

const float* Model::step(int32_t token) {
    const auto t_start = std::chrono::steady_clock::now();
    write_inputs(*dec_, &token, 1);
    const auto t_inputs = std::chrono::steady_clock::now();
    decode_.rec.submit_and_wait(ctx_, last_gpu_ms_);
    last_host_ms_ = std::chrono::duration<double, std::milli>(t_inputs - t_start).count();
    last_wall_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    decode_.intervals = decode_.rec.read_intervals(ctx_);
    last_gpu_ms_ = 0;
    for (double t : decode_.intervals) last_gpu_ms_ += t * 1e3;
    return dec_->logits_host.data<float>();
}

const float* Model::prefill(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) throw std::runtime_error("prefill: no tokens");
    prefill_stats_ = {};
    for (size_t first = 0, T = 0; first < tokens.size(); first += T) {
        T = prefill_piece(tokens.size() - first);
        if (T == 1) {  // a single token takes the decode path
            step(tokens[first]);
            continue;
        }
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        Pass& p = prefill_pass((uint32_t)T);
        const auto t1 = clock::now();
        write_inputs(*pre_, tokens.data() + first, (uint32_t)T);
        const auto t2 = clock::now();
        p.rec.submit_and_wait(ctx_);
        const auto t3 = clock::now();
        if (profile_) p.intervals = p.rec.read_intervals(ctx_), last_prefill_ = &p;
        auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        prefill_stats_.record_ms += ms(t1 - t0);
        prefill_stats_.inputs_ms += ms(t2 - t1);
        prefill_stats_.gpu_ms += ms(t3 - t2);
    }
    return dec_->logits_host.data<float>();
}

void Model::print_profile(bool prefill) const {
    const Pass* pass = prefill ? last_prefill_ : &decode_;
    if (!profile_ || !pass || pass->intervals.empty()) return;
    double total_ms = 0;
    for (double t : pass->intervals) total_ms += t * 1e3;
    struct Agg { double ms = 0; uint64_t bytes = 0; int count = 0; };
    std::map<std::string, Agg> agg;
    const auto& labels = pass->rec.timestamp_labels;
    for (size_t i = 0; i < pass->intervals.size(); ++i) {
        Agg& a = agg[labels[i + 1]];
        a.ms += pass->intervals[i] * 1e3;
        a.bytes += pass->prof_bytes[i];
        a.count++;
    }
    std::vector<std::pair<std::string, Agg>> rows(agg.begin(), agg.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    std::printf("\n%-18s %8s %6s %10s %8s %7s\n", "stage", "ms", "%", "weights MB", "GB/s", "count");
    for (const auto& [name, a] : rows)
        std::printf("%-18s %8.2f %5.1f%% %10.1f %8.1f %7d\n", name.c_str(), a.ms, 100 * a.ms / total_ms,
                    a.bytes / 1e6, a.ms > 0 ? a.bytes / (a.ms * 1e6) : 0.0, a.count);
    std::printf("%-18s %8.2f\n", "total", total_ms);
}

const float* Model::debug_data(const Checkpoint& cp) const {
    return reinterpret_cast<const float*>(static_cast<const char*>(dec_->debug.mapped) + cp.offset);
}

}  // namespace qwen4
