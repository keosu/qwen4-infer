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
    int slot = 0;   // index into the per-layer state lists (GDN: conv/ssm, QSA: caches)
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
    // MTP layer (blk.40.nextn.*): input projection and its own output mixer
    bool mtp = false;
    QMatrix eh_proj, head_down, head_up;
    uint32_t enorm = 0, hnorm = 0, head_norm = 0;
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
struct PushConvState { uint32_t dim, in_stride, T, snap; };
struct PushRecur {
    uint32_t hk, hv, dk, dv, key_dim, dt_off, a_off;
    float eps;
    uint32_t T, conv_dim, snap;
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
struct PushRing { uint32_t row, R; };
struct PushMtpIn { uint32_t n, hc, enorm_off, hnorm_off, R; float eps; };

struct Model::Kernels {
    Pipeline rmsnorm, hc_lowrank, hc_pre, hc_post, gdn_conv, gdn_conv_state, gdn_recur, gdn_norm, qsa_prep, qsa_index,
        qsa_pool, qsa_score, qsa_select, qsa_attn, moe_route, moe_group, swiglu, moe_combine, ple_gate, ple_conv,
        ring_store, mtp_input;

    Kernels(const vkc::Context& c, uint32_t max_sel) {
        auto mk = [&](const char* shader, uint32_t nbuf, uint32_t push, std::vector<uint32_t> spec = {}) {
            return Pipeline::create(c, {shader, nbuf, push, std::move(spec), 64});
        };
        rmsnorm = mk("rmsnorm.spv", 3, sizeof(PushRms));
        hc_lowrank = mk("hc_lowrank.spv", 1, sizeof(PushLowRank));
        hc_pre = mk("hc_pre.spv", 3, sizeof(PushHcPre));
        hc_post = mk("hc_post.spv", 3, sizeof(PushHcPost));
        gdn_conv = mk("gdn_conv.spv", 4, sizeof(PushConv));
        gdn_conv_state = mk("gdn_conv_state.spv", 3, sizeof(PushConvState));
        gdn_recur = mk("gdn_recur.spv", 6, sizeof(PushRecur));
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
        ring_store = mk("ring_store.spv", 3, sizeof(PushRing));
        mtp_input = mk("mtp_input.spv", 5, sizeof(PushMtpIn));
    }
    void destroy(const vkc::Context& c) {
        for (Pipeline* p : {&rmsnorm, &hc_lowrank, &hc_pre, &hc_post, &gdn_conv, &gdn_conv_state, &gdn_recur, &gdn_norm,
                            &qsa_prep, &qsa_index, &qsa_pool, &qsa_score, &qsa_select, &qsa_attn, &moe_route,
                            &moe_group, &swiglu, &moe_combine, &ple_gate, &ple_conv, &ring_store, &mtp_input})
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
    Buffer mtp_e, eh;                                                  // MTP input
    Buffer params;                                                     // { first position }
    Buffer logits, logits_host, debug;                                 // small batches only

    std::vector<Buffer*> all() {
        return {&res, &xn, &lo, &gate, &x, &y, &qkvz, &ba, &conv, &gdn_o, &qg, &kin, &vin, &qout, &attn,
                &idx_kr, &idx_qr, &qidx, &scores, &sel_list, &sel_count, &router, &sg, &ids, &wts, &groups, &he,
                &de, &shg, &shu, &shh, &sho, &ple_emb, &ple_key, &ple_val, &ple_gated, &mtp_e, &eh, &params,
                &logits, &logits_host, &debug};
    }
};

// Model state shared by all passes.
struct Model::State {
    std::vector<Buffer> conv_state, ssm_state;                 // per GDN layer
    std::vector<Buffer> conv_snap, ssm_snap;                   // per GDN layer: [kMaxVerify-1] states (verify)
    std::vector<Buffer> kcache, vcache, idx_raw, idx_pooled;   // per QSA layer (incl. the MTP layer)
    Buffer ple_hist;
    Buffer h_ring;   // trunk's last hidden state by position (read by the MTP layer)
    Buffer h_mtp;    // the MTP layer's last output (drafting a chain)
    std::vector<Buffer*> all() {
        std::vector<Buffer*> v{&ple_hist, &h_ring, &h_mtp};
        for (auto* list : {&conv_state, &ssm_state, &conv_snap, &ssm_snap, &kcache, &vcache, &idx_raw, &idx_pooled})
            for (auto& b : *list) v.push_back(&b);
        return v;
    }
};

namespace {
// PLE history ring: >= prefill chunk + (conv_k - 1) * ngram_size positions
constexpr uint32_t kPleRing = Model::kPrefillChunk + 64;
// hidden-state ring for the MTP layer: a prefill chunk reads one position back
constexpr uint32_t kHRing = Model::kPrefillChunk + 2 * Model::kMaxVerify;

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
             bool profile, bool mtp)
    : max_ctx_(max_ctx), debug_(debug), profile_(profile) {
    file_ = std::make_unique<gguf::File>(std::vector<std::string>{model_path, ngram_path});
    cfg_ = Config::from_gguf(*file_);
    if (max_ctx_ % cfg_.kpool) throw std::runtime_error("max_ctx must be a multiple of the indexer block size");
    if (cfg_.gdn_dk != 128 || cfg_.gdn_dv != 128) throw std::runtime_error("gdn_recur.comp assumes 128x128 states");
    if (cfg_.head_dim != 256 || cfg_.n_head != 8 * cfg_.n_head_kv)
        throw std::runtime_error("qsa_attn.comp assumes head_dim 256, 8 q heads per kv head");
    if (kPleRing < kPrefillChunk + (uint32_t)((cfg_.ple_conv_k - 1) * cfg_.ple_ngram))
        throw std::runtime_error("PLE ring too small for the prefill chunk");
    ctx_ = vkc::Context::create();
    mv_.init(ctx_);
    k_ = std::make_unique<Kernels>(ctx_, max_selected());
    model_rows_ = std::make_unique<RowReader>(model_path);
    ngram_rows_ = std::make_unique<RowReader>(ngram_path);

    auto t0 = std::chrono::steady_clock::now();
    load_weights(mtp && cfg_.n_nextn > 0);
    std::printf("loaded weights in %.1f s%s\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                has_mtp() ? " (with the MTP layer)" : "");
    weights_->print_summary();
    create_state();
    dec_ = create_acts(kMaxVerify, true);
    pre_ = create_acts(kPrefillChunk, false);

    // record every pass up front: no recording latency while generating
    t0 = std::chrono::steady_clock::now();
    for (uint32_t T = 1; T <= kMaxVerify; ++T) pass({T, false, false, Out::All});
    for (uint32_t T = 2; T <= kPrefillChunk; T = T < 64 ? 2 * T : T + 64) {  // all prefill piece sizes
        pass({T, true, false, Out::Last});
        if (has_mtp()) pass({T, true, true, Out::None});
    }
    if (has_mtp()) {
        for (uint32_t T = 1; T <= kMaxVerify; ++T) pass({T, false, true, Out::None}), pass({T, false, true, Out::Last});
        pass({1, false, true, Out::Last, true});
        // keep(k): restore the recurrent state saved after the k-th verified token
        const State& s = *st_;
        for (uint32_t k = 1; k < kMaxVerify; ++k) {
            Pass& p = keep_[k];
            p.pool = vkc::DescriptorPool::create(ctx_, 1, 1);
            p.rec = vkc::Recorder::create(ctx_, 0);
            p.rec.begin(ctx_);
            for (size_t g = 0; g < s.ssm_state.size(); ++g) {
                const VkDeviceSize ssm = s.ssm_state[g].size, conv = s.conv_state[g].size;
                p.rec.copy(BufferRange(s.ssm_snap[g], (k - 1) * ssm, ssm), s.ssm_state[g], 0);
                p.rec.copy(BufferRange(s.conv_snap[g], (k - 1) * conv, conv), s.conv_state[g], 0);
            }
            p.rec.end();
        }
    }
    std::printf("recorded %zu passes in %.1f s\n", passes_.size() + keep_.size(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    ctx_.print_memory_budget();
}

Model::~Model() {
    vkDeviceWaitIdle(ctx_.device);
    for (auto& [key, p] : passes_) p.rec.destroy(ctx_), p.pool.destroy(ctx_);
    for (auto& [k, p] : keep_) p.rec.destroy(ctx_), p.pool.destroy(ctx_);
    destroy_acts(*dec_);
    destroy_acts(*pre_);
    for (Buffer* b : st_->all())
        if (b->buffer) b->destroy(ctx_);
    k_->destroy(ctx_);
    mv_.destroy(ctx_);
    weights_.reset();
    ctx_.destroy();
}

// Dense weights of layer il (experts are loaded separately, last).
void Model::load_layer(int il, Layer& L) {
    WeightStore& w = *weights_;
    const std::string p = "blk." + std::to_string(il) + ".";
    L.recurrent = il < cfg_.n_layer && cfg_.recurrent[il];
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
    if (il >= cfg_.n_layer) {
        L.mtp = true;
        L.eh_proj = w.matrix(p + "nextn.eh_proj.weight");
        L.enorm = w.aux(p + "nextn.enorm.weight");
        L.hnorm = w.aux(p + "nextn.hnorm.weight");
        L.head_norm = w.aux(p + "nextn.hc_head_norm.weight");
        L.head_down = w.matrix(p + "nextn.hc_head_down.weight");
        L.head_up = w.matrix(p + "nextn.hc_head_up.weight");
    }
}

void Model::load_weights(bool mtp) {
    weights_ = std::make_unique<WeightStore>(ctx_, *file_);
    WeightStore& w = *weights_;
    const int n_all = cfg_.n_layer + (mtp ? 1 : 0);
    layers_.resize(n_all);
    for (int il = 0; il < n_all; ++il) {
        std::printf("\rloading layer %d/%d", il + 1, n_all);
        std::fflush(stdout);
        load_layer(il, layers_[il]);
    }
    if (mtp) mtp_layer_ = cfg_.n_layer;
    out_hc_norm_ = w.aux("output_hc_norm.weight");
    out_hc_down_ = w.matrix("output_hc_down.weight");
    out_hc_up_ = w.matrix("output_hc_up.weight");
    output_ = w.matrix("output.weight");

    // Routed experts last: every token reads all dense weights above but only
    // 8/256 of the experts, so if device-local memory runs out it is the
    // experts that spill to the (slightly slower) host heap.
    for (int il = 0; il < n_all; ++il) {
        Layer& L = layers_[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        std::printf("\rloading experts %d/%d", il + 1, n_all);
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
    const uint64_t snaps = has_mtp() ? kMaxVerify - 1 : 0;  // verify() is only used with the MTP layer
    for (Layer& L : layers_) {
        if (L.recurrent) {
            L.slot = (int)s.conv_state.size();
            const uint64_t conv = (uint64_t)(c.conv_k - 1) * c.gdn_conv_dim(), ssm = (uint64_t)c.gdn_hv * c.gdn_dk * c.gdn_dv;
            s.conv_state.push_back(f32_buffer(ctx_, conv));
            s.ssm_state.push_back(f32_buffer(ctx_, ssm));
            s.conv_snap.push_back(f32_buffer(ctx_, snaps * conv));
            s.ssm_snap.push_back(f32_buffer(ctx_, snaps * ssm));
        } else {
            L.slot = (int)s.kcache.size();
            // per-position caches live in the host heap: attention reads only the
            // selected <= 2052 positions per token, and the device heap holds the weights
            const uint64_t kv_bytes = (uint64_t)max_ctx_ * c.n_head_kv * c.head_dim * 2;  // f16
            s.kcache.push_back(Buffer::create(ctx_, kv_bytes, MemKind::Host));
            s.vcache.push_back(Buffer::create(ctx_, kv_bytes, MemKind::Host));
            s.idx_raw.push_back(Buffer::create(ctx_, (uint64_t)max_ctx_ * c.idx_dim * 4, MemKind::Host));
            s.idx_pooled.push_back(Buffer::create(ctx_, (uint64_t)max_ctx_ / c.kpool * c.idx_dim * 4, MemKind::Host));
        }
    }
    const uint64_t hcn = (uint64_t)c.hc * c.n_embd;
    s.ple_hist = f32_buffer(ctx_, (uint64_t)kPleRing * hcn);
    s.h_ring = f32_buffer(ctx_, has_mtp() ? kHRing * hcn : 1);
    s.h_mtp = f32_buffer(ctx_, hcn);
}

std::unique_ptr<Model::Acts> Model::create_acts(uint32_t T, bool logits) {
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
    a->mtp_e = f32_buffer(ctx_, has_mtp() ? T * n : 1);
    a->eh = f32_buffer(ctx_, has_mtp() ? T * hcn * 2 : 1);
    a->params = f32_buffer(ctx_, 4);
    if (logits) {
        // The LM head writes device-local memory (fast for the GPU); a copy into a
        // CPU-cached buffer at the end of the pass makes reading it fast for the CPU.
        a->logits = f32_buffer(ctx_, T * (uint64_t)c.n_vocab);
        a->logits_host = f32_buffer(ctx_, T * (uint64_t)c.n_vocab, MemKind::HostCached);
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
    mtp_done_ = mtp_pos_ = 0;
    // only the recurrent state needs clearing: KV / indexer caches and the PLE
    // history are written position by position before they are read
    for (auto* list : {&st_->conv_state, &st_->ssm_state})
        for (auto& buf : *list) std::memset(buf.mapped, 0, buf.size);
}

// ---------------------------------------------------------------------------
// recording a pass
// ---------------------------------------------------------------------------
void Model::record_pass(Pass& pass, Acts& a, const PassSpec& spec) {
    const Config& c = cfg_;
    State& s = *st_;
    Kernels& K = *k_;
    vkc::Recorder& rec = pass.rec;
    const uint32_t T = spec.T;
    const bool small = !spec.gemm;   // matvec kernels, weights read once for all T tokens
    const uint32_t n = c.n_embd, hc = c.hc, hcn = hc * n, lo_stride = c.hc_lr + c.hc, vocab = c.n_vocab;
    const uint32_t used = c.n_expert_used, ff = c.n_ff_expert;
    const uint32_t max_blocks = (uint32_t)(c.idx_top_k / c.kpool), score_stride = max_ctx_ / c.kpool;
    const uint32_t snap = small && T > 1 && has_mtp() ? 1u : 0u;  // per-token recurrent snapshots (verify)
    const float eps = c.eps;
    const bool prof = profile_;
    const bool trace = debug_ && small && T == 1 && !spec.mtp;   // debug checkpoints: the decode step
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
    // y[r] = W x[r] for `rows` rows (default: the pass's T tokens)
    auto proj = [&](const QMatrix& w, const Buffer& x, const Buffer& y, uint32_t x_stride = 0, uint32_t y_stride = 0,
                    uint32_t rows = 0) {
        const uint32_t xs = x_stride ? x_stride : w.K, ys = y_stride ? y_stride : w.N, R = rows ? rows : T;
        if (small) {
            for (uint32_t r0 = 0; r0 < R; r0 += 8)
                mv_.record(ctx_, rec, pass.pool, w, x, r0 * xs, y, r0 * ys, std::min(8u, R - r0), xs, ys);
        } else {
            mv_.record_matmul(ctx_, rec, pass.pool, w, R, x, 0, xs, y, 0, ys);
        }
        pending += w.data.size;
    };
    uint64_t dbg = 0;
    auto checkpoint = [&](const std::string& name, const Buffer& src, uint32_t count) {
        if (!trace) return;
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

    // ---- input of the MTP layer: [enorm(e) ; hnorm(h)] -> eh_proj, per stream
    std::vector<int> layer_ids;
    if (spec.mtp) {
        const Layer& M = layers_[mtp_layer_];
        run(K.mtp_input, {a.mtp_e, spec.chain ? s.h_mtp : s.h_ring, aux, a.eh, a.params},
            PushMtpIn{n, hc, M.enorm, M.hnorm, spec.chain ? 0u : kHRing, eps}, hc, T);
        bar("mtp.input");
        proj(M.eh_proj, a.eh, a.res, 2 * n, n, T * hc);
        bar("mtp.eh_proj");
        layer_ids.push_back(mtp_layer_);
    } else {
        for (int il = 0; il < c.n_layer; ++il) layer_ids.push_back(il);
    }

    for (int il : layer_ids) {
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
            run(K.gdn_conv, {a.qkvz, aux, s.conv_state[L.slot], a.conv}, PushConv{conv_dim, L.conv_w, qkvz_dim},
                (conv_dim + 255) / 256, T);
            bar("gdn.conv");
            run(K.gdn_conv_state, {a.qkvz, s.conv_state[L.slot], s.conv_snap[L.slot]},
                PushConvState{conv_dim, qkvz_dim, T, snap}, (conv_dim + 255) / 256);
            run(K.gdn_recur, {a.conv, a.ba, s.ssm_state[L.slot], aux, a.gdn_o, s.ssm_snap[L.slot]},
                PushRecur{(uint32_t)c.gdn_hk, (uint32_t)c.gdn_hv, (uint32_t)c.gdn_dk, (uint32_t)c.gdn_dv,
                          (uint32_t)c.gdn_key_dim(), L.dt_bias, L.ssm_a, eps, T, conv_dim, snap},
                c.gdn_hv * (c.gdn_dv / 32));
            bar("gdn.recur");
            run(K.gdn_norm, {a.gdn_o, a.qkvz, aux},
                PushGdnNorm{(uint32_t)c.gdn_hv, (uint32_t)c.gdn_dv, conv_dim, qkvz_dim, L.ssm_norm, eps}, c.gdn_hv, T);
            bar("gdn.norm");
            proj(L.ssm_out, a.gdn_o, a.y);
            bar("gdn.out");
            checkpoint("linear_attn_out" + sfx, a.y, n);
        } else {
            const int q = L.slot;
            proj(L.wq, a.x, a.qg);
            proj(L.wk, a.x, a.kin);
            proj(L.wv, a.x, a.vin);
            proj(L.idx_k, a.x, a.idx_kr);
            proj(L.idx_q, a.x, a.idx_qr);
            bar("qsa.proj");
            run(K.qsa_prep, {a.qg, a.kin, a.vin, aux, a.qout, s.kcache[q], s.vcache[q], a.params},
                PushQsaPrep{(uint32_t)c.head_dim, (uint32_t)c.n_head, (uint32_t)c.n_head_kv, (uint32_t)c.n_rot,
                            L.q_norm, L.k_norm, c.rope_base, eps},
                c.n_head + 2 * c.n_head_kv, T);
            run(K.qsa_index, {a.idx_kr, a.idx_qr, aux, s.idx_raw[q], a.qidx, a.params},
                PushQsaIndex{(uint32_t)c.idx_dim, (uint32_t)c.idx_heads, (uint32_t)c.n_rot, L.idx_q_norm,
                             c.rope_base, eps},
                1, T);
            bar("qsa.prep");
            run(K.qsa_pool, {s.idx_raw[q], aux, s.idx_pooled[q], a.params},
                PushQsaPool{(uint32_t)c.idx_dim, (uint32_t)c.kpool, (uint32_t)c.n_rot, L.idx_k_norm, T,
                            c.rope_base, eps},
                T / c.kpool + 1);
            bar("qsa.pool");
            run(K.qsa_score, {a.qidx, s.idx_pooled[q], a.scores, a.params},
                PushQsaScore{(uint32_t)c.idx_dim, (uint32_t)c.idx_heads, (uint32_t)c.kpool, max_blocks, score_stride},
                (score_stride + 255) / 256, T);
            bar("qsa.score");
            run(K.qsa_select, {a.scores, a.sel_list, a.sel_count, a.params},
                PushQsaSelect{(uint32_t)c.kpool, max_blocks, score_stride, max_selected()}, T);
            bar("qsa.select");
            run(K.qsa_attn, {a.qout, s.kcache[q], s.vcache[q], a.qg, a.attn, a.sel_list, a.sel_count},
                PushQsaAttn{(uint32_t)c.head_dim, (uint32_t)c.n_head, (uint32_t)c.n_head_kv, max_selected()},
                c.n_head_kv, T);
            bar("qsa.attn");
            proj(L.wo, a.attn, a.y);
            bar("qsa.out");
            checkpoint("attn_output" + sfx, a.y, n);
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
        if (small) {  // one slot per (token, expert): slot / used = token
            mv_.record_gate_up(ctx_, rec, pass.pool, L.gate_exps, L.up_exps, a.ids, T * used, a.x, a.he, n, used);
            pending += 2ull * T * used * L.gate_exps.expert_stride;
            proj(L.down_sh, a.shh, a.sho);
            bar("moe.gate_up");
            mv_.record_id(ctx_, rec, pass.pool, L.down_exps, a.ids, 0, T * used, a.he, 0, ff, a.de, 0, n);
            pending += (uint64_t)T * used * L.down_exps.expert_stride;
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

    // the trunk's last hidden state, by position, for the MTP layer
    if (!spec.mtp && has_mtp()) {
        run(K.ring_store, {a.res, s.h_ring, a.params}, PushRing{hcn, kHRing}, (hcn + 255) / 256, T);
        bar("h.store");
    }

    // ---- output head: final hyper-connection mixer + LM head --------------------
    const uint32_t head_norm = spec.mtp ? layers_[mtp_layer_].head_norm : out_hc_norm_;
    const QMatrix& head_down = spec.mtp ? layers_[mtp_layer_].head_down : out_hc_down_;
    const QMatrix& head_up = spec.mtp ? layers_[mtp_layer_].head_up : out_hc_up_;
    if (spec.out == Out::All) {  // every token, in this pass's buffers
        run(K.rmsnorm, {a.res, aux, a.xn}, PushRms{n, 0, head_norm, n, 0, hc, eps}, T * hc);
        bar("out.norm");
        proj(head_down, a.xn, a.lo, 0, lo_stride);
        bar("out.down");
        run(K.hc_lowrank, {a.lo}, PushLowRank{(uint32_t)c.hc_lr, hc}, 1, T);
        bar("out.lowrank");
        proj(head_up, a.lo, a.gate, lo_stride, 0);
        bar("out.up");
        run(K.hc_pre, {a.xn, a.gate, a.x}, PushHcPre{n, hc}, (n + 255) / 256, T);
        bar("out.pre");
        checkpoint("result_norm", a.x, n);
        proj(output_, a.x, a.logits);
        rec.barrier();
        rec.copy(BufferRange(a.logits, 0, (VkDeviceSize)T * vocab * 4), a.logits_host, 0);
    } else if (spec.out == Out::Last) {  // the last token, in the small-batch buffers (row 0)
        Acts& d = *dec_;
        run(K.rmsnorm, {a.res, aux, d.xn}, PushRms{n, (T - 1) * hcn, head_norm, n, 0, hc, eps}, hc);
        bar("out.norm");
        mv_.record(ctx_, rec, pass.pool, head_down, d.xn, 0, d.lo, 0);
        pending += head_down.data.size;
        bar("out.down");
        run(K.hc_lowrank, {d.lo}, PushLowRank{(uint32_t)c.hc_lr, hc}, 1);
        bar("out.lowrank");
        mv_.record(ctx_, rec, pass.pool, head_up, d.lo, 0, d.gate, 0);
        pending += head_up.data.size;
        bar("out.up");
        run(K.hc_pre, {d.xn, d.gate, d.x}, PushHcPre{n, hc}, (n + 255) / 256);
        bar("out.pre");
        mv_.record(ctx_, rec, pass.pool, output_, d.x, 0, d.logits, 0);
        pending += output_.data.size;
        rec.barrier();
        rec.copy(BufferRange(d.logits, 0, (VkDeviceSize)vocab * 4), d.logits_host, 0);
        if (spec.mtp)  // the next draft step continues from this hidden state
            rec.copy(BufferRange(a.res, (VkDeviceSize)(T - 1) * hcn * 4, (VkDeviceSize)hcn * 4), s.h_mtp, 0);
    }
    if (prof) {
        rec.timestamp(spec.out == Out::None ? "end" : "out.lm_head");
        pass.prof_bytes.push_back(pending);
    } else {
        rec.timestamp("pass");
    }
    rec.end();
}

Model::Pass& Model::pass(const PassSpec& spec) {
    auto it = passes_.find(spec.key());
    if (it != passes_.end()) return it->second;
    Pass& p = passes_[spec.key()];
    p.pool = spec.mtp ? vkc::DescriptorPool::create(ctx_, 512, 4096) : vkc::DescriptorPool::create(ctx_, 4096, 24576);
    p.rec = vkc::Recorder::create(ctx_, profile_ ? 4096 : 4);
    record_pass(p, acts_for(spec), spec);
    return p;
}

Model::Acts& Model::acts_for(const PassSpec& spec) { return spec.gemm ? *pre_ : *dec_; }

void Model::run_pass(const PassSpec& spec) {
    Pass& p = pass(spec);
    p.rec.submit_and_wait(ctx_);
    if (profile_) p.intervals = p.rec.read_intervals(ctx_);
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

namespace {
float bf16(uint16_t v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
}  // namespace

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
    const size_t hcn = (size_t)c.hc * c.n_embd;
    for (uint32_t t = 0; t < T; ++t) {
        float* res = a.res.data<float>() + t * hcn;
        for (int i = 0; i < c.n_embd; ++i) res[i] = bf16(embd_raw_[(size_t)t * c.n_embd + i]);
        for (int s = 1; s < c.hc; ++s) std::memcpy(res + (size_t)s * c.n_embd, res, (size_t)c.n_embd * 4);
    }
    float* pe = a.ple_emb.data<float>();
    for (size_t i = 0; i < (size_t)T * heads * dim; ++i) pe[i] = bf16(ple_raw_[i]);
}

void Model::write_mtp_inputs(Acts& a, const int32_t* toks, uint32_t T, uint32_t pos0) {
    const Config& c = cfg_;
    a.params.data<uint32_t>()[0] = pos0;
    const gguf::Tensor& emb = file_->tensor("token_embd.weight");
    embd_raw_.resize((size_t)T * c.n_embd);
    std::vector<RowReader::Request> reqs;
    for (uint32_t t = 0; t < T; ++t)
        reqs.push_back({emb.offset + (uint64_t)toks[t] * c.n_embd * 2, (uint32_t)c.n_embd * 2,
                        embd_raw_.data() + (size_t)t * c.n_embd});
    model_rows_->read(reqs);
    float* e = a.mtp_e.data<float>();
    for (size_t i = 0; i < (size_t)T * c.n_embd; ++i) e[i] = bf16(embd_raw_[i]);
}

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------
const float* Model::step(int32_t token) {
    const auto t_start = std::chrono::steady_clock::now();
    write_inputs(*dec_, &token, 1);
    const auto t_inputs = std::chrono::steady_clock::now();
    Pass& p = pass({1, false, false, Out::All});
    p.rec.submit_and_wait(ctx_, last_gpu_ms_);
    p.intervals = p.rec.read_intervals(ctx_);
    last_decode_ = &p;
    last_gpu_ms_ = 0;
    for (double t : p.intervals) last_gpu_ms_ += t * 1e3;
    if (has_mtp()) mtp_catch_up(n_past());
    last_host_ms_ = std::chrono::duration<double, std::milli>(t_inputs - t_start).count();
    last_wall_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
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
        auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        const auto t0 = clock::now();
        const PassSpec spec{(uint32_t)T, true, false, Out::Last};
        Pass& p = pass(spec);
        const auto t1 = clock::now();
        const uint32_t pos0 = n_past();
        write_inputs(*pre_, tokens.data() + first, (uint32_t)T);
        const auto t2 = clock::now();
        p.rec.submit_and_wait(ctx_);
        if (profile_) p.intervals = p.rec.read_intervals(ctx_), last_prefill_ = &p;
        if (has_mtp()) {  // the MTP layer reads the chunk too (its KV cache), pairing token q with h(q-1)
            mtp_catch_up(pos0);
            write_mtp_inputs(*pre_, tokens.data() + first, (uint32_t)T, pos0);
            run_pass({(uint32_t)T, true, true, Out::None});
            mtp_done_ = pos0 + (uint32_t)T;
        }
        const auto t3 = clock::now();
        prefill_stats_.record_ms += ms(t1 - t0);
        prefill_stats_.inputs_ms += ms(t2 - t1);
        prefill_stats_.gpu_ms += ms(t3 - t2);
    }
    return dec_->logits_host.data<float>();
}

const float* Model::verify(const int32_t* tokens, uint32_t T) {
    if (T == 0 || T > kMaxVerify) throw std::runtime_error("verify: 1.." + std::to_string(kMaxVerify) + " tokens");
    if (T > 1 && !has_mtp()) throw std::runtime_error("verify: needs the MTP layer (recurrent-state snapshots)");
    verify_base_ = n_past();
    verify_T_ = T;
    write_inputs(*dec_, tokens, T);
    run_pass({T, false, false, Out::All});
    last_decode_ = &pass({T, false, false, Out::All});  // print_profile()
    return dec_->logits_host.data<float>();
}

void Model::keep(uint32_t k) {
    if (k < 1 || k > verify_T_) throw std::runtime_error("keep: k out of range");
    if (k < verify_T_) keep_.at(k).rec.submit_and_wait(ctx_);
    tokens_.resize(verify_base_ + k);
    verify_T_ = k;
    mtp_done_ = std::min(mtp_done_, n_past() + 1);
}

void Model::mtp_catch_up(uint32_t end) {
    while (mtp_done_ < end) {
        const uint32_t T = std::min(end - mtp_done_, kMaxVerify);
        write_mtp_inputs(*dec_, tokens_.data() + mtp_done_, T, mtp_done_);
        run_pass({T, false, true, Out::None});
        mtp_done_ += T;
    }
}

const float* Model::draft(int32_t next) {
    if (!has_mtp()) throw std::runtime_error("draft: the MTP layer is not loaded");
    const uint32_t P = n_past();
    if (P + 1 > max_ctx_) throw std::runtime_error("context full");
    mtp_done_ = std::min(mtp_done_, P);  // (a repeated draft() redoes position P)
    mtp_catch_up(P + 1 > kMaxVerify ? std::max(mtp_done_, P + 1 - kMaxVerify) : mtp_done_);
    // fed positions [mtp_done_, P) the MTP layer has not seen, then `next` at P
    std::vector<int32_t> toks(tokens_.begin() + mtp_done_, tokens_.end());
    toks.push_back(next);
    const uint32_t T = (uint32_t)toks.size();
    write_mtp_inputs(*dec_, toks.data(), T, mtp_done_);
    run_pass({T, false, true, Out::Last});
    mtp_done_ = P + 1;
    mtp_pos_ = P;
    return dec_->logits_host.data<float>();
}

const float* Model::draft_next(int32_t tok) {
    const uint32_t pos = mtp_pos_ + 1;
    if (pos >= max_ctx_) throw std::runtime_error("context full");
    write_mtp_inputs(*dec_, &tok, 1, pos);
    run_pass({1, false, true, Out::Last, true});
    mtp_pos_ = pos;  // its KV entry is provisional: draft() rewrites it from the trunk's state
    return dec_->logits_host.data<float>();
}

void Model::print_profile(bool prefill) const {
    const Pass* pass = prefill ? last_prefill_ : last_decode_;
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
