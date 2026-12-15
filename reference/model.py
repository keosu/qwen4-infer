"""Qwen4-35B-A3B ("qwen4exp") reference forward pass, one token at a time.

Written for clarity, not speed: every block follows the math of llama.cpp
`src/models/qwen4exp.cpp` (tag b13171). Shapes in comments use (rows, cols).

Per token:
    res = 4 copies of the token embedding                     (hyper-connections)
    for each of the 40 layers:
        [layer 1 only] res = PLE n-gram injection(res)
        x, inj = hc_mix(res, attn mixer);  y = GDN(x) or QSA(x);  res = hc_combine(res, y, inj)
        x, inj = hc_mix(res, ffn mixer);   y = MoE(x);            res = hc_combine(res, y, inj)
    h = hc_mix(res, output mixer);  logits = output @ h
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from gguf_io import Weights

# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------

def rmsnorm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    """RMSNorm over the last axis. GGUF norm weights already include the +1."""
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y * w if w is not None else y


def l2norm(x: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def rope_neox(x: np.ndarray, pos: int, n_rot: int, base: float) -> np.ndarray:
    """NEOX-style RoPE on the first n_rot dims of the last axis: rotates pairs
    (i, i + n_rot/2). Qwen4's IMRoPE with text positions [p,p,p,0] reduces to this."""
    half = n_rot // 2
    inv = base ** (-np.arange(half, dtype=np.float64) * 2.0 / n_rot)
    ang = pos * inv
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    y = x.copy()
    a, b = x[..., :half], x[..., half:n_rot]
    y[..., :half] = a * c - b * s
    y[..., half:n_rot] = a * s + b * c
    return y


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------

@dataclass
class Config:
    n_embd: int
    n_layer: int
    eps: float
    hc: int
    hc_lr: int
    recurrent: list[bool]
    # GDN
    gdn_hk: int
    gdn_hv: int
    gdn_dk: int
    gdn_dv: int
    conv_k: int
    # QSA
    n_head: int
    n_head_kv: int
    head_dim: int
    n_rot: int
    rope_base: float
    idx_heads: int
    idx_dim: int
    idx_top_k: int
    kpool: int
    # MoE
    n_expert: int
    n_expert_used: int
    # PLE
    ple_layer: int
    ple_ngram: int
    ple_heads_per_ngram: int
    ple_conv_k: int
    ple_eos: int
    ple_mult: list[int]
    ple_offsets: list[int]
    ple_vocab: list[int]

    @staticmethod
    def from_weights(w: Weights) -> "Config":
        a = "qwen4exp."
        n_layer = w.kv(a + "block_count") - w.kv(a + "nextn_predict_layers")
        ratios = w.kv(a + "attention.compress_ratios")
        return Config(
            n_embd=w.kv(a + "embedding_length"),
            n_layer=n_layer,
            eps=w.kv(a + "attention.layer_norm_rms_epsilon"),
            hc=w.kv(a + "hyper_connection.count"),
            hc_lr=w.kv(a + "hyper_connection.low_rank"),
            recurrent=w.kv(a + "attention.recurrent_layers")[:n_layer],
            gdn_hk=w.kv(a + "ssm.group_count"),
            gdn_hv=w.kv(a + "ssm.time_step_rank"),
            gdn_dk=w.kv(a + "ssm.state_size"),
            gdn_dv=w.kv(a + "ssm.inner_size") // w.kv(a + "ssm.time_step_rank"),
            conv_k=w.kv(a + "ssm.conv_kernel"),
            n_head=w.kv(a + "attention.head_count"),
            n_head_kv=w.kv(a + "attention.head_count_kv"),
            head_dim=w.kv(a + "attention.key_length"),
            n_rot=w.kv(a + "rope.dimension_count"),
            rope_base=w.kv(a + "rope.freq_base"),
            idx_heads=w.kv(a + "attention.indexer.head_count"),
            idx_dim=w.kv(a + "attention.indexer.key_length"),
            idx_top_k=w.kv(a + "attention.indexer.top_k"),
            kpool=max(ratios),
            n_expert=w.kv(a + "expert_count"),
            n_expert_used=w.kv(a + "expert_used_count"),
            ple_layer=w.kv(a + "ple.layers")[0],
            ple_ngram=w.kv(a + "ple.ngram_size"),
            ple_heads_per_ngram=w.kv(a + "ple.heads_per_ngram"),
            ple_conv_k=w.kv(a + "ple.conv_kernel"),
            ple_eos=w.kv(a + "ple.eos_token_id"),
            ple_mult=w.kv(a + "ple.layer_multipliers"),
            ple_offsets=w.kv(a + "ple.head_offsets"),
            ple_vocab=w.kv(a + "ple.head_vocab_sizes"),
        )


# ----------------------------------------------------------------------------
# decode state (everything that persists between tokens)
# ----------------------------------------------------------------------------

@dataclass
class State:
    tokens: list[int] = field(default_factory=list)             # all tokens fed so far
    conv: dict[int, np.ndarray] = field(default_factory=dict)    # GDN layer -> (K-1, conv_dim)
    ssm: dict[int, np.ndarray] = field(default_factory=dict)     # GDN layer -> (Hv, dk, dv)
    k_cache: dict[int, list] = field(default_factory=dict)       # QSA layer -> list of (Hkv, D)
    v_cache: dict[int, list] = field(default_factory=dict)
    idx_k_raw: dict[int, list] = field(default_factory=dict)     # QSA layer -> list of (idx_dim,)
    idx_pooled: dict[int, list] = field(default_factory=dict)    # QSA layer -> list of pooled keys
    ple_hist: list = field(default_factory=list)                 # normalized PLE values, (hc*n_embd,)


class Qwen4:
    def __init__(self, w: Weights):
        self.w = w
        self.cfg = Config.from_weights(w)
        # Optional callback trace(name, value): receives intermediate tensors under
        # the same names llama.cpp uses, for layer-by-layer comparison.
        self.trace = None

    def _t(self, name: str, value: np.ndarray) -> None:
        if self.trace is not None:
            self.trace(name, value)

    # ---- hyper-connections --------------------------------------------------
    def hc_mix(self, res: np.ndarray, prefix: str, with_inject: bool = True):
        """res (hc, n_embd) -> block input (n_embd,), inject (hc,) or None."""
        c, w = self.cfg, self.w
        norm_w = w.get(prefix + "norm.weight").reshape(c.hc, c.n_embd)
        xn = rmsnorm(res, norm_w, c.eps)                               # per-stream RMSNorm
        down = w.get(prefix + ("down_inject.weight" if with_inject else "down.weight"))
        lo_inj = down @ xn.reshape(-1) / c.hc                          # (hc_lr [+ hc],)
        lo = silu(lo_inj[: c.hc_lr])
        gate = (w.get(prefix + "up.weight") @ lo).reshape(c.hc, c.n_embd)
        mixed = np.mean(xn * sigmoid(gate), axis=0)
        inject = lo_inj[c.hc_lr: c.hc_lr + c.hc] if with_inject else None
        return mixed, inject

    @staticmethod
    def hc_combine(res: np.ndarray, out: np.ndarray, inject: np.ndarray) -> np.ndarray:
        return res + (2.0 * sigmoid(inject))[:, None] * out[None, :]

    # ---- PLE / n-gram embedding (one layer) ---------------------------------
    def ple_rows(self, tokens: list[int]) -> np.ndarray:
        """Row index into per_layer_token_embd for each of the 16 heads."""
        c = self.cfg
        mask = (1 << 64) - 1
        ctx = [tokens[-1]]
        cut = False
        for s in range(1, c.ple_ngram):
            t = tokens[-1 - s] if len(tokens) > s else -1
            cut = cut or t < 0 or t == c.ple_eos
            ctx.append(c.ple_eos if cut else t)
        rows = []
        for n in range(2, c.ple_ngram + 1):
            mixed = (ctx[0] * c.ple_mult[0]) & mask
            for j in range(1, n):
                mixed ^= (ctx[j] * c.ple_mult[j]) & mask
            for g in range(c.ple_heads_per_ngram):
                h = (n - 2) * c.ple_heads_per_ngram + g
                rows.append(mixed % c.ple_vocab[h] + c.ple_offsets[h])
        return np.array(rows, dtype=np.int64)

    def ple(self, res: np.ndarray, st: State, il: int) -> np.ndarray:
        c, w = self.cfg, self.w
        p = f"blk.{il}."
        emb = w.rows("per_layer_token_embd.weight", self.ple_rows(st.tokens)).reshape(-1)  # (16*128,)
        key = (w.get(p + "ple_key.weight") @ emb).reshape(c.hc, c.n_embd)
        value = w.get(p + "ple_value.weight") @ emb                                       # (n_embd,)
        key = rmsnorm(key, w.get(p + "ple_norm_key.weight").reshape(c.hc, c.n_embd), c.eps)
        query = rmsnorm(res, w.get(p + "ple_norm_query.weight").reshape(c.hc, c.n_embd), c.eps)
        s = np.sum(key * query, axis=1) / math.sqrt(c.n_embd)                            # (hc,)
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gated = value[None, :] * gate[:, None]                                            # (hc, n_embd)
        self._t(f"ple_gated_value-{il}", gated)
        normed = rmsnorm(gated, w.get(p + "ple_norm_conv.weight").reshape(c.hc, c.n_embd), c.eps)
        st.ple_hist.append(normed.reshape(-1))
        # depthwise causal conv, kernel K, dilation = ngram size
        cw = w.get(p + "ple_conv1d.weight")                                               # (hc*n_embd, K)
        K, D = c.ple_conv_k, c.ple_ngram
        conv = np.zeros(c.hc * c.n_embd, dtype=np.float32)
        for k in range(K):
            back = (K - 1 - k) * D
            if back < len(st.ple_hist):
                conv += cw[:, k] * st.ple_hist[-1 - back]
        conv = silu(conv).reshape(c.hc, c.n_embd)
        self._t(f"ple_conv_out-{il}", conv)
        return res + gated + conv

    # ---- Gated DeltaNet ------------------------------------------------------
    def gdn(self, x: np.ndarray, st: State, il: int) -> np.ndarray:
        c, w = self.cfg, self.w
        p = f"blk.{il}."
        key_dim, val_dim = c.gdn_hk * c.gdn_dk, c.gdn_hv * c.gdn_dv
        conv_dim = 2 * key_dim + val_dim
        qkvz = w.get(p + "attn_qkv_gate.weight") @ x
        qkv, z = qkvz[:conv_dim], qkvz[conv_dim:].reshape(c.gdn_hv, c.gdn_dv)
        ba = w.get(p + "ssm_beta_alpha.weight") @ x
        beta = sigmoid(ba[: c.gdn_hv])
        g = softplus(ba[c.gdn_hv:] + w.get(p + "ssm_dt.bias")) * w.get(p + "ssm_a")      # log-decay (<0)

        # short causal conv over the last K inputs (state holds the previous K-1)
        if il not in st.conv:
            st.conv[il] = np.zeros((c.conv_k - 1, conv_dim), dtype=np.float32)
            st.ssm[il] = np.zeros((c.gdn_hv, c.gdn_dk, c.gdn_dv), dtype=np.float32)
        window = np.concatenate([st.conv[il], qkv[None, :]], axis=0)                     # (K, conv_dim)
        st.conv[il] = window[1:]
        cw = w.get(p + "ssm_conv1d.weight")                                               # (conv_dim, K)
        cx = silu(np.sum(cw.T * window, axis=0))

        q = l2norm(cx[:key_dim].reshape(c.gdn_hk, c.gdn_dk), c.eps)
        k = l2norm(cx[key_dim: 2 * key_dim].reshape(c.gdn_hk, c.gdn_dk), c.eps)
        v = cx[2 * key_dim:].reshape(c.gdn_hv, c.gdn_dv)

        S = st.ssm[il]
        out = np.empty((c.gdn_hv, c.gdn_dv), dtype=np.float32)
        for h in range(c.gdn_hv):
            qh, kh = q[h % c.gdn_hk], k[h % c.gdn_hk]
            S[h] *= np.exp(g[h])
            delta = (v[h] - kh @ S[h]) * beta[h]          # (dv,)
            S[h] += np.outer(kh, delta)
            out[h] = (qh @ S[h]) / math.sqrt(c.gdn_dk)
        out = rmsnorm(out, w.get(p + "ssm_norm.weight"), c.eps) * sigmoid(z)
        y = w.get(p + "ssm_out.weight") @ out.reshape(-1)
        self._t(f"linear_attn_out-{il}", y)
        return y

    # ---- Qwen Sparse Attention ----------------------------------------------
    def qsa(self, x: np.ndarray, st: State, il: int) -> np.ndarray:
        c, w = self.cfg, self.w
        p = f"blk.{il}."
        pos = len(st.tokens) - 1
        D = c.head_dim

        qg = (w.get(p + "attn_q.weight") @ x).reshape(c.n_head, 2 * D)
        q, gate = qg[:, :D], qg[:, D:]
        k = (w.get(p + "attn_k.weight") @ x).reshape(c.n_head_kv, D)
        v = (w.get(p + "attn_v.weight") @ x).reshape(c.n_head_kv, D)
        q = rope_neox(rmsnorm(q, w.get(p + "attn_q_norm.weight"), c.eps), pos, c.n_rot, c.rope_base)
        k = rope_neox(rmsnorm(k, w.get(p + "attn_k_norm.weight"), c.eps), pos, c.n_rot, c.rope_base)
        st.k_cache.setdefault(il, []).append(k)
        st.v_cache.setdefault(il, []).append(v)

        # indexer: raw keys cached; a block's pooled key is built when it completes
        k_raw = w.get(p + "indexer.k_proj.weight") @ x
        raw = st.idx_k_raw.setdefault(il, [])
        raw.append(k_raw)
        pooled = st.idx_pooled.setdefault(il, [])
        if len(raw) % c.kpool == 0:
            b0 = len(raw) - c.kpool
            pk = np.mean(np.stack(raw[b0:]), axis=0)
            pk = rmsnorm(pk, w.get(p + "indexer.k_norm.weight"), c.eps)
            pooled.append(rope_neox(pk, b0, c.n_rot, c.rope_base))

        n_tok = pos + 1
        n_blocks = n_tok // c.kpool                      # complete, visible blocks
        tail = list(range(n_blocks * c.kpool, n_tok))   # tokens of the incomplete block
        max_blocks = c.idx_top_k // c.kpool
        if n_blocks <= max_blocks:
            picked = list(range(n_blocks))
        else:
            qi = (w.get(p + "indexer.q_proj.weight") @ x).reshape(c.idx_heads, c.idx_dim)
            qi = rope_neox(rmsnorm(qi, w.get(p + "indexer.q_norm.weight"), c.eps),
                           pos, c.n_rot, c.rope_base)
            P = np.stack(pooled[:n_blocks])                                  # (n_blocks, idx_dim)
            score = np.sum(np.maximum(qi @ P.T, 0.0), axis=0) / math.sqrt(c.idx_dim)
            picked = sorted(np.argsort(-score, kind="stable")[:max_blocks].tolist())
        sel = [b * c.kpool + i for b in picked for i in range(c.kpool)] + tail

        K = np.stack([st.k_cache[il][t] for t in sel], axis=1)   # (Hkv, n, D)
        V = np.stack([st.v_cache[il][t] for t in sel], axis=1)
        group = c.n_head // c.n_head_kv
        out = np.empty((c.n_head, D), dtype=np.float32)
        for h in range(c.n_head):
            kv = h // group
            s = K[kv] @ q[h] / math.sqrt(D)
            pr = np.exp(s - s.max())
            pr /= pr.sum()
            out[h] = pr @ V[kv]
        out = out * sigmoid(gate)
        y = w.get(p + "attn_output.weight") @ out.reshape(-1)
        self._t(f"attn_output-{il}", y)
        return y

    # ---- MoE ----------------------------------------------------------------
    def moe(self, x: np.ndarray, il: int) -> np.ndarray:
        c, w = self.cfg, self.w
        p = f"blk.{il}."
        logits = w.get(p + "ffn_gate_inp.weight") @ x
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        top = np.argsort(-probs, kind="stable")[: c.n_expert_used]
        wts = probs[top] / max(probs[top].sum(), 6.103515625e-5)
        out = np.zeros_like(x)
        for e, we in zip(top, wts):
            h = silu(w.expert(p + "ffn_gate_exps.weight", e) @ x) * (w.expert(p + "ffn_up_exps.weight", e) @ x)
            out += we * (w.expert(p + "ffn_down_exps.weight", e) @ h)
        sh = silu(w.get(p + "ffn_gate_shexp.weight") @ x) * (w.get(p + "ffn_up_shexp.weight") @ x)
        sh = w.get(p + "ffn_down_shexp.weight") @ sh
        sh *= sigmoid(w.get(p + "ffn_gate_inp_shexp.weight") @ x)
        self._t(f"ffn_moe_out-{il}", out)
        self._t(f"ffn_shexp_gated-{il}", sh)
        return out + sh

    # ---- full step -----------------------------------------------------------
    def step(self, token: int, st: State, dump: dict | None = None) -> np.ndarray:
        """Feed one token, return logits for the next one. `dump` collects
        intermediate values (for golden files / debugging)."""
        c, w = self.cfg, self.w
        st.tokens.append(token)
        x0 = w.rows("token_embd.weight", np.array([token]))[0]
        res = np.repeat(x0[None, :], c.hc, axis=0)
        self._t("hc_init", res)
        for il in range(c.n_layer):
            p = f"blk.{il}."
            if il == c.ple_layer:
                res = self.ple(res, st, il)
            x, inj = self.hc_mix(res, p + "hc_attn_")
            self._t(f"hc_mixed-{il}", x)
            y = self.gdn(x, st, il) if c.recurrent[il] else self.qsa(x, st, il)
            res = self.hc_combine(res, y, inj)
            self._t(f"hc_combine-{il}", res)
            x, inj = self.hc_mix(res, p + "hc_ffn_")
            self._t(f"hc_mixed-{il}", x)
            y = self.moe(x, il)
            res = self.hc_combine(res, y, inj)
            self._t(f"hc_combine-{il}", res)
            if dump is not None:
                dump[f"res.{il}"] = res.copy()
        h, _ = self.hc_mix(res, "output_hc_", with_inject=False)
        self._t("result_norm", h)
        logits = w.get("output.weight") @ h
        self._t("result_output", logits)
        if dump is not None:
            dump["h_final"] = h
            dump["logits"] = logits
        return logits
