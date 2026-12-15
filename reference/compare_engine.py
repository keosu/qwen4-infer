"""Compare the engine's checkpoint dump (run_tokens --dump) with the reference.

The reference is fed the same tokens (teacher forcing on what the engine fed),
and every checkpoint is compared by relative error max|e - r| / max|r|.

Usage: python compare_engine.py DUMP.bin --tokens 760,6511,... [--steps 6]
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from check_reference import MODEL, NGRAM
from gguf_io import Weights
from model import Qwen4, State


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--tokens", required=True, help="token ids the engine was fed, in order")
    ap.add_argument("--steps", type=int, default=6)
    args = ap.parse_args()
    tokens = [int(t) for t in args.tokens.split(",")][: args.steps]

    raw = np.fromfile(args.dump, dtype=np.float32)
    engine = defaultdict(list)  # (step, name) -> list of arrays in order
    for line in open(args.dump + ".idx"):
        name, step, off, count = line.split()
        step, off, count = int(step), int(off), int(count)
        if step < len(tokens):
            engine[(step, name)].append(raw[off // 4: off // 4 + count])

    model = Qwen4(Weights(MODEL, NGRAM))
    cur = [0]
    ref = defaultdict(list)
    model.trace = lambda name, v: ref[(cur[0], name)].append(np.array(v, dtype=np.float32).reshape(-1))
    st = State()
    for s, tok in enumerate(tokens):
        cur[0] = s
        model.step(tok, st)
        # the engine checkpoints the whole MoE output; the reference traces its two parts
        for il in range(model.cfg.n_layer):
            moe, sh = ref.get((s, f"ffn_moe_out-{il}")), ref.get((s, f"ffn_shexp_gated-{il}"))
            if moe and sh:
                ref[(s, f"ffn_out-{il}")] = [moe[0] + sh[0]]
        print(f"reference step {s} done")

    worst = defaultdict(float)
    for (s, name), arrs in engine.items():
        for k, e in enumerate(arrs):
            r_list = ref.get((s, name))
            if not r_list or k >= len(r_list):
                continue
            r = r_list[k]
            rel = float(np.max(np.abs(e - r)) / max(np.max(np.abs(r)), 1e-12))
            key = f"{name}#{k}"
            worst[key] = max(worst[key], rel)

    def layer_of(key):
        part = key.split("#")[0].rsplit("-", 1)
        return int(part[1]) if len(part) == 2 and part[1].isdigit() else 999

    print(f"\n{'checkpoint':28s} {'max rel err over steps':>24s}")
    for key in sorted(worst, key=lambda k: (layer_of(k), k)):
        flag = "  <-- check" if worst[key] > 2e-3 else ""
        print(f"{key:28s} {worst[key]:24.2e}{flag}")
    print(f"\noverall worst: {max(worst.values()):.2e}")


if __name__ == "__main__":
    main()
