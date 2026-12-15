"""Layer-by-layer comparison against llama.cpp's `llama-eval-callback` dump.

The dump prints, for every graph tensor, the first/last 3 values of the first/last
rows and the total sum. We run the reference model on the same prompt with
tracing on, then compare each traced checkpoint (in execution order) by sum and
by the printed edge values, so the first diverging operation stands out.

Usage: python compare_dump.py DUMP.txt --prompt 0 [--layers 4]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np

from check_reference import MODEL, NGRAM, HERE
from gguf_io import Weights
from model import Qwen4, State

HEAD = re.compile(r"^common_debug_cb_eval:\s+(.+?) = \(\w+\)\s+.*= \{([\d, ]+)\}")
NUM = re.compile(r"-?\d+\.\d+(?:e[-+]?\d+)?|nan|inf", re.I)


def parse_dump(path: str) -> dict[str, list[dict]]:
    """name -> list of occurrences {shape, first_row, last_row, sum}."""
    out: dict[str, list[dict]] = defaultdict(list)
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = HEAD.match(line)
        if m:
            name = m.group(1).strip()
            cur = None
            if "(" in name:
                continue  # views / reshapes of other tensors
            cur = {"shape": [int(v) for v in m.group(2).split(",")], "rows": []}
            out[name].append(cur)
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith("sum ="):
            cur["sum"] = float(s.split("=")[1])
            cur = None
        elif s.startswith("[") and "," in s:
            cur["rows"].append([float(v) for v in NUM.findall(s)])
    return out


def edges(row: np.ndarray) -> list[float]:
    return list(row[:3]) + list(row[-3:]) if row.size > 6 else list(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--prompt", type=int, default=0)
    ap.add_argument("--layers", type=int, default=40, help="compare only layers < this")
    args = ap.parse_args()

    dump = parse_dump(args.dump)
    golden = json.load(open(os.path.join(HERE, "golden", "llamacpp.json"), encoding="utf-8"))
    ids = golden[args.prompt]["prompt_ids"]

    model = Qwen4(Weights(MODEL, NGRAM))
    traced: list[tuple[int, str, np.ndarray]] = []  # (token index, name, value)
    tok_index = [0]
    model.trace = lambda name, v: traced.append((tok_index[0], name, np.array(v, dtype=np.float32)))
    st = State()
    for t, tok in enumerate(ids):
        tok_index[0] = t
        model.step(tok, st)
        print(f"  fed token {t}")

    # Group per (name, occurrence-within-token) and stack over tokens.
    per_tok: dict[tuple[str, int], dict[int, np.ndarray]] = defaultdict(dict)
    order: list[tuple[str, int]] = []
    counts: dict[tuple[int, str], int] = defaultdict(int)
    for t, name, v in traced:
        k = counts[(t, name)]
        counts[(t, name)] += 1
        per_tok[(name, k)][t] = v
        if (name, k) not in order:
            order.append((name, k))

    print(f"\n{'checkpoint':28s} {'llama sum':>14s} {'ref sum':>14s} {'edge max|d|':>12s} {'edge scale':>11s}")
    for name, k in order:
        layer = re.search(r"-(\d+)$", name)
        if layer and int(layer.group(1)) >= args.layers:
            continue
        occ = dump.get(name, [])
        if k >= len(occ):
            print(f"{name}#{k}: not in dump")
            continue
        d = occ[k]
        vals = per_tok[(name, k)]
        if name.startswith("result_"):
            ref = vals[max(vals)]                    # llama computes the output for the last token only
        else:
            ref = np.stack([vals[t] for t in sorted(vals)])
        rows = ref.reshape(-1, ref.shape[-1])
        ref_edges = edges(rows[0]) + edges(rows[-1])
        llama_edges = d["rows"][0] + d["rows"][-1] if d["rows"] else []
        n = min(len(ref_edges), len(llama_edges))
        diff = max(abs(a - b) for a, b in zip(ref_edges[:n], llama_edges[:n])) if n else float("nan")
        scale = max(abs(v) for v in llama_edges[:n]) if n else float("nan")
        flag = "  <-- check" if n and diff > 0.02 * max(scale, 1e-3) else ""
        print(f"{name + '#' + str(k):28s} {d.get('sum', float('nan')):14.4f} {float(ref.sum()):14.4f} "
              f"{diff:12.5f} {scale:11.4f}{flag}")


if __name__ == "__main__":
    main()
