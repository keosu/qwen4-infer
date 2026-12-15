"""Test vectors for the engine's matvec kernels: for every quant type in the
model, take (the first rows of) a real tensor, a random x, and y = dequant(W) @ x
computed in float64 with gguf-py.

Writes golden/matvec/manifest.txt with one line per test:
    type tensor_name expert first_row rows K x_file y_file
and float32 little-endian .bin files for x and y.
"""
from __future__ import annotations

import os

import numpy as np
from gguf.quants import dequantize

from check_reference import MODEL, NGRAM, HERE
from gguf_io import Weights

MAX_ROWS = 1024

w = Weights(MODEL, NGRAM, cache_dense=False)
out_dir = os.path.join(HERE, "golden", "matvec")
os.makedirs(out_dir, exist_ok=True)
rng = np.random.default_rng(0)

seen: dict[str, str] = {}
for name, t in w.tensors.items():
    ty = t.tensor_type.name
    if ty in seen or len(t.shape) < 2 or name.startswith("per_layer") or name.startswith("blk.40."):
        continue
    seen[ty] = name

lines = []
for ty, name in sorted(seen.items()):
    t = w.tensors[name]
    data = t.data[0] if len(t.shape) == 3 else t.data      # expert 0 of a stacked tensor
    K = int(t.shape[0])
    first = 0
    rows = min(MAX_ROWS, data.shape[0])
    W = dequantize(data[first:first + rows], t.tensor_type).astype(np.float64)
    x = rng.standard_normal(K).astype(np.float32)
    y = (W @ x.astype(np.float64)).astype(np.float32)
    xf, yf = f"{ty}_x.bin", f"{ty}_y.bin"
    x.tofile(os.path.join(out_dir, xf))
    y.tofile(os.path.join(out_dir, yf))
    expert = 0 if len(t.shape) == 3 else -1
    lines.append(f"{ty} {name} {expert} {first} {rows} {K} {xf} {yf}")
    print(lines[-1])

with open(os.path.join(out_dir, "manifest.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
