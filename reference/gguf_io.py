"""Weight access for the reference implementation.

Opens the model shard and the n-gram shard with gguf-py's memory-mapped reader
and returns float32 numpy arrays in "math" orientation: a matrix W has shape
(out_features, in_features) so that y = W @ x.

Dense tensors are dequantized once and cached as float16 (the whole dense part
is ~5 GB that way). Routed experts are dequantized per call, one expert slice at
a time, because only 8 of 256 are used per token.
"""
from __future__ import annotations

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


class Weights:
    def __init__(self, model_path: str, ngram_path: str, cache_dense: bool = True):
        self.reader = GGUFReader(model_path)
        self.ngram_reader = GGUFReader(ngram_path)
        self.tensors = {t.name: t for t in self.reader.tensors}
        self.tensors.update({t.name: t for t in self.ngram_reader.tensors})
        self.meta = {f.name: f for f in self.reader.fields.values()}
        self.cache_dense = cache_dense
        self._cache: dict[str, np.ndarray] = {}

    # ---- metadata -----------------------------------------------------------
    def kv(self, key: str):
        """Metadata value: scalar, string or list."""
        f = self.reader.fields[key]
        vals = [f.parts[i] for i in f.data]
        if f.types and f.types[0].name == "STRING":
            return bytes(vals[0]).decode("utf-8")
        out = [v.tolist()[0] if hasattr(v, "tolist") and len(v) == 1 else v.tolist() for v in vals]
        if f.types[0].name == "ARRAY":
            return out
        return out[0]

    # ---- tensors ------------------------------------------------------------
    def has(self, name: str) -> bool:
        return name in self.tensors

    def get(self, name: str) -> np.ndarray:
        """Whole tensor as float32, (out, in) orientation for matrices."""
        if name in self._cache:
            return self._cache[name].astype(np.float32)
        t = self.tensors[name]
        arr = dequantize(t.data, t.tensor_type).astype(np.float32)
        if self.cache_dense:
            self._cache[name] = arr.astype(np.float16) if arr.ndim > 1 else arr
        return arr

    def expert(self, name: str, e: int) -> np.ndarray:
        """Expert e of a stacked expert tensor (256, out, in) -> (out, in) float32."""
        t = self.tensors[name]
        return dequantize(t.data[e], t.tensor_type).astype(np.float32)

    def rows(self, name: str, idx: np.ndarray) -> np.ndarray:
        """Selected rows of a 2-D table (embedding lookups) as float32."""
        t = self.tensors[name]
        return dequantize(t.data[idx], t.tensor_type).astype(np.float32)
