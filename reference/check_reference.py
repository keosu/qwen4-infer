"""Run the reference model on the golden prompts and compare with llama.cpp:
  - top-10 next-token log-probabilities after the prompt,
  - greedy continuation (teacher-forced on llama.cpp's tokens, so one early
    mismatch does not cascade).

Usage: python -I check_reference.py [--prompts 0,1] [--steps 4]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from gguf_io import Weights
from model import Qwen4, State

MODEL = "D:/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
NGRAM = "D:/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
HERE = os.path.dirname(__file__)


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="0")
    ap.add_argument("--steps", type=int, default=4, help="generated tokens to check per prompt")
    args = ap.parse_args()

    golden = json.load(open(os.path.join(HERE, "golden", "llamacpp.json"), encoding="utf-8"))
    model = Qwen4(Weights(MODEL, NGRAM))
    print("config:", model.cfg.n_layer, "layers, PLE layer", model.cfg.ple_layer, "kpool", model.cfg.kpool)

    worst = 0.0
    for pi in map(int, args.prompts.split(",")):
        g = golden[pi]
        st = State()
        feed = g["prompt_ids"] + [s["id"] for s in g["steps"]]
        n_prompt = len(g["prompt_ids"])
        print(f"\n=== prompt {pi}: {g['prompt']!r} ({n_prompt} tokens)")
        for i, tok in enumerate(feed[: n_prompt + args.steps - 1]):
            t0 = time.time()
            logits = model.step(tok, st)
            if i < n_prompt - 1:
                print(f"  fed token {i}: {time.time() - t0:.1f}s")
                continue
            step = g["steps"][i - n_prompt + 1]
            lp = log_softmax(logits)
            ours_top = np.argsort(-lp)[:10]
            ref_ids = [t["id"] for t in step["top"]]
            diffs = [abs(lp[t["id"]] - t["logprob"]) for t in step["top"]]
            worst = max(worst, max(diffs))
            print(f"  step {i - n_prompt + 1}: ref greedy {step['id']} {step['token']!r} | ours {ours_top[0]} "
                  f"| top10 overlap {len(set(ours_top) & set(ref_ids))}/10 | max |dlogprob| {max(diffs):.3f} "
                  f"| {time.time() - t0:.1f}s")
    print(f"\nworst |dlogprob| over checked tokens: {worst:.3f}")


if __name__ == "__main__":
    main()
