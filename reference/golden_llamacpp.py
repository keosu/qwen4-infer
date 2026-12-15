"""Collect ground truth from a running llama-server (llama.cpp) for a few prompts:
token ids, greedy continuation, and top-k log-probabilities of each generated
token. Saved as JSON; the reference model and the engine are checked against it.

Usage: python golden_llamacpp.py [--port 8080] [--out golden/llamacpp.json]
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request

PROMPTS = [
    "The capital of France is",
    "1, 2, 3, 4, 5,",
    "def fibonacci(n):",
    "今天天气很好，我们去",
]


def post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=3600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "golden", "llamacpp.json"))
    ap.add_argument("--n-predict", type=int, default=8)
    args = ap.parse_args()

    results = []
    for text in PROMPTS:
        ids = post(args.port, "/tokenize", {"content": text, "add_special": False})["tokens"]
        r = post(args.port, "/completion", {
            "prompt": ids, "n_predict": args.n_predict, "temperature": 0.0,
            "n_probs": 10, "cache_prompt": False, "return_tokens": True,
        })
        steps = []
        for p in r["completion_probabilities"]:
            steps.append({
                "id": p["id"], "token": p["token"], "logprob": p["logprob"],
                "top": [{"id": t["id"], "token": t["token"], "logprob": t["logprob"]} for t in p["top_logprobs"]],
            })
        results.append({"prompt": text, "prompt_ids": ids, "steps": steps})
        print(f"{text!r} -> {r['content']!r}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
