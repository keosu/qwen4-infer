"""End-to-end test of tools/server.exe (must already be running).

1. non-streaming request,
2. streaming follow-up that sends the first answer back as history: the server
   should reuse its context and only process the new user turn.

Usage: python test_server.py [--port 8090]
"""
import argparse
import json
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(port, body, stream=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = OPENER.open(req, timeout=600)
    if not stream:
        return json.loads(r.read())
    content, reasoning, final = "", "", None
    for raw in r:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        j = json.loads(line[5:])
        d = j["choices"][0]["delta"]
        content += d.get("content", "")
        reasoning += d.get("reasoning_content", "")
        if j["choices"][0]["finish_reason"]:
            final = j
    return content, reasoning, final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    port = ap.parse_args().port

    msgs = [{"role": "user", "content": "法国的首都是哪里？只回答城市名。"}]
    t = time.time()
    r = post(port, {"messages": msgs, "reasoning_effort": "low", "seed": 1, "max_tokens": 300})
    m = r["choices"][0]["message"]
    print(f"[1] {time.time() - t:.1f}s finish={r['choices'][0]['finish_reason']} usage={r['usage']}")
    print("    reasoning:", m.get("reasoning_content", "")[:120].replace("\n", " "))
    print("    content  :", m["content"])
    print("    timings  :", r["timings"])

    msgs += [{"role": "assistant", "content": m["content"], "reasoning_content": m.get("reasoning_content", "")},
             {"role": "user", "content": "那德国的呢？"}]
    t = time.time()
    content, reasoning, final = post(port, {"messages": msgs, "reasoning_effort": "low", "seed": 1,
                                            "max_tokens": 300, "stream": True}, stream=True)
    print(f"[2] {time.time() - t:.1f}s (stream) finish={final['choices'][0]['finish_reason']} usage={final['usage']}")
    print("    content  :", content)
    print("    timings  :", final["timings"])
    fed, total = final["timings"]["prompt_n"], final["usage"]["prompt_tokens"]
    print(f"    context reuse: processed {fed} of {total} prompt tokens ->", "OK" if fed < total / 2 else "NOT REUSED")


if __name__ == "__main__":
    main()
