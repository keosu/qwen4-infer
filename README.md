# qwen4-infer

A from-scratch inference engine for **Qwen4-35B-A3B** (GSQ-RCO IQ3_S GGUF) on an
AMD Radeon 890M iGPU, written in C++ and Vulkan compute shaders, with a
readable Python/NumPy reference implementation for validation.

| decode speed (one token, Radeon 890M, 16 GB VGM) | tok/s |
|---|---|
| llama.cpp b13171 Vulkan | ~24 |
| this engine, GPU time per token (31.5 ms) | ~32 |
| this engine, end to end incl. CPU work | ~29-30 |

## Layout

```
reference/   Python reference (gguf_io, model) + golden-data and comparison scripts
engine/
  src/vk/      thin Vulkan layer: device, buffers, pipelines, command recording
  src/gguf/    GGUF reader (chunked file reads, no whole-file mapping)
  src/model/   config, weight store (repacking, arenas), matvec kernels, Qwen4 decoder
  src/host/    tokenizer, sampler, chat session, conversation cache, JSON, web UI
  shaders/     GLSL compute shaders (one file per weight format / operator)
  tests/       test_matvec, test_tokenizer, test_server.py
  tools/       chat, server, run_tokens (--profile/--dump), bench_matvec, bench_bandwidth
scripts/     start-server.ps1
```

## Build

Needs Visual Studio 2022, CMake and the Vulkan SDK (glslc).

```
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

## Use

```
# terminal chat (/reset, /effort low|high|xhigh|off, /quit)
build\engine\Release\chat.exe MODEL-00001-of-00002.gguf NGRAM.gguf --effort low

# web UI + OpenAI-compatible API on http://127.0.0.1:8090
powershell -File scripts\start-server.ps1
```

`/v1/chat/completions` accepts `messages`, `stream`, `max_tokens`, `temperature`,
`top_p`, `top_k`, `seed` and `reasoning_effort`; replies carry `content` and
`reasoning_content`. A request that extends the previous conversation only
processes its new tokens.

## Validation

- `test_matvec`: every weight format (13 types, plain / expert-id variants) vs gguf-py dequantization.
- `reference/compare_engine.py`: engine checkpoints vs the float32 reference (~5e-4 relative).
- `test_tokenizer`: 22 multilingual / special-token cases vs llama.cpp's tokenizer.
- `engine/tests/test_server.py`: streaming + context reuse through the HTTP API.

## Limits (for now)

- Context up to 2048 tokens (QSA's sparse block selection beyond the indexer's
  top-k is not implemented yet; within 2048 tokens attention is exact).
- Prompts are processed one token at a time (~30 tok/s); batched prefill is future work.
- Text only; no tool calls.
