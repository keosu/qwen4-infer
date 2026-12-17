# qwen4-infer

A from-scratch inference engine for **Qwen4-35B-A3B** (GSQ-RCO IQ3_S GGUF) on an
AMD Radeon 890M iGPU, written in C++ and Vulkan compute shaders, with a
readable Python/NumPy reference implementation for validation.

| decode speed (one token, Radeon 890M, 16 GB VGM) | tok/s |
|---|---|
| llama.cpp b13171 Vulkan | ~24 |
| this engine, GPU time per token (31.5 ms) | ~32 |
| this engine, end to end incl. CPU work | ~29-30 |

| prompt processing (prefill) | tok/s |
|---|---|
| this engine, one token at a time (before batching) | ~28 |
| this engine, batched, fp32 tiled GEMM (QWEN4_NO_COOPMAT=1) | ~250 |
| this engine, batched, cooperative matrices (WMMA, default) | ~410-435 |

Prefill runs the same layer code with batched kernels, in chunks of up to 1024
tokens: per weight format a GEMM that decodes the weights into shared memory as
f16 and multiplies on the matrix units (16x16x16 f16 -> f32, VK_KHR_cooperative_matrix),
MoE tokens grouped by expert, and attention / recurrence kernels that loop over
the chunk's tokens. GPUs without cooperative matrices use an fp32 tiled GEMM.
The f16 inputs shift prompt log-probs slightly (top candidates ~0.1-0.5 vs
feeding tokens one by one; greedy continuations match in the tests).

## Layout

```
reference/   Python reference (gguf_io, model) + golden-data and comparison scripts
engine/
  src/vk/      thin Vulkan layer: device, buffers, pipelines, command recording
  src/gguf/    GGUF reader (chunked file reads, no whole-file mapping)
  src/model/   config, weight store (repacking, arenas), matvec kernels, Qwen4 decoder
  src/host/    tokenizer, sampler, chat session, conversation cache, JSON
  shaders/     GLSL compute shaders (one file per weight format / operator)
  web/         index.html: the chat UI (embedded into server.exe at build time, cmake/embed.cmake)
  tests/       test_matvec, test_matmul, test_qsa_select, test_tokenizer, test_server.py
  tools/       chat, server, run_tokens (--prefill/--profile/--dump), bench_matvec, bench_bandwidth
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
processes its new tokens; a streaming client that disconnects stops the generation
(and the next request still reuses the state). `GET /props` returns the model name
and context size.

The web UI keeps chats in the browser (localStorage): sidebar with new / search /
rename / delete, markdown, code blocks (scrollable, copy, sandboxed HTML / SVG
preview), live tok/s while generating, stop, regenerate, edit-and-resend, settings
(temperature, max tokens, system prompt, light / dark theme).

## Validation

- `test_matvec`: every weight format (13 types, plain / expert-id variants) vs gguf-py dequantization.
- `test_matmul`: the batched (prefill) matmuls - plain, grouped by expert, fused gate+up - vs the matvec
  (WMMA path: f16 tolerance; QWEN4_NO_COOPMAT=1 tests the fp32 path).
- `test_qsa_select`: the indexer's top-k block selection vs a CPU reference.
- `run_tokens --prefill`: last-token logits / greedy continuation vs feeding the prompt one token at a time.
- `reference/compare_engine.py`: engine checkpoints vs the float32 reference (~5e-4 relative).
- `test_tokenizer`: 22 multilingual / special-token cases vs llama.cpp's tokenizer.
- `engine/tests/test_server.py`: streaming + context reuse through the HTTP API.

## Limits (for now)

- Context: 32768 tokens by default (--ctx); beyond 2048 tokens QSA attends to
  the 512 top-scoring 4-token blocks chosen by the lightning indexer.
- Text only; no tool calls.
