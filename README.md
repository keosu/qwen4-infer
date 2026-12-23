# qwen4-infer

A from-scratch inference engine for **Qwen4-35B-A3B** (GSQ-RCO IQ3_S GGUF) on an
AMD Radeon 890M iGPU, written in C++ and Vulkan compute shaders, with a
readable Python/NumPy reference implementation for validation.

| decode speed (one token, Radeon 890M, 16 GB VGM) | tok/s |
|---|---|
| llama.cpp b13171 Vulkan | ~24 |
| this engine, GPU time per token (31.5 ms) | ~32 |
| this engine, end to end incl. CPU work | ~29-30 |
| this engine + MTP speculative decoding (server default, 1 draft) | ~33 (code / reasoning ~35, prose ~28) |

Speculative decoding uses the model's own multi-token-prediction layer (blk.40):
it drafts the token after next from the trunk's last hidden state, and the trunk
verifies [token, draft] in one pass whose matvecs read every weight once for both
tokens (the recurrent GDN state is snapshotted per token, so a rejected draft is
rolled back). Drafts are accepted by "sample and match", so the output keeps the
trunk's distribution; greedy output is identical to plain decoding.

| prompt processing (prefill) | tok/s |
|---|---|
| this engine, one token at a time (before batching) | ~28 |
| this engine, batched, fp32 tiled GEMM (QWEN4_NO_COOPMAT=1) | ~250 |
| this engine, batched, cooperative matrices (WMMA), weights via shared memory (QWEN4_NO_DIRECT=1) | ~390-415 |
| this engine, batched, WMMA, MoE weights decoded straight into the matrices (default) | ~415-440 |

(3.7K / 4K-token prompts, the last two rows measured back to back.)

Prefill runs the same layer code with batched kernels, in chunks of up to 1024
tokens: per weight format a GEMM that decodes the weights into shared memory as
f16 and multiplies on the matrix units (16x16x16 f16 -> f32, VK_KHR_cooperative_matrix),
MoE tokens grouped by expert, and attention / recurrence kernels that loop over
the chunk's tokens. GPUs without cooperative matrices use an fp32 tiled GEMM.
The MoE matmuls of the IQ3_S / IQ3_XXS experts skip the shared-memory step:
on this GPU a cooperative matrix's elements sit in the invocations exactly like
the RDNA3 WMMA registers (checked at startup), so each invocation decodes the
weights of its own row straight into the matrix (`shaders/matmul_direct.glsl`;
IQ3_S gate+up 11.0 -> 7.8 ms per layer and chunk).
The f16 inputs shift prompt log-probs slightly (top candidates ~0.1-0.5 vs
feeding tokens one by one; greedy continuations match in the tests).

### HIP?

HIP kernels were tried (`experiments/hip/`, with numbers): decode would not gain
(it is bandwidth bound and HIP reads memory no faster than Vulkan, with costlier
launches); the prefill MoE matmuls were ~1.7x faster in HIP, and the reason
(decoding into the WMMA registers) is what `matmul_direct.glsl` now does in
Vulkan. Running HIP kernels inside this engine is not possible on this machine:
memory shared between Vulkan and HIP is counted twice against the 16 GB GPU
budget, and the weights alone take 13.3 GB.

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
  tools/       chat, server, run_tokens (--prefill/--profile/--dump), bench_matvec, bench_matmul, bench_bandwidth
  cmake/       embed.cmake (web UI -> byte array)
scripts/     start-server.ps1 (runs the most recently built server.exe)
experiments/ hip/: the HIP experiments (not built; see experiments/hip/README.md)
xmake.lua, CMakeLists.txt   the two (equivalent) builds
```

## Build

Needs Visual Studio 2022 and the Vulkan SDK (headers, loader, glslc; found through
`VULKAN_SDK`), plus either xmake or CMake. Both builds are equivalent.

```
# xmake (outputs in build-xmake/: executables in build-xmake/windows/x64/release/)
xmake f -m release
xmake

# CMake (outputs in build/: executables in build/engine/Release/)
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

What a build does:

1. Compiles every `engine/shaders/*.comp` with glslc into `<builddir>/shaders/*.spv`;
   each `matvec_<type>.comp` (one per weight format) also into 8 variants through
   defines (MoE expert ids, fused gate+up, batched matmul, cooperative-matrix matmul),
   IQ3_S / IQ3_XXS into 2 more (MoE matmuls decoding into the matrices): ~145 SPIR-V
   files. The engine loads them at run time from the directory compiled in as
   `QWEN4_SHADER_DIR` (an environment variable of that name overrides it).
2. Builds the static library `qwen4core` (`engine/src/**`).
3. Embeds `engine/web/index.html` as a byte array (`<builddir>/generated/web_ui_data.h`)
   into `server.exe`.
4. Links the tools (`server`, `chat`, `run_tokens`, ...) and tests against `qwen4core`.

`engine/src/model/iq_tables.h` and `engine/src/host/unicode_tables.h` are generated
once by `engine/tools/gen_*.py` and checked in.

## Use

```
# terminal chat (/reset, /effort low|high|xhigh|off, /quit)
build\engine\Release\chat.exe MODEL-00001-of-00002.gguf NGRAM.gguf --effort low

# web UI + OpenAI-compatible API on http://127.0.0.1:8090
powershell -File scripts\start-server.ps1

# server options: --port 8090 --host 127.0.0.1 --ctx 32768
#   --mtp N   MTP drafts per verify pass (default 1; 0 = off, the MTP layer is not loaded)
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
  (WMMA path: f16 tolerance; QWEN4_NO_COOPMAT=1 tests the fp32 path, QWEN4_NO_DIRECT=1 the MoE
  matmuls through shared memory). `bench_matmul` times them on the model's shapes.
- `test_qsa_select`: the indexer's top-k block selection vs a CPU reference.
- `run_tokens --prefill`: last-token logits / greedy continuation vs feeding the prompt one token at a time.
- `run_tokens --mtp N`: greedy speculative decoding, same tokens as plain decoding; prints tok/s and the
  draft acceptance rate.
- `reference/compare_engine.py`: engine checkpoints vs the float32 reference (~5e-4 relative).
- `test_tokenizer`: 22 multilingual / special-token cases vs llama.cpp's tokenizer.
- `engine/tests/test_server.py`: streaming + context reuse through the HTTP API.

## Limits (for now)

- Context: 32768 tokens by default (--ctx); beyond 2048 tokens QSA attends to
  the 512 top-scoring 4-token blocks chosen by the lightning indexer.
- Text only; no tool calls.
