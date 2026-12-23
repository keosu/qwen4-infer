# AGENTS.md

Guidance for coding agents (Claude Code, Codex, Cursor, ...) working in this
repository. README.md has the user-facing overview; this file has what you need
to change the code safely.

## What this is

A from-scratch inference engine for **one model on one machine**:
Qwen4-35B-A3B (GSQ-RCO IQ3_S GGUF) on an AMD Radeon 890M iGPU (gfx1150, 16 CUs,
RDNA 3.5, wave64, 32 KB shared memory per workgroup, VK_KHR_cooperative_matrix
16x16x16 f16), Ryzen AI 300, LPDDR5X unified memory, Windows 11, 16 GB VGM.
C++20 + Vulkan compute shaders (GLSL), plus a Python/NumPy reference.

The owner deliberately keeps optimizing this engine rather than switching to
llama.cpp / Ollama / Strata: propose improvements *to this engine*.
Code must stay clear and easy to modify; comments explain *why*.

Model files (not in the repo):

```
D:\models\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
D:\models\Qwen4-35B-A3B-GSQ-RCO-GGUF\ngram\Qwen4-35B-A3B-ngram-BF16.gguf      (PLE n-gram table)
```

## Layout

```
engine/src/vk/       Vulkan layer: context (features, coopmat), buffers, pipelines, Recorder
engine/src/gguf/     GGUF reader (chunked reads; no whole-file mapping)
engine/src/model/    config, weights (repack + arenas), quant.{h,cpp} (Matvec: matvec / matmul /
                     grouped MoE / small-batch), qwen4.{h,cpp} (the decoder: passes, state, MTP)
engine/src/host/     tokenizer, sampler, chat session (CLI), conversation (server, prefix reuse),
                     speculative (MTP drafting), json, row_reader (overlapped file reads)
engine/shaders/      matvec_<type>.comp (one per weight format: dot32 + dequant32) compiled into
                     variants by CMake defines (_id, _gu, _mm*, _mmc* = coopmat, _mmd* = MoE
                     matmul decoding into the coopmats: IQ3_S/IQ3_XXS, dequant16); op kernels
engine/web/          index.html: the chat UI, embedded into server.exe (cmake/embed.cmake)
engine/tests/        test_matvec, test_matmul, test_qsa_select, test_tokenizer, test_server.py
engine/tools/        server, chat, run_tokens, inspect_model, bench_matvec, bench_matmul, bench_bandwidth
reference/           Python reference model + golden-data generators / comparison scripts
scripts/             start-server.ps1
experiments/hip/     HIP experiments, not built (why the engine stays on Vulkan: README.md there)
```

## Build

Visual Studio 2022, Vulkan SDK (`VULKAN_SDK` is set machine-wide), xmake or CMake.
Two equivalent builds; keep them in sync when adding files, shader variants or targets
(`xmake.lua` / `engine/CMakeLists.txt`).

```
xmake f -m release && xmake          # -> build-xmake/windows/x64/release/*.exe, build-xmake/shaders/
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 && cmake --build build --config Release
                                     # -> build/engine/Release/*.exe, build/shaders/
```

- xmake picks MSVC (`windows` platform) also from Git Bash (set in xmake.lua).
- Shaders compile to `<builddir>/shaders/*.spv` (loaded at run time from `QWEN4_SHADER_DIR`);
  `web/index.html` is embedded through `<builddir>/generated/web_ui_data.h`.
- `scripts/start-server.ps1` runs whichever `server.exe` was built last.
- **Stop the server before building or running anything that loads the model**
  (`taskkill //IM server.exe //F`): it locks `server.exe`, and every process that
  loads the model takes ~14 GB of GPU memory — two at once do not fit.

## Run

```
# (binaries: build-xmake/windows/x64/release/ with xmake, build/engine/Release/ with CMake)
M=D:/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
N=D:/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
build/engine/Release/run_tokens.exe $M $N --tokens 760,6511,314,9338,369 --gen 16 [--prefill] [--mtp 1] [--profile]
build/engine/Release/run_tokens.exe $M $N --text-file prompt.txt [--max-tokens N] --prefill --profile
build/engine/Release/chat.exe $M $N --effort low
powershell -File scripts/start-server.ps1     # http://127.0.0.1:8090, log: %TEMP%\qwen4-infer-server.log
```

Server options: `--port --host --ctx 32768 --mtp 1` (0 = no MTP, its weights are not loaded).
Loading takes ~15-30 s plus ~2.5 s recording all passes; wait for "listening".
Leave the user's server running when you are done (restart it with the script).

## Validate every change

Run what your change touches; all of these must pass / match:

| change | check |
|---|---|
| any kernel / quant / Matvec | `test_matvec.exe $M reference/golden/matvec` and `test_matmul.exe $M reference/golden/matvec` (also with `QWEN4_NO_COOPMAT=1`, and `QWEN4_NO_DIRECT=1` for MoE matmul changes); speed: `bench_matvec`, `bench_matmul` |
| QSA selection | `test_qsa_select.exe` |
| decoder (qwen4.cpp, op shaders) | decode regression below; prefill vs step; `--mtp 1` greedy output identical |
| tokenizer | `test_tokenizer.exe $M reference/golden/tokenizer_cases.txt` |
| server / conversation | `python engine/tests/test_server.py --port 8090` (stream + context reuse) |

- Decode regression: `run_tokens --tokens 760,6511,314,9338,369 --gen 16` must print
  `generated: 11751 13 561 6511 314 9564 369 19241 13 561 6511 314 14898 369 21047 13`
  (same with `--prefill`, and with `--mtp 0..3`).
- Prefill vs step: compare the top-5 log-probs at the last prompt token with and without
  `--prefill` (e.g. a 600-token `--text-file`): within ~0.1-0.5 (prefill uses f16 WMMA).
- Golden data is git-ignored: `python reference/gen_matvec_tests.py` (gguf-py) and
  `python reference/gen_tokenizer_tests.py llama-tokenize.exe $M` regenerate it.
- Ground truth for model math: CPU-only llama.cpp (`--device none -ngl 0`) and
  `reference/` (see reference/README.md). Never load the model on the GPU with
  llama.cpp: it caused driver BSODs (0x4E / 0xA) on this machine.

## Performance baselines (detect regressions)

| | value |
|---|---|
| decode, short context, GPU time / token | ~31.5-32.5 ms (~29-30 tok/s end to end) |
| decode at 7.5K context | ~42 ms / token (~24 tok/s); QSA attention ~6 ms of it |
| MTP speculative (server default, 1 draft) | ~33 tok/s mixed, ~35 code / reasoning |
| prefill (WMMA, chunks of 1024) | ~415-440 tok/s on a 3.7K-4K prompt (`QWEN4_NO_DIRECT=1`: ~390-415) |
| MoE matmul, IQ3_S, 1024 tokens (`bench_matmul`) | gate+up 7.8 ms, down 5.1 ms per layer |
| device-local memory used (32K ctx, MTP on) | ~13.9 / 15.2 GiB budget |

`--profile` prints per-stage GPU time and weight bandwidth (decode / last prefill chunk).
Decode is memory-bandwidth bound (~2.4 GB of weights per token, ~90-100 GB/s
achievable); prefill matmuls are compute bound.

## Design notes / invariants

- `Model` records every pass once at startup (`PassSpec`: T tokens, gemm vs
  small-batch matvec, trunk vs MTP layer, logits none/last/all, chain) and replays it;
  per-token inputs (embeddings, PLE n-gram rows, position in `params[0]`) are written
  by the CPU before each submit. Kernels take token t from workgroup y.
- Weights are repacked 4-byte aligned (`repack.cpp`); each format defines `dot32`
  (matvec) and `dequant32` (matmul, small-batch). Adding a format = one
  `matvec_<type>.comp` + repack + `shader_for`.
- KV / indexer caches live in the host heap; dense weights first in device memory,
  routed experts last (they may spill to the host heap).
- Speculative decoding: `verify(T<=4)` snapshots the GDN recurrent state per token;
  `keep(k)` restores it. The MTP layer (blk.40) reads the trunk's last hidden state from a
  ring by position; its KV cache is caught up in prefill / step / draft.
- `Conversation` reuses the model state when the new prompt extends the previous one;
  generated assistant turns are re-rendered from their exact tokens (`generated_`),
  cancelled turns by prefix (`cancelled_`).
- Hardware limits that shaped kernels: 32 KB shared memory, wave64 pipelines
  (`subgroup_size` 64), coopmat only 16x16x16 with f16 A/B.
- With subgroup size 32 the driver lays out coopmat elements like the RDNA3 WMMA
  registers (B: lane l = column l%16, rows 0..15; C: column l%16, rows 2i + l/16;
  lanes 16-31 repeat A/B). `matmul_direct.glsl` writes decoded weights straight into
  B elements; `Matvec::init` checks the layout once (`coop_layout.comp`) and falls
  back to `matmul_coop.glsl` if it ever differs.

## Gotchas

- Files have mixed line endings (CRLF and LF): keep each file's existing EOL
  (`git ls-files --eol <file>`); don't convert whole files.
- In this environment, shell heredocs/scripts passed through the agent's Bash tool turn
  `\\n` into real newlines inside C++/JS string literals: write patch scripts with the
  file-editing tool, and check `printf("...\n")` strings after shell-based edits.
- Web UI checks: headless Edge does not repaint scrollbars / OOPIFs reliably; use a
  normal Edge window placed off-screen (`--window-position=-3000,0
  --disable-features=CalculateNativeWinOcclusion --disable-renderer-backgrounding
  --disable-backgrounding-occluded-windows`) driven over CDP. Only stop Edge processes
  started with your own `--user-data-dir`.
- MSVC limits string literals: embedded assets go through `cmake/embed.cmake` byte arrays.

## Conventions

- Talk to the user in **Chinese**; code, comments, commit messages in English.
- Commit only when asked. Identity: `git -c user.name="Yi Jianlong"
  -c user.email="jianlong.yi@outlook.com" commit ...`; subject states the change and,
  for performance work, the measured result; body lists what changed; end with the
  agent's Co-Authored-By trailer. Never push unless asked.
- Keep README.md's performance tables, usage and validation sections current.
- Report measured numbers (and how they were measured); say when something was not verified.

## Ideas not done yet

- HIP was evaluated (`experiments/hip/README.md`): no decode gain (same memory
  bandwidth, costlier launches); prefill MoE ~1.7x, now mostly recovered in Vulkan by
  `matmul_direct.glsl`. Vulkan+HIP in one process fails here: memory shared with HIP
  is counted twice against the GPU budget. Don't retry unless a driver changes that.
- `matmul_direct.glsl` for more formats (IQ2_XXS/IQ2_XS fit in shared memory; IQ2_S,
  IQ1_M codebooks are too big as f16) and for the dense prefill matmuls; its down
  projection re-reads the activations once per 128-row tile (HIP's version: 3.9 vs 5.1 ms).
- Long-context attention: split QSA attention over many workgroups (flash-decoding);
  decode currently runs 2 workgroups per layer (~6 ms/token at >2K context).
- MTP: the draft's LM head is ~4.3 ms of a ~7.5 ms draft; verify reads a second token's
  experts separately (dedup shared experts); the chat CLI does not use MTP yet.
- Prefill: op fusion (hc norm/pre/post), overlap CPU input preparation with the GPU.
- Save / restore conversation state (KV + recurrent) across sessions.
