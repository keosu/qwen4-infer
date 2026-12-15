# Reference implementation (Python + NumPy)

Slow, readable Qwen4-35B-A3B forward pass used as the numerical ground truth for
the Vulkan engine. Mirrors llama.cpp `src/models/qwen4exp.cpp` (tag b13171).

| file | purpose |
|---|---|
| `gguf_io.py` | GGUF access + dequantization (gguf-py), float16 cache for dense weights |
| `model.py` | the model: hyper-connections, PLE n-gram, Gated DeltaNet, QSA, MoE |
| `golden_llamacpp.py` | collects token ids / greedy tokens / top-10 logprobs from llama-server |
| `check_reference.py` | compares next-token logprobs with the golden file |
| `compare_dump.py` | layer-by-layer comparison with a `llama-eval-callback` dump |

Validation (prompt "The capital of France is", 8 layers checked in detail):
every checkpoint tracks llama.cpp CPU within ~1-3%; the residual gap comes from
llama.cpp quantizing activations to Q8 before quantized dot products
(reproduced exactly by simulating Q8_0 activations), so the float32 reference is
the more precise of the two. Next-token: same greedy token, 9-10/10 top-10
overlap, |d logprob| <= 0.45.

Golden data needs llama.cpp running CPU-only with the GPU disabled
(`--device none -ngl 0`); `llama-eval-callback` built CPU-only from source
needs the n-gram table next to the model as `...-00002-of-00002.gguf`.
