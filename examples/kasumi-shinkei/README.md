# Kasumi Shinkei · SpikingBrain 2.0 CPU reference

This standalone experiment implements one token of routed gated delta recurrence
for the 5B text configuration. It is separate from the llama.cpp build. It
does not load a model, generate text, or add GGUF support.

## Reproduce the numerical check on Linux

Run from this directory with a C++17 compiler, Python 3 and NumPy.

```sh
python3 check.py
c++ -std=c++17 -O3 sse.cpp bench.cpp -o /tmp/shinkei-bench
/tmp/shinkei-bench
```

The check compares 16 synthetic steps of the FP32 kernel against FP64 NumPy
matrix operations, including changing routes, repeated visits, zero inputs,
tiny vectors, identity updates and extreme logits. Inactive states must remain
unchanged. This is a math check only. Comparison against real BICLab tensors
and the original BF16/Triton implementation remains open.

## Run the isolated benchmark on Android arm64

For a Linux x86-64 host with Android NDK, ANDROID_NDK_HOME set and an authorized
ADB device, run the following from this directory. The binary needs about
260 MiB for recurrent state. Android execution has not yet been verified.

```sh
CXX="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++"
"$CXX" -std=c++17 -O3 -static-libstdc++ sse.cpp bench.cpp -o /tmp/shinkei-arm64
adb push /tmp/shinkei-arm64 /data/local/tmp/shinkei-arm64
adb shell 'chmod 700 /data/local/tmp/shinkei-arm64 && /data/local/tmp/shinkei-arm64'
```

The benchmark times 26 independent layer states on one thread with synthetic
inputs, two warm-ups and 20 measured passes. The median excludes projections,
window attention, MoBA, feed-forward layers, sampling and model weight reads.
Do not convert it to model tokens per second.

## Scope and memory

The input boundary is after SiLU and gate preparation, before routing.
For each token the shared bank and two of four sparse banks are updated.
Apply the selected softmax probabilities to Q and K before L2 normalization
(epsilon 1e-6). Sum the three outputs before SSE normalization. Equal routing
scores prefer lower bank indices here. PyTorch topk can order ties differently.
See [BICLab routing and decode](https://github.com/BICLab/SpikingBrain2.0/blob/02561132682c2a66925bb0df9f6a1d3f9e816723/spb2/sse_swa.py#L861-L954)
and [the recurrent kernel](https://github.com/BICLab/SpikingBrain2.0/blob/02561132682c2a66925bb0df9f6a1d3f9e816723/flash-linear-attention_dev/fla/ops/gated_delta_rule/fused_recurrent.py).

For [rsft_config.json](https://github.com/BICLab/SpikingBrain2.0/blob/02561132682c2a66925bb0df9f6a1d3f9e816723/spb2/configs/rsft_config.json),
one sequence uses 26 × 5 × 32 × 128 × 128 FP32 elements = 260 MiB.
Assuming 16-bit KV, 8 KV heads of width 128, 10 layers retaining all tokens and
26 retaining 128 tokens each, KV storage is 4096 × (10T + 26 min(T,128)) bytes.

| Tokens | Recurrent | KV | Combined |
|---:|---:|---:|---:|
| 2048 | 260 MiB | 93 MiB | 353 MiB |
| 4096 | 260 MiB | 173 MiB | 433 MiB |
| 8192 | 260 MiB | 333 MiB | 593 MiB |

These figures exclude weights, allocator overhead, scratch buffers and OS use.
A next integration test should compare the routed update with ggml_gated_delta_net_ext,
including state layout and inactive-bank preservation, before adding the model loader.
