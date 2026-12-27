# Kasumi Shinkei · SpikingBrain 2.0 on GGML

This example implements one hybrid decoder block for the SpikingBrain 2.0
5B text configuration. It includes both attention paths, their projections
and merge, both residuals and the gated MLP. It decodes one FP32 token at a
time for one sequence on GGML CPU. The default llama.cpp build is unchanged.
There is no checkpoint loader, GGUF conversion or text generation yet.

## Build and test on Linux

From this directory, with CMake, a C++17 compiler, Python 3 and NumPy:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CPU=ON -DGGML_BACKEND_DL=OFF
cmake --build build --target shinkei-check shinkei-fixture -j 4
(cd build && ctest --output-on-failure)
python3 check-hybrid.py build/shinkei-fixture --extended
```

The Python test is registered with CTest when NumPy is available during
configuration on a native Unix host. The fixture allocates full-size FP32
matrices, so allow at least 1 GiB of free RAM. The C++ tests were built
directly with GCC 14.2 against this checkout. CMake and Android remain untested.

## Hybrid block

`hybrid.cpp` follows BICLab's [hybrid attention](https://github.com/BICLab/SpikingBrain2.0/blob/02561132682c2a66925bb0df9f6a1d3f9e816723/spb2/sse_swa.py#L1087-L1222)
and [decoder block](https://github.com/BICLab/SpikingBrain2.0/blob/02561132682c2a66925bb0df9f6a1d3f9e816723/spb2/modeling_sse_swa_moba.py#L139-L196).
The target configuration has 26 hybrid blocks, 9 MoBA blocks and one global
attention block. Only the hybrid type is implemented here.

1. Use a persistent tensor context for weights, input, recurrent state and
   `new_cache`. Pass a resolver for layer-relative tensor names to
   `build_hybrid`. Shapes are in GGML order. See `check-hybrid.cpp` for the
   allocation sequence and example resolver.
2. Expand both `output` and `updated` in the same graph. K/V writes precede
   local attention. The recurrent write is a separate graph root.
3. Before each new sequence, zero the recurrent state and call `reset_cache`
   on the backend-allocated window tensors. Call `prepare_token` with
   consecutive absolute positions starting at zero before each compute.
   A failed execution may have changed state. Reset before restarting.
4. The 128-slot ring stores already rotated keys and plain values. Absolute
   positions determine split-half RoPE phases with base 5,000,000. Only the
   write index wraps. Each of 8 K/V heads serves 4 adjacent query heads.
   The current token is included. Persistent FP32 K/V costs 1 MiB per hybrid
   layer, in addition to the 10 MiB recurrent state.

### Numerical coverage

`check-hybrid.py` compares GGML to FP64 NumPy using a chronological history
and independent attention, projection and MLP calculations. For recurrence
it reuses the FP64 equations in `check.py`. Synthetic projections have three
taps per row to keep the reference cheap. GGML runs dense matrix operations.
The check compares local attention, the normalized merge and final hidden
state. It uses absolute and relative tolerances of 5e-5, with a tighter
2e-6 check on uniform attention at the two wrap boundaries.

| Direct GCC build, x86-64 | Steps including reset | Maximum absolute error |
|---|---:|---:|
| Window, native CPU | 260 | 7.302e-6 |
| Full hybrid block, native CPU, extended | 131 | 6.056e-6 |
| Window, OpenMP | 260 | 7.421e-6 |
| Full hybrid block, OpenMP, short | 6 | 9.663e-7 |

Both thread counts (1 and 4) passed. The last step repeats the first input
after clearing both caches. The extended check includes 130 consecutive
steps followed by that reset. These checks do not establish parity with
trained weights, very long contexts, reduced precision or a phone.

## Recurrence in isolation

The test builds the graph once per thread count and runs 32 synthetic tokens
with a reset at token 17. It compares all 4,096 output values and all 2,621,440
state elements per token to the standalone C++ implementation. It also checks
the selected bank IDs, bitwise preservation of inactive banks and in-place
writeback. The tolerance is 2e-6 absolute plus 2e-5 relative. Inputs include
zero vectors, small vectors, identity updates, extreme logits and changing routes.

On Linux x86-64, GCC 14.2 direct builds with and without OpenMP passed at
1 and 4 threads. The CMake entry point and Android build remain unverified.
The small graph used about 12.2 MiB of GGML scratch in these tests, separate
from the 10 MiB of persistent state per layer. This is not a full-model peak.

### Graph contract

- Allocate the seven inputs in persistent storage. Clear the state once per
  independent sequence. Input shapes and address order are in `sse-ggml.h`.
- Call `shinkei::build_step` and expand **both** `output` and `updated`.
  Only the latter writes recurrent state. See `check-ggml.cpp` for usage with
  deferred allocation. Preserve `banks` as a graph output if inspecting it.
- Softmax and top-two selection happen inside the graph. The shared and two
  active banks form three sequences for `ggml_gated_delta_net_ext`. The output
  is summed and `ggml_set_rows` writes only these three banks.
- State stays in GGML layout (K contiguous). The scalar reference uses V
  contiguous. Transpose each head only when comparing or exchanging state.
- Weight Q/K before normalization. RMS normalization with epsilon divided by
  head width, followed by scaling by the inverse square root of that width,
  reproduces the BICLab denominator even for weakly routed heads.
- GGML argsort may break equal probabilities differently from PyTorch or the
  scalar reference. The cross-implementation route checks use distinct top
  scores. Exact ties remain backend-dependent.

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
(epsilon 1e-6). Sum the three outputs before SSE normalization. In the scalar reference, equal routing
scores prefer lower bank indices. PyTorch topk can order ties differently.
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
The table assumes a future 16-bit KV implementation. The current FP32 hybrid
test uses twice the window KV bytes. Next, check tensor names and outputs
against a real checkpoint before quantizing the block.
