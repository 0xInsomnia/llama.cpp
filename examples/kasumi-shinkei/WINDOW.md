# Attention cache in Shinkei Lab 0.24

On the Linux host, the full Think 5B decoder took **10.32% less total time**
across six short prompts repeated four times. It saved most consistently
on time to first token. The follow-up with 155 tokens already in memory
showed little change. These measurements do not predict Galaxy S24 latency.

## What changed

The GGUF, quantization, recurrence, routing and FFN math stay the same.
These runs compare attention implementations. They do not compare a
spiking network with dense INT8.

| Mode | Value storage | Work per step |
| --- | --- | --- |
| A · 0.23 reference | One contiguous row per token | Transpose the full value cache, then multiply over all positions |
| B · direct | Time contiguous within each channel | Write the current slot directly, keep both full multiplications |
| C · Lab 0.24 | Same as B | Skip key scores past the last filled slot and stop the weighted value sum at the next 128-slot boundary |

At context 512 the 26 local rings and ten full windows have
`26 × 128 + 10 × 512 = 8,448` slots in total. A materializes 33 MiB of
transposed values per token across all layers. B and C write 144 KiB of
new values directly in their final layout. These are logical sizes.
Cache lines, weight reads and other operations also contribute to memory
traffic. The FP32 graph scratch allocation reported by the host fell from
4,558,848 to 1,259,008 bytes. Persistent storage stayed at 341,880,000
bytes. The model still maps 3,704,732,672 bytes.

C keeps the complete softmax row and padding mask. It fills the skipped
scores with zero before applying the existing negative-infinity mask.
Values use the same GGML FP32 dot product and whole 128-element groups to
keep the reduction order. Capacities that are not multiples of 128 retain
the full value dot product. Once a local window fills, every slot is live.
The shared position is absolute and the write slot wraps independently.

The Android standard and compact constructors use C. The reference JNI
entry is reserved for the paired comparison. CLI tools and older studies
retain the original default to keep their baselines comparable.

## Measurements

Linux x86-64, AMD EPYC 9V74, five threads, 512 slots, original GGUF, FP32
state, greedy Think generation. Each method uses a separate engine sharing
the same read-only weights. Engines take turns. A four-token warm-up,
model open and construction are excluded. The initial interval covers
the reset or prefix reuse, prompt and T1. Decode runs from T1 to the last
callback and includes copying preceding logits for verification. Total
equals their sum. Each percentage compares sums of seconds within a row.
A win means a strictly shorter time. The Android decision rule below is
more conservative.

| Workload | Paired runs | A seconds | B seconds | C seconds | C vs A | C wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Six short prompts, through T1 | 24 | 51.062 | 45.840 | 44.804 | −12.26% | 22 |
| Same prompts, T2–T24 | 24 | 58.476 | 54.149 | 53.434 | −8.62% | 17 |
| Same prompts, total | 24 | 109.538 | 99.988 | 98.238 | −10.32% | 21 |
| Workshop problem, total through T80 | 4 | 50.143 | 44.644 | 43.811 | −12.63% | 4 |
| Continuation, total through T8 | 4 | 3.222 | 3.460 | 3.162 | −1.86% | 3 |
| All samples, total | 32 | 162.903 | 148.092 | 145.212 | −10.86% | 28 |

The short prompts use the six permutations of ABC once per sweep. Each
second sweep reverses every triple, including the longer case and reuse.
The four short-prompt totals for C changed by −13.11%, −4.41%, −7.73%
and −17.61%. In sweep three, T2–T24 alone took 0.91% longer. The median
paired total change over all 24 trials was −12.00%. These are repeated
measurements on a shared host with changing load, including SDK transfers
during some runs. They cover six distinct short prompts.

The process counter tracks all major faults during each run. Restricting
the comparison to the 11 short triples with zero major faults for all
methods, C saved 9.12% and B saved 10.53% relative to A. This subset is
unbalanced. Most of the observed gain appears to come from avoiding the
transpose. The incremental benefit of C over B needs more measurements.
The 60 ms saved across all four continuations is too small to draw a
reliable conclusion about resumed chats.

## Correctness and records

The harness fails on differing token IDs, processed prefixes, prefill
counts, any bit difference in the 151,936 logits at any emitted position,
or a mismatch in the recurrent banks or full KV cache after a run. It
compares values in logical order across the two layouts. Each sweep
checks 232 generated positions per method, excluding warm-up. The
76-token workshop prompt and 80 outputs cross the 128-slot local ring.
The follow-up appends two IDs to the 155 processed positions and requests
eight new tokens. The repeat harness asserts the actual reused length.

- [Early timing rows](mobile/tests/window-early.csv) contain the two
  completed initial sweeps, transcribed from the timing log after a
  workspace restart. Both runtime equality checks passed. Their raw IDs
  were not retained. Unfinished runs are excluded.
- [Forward repeat](mobile/tests/window-live.csv) and [reverse repeat](mobile/tests/window-reverse.csv)
  include all generated IDs. The validator checks them across both orders.
- [Synthetic test](check-window.cpp) checks the output, updated key and
  value, reset boundaries and wraparound with one and five threads. The
  690 cases cover capacities 128, 137, 512, 1024 and 1536. Larger windows
  have zero-filled gaps between edge cases. The tests passed on x86-64
  and in a static ARM64 QEMU diagnostic build. No emulation times are used.
- [Android flow test on the JVM](mobile/tests/CheckWindow.java) covers
  cancellation, report rules, checkpointing and the four JNI runs. See
  the [host commands](README.md#host-jvm-tests) for the application tests.

## Reproduce

From this example directory run `python3 mobile/tests/summarize-window.py`
for the recorded totals. To repeat on a Linux host use the pinned GGUF
and vocabulary described in the README. Set JAVA_HOME to a JDK and BUILD
to a separate build directory. Use Bash. Prepare `gate.ids` and
`pruning.ids` with the Java commands in [GATE.md](GATE.md#reproduction-on-a-linux-host)
through the line appending the workshop problem. The calibration and FFN
experiments are unnecessary.

```bash
set -eu
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF
cmake --build "$BUILD" --target shinkei-window -j 5
"$BUILD/shinkei-window"
{ head -5 "$BUILD/gate.ids"; sed -n '2,3p' "$BUILD/pruning.ids"; tail -1 "$BUILD/gate.ids"; } > "$BUILD/window.ids"
c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
    -I../../ggml/include -I../../ggml/src mobile/tests/check-window-live.cpp \
    "$BUILD/libshinkei-ggml.a" "$BUILD/ggml/src/libggml.a" "$BUILD/ggml/src/libggml-cpu.a" \
    "$BUILD/ggml/src/libggml-base.a" -ldl -lpthread -o "$BUILD/check-window-live"
"$BUILD/check-window-live" think.gguf < "$BUILD/window.ids" > "$BUILD/forward.csv"
"$BUILD/check-window-live" think.gguf --reverse < "$BUILD/window.ids" > "$BUILD/reverse.csv"
python3 mobile/tests/summarize-window.py "$BUILD/forward.csv" "$BUILD/reverse.csv"
```

## Galaxy S24 comparison

The single APK contains A and C. Select **Benchmark** → **Cache attenzione ·
0.23 / 0.24** → **Avvia**. The isolated service opens one engine at a time
and runs A1, C1, C2, A2 with the same document, prompt, CPU settings and
warm-up. Each run produces 16 tokens. The report excludes opening and
warm-up, compares token IDs, and lists major faults during T2–T16. It
checks thermal readings at the start and end. The service uses a fixed
prompt and leaves conversation text unchanged.

It reports a winner only for matching sequences, stable thermal readings
below level 2, known zero major faults during decode, and at least 10%
less total and decode time in each pair with no increase in time spent
in gaps of 450 ms or more. Mobile performance and energy use remain open.

## Build verification

The signed arm64 Lab 0.24 APK (version code 27) is 7,726,042 bytes.
SHA-256 is
`0eee0673ded4b8a20dcc88c0d6bd6339ffc9a09827567422578606e82a83a31a`.
The signing certificate, model digest, tokenizer and adapter matched the
0.23 package. All 24 Java native methods had matching exports. APK signature
verification and the 16 KiB alignment check passed.

After workspace recovery, rebuilding against the same source directory
name reproduced the DEX exactly. The stripped ARM64 library matched
outside the 20-byte GNU build ID. The SHA-256 of its executable
`.text` section was
`8fd983d97ca84d51c604a5e7f13c31e109c8b6168a66b1d416038282d809d42a`.
This compares compiled code and leaves installation and runtime behavior
on physical hardware unverified.
