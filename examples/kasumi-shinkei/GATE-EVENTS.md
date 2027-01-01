# Shinkei Lab 0.29 · Q4_K and conditional FFN rows

## What changed

**A** remains the default. It uses the original weights. The static Android
arm64 build with dot product now uses a [local Q4_K dot product](q4-arm.c)
across profiles. The 256-value block keeps the scale multiplications in
integer vectors. The release build uses two horizontal ADDV instructions
per block where the GGML routine had nine. Both use 16 SDOT instructions
and preserve the order of the two FP32 accumulations. Instruction counts
alone cannot predict a speedup.

**F** converts 99 Q6_K matrices to Q4_K, including all 36 down projections
and the output head. It retains all rows. **G** uses that exact cache and
the same dense prompt processing as F. From T2 on, at every layer, each
channel fires if its absolute SiLU gate value reaches the
[layer threshold](gate-cutoffs.inc). For a silent channel, G writes zero
and skips the complete 2,560-input Q4_K up dot product. The FFN down
projection and all recurrent and KV updates still run. A worker claims
64 rows at a time. This is a lossy conditional computation rule, separate
from the [integrated INT8 durations](PULSES.md) of D and E. There is no
spiking-neuron training or time-step loop.

The threshold for each layer is fitted on 16 generated positions of a
counting prompt with original weights. Sort the gate magnitudes and
accumulate the squared SwiGLU products in that order. Use the first
magnitude at 0.045 squared times the total energy. Equality fires.
The 4.5% relative L2 budget describes those calibration products only.
New prompts and the changed Q4 weights can produce different errors.

The shared [private cache](q4-cache.h) uses 929,525,760 bytes plus a
32-byte SHA-256 trailer. The app streams conversion in tiles, checks the
digest on reopening, and uses an atomic move to publish the complete file.
The GGUF is read-only. In the [logical matrix inventory](BANDWIDTH.md),
F avoids 406.30 MiB per token compared with A. G skipped another 81.61 MiB
per generated step on the six inputs below. The combined 487.91 MiB is
about 15.1% of the original 3,227.42 MiB. These estimates exclude
activation buffers, caching, kernel overhead and physical memory traffic.

## Full 5B replay on x86-64

The [harness](mobile/tests/check-gate-events.cpp) runs the six
[Fast prompts](mobile/tests/CheckPulseInputs.java) on CPU with five threads
and 1,024 slots. It holds the input prefixes fixed. The second sweep
reverses both prompt and method order. Each mode has a warm-up. The
timed interval from T1 to T32 covers 31 generated steps, including the
harness copying logits. Opening the engine, conversion and prompt time
are excluded. All 12 triplets had zero major faults in this interval.
The ARM dot product is absent on this host.

| Comparison | Faster in | Median paired change in decode time | Median change in tokens/s | Median change in time to first token |
|---|---:|---:|---:|---:|
| F vs A | 9/12 | −4.62% | +4.84% | +7.19% |
| G vs A | 8/12 | −5.37% | +5.69% | +3.07% |
| G vs F | 7/12 | −2.51% | +2.60% | −1.50% |

G vs F measures the incremental effect of the threshold schedule. The
median time change was −4.71% forward and +0.33% in reverse. This is
weak evidence of a benefit. The gate skipped 16.97% of FFN up rows.
[Raw timings and scores](mobile/tests/gate-events.csv) count both sweeps.
The 192 distinct positions below include T1 and are counted once.

| Profile | Same top choice as A | Same as F | Reference NLL in nats | KL from A in nats |
|---|---:|---:|---:|---:|
| A | 192/192 | 178/192 | 1.79844 | 0 |
| F | 178/192 | 192/192 | 1.84074 | 0.03995 |
| G | 173/192 | 181/192 | 1.83931 | 0.06286 |

On the separate [six free Fast questions](mobile/Ability.java) with
no extra instructions, all three scored 3/6. All passed arithmetic,
object retrieval and ordering. All missed the logic question, hit the
24-token test cap on the cutting problem and failed the requested casing.
The chat cap is still 512. A small scorecard cannot establish equivalent
general quality.

## Historical comparison in the 0.29 Android app

For the current F / G comparison see [0.30 replay](GATE-REPLAY.md).

**Benchmark → A / F / G · 36 livelli** compares one fixed Italian text
with 16 positions per run in A F G G F A order. It loads only one engine
at a time in the private probe process. The timer excludes conversion,
setup and T1. The [report](mobile/GateTest.java) shows each rate, observed
thermal endpoints, major faults, gate counts, agreement and arithmetic
means of the two rates. It suppresses the summary on thermal drift, missing
readings, major faults or inconsistent repeated IDs. Exiting the activity
cancels the run. Chat settings remain unchanged.

On the test host, a separate replay through this Java/JNI path on the
sea-salt question measured 12.12, 11.76 and 11.38 tokens/s for A, F and G
respectively. G was 6.1% slower than A on this short input. The test
supplies simulated thermal and memory callbacks. Its variation and the
six-prompt results favor leaving A selected. There was no physical S24
timing or Android UI test.

## Verification

- With the real model on the host, six positions matched a dense-then-mask
  control byte for byte in all logits, choices, KV caches and recurrent state.
- The [ARM64 check](mobile/tests/check-q4-arm.cpp) under QEMU covered
  45,696 dot products on 258 original and 99 converted matrices. All matched
  the original routine bit for bit. All 350,208 FFN gate rows matched the
  control with deterministic test inputs, including exact threshold ties.
- A [full-graph smoke test](mobile/tests/check-arm-live.cpp) under QEMU used
  the same model and host-produced Q4 cache for two fixed input positions
  in each profile. The 911,616 logits matched exactly with and without
  the ARM wrapper within each profile. This comparison checks the kernel.
  A, F and G can disagree with each other.
- All seven CTest targets passed. Desktop JNI checks covered cache creation,
  digest rejection, cancellation, prefix reuse, thread changes, profile
  isolation, device-test input validation, memory guards and wide prefill.
  The signed APK retains the 0.28 signing certificate, model digest, tokenizer
  and adapter. All 28 native methods and 16 KiB ZIP alignment were verified.
  Version code 32. APK SHA-256
  `6fe5cd0c7ea4398d029f86b892818be32b9859bebf24d3538dc8d90857f67af0`.

## Reproduction

From this directory use the [host build](README.md#host-jvm-tests) with
native CPU features, the pinned model and the Lab vocabulary. Use a fresh
scratch directory for the cache. To summarize committed rows only, run
`python3 mobile/tests/summarize-events.py`.

```bash
set -eu
work=$(mktemp -d)
hash=$(sha256sum think.gguf | cut -d' ' -f1)
java -cp jni it.kasumi.shinkei.CheckPulseInputs jni/vocab.bin > "$work/fast.ids"
java -cp jni it.kasumi.shinkei.CheckPruningInputs jni/vocab.bin > "$work/fixture.ids"
for name in build-q4 check-gate-events check-gate-replay capture-gate; do
    c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
        -I../../ggml/include -I../../ggml/src "mobile/tests/$name.cpp" \
        jni/libshinkei-ggml.a jni/ggml/src/libggml{,-cpu,-base}.a -ldl -lpthread -o "$work/$name"
done
cache="$work/q4k-v1-$hash.bin"
"$work/build-q4" think.gguf "$cache"
python3 - "$cache" <<'PY'
import hashlib, sys
with open(sys.argv[1], 'rb') as f:
    digest = hashlib.file_digest(f, 'sha256').digest()
with open(sys.argv[1], 'ab') as f:
    f.write(digest)
PY
"$work/check-gate-events" think.gguf "$cache" < "$work/fast.ids" > "$work/rows.csv"
python3 mobile/tests/summarize-events.py "$work/rows.csv"
"$work/check-gate-replay" think.gguf "$cache" < "$work/fast.ids"
"$work/capture-gate" think.gguf "$work/activations" < "$work/fixture.ids"
python3 mobile/tests/calibrate-events.py "$work/activations" > "$work/cutoffs"
cmp gate-cutoffs.inc "$work/cutoffs"
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckGateChat jni/vocab.bin "$hash" < think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckGateTest jni/vocab.bin "$work" "$hash" < think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckLongQ4 jni/vocab.bin "$work" "$hash" < think.gguf
```

With the Android build in `android`, continue in the same shell.

```bash
CXX="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++"
for name in check-q4-arm check-arm-live plain; do
    file="$name"
    flags=(-Wl,--wrap=ggml_vec_dot_q4_K_q8_K)
    if [[ "$name" == plain ]]; then file=check-arm-live; flags=(); fi
    "$CXX" -std=c++17 -O3 -march=armv8.2-a+dotprod -ffunction-sections -fdata-sections \
        -static -Wl,--gc-sections "${flags[@]}" -I../../ggml/include -I../../ggml/src \
        "mobile/tests/$file.cpp" -o "$work/$name" android/libshinkei-ggml.a \
        android/ggml/src/libggml{,-cpu,-base}.a -ldl
done
qemu-aarch64 "$work/check-q4-arm" think.gguf
qemu-aarch64 "$work/check-arm-live" think.gguf "$cache" > "$work/arm.f32"
qemu-aarch64 "$work/plain" think.gguf "$cache" > "$work/base.f32"
cmp "$work/arm.f32" "$work/base.f32"
```
