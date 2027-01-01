# Shinkei Lab 0.27 · CPU prompt blocks

## Why change the prompt

In the S24 lightweight 0.26 attention run, 71 of 72 triplets were usable.
Where D used the full B path throughout, D won 20 of 24 pairs against C
with a median of −39.3% over the four case deltas. The independent B run
also beat C in all four case medians. When D stayed on C it won 16 of 35
pairs, with a median of +6.1% and one case at +38.9%. This is a control.
The same prefix math runs in both cases. The dispatch check returns
immediately after the warm-up when there is no switch. The measurements
cannot isolate scheduling, frequency or allocation effects. Keep the 0.26
threshold and separate these groups in the report. No claim follows about
chat throughput or impulse versus INT8 performance.

## Production behavior

Standard FP32 CPU chat processes the unconsumed prompt in blocks of eight,
four, two, then single positions. It always leaves the last prompt token to
the regular output path. Every block advances recurrent state and attention
one position at a time. All graphs share the model mapping, the KV tensors,
state, position inputs, worker pool and a work buffer sized for the largest
plan. The optional block graphs have separate activation buffers. The app
can still stop between GGML operations. A changed thread count takes effect
before the next block. Changing the mode closes the engine. Conversation
text survives and the next prompt is processed again.

For the ten measured turns, the number of graph executions through the
first output falls from 108 to 64 per pass. These are counts of body graph
calls. They do not measure bytes read from storage or RAM. The individual
output token loop is unchanged. At 512 positions on the host the graph
metadata used 17,436,688 bytes versus 7,032,704 within the existing 24 MiB
arena. Activation buffers went from 1,259,008 to 2,730,496 bytes. Persistent
tensor storage went from 341,880,000 to 341,890,816 bytes. These counts
exclude process overhead and work buffers.

## Full GGUF results

The five-thread x86-64 CPU replay uses the same pinned 5B model, FP32
state and adaptive attention for both variants. Each sweep has one warm-up,
nine measured turns crossing both thresholds and one reset. Ten fixed
workloads run twice in opposite orders. Timing starts inside the harness
before the decode call, after opening and graph construction. It includes
reset and the first projection. Decode timing includes the cost of copying
logits in the harness. Each row generates 16 tokens.

| Paired observations | First token, old → new total | Median paired change | Earlier first token | Median total change through T16 |
|---|---:|---:|---:|---:|
| Forward | 18.714 → 16.293 s | −10.50% | 10/10 | −9.82% |
| Reversed | 17.580 → 16.120 s | −8.18% | 10/10 | −6.55% |
| All | 36.294 → 32.413 s | −9.61% | 20/20 | −6.76% |
| No major faults in either run | 32.607 → 29.112 s | −8.76% | 19/19 | −6.70% |

One forward pair had a single major fault during the candidate run.
Over the 19 clean pairs the median T2–T16 change was −1.54%. Treat that
as variation on the unchanged generation path. The ten repeated workloads
are a limited sample and the host does not predict physical S24 latency.

The first x86 prototype changed logits because GGML switches to tiled
matrix multiplication at eight columns on supported x86 CPUs. Disabling
that kernel restored parity. The final eight-column plan uses GGML's
reference flag on x86 only. This also disables RMS fusion for that plan.
The tiled path is unavailable on the ARM64 CPU build. Both final sweeps
matched every generated ID, every logit, recurrent state, the processed
prefix and all KV contents bit for bit.

## Other checks

- The static Android ARM64 test linked the same GGML objects as the APK.
  Under QEMU it checked the first four rows of every layer matrix with
  eight deterministic input columns. Blocks of two, four and eight matched
  single-column products in all 51,648 comparisons over 538 matrices
  (78 F32, 104 Q8_0, 258 Q4_K and 98 Q6_K). This exercises real weights
  on emulated ARM instructions. It does not time the phone or run Android UI.
- Seven CTest cases passed. Desktop JNI tests covered 14 prompt lengths,
  three cache capacities, changing threads, cancellation after eight inputs,
  prefix reuse, reset, pressure guards, the separate Lab graph and the
  lightweight synthetic controls.
- Lab version code 30 retains the 0.26 signing certificate, model digest,
  vocabulary and adapter. The 26 JNI exports, signature and ZIP alignment
  checks passed. The signed APK SHA-256 is
  `a727266cdd397b4d6b86be05c71965255fc995613128d9c67d5c02114aa8102f`.

## Reproduce

Run `python3 mobile/tests/summarize-adaptive.py --prompt` for the committed
rows. Use the [window replay setup](WINDOW.md#reproduce) for the model,
static CPU build and inputs. Run these commands in Bash.

```bash
set -eu
c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
    -I../../ggml/include -I../../ggml/src mobile/tests/check-wide.cpp \
    "$BUILD/libshinkei-ggml.a" "$BUILD/ggml/src/libggml"{,-cpu,-base}.a \
    -ldl -lpthread -o "$BUILD/check-wide"
"$BUILD/check-wide" think.gguf < "$BUILD/window.ids" > "$BUILD/blocks.csv"
"$BUILD/check-wide" think.gguf --reverse < "$BUILD/window.ids" > "$BUILD/blocks-reverse.csv"
python3 mobile/tests/summarize-adaptive.py --prompt "$BUILD/blocks.csv" "$BUILD/blocks-reverse.csv"
```

With a Linux host, the NDK and the ARM64 CMake output in `android`, run
the projection check with the same CPU build used for the APK.

```bash
CXX="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++"
"$CXX" -std=c++17 -O3 -march=armv8.2-a+dotprod -ffunction-sections -fdata-sections \
    -static -Wl,--gc-sections -I../../ggml/include -I../../ggml/src \
    mobile/tests/check-prompt-matrices.cpp -o android/check-prompt-matrices \
    android/libshinkei-ggml.a android/ggml/src/libggml{,-cpu,-base}.a -ldl
qemu-aarch64 android/check-prompt-matrices think.gguf
```
