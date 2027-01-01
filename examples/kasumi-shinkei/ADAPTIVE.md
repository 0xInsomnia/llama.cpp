# Shinkei Lab 0.26 · Adaptive attention

The isolated ARM64 phone test motivated trying a different method near
the end of each window. D uses the same transposed value layout as B
and C from [the attention study](WINDOW.md). It starts with C and uses
B from absolute zero-based position `floor(3 × capacity / 4)` onward.
This is a fixed heuristic. No optimal cutoff has been established.
A full local ring keeps using B even when its write slot wraps to zero.

| Window capacity | C, skip masked work | B, full GGML products |
| ---: | --- | --- |
| 128 | 0–95 | 96 onward |
| 512 | 0–383 | 384 onward |
| 1024 | 0–767 | 768 onward |
| 1536 | 0–1151 | 1152 onward |

## Implementation and scope

Each independent position input has a dispatcher. The 26 local layers
share a decision, as do the ten full-window layers. Each column in a
four-token prompt block has its own decision so a block may span the
threshold. The idle CPU graph switches between matched FP32 operations
before compute. Shapes, edges, buffers and worker count are preserved.
The prefix callback reads the persistent position through userdata.
The rotary projection already depends on the same position. This keeps
the third input empty for the full GGML products, which interpret an
optional third input as a scale.

The dispatcher operates only on the two attention products. It changes
neither model weights nor FFN arithmetic. Both direct storage and the
prefix algorithm were already available in the prior experiment. This
change does not resolve model paging. The separate A/D comparison in
the Android benchmark uses a short prompt that stays below both cutoffs.
Use **Cache leggera · B / C / D** for the isolated comparison at full
occupancy and around the two transitions. It uses no GGUF. Details are in
[the Android instructions](README.md#lightweight-attention-comparison).

## Paired replay on a Linux host

AMD EPYC 9V74, five threads, 512 slots, full original Think 5B GGUF,
FP32 state. The [first sweep](mobile/tests/adaptive-live.csv) and
[reversed sweep](mobile/tests/adaptive-reverse.csv) alternate the first
method each turn. The first nine turns append fixed input sequences to
the processed prefix. The final turn resets both engines. These are replay
inputs for exercising decoder state. They are unsuitable for grading
answers. Each turn produces 16 tokens, with a separate four-token warm-up.
The harness checks every vocabulary logit, emitted ID, processed prefix,
prefill count, reuse count, K/V contents and recurrent state before
accepting the paired measurements. The two sweeps matched on all 320
generated positions per mode, excluding warm-up.

| Interval, 20 pairs | C seconds | D seconds | Time change | D shorter |
| --- | ---: | ---: | ---: | ---: |
| Through first token | 35.2854 | 35.0156 | −0.76% | 11/20 |
| T2–T16 | 19.0464 | 18.6190 | −2.24% | 13/20 |
| Total | 54.3318 | 53.6346 | −1.28% | 13/20 |

Totals changed by −0.83% and −1.73% in the individual sweeps. The 13
pairs with zero recorded major faults saved 2.36% in aggregate. The 16
pairs crossing or above the local threshold saved 1.01%. The other four
pairs, where both methods run the prefix kernel, differed by 2.58%.
**The variation in this control exceeds the observed improvement.** The
test establishes numerical parity for these cases. There is no reliable
estimate here of a speed gain on a phone.

## Hardware differences in the isolated test

On the target phone the 0.25 measurements favored B over C in full
windows. On this x86-64 host, the same decision went the other way.
Three standalone JVM runs yielded these median paired time changes
relative to C, summarized by the route taken by D. Positive means slower.

| D route | Cases per run | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: | ---: |
| B throughout | 4 | +31.0% | +16.3% | +24.8% |
| C throughout | 6 | −0.7% | −4.9% | +2.0% |
| Crossed from C to B | 2 | +17.2% | +16.8% | +18.4% |

All three runs used an empty working directory and no GGUF. The JVM
harness supplies synthetic stable thermal and memory signals. The
timings and process fault counters come from the native test.
Different CPUs, workload sizes and thread scheduling can change the
ranking. The new D route still needs direct measurement on the phone.
Neither this test nor the replay compares spike coding with INT8.

## Further checks

- The compact FP16 state replay checked C against D with five, four,
  five and two threads, including a prompt block crossing position 96,
  continuation and reset. The original FP32 and FP16 pressure guards
  passed their cancellation and clean-prefix tests.
- The standalone window parity check passed 702 positions on x86-64 and
  under static ARM64 emulation, including odd capacities, resets and
  two local ring wraps. A separate ARM64 diagnostic checked 96 triplets
  across all six orders with matching outputs, including both switches.
  Emulation timing is excluded. Counted buffers peaked at 15,451,776
  bytes excluding threads, framework and allocator overhead.
- The lightweight report excludes only triplets affected by faults,
  missing readings or thermal changes. A case needs four valid triplets.
  The injected single-fault case retained 71/72 triplets and all 12
  cases. Three affected triplets in one case excluded that case.
- The arm64 APK has version code 29. The signing certificate and pinned
  assets matched 0.25, the native exports matched the DEX, and signature
  and alignment verification passed. Package SHA-256 is
  `88b779f760fcf427f05ae157e9ab3c1c5460ea5932af28b5bad50714466beec1`.

## Reproduction

Run `python3 mobile/tests/summarize-adaptive.py` to verify and summarize
the committed rows. To repeat the model test, prepare the static host
build, `window.ids`, `JAVA_HOME` and `BUILD` as in
[the previous study](WINDOW.md#reproduce). Use Bash in this directory.

```bash
set -eu
for name in check-adaptive-window check-adaptive-compact; do
  c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
      -I../../ggml/include -I../../ggml/src "mobile/tests/$name.cpp" \
      "$BUILD/libshinkei-ggml.a" "$BUILD/ggml/src/libggml.a" "$BUILD/ggml/src/libggml-cpu.a" \
      "$BUILD/ggml/src/libggml-base.a" -ldl -lpthread -o "$BUILD/$name"
done
"$BUILD/check-adaptive-window" think.gguf < "$BUILD/window.ids" > "$BUILD/forward.csv"
"$BUILD/check-adaptive-window" think.gguf --reverse < "$BUILD/window.ids" > "$BUILD/reverse.csv"
python3 mobile/tests/summarize-adaptive.py "$BUILD/forward.csv" "$BUILD/reverse.csv"
"$BUILD/check-adaptive-compact" think.gguf < "$BUILD/window.ids"
```
