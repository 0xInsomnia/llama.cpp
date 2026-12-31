# Can Shinkei reuse the last token's INT8 calculation?

**Decision.** Keep the grouped dense INT8 control. Do not add a temporal cache
to Android on this evidence. On the Think 5B inputs examined here, the
positions of active values are quite stable. Their numerical values are
usually different. The more promising exact target is to skip groups
that are zero on the current step, selectively, in layers 3 and 4.

This is a host experiment alongside Lab 0.23. The APK, chat path and weights
are unchanged. The lab tests sparsity in groups of four INT8 codes. It does
not implement a neuromorphic chip or recreate the paper's spike trains.

## What repeats?

We captured all 36 FFN down-projection inputs during greedy GGUF inference
with cache 512 and five CPU threads. One separate 16-token run fixed a
permutation per 128 inputs using the Lab's activity history. Six other
prompts each supplied 32 steps. T1 seeded state with no carry between
prompts. The remaining 186 transitions covered 65,138,688 scalar pairs.
Layer numbers start at one.

| Layer | Nonzero mask Jaccard | Equal codes | All zero now | Identical quartet with at least one nonzero |
| --- | ---: | ---: | ---: | ---: |
| 3 | 73.46% | 41.44% | 34.414% | 1.386% |
| 4 | 83.12% | 21.79% | 15.582% | 0.877% |
| 18 | 91.32% | 2.52% | 0.005% | 0.001% |
| 36 | 84.68% | 9.92% | 1.834% | 0.275% |
| All 36 | 89.95% | 4.77% | 1.516% | 0.078% |

Jaccard divides the pooled intersection by the pooled union. The last two
columns divide by all quartets. Of 16,284,672 quartets, 209,985 repeated
exactly. Of those, 197,244 were already zero at both steps. Only 12,741
repeated with a signal. Even choosing the better of current zeros and
zero differences for every block of 128, for free and without overflow
limits, would omit at most 255,860 instead of 246,874 quartets, a gain of
0.055 percentage points. This bound applies to this grouping and choice.

The activation scale changed in every measured block. Caching a scaled
FP32 contribution would be unsafe. We store an INT32 dot product per
block and output, update it with the dot product of the difference, then
apply the current scale. Each temporal method needs 760 KiB of sums plus
9.5 KiB of history per layer, before any bookkeeping.

## Full down-projection replay

We unpacked the original Q6_K down weights and quantized them once with
the same Lab INT8 code for all paths. The two dense controls separate the
effect of arranging the weights from the effect of skipping work.

* **Rows** processes contiguous rows. **Grouped** processes every quartet
  in the 4 by 64 layout. Both use AVX-512 VNNI on this host.
* **Zeros** omits current all-zero quartets. At least four of 32 quartets
  must be silent in a block to use the indexed loop.
* **Delta** uses the same rule for changes since the previous step. If
  any difference exceeds the signed range from -127 to 127 it recomputes
  the whole block directly. No clipping is allowed.
* **Hybrid** chooses the shorter list per block, favoring Zeros on ties
  or out-of-range differences. It also maintains the cache.

Times below are microseconds per matrix-vector product on an AMD EPYC
9V74 host. Each cell averages the median of ten timings per input. The
four-layer rows weight layers equally. A grouped dense pass primes the
matrix before each set of five methods. A balanced Latin square and its
reverse rotate positions and predecessors. The timed interval includes
activation quantization, permutation, list construction, thread dispatch,
cache maintenance and computation. It excludes capture, weight packing,
priming and output verification.

| Threads | Layer | Rows | Grouped | Zeros | Delta | Hybrid |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 3 | 666.38 | 251.96 | 271.80 | 306.58 | 307.10 |
| 5 | 4 | 499.81 | 233.89 | 229.13 | 258.69 | 256.43 |
| 5 | 18 | 463.24 | 237.29 | 234.50 | 264.81 | 258.71 |
| 5 | 36 | 541.04 | 238.77 | 242.81 | 269.26 | 268.89 |
| 5 | Four | 542.62 | 240.48 | 244.56 | 274.83 | 272.78 |
| 1 | Four | 1110.21 | 737.06 | 804.73 | 845.96 | 850.81 |

For each thread count, 7,440 measured sets of five produced bit-identical
2,560-value outputs relative to Rows. The capture and replay also agreed
on the Zero and Delta skip counts. This checks INT8 arithmetic only.
It says nothing about INT8 vs Q6_K answer quality.

Delta took 14.29% more time than Grouped at five threads and 14.77% more
at one. A preliminary cyclic order always placed Grouped right after Rows,
confounding layout with cache effects. Its five-thread Zeros time looked
9.25% better than Grouped even though a nearly dense control layer also
seemed faster. We discarded that timing design. Treat small differences
as inconclusive. The primed run tests hot grouped matrices. Rows uses a
separate buffer, so its time is context only. The sample overrepresents
sparse layers, and neither configuration measures end-to-end generation,
cold weight streaming, Galaxy S24 latency or battery life.

## How much does allowing errors buy?

For each quartet, **magnitude** replaces all four codes with zero if their
absolute values are at most the threshold. **Hold** reuses the most recently
accepted quartet if all four differences are within that threshold. Otherwise
it refreshes all four codes. Both use the current scale. This screen counts
candidates before the four-group minimum, with no overflow or cache costs.
The error is the relative L2 norm of the change to dequantized INT8 inputs
pooled over all six prompts, before multiplication by the weight matrix.

| Layer | Threshold | Magnitude omitted | Input error | Hold omitted | Input error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 46.13% | 1.38% | 44.20% | 1.24% |
| 4 | 1 | 21.10% | 1.37% | 19.65% | 1.11% |
| 18 | 1 | 0.10% | 0.54% | 0.03% | 0.46% |
| 36 | 1 | 6.28% | 2.91% | 4.34% | 2.96% |
| 3 | 4 | 55.43% | 4.56% | 51.30% | 4.20% |
| 4 | 4 | 30.07% | 3.40% | 26.00% | 3.51% |

At the same tested thresholds (0, 1, 2, 4, 8, 16), magnitude omitted
more groups in all four layers. The errors differ. This is not a comparison
at matched quality. A reasonable next experiment would measure logits,
held-out loss and complete generation time with magnitude threshold 1
only on layers 3 and 4, retaining both dense INT8 and original GGUF
controls. No approximate mode was used for chat or for the timing table.

## Related research

* [SpikingBrain 2.0, section 5.4](https://arxiv.org/html/2604.22575v1)
  reports 64.31% spike-sequence sparsity and a simulated power reduction
  of 46.5% at 500 MHz for custom hardware. Neither figure measures
  skippable CPU quartets.
* [Delta Networks](https://arxiv.org/abs/1612.05571) motivates comparing
  new activations with the most recently transmitted state. A speech RNN
  has different temporal statistics from autoregressive text.
* [Dynamic Input Pruning](https://arxiv.org/abs/2412.01380) investigates
  magnitude, cache-aware masking and adaptation. Our simple threshold
  screen does not reproduce its training or hardware simulations.

## Reproduce on Linux

Run from this directory with a JDK, Python 3, NumPy, CMake and a C++17
compiler. Set JAVA_HOME to the JDK root. Supply the verified Lab Think
GGUF as think.gguf and its matching vocab.bin. Keep the temporary native
float capture local. The scripts check the six-prompt grid below.

```bash
set -eu
BUILD="$PWD/build-temporal"
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DGGML_OPENMP=OFF
cmake --build "$BUILD" --target shinkei-ggml -j 6
javac -encoding UTF-8 -d "$BUILD" mobile/Bpe.java mobile/tests/CheckEventInputs.java
java -cp "$BUILD" it.kasumi.shinkei.CheckEventInputs vocab.bin \
  "Conta da 1 a 30." \
  "Come si misura un diametro interno con un alesametro?" \
  "In una scatola ci sono 18 matite. Quante matite ci sono in 7 scatole?" \
  "Descrivi un tramonto in montagna in cinque frasi." \
  "Write a Python function that merges two sorted lists and explain its complexity." \
  "Traduci in spagnolo e spiega la scelta dei tempi verbali: avevo quasi finito quando mi hai chiamato." \
  "Scrivi la parola rosso 50 volte, separata da una virgola." > "$BUILD/prompts.ids"
for name in capture-temporal check-temporal; do
  c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
    -I../../ggml/include "mobile/tests/$name.cpp" "$BUILD/libshinkei-ggml.a" \
    "$BUILD/ggml/src/libggml.a" "$BUILD/ggml/src/libggml-cpu.a" \
    "$BUILD/ggml/src/libggml-base.a" -ldl -lpthread -o "$BUILD/$name"
done
"$BUILD/capture-temporal" think.gguf "$BUILD/input.bin" < "$BUILD/prompts.ids" > "$BUILD/counts.csv"
for n in 5 1; do
  "$BUILD/check-temporal" think.gguf "$BUILD/input.bin" "$n" > "$BUILD/times$n.csv"
done
python3 mobile/tests/summarize-temporal.py "$BUILD/counts.csv" "$BUILD/times5.csv" "$BUILD/times1.csv"
python3 mobile/tests/threshold-temporal.py "$BUILD/input.bin" "$BUILD/counts.csv"
```
