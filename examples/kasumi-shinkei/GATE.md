# Shinkei · Can the gate predict which FFN rows to skip?

This host experiment follows the [weight inventory](BANDWIDTH.md). It
keeps the original Q4_K up weights, Q6_K down weights and CPU backend.
No APK, Android chat path or model weight file was modified.

## The decision before each up projection

Each of 36 layers has 9,728 FFN channels. The model multiplies a gate
(after SiLU) by the up projection, then passes that product to the down
projection. The single-token CPU graph already evaluates the gate first.
For a small gate we can avoid the corresponding up dot product entirely.
This is approximate because a small gate can multiply a large up value.

The [capture](mobile/tests/capture-gate.cpp) checks every collected product
against GGML. The [calibrator](mobile/tests/calibrate-gate.py) fits a
threshold per channel on the first 16 tokens of a single prompt. It
ranks gate magnitudes weighted by the channel's RMS up value, floored
at half the layer mean RMS. It accumulates the squared energy of the
actual products in that order. The cutoff targets a relative L2 error
budget on those calibration products. It is not a guarantee about future
tokens or answer quality.

| Mode | Operation after T1 |
| --- | --- |
| A | Original GGML |
| B | Custom dense control in all 36 layers with no row omissions |
| C | 1% calibration error budget, only layers with at least 20% predicted skips on calibration |
| D | 2.5% calibration error budget across all 36 layers |

C selects layers 2, 3, 4 and 36 (one-based). D changes both scope and
threshold. Differences between C and D cannot be attributed to just one
of those factors. The prompt and T1 use the original graph in every mode.

The [decoder test](mobile/tests/check-gate.cpp) reads the gate and skips
the entire Q4_K weight row when its magnitude falls below the threshold.
Each of five workers quantizes the shared up input to Q8_K independently.
On layer 2 the custom schedules also trim complete trailing zero blocks
of 256 down inputs. Interior zeros are retained. The other down matrices
use stock GGML. The schedule does not allocate another weight matrix.

## What was checked

The warm-up checked original vs custom dense logits and compared each
sparse path against a separate implementation that evaluated all rows,
then masked the omitted outputs and ran the full down projection.
All six-token comparisons passed bit for bit. The check covers the
implementation of each mask, not the accuracy of the mask itself.

On a separate set of four 24-token sequences, the [calibration table](mobile/tests/gate-calibration.csv)
reports every layer's candidate threshold behavior before selection.
The [Q8_K diagnostic](mobile/tests/check-gate-zeros.cpp) re-encodes
the products with GGML and compares the resulting bytes. Its [counts](mobile/tests/gate-zeros.csv)
for C include only actual C omissions. All 96 positions on each of the
four selected layers changed at least one Q8_K block. This is a lossy
experiment even if the top token stays the same.

| Layer | Up rows omitted by C | Relative L2 error in product | Trailing down blocks removable |
| --- | ---: | ---: | ---: |
| 2 | 45.77% | 0.56% | 9.98% |
| 3 | 56.55% | 0.95% | 0% |
| 4 | 39.36% | 1.13% | 0% |
| 36 | 34.97% | 1.17% | 0% |

These rows use the original decoder's activations offline. The live
schedule below feeds its own predictions back into subsequent steps.
Modes M and Z in the diagnostic require the completed up projection.
M uses the actual maximum up magnitude and product peak in each block
to check whether a code would round to zero even at that maximum.
Z examines the completed quantized product. Neither is an online shortcut.

## Full decoder results

[Raw decoder rows](mobile/tests/gate-run.csv) include greedy token IDs,
per-run timings, skip counters and scores. The four short prompts use
balanced order ABDC, BCAD, CDBA, DACB and a fresh decoder state before
every run. The totals below cover T2–T24 for four independent prompts,
92 decoding steps per mode. Setup and prefill are excluded from decode
time. All four modes returned identical 24-token prefixes on all four
prompts. Those prefixes cover only the beginning of the reasoning.

| Mode | Up rows skipped across all layers | Up MiB avoided | Down MiB avoided | Total matrix share avoided | Decode s | Including prompts s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0% | 0 | 0 | 0% | 11.193 | 21.043 |
| B | 0% | 0 | 0 | 0% | 11.206 | 21.101 |
| C | 4.72% | 22.69 | 1.74 | 0.76% | 11.674 | 22.192 |
| D | 14.81% | 71.21 | 2.62 | 2.29% | 11.258 | 21.339 |

Each omitted up row represents 1,440 bytes. Each trimmed block omits
210 bytes across 2,560 output rows. MiB values are per step, relative to
the [3,227.42 MiB matrix inventory](BANDWIDTH.md). They measure logical
weights bypassed, not memory allocated or DRAM transfers. Other costs
include scanning gates, branches, Q8_K input preparation and load
imbalance between workers.

C took 4.30% more aggregate decode time than A. D took 0.58% more.
Both were faster on only one prompt out of four. The per-prompt changes
for D ranged from −10.61% to +6.03%. This small sample does not establish
a speedup or a reliable size for a slowdown. No major page faults were
recorded in these short decode intervals.

### Fixed answers

Each method receives the same previous reference tokens for six short
answers generated by the [input fixture](mobile/tests/CheckPruningInputs.java).
T1 stays on the original path and is excluded. Mean negative log
likelihood (NLL) scores the supplied answer. KL measures divergence from
A over the full vocabulary. Both are in nats. The sample is too small to
infer an improvement in answer quality from the small NLL differences.

| Mode | NLL | KL from A | Top token matches |
| --- | ---: | ---: | ---: |
| A | 0.65096 | 0 | 88/88 |
| B | 0.65096 | 0 | 88/88 |
| C | 0.64829 | 0.00252 | 87/88 |
| D | 0.64964 | 0.00494 | 87/88 |

The one change for both sparse modes was at position 9 on the capital of
Portugal prompt. The baseline chose the piece ` Lisbon` and the sparse
paths chose ` **`. This suggests a formatting difference. Because the next
input is fixed, it does not establish what answer would follow freely.

### Longer free run

One additional 128-token Think prefix on the two-lathe production problem
used fresh state, in fixed order A, C, D. Both C and D first diverged
from A at token 31. The wording describing the lathes changed. All three
prefixes ended before the final answer, so they cannot be used to judge
the arithmetic result.

| Mode | T2–T128 | Including prompt | Matrix payload avoided per step |
| --- | ---: | ---: | ---: |
| A | 15.027 s | 21.047 s | 0 |
| C | 14.695 s | 20.566 s | 26.74 MiB |
| D | 14.452 s | 20.142 s | 77.77 MiB |

D took 3.83% less decode time on this one run. The order was fixed and
the continuations differed. This does not resolve the variability seen
in short runs. The timings are from the complete rerun after a workspace
reset. An earlier interrupted sweep also showed no aggregate benefit on
its four short prompts.

**Decision.** Leave this experiment out of Android chat. The main limit
here is how few complete down-projection blocks become removable. A
future change to the weight layout should first demonstrate that it can
skip substantially more bytes while preserving acceptable quality.

## Reproduction on a Linux host

Start from the static GGML build in [the temporal study](TEMPORAL.md)
with the pinned Think GGUF, Lab vocabulary, BUILD and JAVA_HOME set.
The run used AMD EPYC 9V74, five threads and 512 context slots. Use Bash
from this example directory. Keep the temporary native captures local.
The test refuses missing inputs, short sequences and failed parity checks.

```bash
set -eu
javac -encoding UTF-8 -d "$BUILD" mobile/Bpe.java mobile/tests/Check{Pruning,Event}Inputs.java
java -cp "$BUILD" it.kasumi.shinkei.CheckPruningInputs vocab.bin > "$BUILD/pruning.ids"
java -cp "$BUILD" it.kasumi.shinkei.CheckEventInputs vocab.bin \
  "Conta da 1 a 30." \
  "Spiega in tre passaggi come si controlla la perpendicolarità di due superfici." \
  "Un treno percorre 135 km in 90 minuti. Calcola la velocità media in km/h." \
  "Write a dialogue between an astronaut and a gardener about the smell of rain." \
  "Traduci in spagnolo e commenta i tempi verbali: se avessi avuto tempo, sarei venuta." > "$BUILD/gate.ids"
tail -n 6 "$BUILD/pruning.ids" >> "$BUILD/gate.ids"
java -cp "$BUILD" it.kasumi.shinkei.CheckEventInputs vocab.bin \
  "Una piccola officina deve produrre 150 pezzi. Il primo tornio produce 12 pezzi all'ora, il secondo 8. Dopo due ore il primo si ferma per 30 minuti. Calcola il tempo totale e spiega ogni passaggio." >> "$BUILD/gate.ids"
for name in capture-gate check-gate check-gate-zeros; do
  c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
    -I../../ggml/include -I../../ggml/src "mobile/tests/$name.cpp" "$BUILD/libshinkei-ggml.a" \
    "$BUILD/ggml/src/libggml.a" "$BUILD/ggml/src/libggml-cpu.a" \
    "$BUILD/ggml/src/libggml-base.a" -ldl -lpthread -o "$BUILD/$name"
done
"$BUILD/capture-gate" think.gguf "$BUILD/gate.bin" < "$BUILD/pruning.ids"
python3 mobile/tests/calibrate-gate.py "$BUILD/gate.bin" "$BUILD/thresholds.bin" > "$BUILD/gate-calibration.csv"
"$BUILD/check-gate-zeros" "$BUILD/gate.bin" "$BUILD/thresholds.bin" > "$BUILD/gate-zeros.csv"
"$BUILD/check-gate" think.gguf "$BUILD/thresholds.bin" < "$BUILD/gate.ids" > "$BUILD/gate-run.csv"
python3 mobile/tests/summarize-gate.py "$BUILD"/gate-{calibration,zeros,run}.csv
```
