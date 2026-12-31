# Do small nonzero INT8 groups pay for themselves?

This experiment follows the [temporal replay](TEMPORAL.md). We compared
four complete decoder paths on the distributed Shinkei Think 5B GGUF.
The changes are confined to host diagnostics. Nothing here changes Android
chat or the contents of the GGUF.

| Mode | Down projections at layers 3 and 4, starting at T2 |
| --- | --- |
| A | Original GGML Q6_K weights |
| B | Densely evaluated INT8 with groups of four |
| C | Same INT8, skip exact zeros |
| D | Same INT8, zero a group if every code is between -1 and +1 inclusive, then skip zeros |

The other 34 layers and all other operations use the original graph. The
prompt and first token also use the original graph. A separate 16-token
calibration fixes the ordering within each block of 128. All INT8 paths
share packed weights and use current per-block input scales. C and D
use an indexed loop only when at least four of the 32 groups are zero.
D still masks small groups in blocks falling back to dense execution.

## Free generation

Four fresh prompts, 24 greedy Think tokens each, five CPU threads, 512
context slots. Each method runs once per prompt in balanced order
ABDC, BCAD, CDBA, DACB. State is reset between runs. The first 24 tokens
matched across all four methods on each prompt. These are short reasoning
prefixes. This does not test the correctness of completed answers.

| Mode | Layer 3 skipped | Layer 4 skipped | T2–T24 summed | Including prompts |
| --- | ---: | ---: | ---: | ---: |
| A | — | — | 11.994 s | 21.029 s |
| B | 0% | 0% | 11.876 s | 21.556 s |
| C | 34.15% | 15.68% | 11.306 s | 19.836 s |
| D | 46.26% | 20.39% | 12.911 s | 22.910 s |

Times on AMD EPYC 9V74, x86-64 AVX-512 VNNI, exclude calibration, model
loading and packing. The packed INT8 payload is an additional 47.5 MiB
before scales and metadata. C omits 11.83 MiB per step on average, D
15.83 MiB, relative to B. These are logical weights omitted by the loop.
They do not measure DRAM traffic or reduce the size of the packed model.
The gain from allowing errors is only about 4 MiB per step across these
two matrices. The single run per prompt and large timing variation do
not support a speed claim on the whole model. These measurements do not
predict Galaxy S24 latency or energy.

## Fixed targets

Six separate prompt and answer pairs cover geography, arithmetic,
translation, geometry, Python and physics. The prompt template closes the
reasoning section before the answer. Each method receives the same correct
previous token even when its own greedy choice differs. We exclude T1
and the end-of-turn marker. We compute mean negative log likelihood
(NLL) on reference tokens and mean KL divergence over the entire output
vocabulary in nats. Lower NLL assigns more probability to these particular
answers. KL measures distribution shift, not correctness.

| Mode | NLL | KL from A | KL from B |
| --- | ---: | ---: | ---: |
| A | 0.650955 | 0 | — |
| B | 0.655449 | 0.002553 | 0 |
| C | 0.655449 | 0.002553 | 0 |
| D | 0.649319 | 0.003224 | 0.001903 |

All methods chose the same top token at all 88 evaluated positions.
B and C also returned identical logits on the fixed prefixes. D changed
the distribution. Its NLL was lower than B on four answers and higher
on two. With six short targets this is insufficient evidence of a change
in overall answer quality. Long generations can still diverge.

## Isolated projections

For the first free prompt, we captured layers 3 and 4 from A at T2–T24.
For each input we primed the grouped matrix before each of twelve rounds,
cycling through all six orders twice. Timings include input quantization,
planning and matrix evaluation. We report the mean of the per-input
medians. Every measured output was checked against an independent dense
integer sum on the unpermuted weights. The oracle masks the corresponding
original indices for D. This verifies the arithmetic of the approximation,
not its equivalence to B.

| Layer | B | C | D | D vs B | D faster than B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 206.27 µs | 192.50 µs | 170.58 µs | −17.31% | 22/23 |
| 4 | 192.66 µs | 185.00 µs | 183.59 µs | −4.71% | 19/23 |

D saves about 45 microseconds over B in these two hot projections combined.
For scale, the complete B decode averaged 129 milliseconds per step.
Cache conditions differ, so the two numbers cannot be used to predict a
whole-model speedup. The isolated test has a single prompt.

**Decision.** Leave threshold 1 disabled. In the complete runs D took 8.7%
more aggregate decode time than B, with individual changes ranging from
−16.6% to +33.8%. C was faster on three prompts out of four and kept
the same logits as B, so it remains the more conservative INT8 option.
A credible deployment decision needs more runs and a larger share of
time spent on the optimized operations. Prefer work on weight traffic
across the whole decoder before adding another phone experiment.

## Reproduce

Use the Linux build, JDK, model, vocabulary and BUILD variable from
[the temporal study](TEMPORAL.md). Run from the example directory.
The fixed data is in [CheckPruningInputs.java](mobile/tests/CheckPruningInputs.java).
The two CSV files from this run are [full decode](mobile/tests/pruning-run.csv)
and [projection timing](mobile/tests/pruning-kernel.csv). A successful run
must exit cleanly before using its output.

```bash
set -eu
javac -encoding UTF-8 -d "$BUILD" mobile/Bpe.java mobile/tests/CheckPruningInputs.java
java -cp "$BUILD" it.kasumi.shinkei.CheckPruningInputs vocab.bin > "$BUILD/pruning.ids"
for name in check-pruning check-pruning-kernel; do
  c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
    -I../../ggml/include "mobile/tests/$name.cpp" "$BUILD/libshinkei-ggml.a" \
    "$BUILD/ggml/src/libggml.a" "$BUILD/ggml/src/libggml-cpu.a" \
    "$BUILD/ggml/src/libggml-base.a" -ldl -lpthread -o "$BUILD/$name"
done
"$BUILD/check-pruning" think.gguf < "$BUILD/pruning.ids" > "$BUILD/pruning-run.csv"
"$BUILD/check-pruning-kernel" think.gguf < "$BUILD/pruning.ids" > "$BUILD/pruning-kernel.csv"
python3 mobile/tests/summarize-pruning.py "$BUILD/pruning-run.csv" "$BUILD/pruning-kernel.csv"
```

The free rows contain generated IDs. Score rows contain the model's best
choice on each fixed prefix. The nll and kl fields are sums in score rows,
and the timing fields are populated only for free runs. In the kernel CSV
B, C and D are in nanoseconds.
