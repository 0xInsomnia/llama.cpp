# Shinkei Think 5B · Weight traffic and greedy selection

The tests use the distributed GGUF with digest starting with f140b20d,
the Lab vocabulary, five CPU threads and 512 context slots. Everything
runs in host tools. Model files stay read-only and the Android app is
unchanged.

## Inventory per decode step

The diagnostic walks the original single-token graph and its output
graph. It checks that every matrix in the GGUF except the embedding table
is used exactly once. Embedding lookup reads one row. The count below is
the logical weight payload of matrix multiplications. Cache hits, DRAM
transfers, page faults and actual storage reads are different quantities.
The count excludes the KV cache, recurrent state, embedding row, vectors
and temporary buffers.

| Matrix family | MiB | Share |
| --- | ---: | ---: |
| FFN gate and up | 961.88 | 29.80% |
| FFN down | 701.37 | 21.73% |
| SSE projections | 685.55 | 21.24% |
| Attention projections | 529.45 | 16.40% |
| Vocabulary output | 304.28 | 9.43% |
| Low-rank routing projections | 44.89 | 1.39% |
| All matrix weights | 3,227.42 | 100% |

## Direct Q4_K replacements

[check-bandwidth.cpp](mobile/tests/check-bandwidth.cpp) requantizes the
original Q6_K tensors in memory using GGML. It builds 37 temporary
matrices, then selects weight inputs on CPU matrix nodes before replanning.
The shared FFN weights are changed in both the prompt and decode graphs.
The original warm-up logits were reproduced bit for bit after restoring
the baseline. Conversion took 23.7 seconds on this host. The benchmark
process keeps the original mapping plus the derived matrices, so a lower
logical payload does not imply a lower process RSS.

* A uses the original graph and GGUF tensors.
* B changes the output matrix alone.
* C changes the 36 FFN down projections.
* D changes both.

The [fixed prompts](mobile/tests/CheckPruningInputs.java) include a warm-up,
four free runs of 24 greedy Think tokens per mode in balanced order and six
fixed answer prefixes. State is reset between sequences. Each fixed target
is fed back after scoring the actual prediction. The 94 scored positions
include T1 because these replacements can affect it. NLL is mean negative
log probability of reference tokens. KL is mean divergence from A across
the full vocabulary. Both are measured in nats.

| Mode | MiB saved per step | Decode s | First change in each free run | NLL | KL | Changed top choices on fixed inputs |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| A | 0 | 11.043 | — | 0.76564 | 0 | 0/94 |
| B | 95.63 | 9.480 | —, 16, —, 9 | 0.74313 | 0.00660 | 2/94 |
| C | 220.43 | 10.066 | 24, 9, 1, — | 0.78781 | 0.01412 | 2/94 |
| D | 316.06 | 9.991 | 24, 16, —, 9 | 0.76503 | 0.02102 | 4/94 |

Decode sums T2–T24 over the four free prompts, excluding conversion and
prefill. A dash means all 24 IDs matched. Different continuations,
one run per prompt and timing variation limit speed conclusions. A lower
NLL on these six examples does not establish a general quality gain.
[Raw matrix experiment](mobile/tests/bandwidth-run.csv).

## Shortlist and rescore

[check-shortlist.cpp](mobile/tests/check-shortlist.cpp) changes only the
decision at the output. It computes a cheap score for all 151,936 tokens,
keeps the best 64 in a heap and rescores their original Q6_K rows against
the same input quantized to Q8_K. Ties prefer the smaller token ID. This is
a greedy decision rule. It cannot provide the model's original probability
distribution. It can miss the original winner if its approximate rank
is worse than 64.

On the original model we captured 96 free and 94 fixed-prefix hidden
vectors. For each vector we ran all methods twice, rotating their order
and reversing it on the second pass. Every rescore winner on these inputs
matched the original ID and its FP32 score bit for bit. Repeats are
excluded from the match counts.

| First pass | Raw matches | Worst rank of original winner | After rescore | Logical head payload |
| --- | ---: | ---: | ---: | ---: |
| Q6_K reference | 190 | 1 | — | 304.28 MiB |
| Q4_0 | 184 | 2 | 190 | 208.78 MiB |
| Q2_K | 169 | 4 | 190 | 121.84 MiB |
| Q4_K | 186 | 2 | 190 | 208.78 MiB |

Each candidate reads another 64 × 2,100 bytes from Q6_K. The table
includes this amount. Q2_K saves 182.44 MiB per step, 59.96% of the head
and 5.65% of matrix payload across the decoder. A Q2_K copy needs an
additional 121.71 MiB alongside the original mapping. Its active pages
and the 64 scattered lookups can cost more on a memory-constrained phone.
The [replay CSV](mobile/tests/shortlist-run.csv) includes timings, but
another CPU job overlapped part of the replay. Use the separate live
runs for speed comparisons.

## Live generation on new prompts

We tested Q4_0 and Q2_K separately on four other Think prompts. Each
candidate uses its own scores, feeds its own chosen token back to the
decoder and verifies the resulting prefix. No original token is forced.
The comparison uses ABBA, BAAB, ABBA, BAAB with fresh state for each run.
A is the original model. B is a shortlist with Q6_K rescoring. In a pair
we compare the two adjacent runs in one half of the schedule. Repeats
must be deterministic. The host decoder still scans the first-pass
logits for a greedy choice before the shortlist scan, and the timing
includes both scans. Warm-up, model open and conversion are excluded.

| First pass | Output phase A → B | Decode A → B | Faster decode pairs | Including prompt A → B |
| --- | ---: | ---: | ---: | ---: |
| [Q4_0](mobile/tests/live-q4.csv) | 1.108 → 1.323 s | 19.306 → 20.372 s | 3/8 | 38.537 → 39.978 s |
| [Q2_K](mobile/tests/live-q2.csv) | 1.219 → 0.775 s | 20.523 → 19.833 s | 6/8 | 41.430 → 41.696 s |

Each row compares a candidate with its own baseline. Times sum eight
runs per arm. Decode and output times cover T2–T24. Both variants
produced all 96 original token IDs across the four prompts, with repeats
excluded. Rescoring changed one preliminary choice for Q4_0 and five
for Q2_K. These are short reasoning prefixes, not complete answers.

**Decision.** Keep Q2_K plus rescoring as a research candidate only.
Output time fell in all eight pairs, by 36.43% in aggregate. It accounted
for just 5.94% of baseline decode time. Aggregate decode time fell 3.36%
and the median paired change was −2.80%, with individual changes from
−20.66% to +20.43%. Including the prompt, time increased 0.64%. These
numbers do not establish an end-to-end speedup. Q4_0 was slower overall.
A longer evaluation should check for shortlist misses and measure page
faults and total latency with the extra matrix on ARM before deployment.

## Reproduce

Use the Linux static build, GGUF, vocabulary, JDK and environment variables
from [the temporal study](TEMPORAL.md). Run from the example directory.
This experiment used an AMD EPYC 9V74 CPU, GCC 14.2, five GGML threads
and the stock CPU kernels. It does not measure phone speed or battery life.

```bash
set -eu
javac -encoding UTF-8 -d "$BUILD" mobile/Bpe.java mobile/tests/Check{Pruning,Event}Inputs.java
java -cp "$BUILD" it.kasumi.shinkei.CheckPruningInputs vocab.bin > "$BUILD/compare.ids"
java -cp "$BUILD" it.kasumi.shinkei.CheckEventInputs vocab.bin \
  "Conta da 1 a 30." \
  "Spiega in tre passaggi come si controlla la perpendicolarità di due superfici." \
  "Un treno percorre 135 km in 90 minuti. Calcola la velocità media in km/h." \
  "Write a dialogue between an astronaut and a gardener about the smell of rain." \
  "Traduci in spagnolo e commenta i tempi verbali: se avessi avuto tempo, sarei venuta." > "$BUILD/live.ids"
for name in check-bandwidth check-shortlist; do
  c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
    -I../../ggml/include "mobile/tests/$name.cpp" "$BUILD/libshinkei-ggml.a" \
    "$BUILD/ggml/src/libggml.a" "$BUILD/ggml/src/libggml-cpu.a" \
    "$BUILD/ggml/src/libggml-base.a" -ldl -lpthread -o "$BUILD/$name"
done
"$BUILD/check-bandwidth" think.gguf < "$BUILD/compare.ids" > "$BUILD/bandwidth-run.csv"
"$BUILD/check-shortlist" think.gguf < "$BUILD/compare.ids" > "$BUILD/shortlist-run.csv"
"$BUILD/check-shortlist" think.gguf --live < "$BUILD/live.ids" > "$BUILD/live-q4.csv"
"$BUILD/check-shortlist" think.gguf --live-q2 < "$BUILD/live.ids" > "$BUILD/live-q2.csv"
python3 mobile/tests/summarize-bandwidth.py "$BUILD"/{bandwidth-run,shortlist-run,live-q4,live-q2}.csv
```
