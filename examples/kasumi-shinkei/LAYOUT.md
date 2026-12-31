# Shinkei Think 5B · Grouping quiet FFN channels

Host experiment following [FFN gating](GATE.md), using the 5B Lab GGUF
with digest starting with f140b20d. The GGUF stays read-only. No APK or
Android chat code changed. These measurements use an AMD EPYC 9V74 CPU,
five threads and 512 context slots. They cannot establish speed, peak
memory or energy use on a Galaxy S24.

## Which blocks can we actually skip?

A small SiLU gate can suppress a row of the up projection. This is the
approximate rule from the previous study, using its conservative profile
with a 1% calibration error budget on FFN products. It has no guarantee
on the error of a new prediction. To skip weight columns in the down
projection as well, a whole suffix of 256-channel blocks must be zero.

The [ordering script](mobile/tests/learn-layout.py) learns one permutation
per layer using 16 steps of the counting prompt. It sorts by number of
silent steps, then the 16-bit silence history, then decreasing maximum
gate magnitude relative to the channel threshold. The quietest channels
end up together at the end. Ties keep their original order. Only layers
with at least 10% removable suffix blocks on those 16 calibration steps
are packed. The rule selects layers 2, 3 and 4, counting from one.

[Offline counts](mobile/tests/layout-blocks.csv) on the other four
capture prompts, 96 positions, 38 blocks per layer and position, use
identical original activations for both orders. The suffix percentages
below refer only to the down projection of each layer.

| Layer | Original order | Learned order | Used in live run |
| --- | ---: | ---: | --- |
| 2 | 9.98% | 38.93% | Yes |
| 3 | 0% | 48.36% | Yes |
| 4 | 0% | 14.12% | Yes |
| 36 | 0% | 0% | No |
| Three selected layers | 364 / 10,944 (3.33%) | 3,699 / 10,944 (33.80%) | |

The masks omit exactly the same individual channels in this comparison.
The layout makes the empty part contiguous. It does not create sparsity.

### Can it scale to the other layers?

A separate [offline sweep](mobile/tests/layout-wide.csv) repeats the
ranking with the earlier 2.5% profile across all 36 layers. Even here,
only layers 2, 3, 4 and 36 had *any* removable learned suffix in the 96
positions. At native Q6_K prices the original order would bypass 76.40 MiB
per step including the up rows. The learned order would bypass 95.28 MiB
(2.95% of the decoder's matrix payload). An oracle grouping all omitted
channels afresh per token at zero cost could bypass 172.05 MiB (5.33%)
with these same masks. The oracle counts complete groups of 256 per
layer, rounding down. These are counts on fixed data, not live speed or
quality estimates. The wider profile is excluded from all live runs.

## What was implemented

The [packer](mobile/tests/layout-pack.h) physically copies complete Q4_K
gate and up rows and permutes thresholds in the same order. For the down
matrix it dequantizes each original Q6_K row, reorders its columns and
quantizes again. Moving columns across scale groups changes the weights
even when the target format is still Q6_K. We also try Q8_0 (INT8) in
the three down matrices. The matching GGML dot products quantize their
inputs to Q8_K for Q6_K and to Q8_0 for Q8_0. The comparison covers two
hybrid configurations of one model. It is not a full INT8 conversion.

| Down format | Extra weight copies held during test | Relative weight L2 error for layers 2, 3, 4 |
| --- | ---: | --- |
| Q6_K | 138.60 MiB | 1.762%, 1.815%, 1.861% |
| Q8_0 | 155.86 MiB | 0.537%, 0.552%, 0.569% |

Copy sizes include gate, up and down matrices for all three layers,
excluding metadata and scratch space. Errors are relative to the
dequantized GGUF row values after applying the permutation. Timings
exclude packing. In particular these prototypes require extra memory.

The [live test](mobile/tests/check-layout.cpp) switches graphs after T1.
All methods start with the unmodified prompt graph and a fresh state.
Only the three selected FFNs change. A new [CPU operation](mobile/tests/layout-stage.h)
interleaves 64-row chunks across workers so one worker does not receive
all the silent rows. It skips individual up rows and shortens the down
dot product only across complete zero suffix blocks. Any active channel,
even a single one, keeps its entire block and the full prefix before it.

| Method | Gate and up rows | Down projection |
| --- | --- | --- |
| A | Original GGML | Original GGML Q6_K |
| B | Native order, sparse up | Original Q6_K with suffix trimming |
| C | Learned order, dense up | Repacked, full width |
| D | Learned order, sparse up | Same weights as C, suffix trimming |

B uses three layers in this study. C and D use either Q6_K or Q8_0
depending on the run. The suffixes 6 and 8 below identify these two formats.
Comparing D with C isolates selective execution
on the same packed weights. Comparing D with A includes weight conversion,
changed activation quantization, masking and the custom schedule.

Warm-up compares all vocabulary logits over six tokens, bit for bit.
The native custom dense control must match A. Each B/C/D path must match
its own GGML control computing all rows with the same weights, applying
the corresponding mask and executing the full down projection. Passing
these checks establishes implementation parity for each mask, not
equivalence of a sparse model to A.

## Whole decoder

[Q6_K live runs](mobile/tests/layout-q6.csv) · [Q8_0 live runs](mobile/tests/layout-q8.csv)

Four independent 24-token Think prefixes use the order ABDC, BCAD,
CDBA and DACB. These are different prompts from the offline capture.
Decode seconds sum T2–T24 over the four prompts (92 steps). Each sweep
has its own controls. Positive time changes mean a slower decode.

| Down format | A original | B native sparse | C packed dense | D packed sparse | D vs A | D vs C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q6_K | 10.882 s | 11.590 s | 12.609 s | 11.982 s | +10.11% | -4.97% |
| Q8_0 | 11.727 s | 11.540 s | 12.094 s | 12.230 s | +4.28% | +1.12% |

D was faster than A on zero of four prompts in Q6_K and one of four
in Q8_0. D beat the matched C on two of four prompts in each sweep.
There were two major faults in the Q8_0 sweep's A decode intervals and
none in the other short runs. Even the original A times varied across
sweeps. With only one timing per prompt and method, the measurements
do not establish a reliable full-model speedup or the size of a penalty.
Longer fixed-order runs are used for divergence checks only. The first
long Q8_0 control began near the end of another host job. The fixed-answer
evaluation also shared the host with other checks and is never timed.

### From empty blocks to bytes

Only up and down projections of three layers are candidates for skips.
Every step still needs the entire gate. Even bypassing **every** up and
down weight in these layers would remove only 3.05% of the original
[3,227.42 MiB matrix payload](BANDWIDTH.md).

| Live method | Up rows skipped | Down suffix skipped | Up MiB avoided | Down MiB avoided | Net MiB avoided vs A | Share of model matrices |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 45.47% | 2.97% | 18.22 | 1.74 | 19.96 | 0.62% |
| D6 | 45.47% | 33.09% | 18.22 | 19.34 | 37.57 | 1.16% |
| D8 | 45.59% | 33.28% | 18.27 | 25.19 | 26.21 | 0.81% |

Percentages in the first two columns are local to the three layers.
Each up row holds 1,440 bytes. A suffix block saves 210 bytes per output
row in Q6_K or 272 bytes for eight Q8_0 blocks. There are 2,560 output
rows. Switching to Q8_0 adds 17.26 MiB for the three full down matrices.
We subtract that increase from the Q8_0 savings. All counts describe
logical matrix weights bypassed per step. They do not measure changes
in memory bus traffic, resident pages or file size.

### Prediction checks

On six reference continuations every path is given the same preceding
answer tokens. We exclude T1, leaving 88 positions. Mean negative log
likelihood (NLL) of the reference tokens and mean KL divergence from A
are in nats. The top choice can be unchanged despite different logits.

| Method | Mean NLL | Mean KL from A | Top choices matching A |
| --- | ---: | ---: | ---: |
| A | 0.65096 | 0.00000 | 88/88 |
| B | 0.64985 | 0.00235 | 87/88 |
| C6 | 0.64448 | 0.00190 | 88/88 |
| D6 | 0.65042 | 0.00166 | 88/88 |
| C8 | 0.64216 | 0.00252 | 88/88 |
| D8 | 0.64292 | 0.00284 | 88/88 |

All four 24-token prefixes matched A in B, C6, D6 and C8. D8 changed
the opening wording of the English dialogue prompt from T3. Both sparse
packed methods matched all 88 reference top choices, but their nonzero
KL scores show that full probabilities still changed. The single B
difference was position 9 of the Portugal prompt.

On the additional 128-token workshop problem every modified path first
differed from A at T31, including both dense packed controls. The wording
about the two lathes changed. This does not isolate a unique cause of
the divergence or score a final arithmetic answer. These short generation
checks and the six references are too small to infer broad quality gains.

[Fast answers](mobile/tests/layout-scored.csv) · [Emitted IDs](mobile/tests/layout-answers.csv)

The [Java bridge](mobile/tests/CheckLayoutAbility.java) uses the app's
[question set and grading](mobile/Ability.java), Fast template, fresh
state, original instructions and 24-token limit. There is no forced
continuation. A completed answer must pass the format check as well.
All three paths passed **3/6** on the same items. They produced identical
token sequences on five questions. Each got the red-lathe logic question
wrong and returned `Rame.` instead of the required uppercase `RAME`.
The cut-length problem produced three different incomplete replies at
the limit. None supplied the required 23.5 mm within the budget. This
small check cannot establish general quality parity.

## Isolated FFN replay

[Code](mobile/tests/check-layout-block.cpp) · [Q6_K paired measurements](mobile/tests/layout-q6-block.csv) · [Q8_0 paired measurements](mobile/tests/layout-q8-block.csv)

Each selected layer receives the original normalized FFN inputs from
T2–T24 of the four short prompts. Every method gets the same 92 vectors
per layer, including when a live trajectory would have diverged. The
timed interval includes the gate, SiLU, up projection, product, down
projection and graph scheduling. It excludes input copying, capture,
packing, attention, the residual addition and output selection.

A–D correspond to the live methods. E applies the same up mask as D
but always executes the full down projection. F runs the same packed
weights as C with stock GGML operations. Each input is measured six
times per method in rotating balanced order after a warm-up. On each
round, D must equal E and C must equal F bit for bit at the FFN output.
For each input we also undo the permutation and check all 9,728
product values before the down projection. A must match C and B must
match D exactly at this point.

Median times across inputs, in microseconds per FFN.

| Format | Layer | A | B | C | D | E | F |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q6_K | 2 | 1278.1 | 1330.2 | 1238.0 | 1097.3 | 1106.7 | 1098.3 |
| Q6_K | 3 | 1345.2 | 1431.6 | 1281.8 | 1056.8 | 1109.8 | 1145.5 |
| Q6_K | 4 | 1244.5 | 1452.4 | 1244.6 | 1285.2 | 1191.1 | 1001.2 |
| Q6_K | All | 1283.6 | 1402.5 | 1250.8 | 1126.3 | 1128.8 | 1086.6 |
| Q8_0 | 2 | 1398.9 | 1407.2 | 1664.1 | 1281.8 | 1504.7 | 1708.3 |
| Q8_0 | 3 | 1394.6 | 1492.2 | 1576.1 | 1109.9 | 1397.0 | 1598.9 |
| Q8_0 | 4 | 1362.5 | 1519.2 | 1530.3 | 1465.1 | 1478.2 | 1520.1 |
| Q8_0 | All | 1378.9 | 1480.8 | 1578.8 | 1281.8 | 1459.2 | 1610.5 |

Median paired change in D time and count of faster inputs in parentheses.

| Format | D vs A | D vs C | D vs E | D vs F |
| --- | ---: | ---: | ---: | ---: |
| Q6_K | -13.3% (210/276) | -9.9% (189/276) | +1.0% (123/276) | +1.3% (125/276) |
| Q8_0 | -2.3% (150/276) | -21.7% (250/276) | -13.5% (224/276) | -22.8% (244/276) |

The CSVs store the median of six times in nanoseconds for each input,
plus the relative L2 output errors B/A, C/A, D/A and D/C. A paired
percentage uses the median of per-input time ratios minus one. Repeated
runs can reuse cached weights and do not simulate phone memory pressure.

### Interpretation

The strongest local result is the third FFN. With Q8_0 its median paired
time fell 30.2% against C and 20.4% against A. On the fourth layer D8
instead took 7.7% more time than A. Over all 276 Q8_0 pairs D won 250
against C, but only 150 against A. D8 took 13.5% less time than E8
with identical FFN outputs, isolating the benefit of suffix trimming.

Q6_K also favored the third layer. D6 took 23.0% less time than A
there and won 91 of 92 pairs. Across all three layers, D6 beat the
custom packed dense control C6 by 9.9% but took 1.3% more time than
the stock packed dense control F6. Here the choice of dense kernel
matters enough to reverse the comparison.

There is also a numerical cost. In layer 2, the median relative L2
output difference between D8 and C8 was 8.45%. The calibration budget
applies to the product **before** the down projection on 16 calibration
steps. It cannot be treated as an output error bound. Matching a few
token choices does not remove this risk.

**Decision.** Keep the layout out of Android chat. The third layer is a
useful target for future selective execution tests. A whole-model change
would need to reach a larger fraction of the matrices, demonstrate a
repeatable decoder gain and control output errors. No phone installation
is needed for this experiment.

## Reproduce

From this example directory, follow [the gate study](GATE.md) through
creation of `gate.ids`, `gate.bin` and `thresholds.bin`. The latter two
are native-format temporary data. The capture contains one calibration
prompt followed by four different prompts. The live file contains the
calibration prompt, four further free prompts, six prompt and answer
pairs and the workshop problem. Use the same GGUF, vocabulary, host
GGML build, BUILD variable and JAVA_HOME as that study. Run in Bash.

```bash
set -eu
T=mobile/tests
python3 "$T/learn-layout.py" "$BUILD/gate.bin" "$BUILD/thresholds.bin" \
  "$BUILD/layout.bin" > "$BUILD/layout-blocks.csv"
python3 "$T/learn-layout.py" "$BUILD/gate.bin" "$BUILD/thresholds.bin" \
  "$BUILD/unused-wide.bin" wide > "$BUILD/layout-wide.csv"
for name in check-layout check-layout-block; do
  c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
    -I../../ggml/include -I../../ggml/src "$T/$name.cpp" "$BUILD/libshinkei-ggml.a" \
    "$BUILD/ggml/src/libggml.a" "$BUILD/ggml/src/libggml-cpu.a" \
    "$BUILD/ggml/src/libggml-base.a" -ldl -lpthread -o "$BUILD/$name"
done
args=(think.gguf "$BUILD/thresholds.bin" "$BUILD/layout.bin")
for f in q8 q6; do
  "$BUILD/check-layout" "${args[@]}" "$f" < "$BUILD/gate.ids" > "$BUILD/layout-$f.csv"
  "$BUILD/check-layout-block" "${args[@]}" "$f" < "$BUILD/gate.ids" > "$BUILD/layout-$f-block.csv"
done
javac -encoding UTF-8 -d "$BUILD" mobile/{Bpe,Conversation,Engine,Ability,Parts,OutputLora,PressureGuard}.java \
  "$T/CheckLayoutAbility.java"
ability=(java -cp "$BUILD" it.kasumi.shinkei.CheckLayoutAbility vocab.bin)
"${ability[@]}" > "$BUILD/ability.ids"
"$BUILD/check-layout" "${args[@]}" answers < "$BUILD/ability.ids" > "$BUILD/layout-answers.csv"
"${ability[@]}" "$BUILD/layout-answers.csv" > "$BUILD/layout-scored.csv"
python3 "$T/summarize-layout.py" "$BUILD"
```

[The validator](mobile/tests/summarize-layout.py) also runs without an
argument on the committed CSVs. The GGUF, packed matrices and activations
are never written to the repository.
