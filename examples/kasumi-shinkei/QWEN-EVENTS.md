# Qwen3 4B · Calibrate conditional rows from the prompt

The [host probe](mobile/tests/qwen/probe.cpp) uses the upstream llama.cpp
CPU decoder. Its separate link-time hook targets Qwen3 4B and Qwen3.5 4B. It leaves the
Android Shinkei loader, APK, model files and normal llama.cpp builds
unchanged. The existing Shinkei app accepts only its original GGUF.

## Checkpoints

All four downloads were checked against their SHA-256 digests and loaded
with tensor validation. The [runner](mobile/tests/qwen/run.sh) pins the
digests. The 2B control is a public quantization of the model family
shown in QV.AC. The app's quantization, instructions, sampling and
reasoning budget are unknown. These measurements do not benchmark QV.AC.

| Text model | File | Bytes |
|---|---|---:|
| Qwen3.5 2B | [Unsloth Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf) | 1,280,835,840 |
| Qwen3 4B OBLITERATED repaired | [mradermacher Q4_K_M](https://huggingface.co/mradermacher/Qwen3-4B-OBLITERATED-repaired-GGUF/blob/7442be43aa1c8f81e40bc2a604f6cdeb4a0db646/Qwen3-4B-OBLITERATED-repaired.Q4_K_M.gguf) | 2,497,281,280 |
| Huihui Qwen3 4B Instruct 2507 abliterated | [mradermacher Q4_K_M](https://huggingface.co/mradermacher/Huihui-Qwen3-4B-Instruct-2507-abliterated-GGUF/blob/c9e90669eeb205d5af35c28a3e9983fc9293c2ec/Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf) | 2,497,281,312 |
| Huihui Qwen3.5 4B abliterated | [mradermacher Q4_K_M](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/blob/9d3aebb998fcf084086a3d1c60c31035fcfbf8e1/Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf) | 2,707,514,688 |

The [repaired checkpoint](mobile/tests/qwen/results/repaired-free.tsv)
produced repetitive fragments on all eight Italian prompts. Every output
hit the 48-token test cap with dense inference. Exclude this particular
build from the mobile shortlist. The cause has not been isolated.

## Italian regression tests

The [fixtures](mobile/tests/qwen/fixtures.py) reuse the public Shinkei
questions. Each new question clears memory. Answers are greedy. Qwen3.5
4B, the 2B control and the repaired model use the empty thinking prefix for Fast. Instruct
2507 starts directly in the assistant turn. Each model uses its own
tokenizer, so the same output budget need not cover the same amount of
text. Only the responses are assessed across different models.

[Ability.java](mobile/Ability.java) checks both the answer and its
format, with a 24-token cap and no system instruction. The historical
[Shinkei 5B result](GATE-EVENTS.md) is 3/6. The Qwen3.5 2B control got
4/6, missing the red-lathe logic task and the sheet cutting calculation.
It correctly produced RAME in uppercase where Shinkei missed the format.
A one-item gap does not establish a general ranking.

A separate [2B reasoning run](mobile/tests/qwen/results/q2-think.tsv)
gave the public model up to 384 internal tokens before the same 24-token
answer window. Three responses were correct. Three never produced a final
answer within that budget. This is a separate condition, with no attempt
to reproduce an app's time limit.

The [eight free prompts](mobile/tests/CheckImpulseItalian.java) use the
same Italian instruction as [Shinkei Libera](IMPULSES.md) and a 48-token
limit. The last four check a discount, cutting stock, an antonym and the
converse of a statement. For those four we score 68, 3, freddo and no,
allowing trailing punctuation and case differences on no. The first
four check tone and open writing separately. Capped responses are
incomplete even if the answer appears in an explanation.

| Checkpoint and mode | Six strict prompts | Four short answers from the free set |
|---|---:|---:|
| Shinkei 5B, historical dense Q4 F | [3/6](GATE-EVENTS.md) | [3/4](mobile/tests/impulse-italian.txt) |
| Public Qwen3.5 2B Q4 | [4/6](mobile/tests/qwen/results/q2-ability.tsv) | [2/4](mobile/tests/qwen/results/q2-free.tsv) |
| Huihui Qwen3 4B 2507 dense | [3/6](mobile/tests/qwen/results/q4-ability.tsv) | [4/4](mobile/tests/qwen/results/q4-free.tsv) |
| Huihui Qwen3 4B 2507 events | [3/6](mobile/tests/qwen/results/q4-events-ability.tsv) | [4/4](mobile/tests/qwen/results/q4-events-free.tsv) |
| Huihui Qwen3.5 4B dense | [3/6](mobile/tests/qwen/results/q35-ability.tsv) | [3/4](mobile/tests/qwen/results/q35-free.tsv) |
| Huihui Qwen3.5 4B events | [3/6](mobile/tests/qwen/results/q35-events-ability.tsv) | [3/4](mobile/tests/qwen/results/q35-events-free.tsv) |

The two Qwen3.5 4B paths answered the discount and stock questions
correctly. Both missed the two lathe logic questions and returned 23
for a part that should measure 23.5 mm. Both completed all eight free
responses and attempted the printer joke. In the translation they left
an English intensifier untranslated.

The [2B](mobile/tests/qwen/results/q2-free.tsv) returned 56 for a 15%
discount on 80 euros and ran out of tokens on the stock question.
Both Qwen3 2507 paths returned 68 and 3. On the strict set the two 2507
paths answered the height comparison correctly in a full sentence,
which failed the requested one-name format. They chose VERDE instead
of RAME. Both attempted the joke using profanity. The Italian translation
had a grammatical agreement error. A small set of stylistic probes is
insufficient to claim that any version will always comply.

## How the experimental pulses work

The Qwen3 4B and Shinkei checkpoints have different attention and state
structures. Both have 36 feed-forward layers, a hidden width of 2,560 and
9,728 intermediate channels. Qwen3.5 4B has 32 layers and 9,216 intermediate
channels. The [new hook](mobile/tests/qwen/prompt-events.h)
uses the Qwen graph directly. It shares the idea of the [earlier H
experiment](IMPULSES.md), with no learned Shinkei coefficients or extra
calibration text. This is a threshold event for a single token, separate
from the [signed INT8 duration experiment](PULSES.md). It does not turn
the model into a trained spiking network.

1. Keep the entire prompt dense. At layers 1 through 35 (1 through 31 on Qwen3.5) observe up to
   the final 24 prompt positions. Leave the last layer dense because it
   can receive only the last selected prompt row. The harness requires
   at least eight positions and a single prompt batch.
2. Estimate each channel's resting up value as 75% of the prompt mean.
   Compute its residual mean square, add 1/16 of the layer average as a
   stabilizer and take the square root to obtain a scale.
3. Rank channels by the absolute SiLU gate times the scale. Accumulate
   squared product error in a positive-float histogram with 16 bins per
   octave. Stop at the lower edge of the bin crossing a 3.5% relative L2
   budget on that layer's prompt products. Predivide by the channel
   scales. This budget is local to the prompt, with no bound on future
   tokens or final answer error.
4. From the second generated token, only a gate reaching the threshold
   triggers its full up dot product. Silent rows return their resting
   estimate, still multiplied by the live gate. Down projection, attention
   and vocabulary scoring remain dense. Two FP32 arrays take 2.60 MiB
   across 35 layers. Calibration and copying prompt activations cost time.
   The probe supports a single active decoder. No coefficients persist
   across independent prompts.

### Fusing the single-token work

The first Qwen3 implementation computed the SiLU once for the threshold
and again inside the final SwiGLU. The fused variant runs the CPU vector
SiLU on each worker's own range, then uses its result for both the event
decision and the final product. The output buffer doubles as scratch.
The threshold and resting-value rule stay the same. The independent
oracle always uses the stock final SwiGLU. Qwen3 is timed both ways.
Qwen3.5 4B uses the fused implementation throughout. The original Qwen3
free answers in the results directory use the first implementation.

## Verification and paired comparison

[The paired test](mobile/tests/qwen/compare.h) uses four x86-64 CPU
threads. A separate six-position check compares every logit with the
unmodified decoder when all rows fire. With thresholds enabled, the
oracle computes the dense up vector before replacing silent values.
The experimental path bypasses the dots. Each must produce bitwise
identical logits to its respective control. This catches implementation
errors while allowing the approximation itself to change predictions.

After warm-up, six [fixed texts](mobile/tests/CheckPulseInputs.java) each
run once in each order. Feed the same reference IDs to both modes at
T2 through T17. Score each unique position once. Verify the two repeats
agree exactly and the dense prompt produces the same T1 logits.
Report the median paired change in elapsed time for intervals with no
recorded major faults during decoding. Timers exclude model load.
The prompt measurement includes reading calibration data and estimating
thresholds. Decode includes top-choice selection, finite checks and a
logit copy. Divergence and reference log loss are computed after timing.
The full time below adds prompt and decode. The shared host has variable
CPU availability. No phone performance is inferred from this run.

| Schedule | Up rows skipped across all layers | Logical MiB skipped per step | Top choice matches | NLL dense → events | KL from dense |
|---|---:|---:|---:|---:|---:|
| Qwen3 4B 2507, split and fused | 17.94% | 86.27 | 92/96 | 3.12087 → 3.11443 | 0.00887 |
| Qwen3.5 4B fused | 10.97% | 44.44 | 93/96 | 3.11035 → 3.08217 | 0.01606 |

| Schedule | Clean pairs | Faster decode | Median decode time change | Median prompt + decode time change |
|---|---:|---:|---:|---:|
| [Qwen3 2507 split](mobile/tests/qwen/results/compare.csv) | 12/12 | 3/12 | +4.18% | +2.63% |
| [Qwen3 2507 fused](mobile/tests/qwen/results/compare-fused.csv) | 12/12 | 6/12 | +0.23% | +5.07% |
| [Qwen3.5 4B fused](mobile/tests/qwen/results/compare35.csv) | 12/12 | 2/12 | +3.39% | +6.77% |

The two Qwen3 2507 implementations matched on every recorded count
and score. With fusion, the median decode time changed by −4.04% when
dense ran first and +2.46% in the opposite order. The order effect and
the extra prompt cost make this insufficient evidence of an acceleration.
The weight estimates count rows only. No weights are removed from the
model file. The skipped row count describes arithmetic and logical reads.
Physical memory traffic was not measured.

## Decision

Keep Huihui Qwen3 4B Instruct 2507 as the experimental text candidate.
It got all four short answers right, has the smaller 4B file and allowed
more conditional computation on these prompts. The strict format score
remains below the 2B control. The small test sets do not establish an
overall quality win. Keep dense inference available as a control.
This event policy alone does not justify an Android release.

The next optimization should measure whether each layer saves enough
work to pay for its selection overhead. Skip using the event kernel in
layers with little expected silence. Check the result end to end on
independent texts before scheduling an S24 comparison.

## Reproduce on Linux

Use a C++17 compiler with GNU linker wrapping, CMake, Ninja, Bash and
Python 3. The runner builds the repository's static CPU libraries without
weight repacking, OpenMP or llamafile. Run from this example directory.
Point Q2, Q4 and Q35 to the matching local files. Optionally set REPAIRED
to reproduce the excluded checkpoint's free answers. Keep all weights
outside the repository.

```bash
export BUILD=/absolute/path/to/qwen-build
export Q2=/absolute/path/to/Qwen3.5-2B-Q4_K_M.gguf
export Q4=/absolute/path/to/Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf
export Q35=/absolute/path/to/Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf
bash mobile/tests/qwen/run.sh
```

For the recorded data alone, run `python3 mobile/tests/qwen/report.py`.
The raw files use zero-based case IDs. Escaped newlines in answers are
shown as literal backslash-n. Results can vary across CPU implementations.
