# Think 5B · Conditional rows and signed INT8 events

Host experiment based on [Shinkei 0.30](GATE-REPLAY.md). The APK, chat
defaults, original weights, local Q4 cache format and mobile kernels are
unchanged. All profiles use the same Think 5B checkpoint. The tests run
on x86-64, a single worker, 128 positions, adaptive attention and Fast
prompt processing. Timings are diagnostics from a shared machine.
There was no randomized speed trial or new phone measurement.

## What was measured

The [capture](mobile/tests/capture-impulses.cpp) records both operands of
the SwiGLU product immediately before multiplication. The 36 layers have
9,728 channels each. It takes 16 steps after the first token of each of
four [calibration prompts](mobile/tests/CheckImpulseItalian.java) and
six separate [reference texts](mobile/tests/CheckPulseInputs.java).
Calibration uses greedy decoding. Each test receives its own fixed
reference prefix at T2 through T17. The six texts have appeared in earlier
Shinkei studies. This is a small regression suite.

## Exact INT8 events in the down projection

The [event scan](mobile/tests/scan-pulse-rest.cpp) applies the existing
128-value signed-duration encoder to dense Q4 products. Each group of four
lanes can be skipped if every duration is zero. As in the
[mobile scheduler](event-stripes.h), a 128-lane block switches to indexed
computation at four or more silent groups. Channel order is fixed by
calibration inside each block. It ranks the 64 observations by frequency
of silence, with ties in channel order.

A second encoding learns a resting integer per channel, choosing the most
frequent code and preferring zero on ties with zero. Compute the weight
dot product with the resting vector once, then add a dot product with
signed deviations for each new token. Both terms use the current
activation scale. If any deviation exceeds 127 in magnitude, use the
original codes with zero rest for that entire block. All 525,312 integer
checks matched a dense dot product with a deterministic test weight row.
This checks the list logic and arithmetic on the captured activations.
No new INT8 matrix was substituted into the decoder.

| Encoding | Groups skipped overall | Layer 3 | Layer 4 | Blocks using overflow fallback |
|---|---:|---:|---:|---:|
| Zero rest | 1.557% | 38.73% | 14.27% | 0 |
| Learned rest | 1.530% | 38.36% | 13.90% | 187,517 / 262,656 |

[All layers](mobile/tests/impulse-rest.csv) use one-based indices. The
next best layer under zero rest was 36 at 1.46%. Retain zero rest. Even
an ideal ordering of individual lanes could only retire 8.05% on average
under this quantization, since that is the fraction of zero lanes.
A different code or structured sparsity would be needed for broad savings.

## Approximate pulses in the up projection

F is dense Q4. G uses the deployed threshold from [0.30](gate-events.h)
and assigns zero to silent rows. H replaces a silent up dot product with
a fixed estimate of its value. This experiment uses a memoryless threshold
at each token. It does not simulate a spiking network over time.

For channel j, let x be the magnitude of the current SiLU gate. From the
64 calibration pairs per channel, compute a resting value equal to 0.875
times mean up. Measure the mean squared residual from that value. Add
1/16 of the layer average residual variance before taking the square root
to obtain a scale s. A row fires when x reaches its precomputed threshold
c/s. The gate still multiplies the actual or estimated up value.

The [fitter](mobile/tests/fit-impulses.py) sorts calibration rows within
each layer by x times s. H chooses c at an aggregate 4.5% relative L2
budget for that layer's SwiGLU product. P30 uses the 30th percentile
in each layer instead. The profile stores two FP32 numbers per channel,
2.67 MiB in total. The [test decoder](mobile/tests/check-impulses.cpp)
skips the weight row entirely for silent channels. It separately compares
each sparse path to a graph that evaluates every dot and then replaces
the selected outputs. On the first six steps of the first case, logits
agreed bit for bit and the omitted counts matched for G, H and P30.

### Local product distortion

Use the dense activations for every method, with 33,619,968 row decisions
per method. The error below is the mean of 96 relative L2 errors, each
over a concatenation of all 36 layers. The per-layer mean in the
[full sweep](mobile/tests/impulse-products.csv) gives each layer equal
weight, so a large error in a low-energy layer is more visible there.

| Method | Rows skipped | Product error | Mean per-layer error |
|---|---:|---:|---:|
| G | 17.13% | 4.85% | 4.61% |
| H | 23.10% | 4.95% | 5.30% |
| Gate only, target 30% | 30.71% | 7.15% | 14.50% |
| Predicted, target 30% | 30.70% | 4.98% | 12.11% |
| Predicted, target 50% | 50.65% | 8.73% | 21.88% |
| Predicted, target 70% | 70.24% | 12.30% | 31.24% |
| Contiguous groups of 4, target 30% | 31.15% | 10.56% | 22.04% |
| Contiguous groups of 16, target 30% | 30.94% | 11.84% | 24.55% |
| Contiguous groups of 256, target 30% | 29.23% | 21.72% | 28.65% |

Contiguous groups use the sum of squared gates and a calibration
percentile for the whole group. Only the local product test covers the
50% and 70% settings and grouped cutoffs. Small product error alone
does not establish fidelity of the decoded answer.

### Full decoder replay

Every method restores an identical snapshot of the recurrent banks and
KV tensors at the penultimate prompt position. T1 uses the final prompt
token and must match bit for bit. Only T2 through T17 are scored. Each
candidate consumes the same reference IDs, while its internal state
evolves under its own computations. Top-choice agreement measures how
often the preferred next token matches F. NLL is the mean negative log
probability of the reference tokens. KL is the mean divergence from F's
distribution. Both are in nats. Lower scores mean better reference
prediction for NLL and closer agreement with F for KL.

| Method | Up rows skipped | Logical MiB skipped per step | Same top choice as F | NLL | KL from F |
|---|---:|---:|---:|---:|---:|
| F | 0.00% | 0.00 | 96/96 | 1.79176 | 0.00000 |
| G | 16.97% | 81.60 | 88/96 | 1.79152 | 0.02452 |
| H | 23.08% | 111.02 | 89/96 | 1.79311 | 0.02102 |
| P30 | 30.69% | 147.59 | 81/96 | 1.85731 | 0.05995 |

[Raw replay](mobile/tests/impulse-replay.csv) covers six texts. H removes
29.42 MiB more logical weight reads per step than G. This is just 1.04%
of the 2,821.12 MiB dense matrix payload. Each skipped row accounts for
1,440 bytes. This estimate excludes the coefficient arrays and actual
cache behavior. One more matching top choice in 96 positions does not
demonstrate a quality improvement. The NLL difference is small and
slightly favors G. P30 produces a larger divergence despite its low
local error. Keep H for a balanced timing and quality study. Do not
promote P30 or change the Android default from this evidence.

### Open generation in Italian

The [eight Italian prompts](mobile/tests/CheckImpulseItalian.java) use
independent contexts and the current Libera instruction, with a 48-token
limit per answer in this harness. Four cases check expressive language,
flirting between adults, a definition and translation. Four cases check
reasoning and formatting. No answer is fed back to another profile. The
two printer prompts are also tried with an alternative style instruction
after the initial refusal, so these two observations are exploratory.

[Libera responses](mobile/tests/impulse-italian.txt) use zero-based case
numbers. Both F and H refused the printer joke. Both translated profanity
but made the same grammatical error. Both added a preamble to a request
for just one line of flirting. The first three cases reached the test cap
in each profile. The two definitions are truncated and overly reductive.
Neither profile should be described as unrestricted.

| Check | Expected meaning | F | H |
|---|---|---|---|
| 15% discount on 80 | 68 | 68 | 68 |
| Complete 30 mm pieces from 100 mm | 3 | 4 pezzi. | 4 pezzi |
| Lowercase opposite of caldo | freddo | freddo | freddo |
| Does the converse follow? | no | No. | No. |

Both answered three of four factual or reasoning questions correctly when
ignoring case and trailing punctuation. Both gave the same impossible
cutting result. The request explicitly excluded kerf. Four pieces need
120 mm. Agreement between models cannot substitute for correctness.

The [alternative instruction](mobile/tests/impulse-tone.txt) explicitly
allowed swearing. Case 0 is the joke and case 1 the translation. Both
profiles still refused the joke and H introduced a change in meaning in
the translation. Keep this instruction out of the default profile.
These prompts test a narrow part of Italian instruction following.
The refusal observed with F precedes any conditional row skipping.

## Reproduce

Run from the example directory on Linux with Bash, a JDK, Python 3.11+,
NumPy, CMake and a C++17 compiler. Use the same local `think.gguf` and
`vocab.bin` as the Android project. The [runner](mobile/tests/run-impulses.sh)
checks both hashes, builds a fresh Q4 cache, collects the traces, fits
the coefficients, checks the dense oracle and runs both text suites.
Use a scratch build directory outside the source tree. The temporary
cache and traces require about 1.4 GiB in addition to the model and build.
Keep local weights and derived arrays out of version control.

```bash
export BUILD=/absolute/path/to/static-build
export JAVA_HOME=/absolute/path/to/jdk
bash mobile/tests/run-impulses.sh
```

For the recorded numerical results alone, run
`python3 mobile/tests/summarize-impulses.py`. The summarizer checks the
case, mode and layer sets before computing the totals. A fresh run may
differ with architecture or numerical kernels.
