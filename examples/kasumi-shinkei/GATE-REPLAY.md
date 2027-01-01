# Shinkei Lab 0.30 · Measuring the cost of conditional rows

## What the two comparisons answer

F and G use the same local Q4_K replacements. F evaluates every row.
After the first output token, G omits up-projection rows selected by
the existing [threshold rule](GATE-EVENTS.md). The thresholds and the
chat kernels are unchanged. Comparing G directly with F isolates the
incremental effect of the rule. A separate original-profile run has
different input and cache settings and is unsuitable as a paired baseline.

### Isolated measurement

The [native sampler](gate-sample.h) reads columns 5–8 of the first real
eight-token Q4 prompt block at all 36 layers. It copies FP32 inputs and
SiLU gate values before the up projection can reuse their storage. Each
pair gets identical inputs, model rows and gates. One warm-up per mode
is excluded. The four measured pairs run FG, GF, GF, FG. Each pass spans
36 up projections. Both paths use the same five-thread pool and the same
Q4_K dot product as chat. The conditional path uses the production event
callback. Timings omit gate generation, attention, the down projection,
the vocabulary head and the validation scan.

The check requires every active value to equal its dense counterpart and
every silent value to be zero. It also checks the event count. The L2
number is the mean of four relative errors in the gated product, with
each position concatenated over the 36 layers. It cannot establish the
quality of a generated answer. The timing summary requires at least three
pairs with zero recorded major faults, stable sampled thermal state and
coverage of both orders. The isolated result is sent to the main process
before decoding starts. Collecting these inputs still requires reading
the body weights once.

### Whole decoder

The [Java worker](mobile/GateTest.java) uses one disposable CPU engine
and the existing Q4 cache format. The same mapped weights back two
schedules. F bypasses the conditional schedule, G selects it after T1.
Each run clears the recurrent state, written attention rows, event counters
and prefix. The fixed prompt has 22 tokens. Each pass generates 16
predictions and feeds the same prescribed continuation to the next step
even after a different prediction. The last occupied position is 36 when
counting from zero.

Only the T2–T16 intervals contribute to throughput. The report requires
repeatable within-profile choices, equal first choices and stable skip
counts. A clean pair requires both passes to have the same valid sampled
thermal status and zero measured major faults. A single clean pair can be
inspected but is labelled uncertain. The two-order average is suppressed
if the thermal status differs. No partial throughput is extrapolated from
a protection stop. Top-choice agreement is descriptive. These are repeated
measurements on a single text.

The 128-position probe reserves 310,407,424 persistent tensor bytes versus
383,868,672 at 1,024 positions on the tested builds. The difference is
70.06 MiB. This excludes the weights, graph workspaces, threads and sampler
scratch, so it is not a measurement of peak Android RAM. The attention
window is still 128 positions. Chat capacity and the 512-token generation
budget are unchanged. There is no assumption that the entire Q4 model
will fit on every device.

## Verification

- [Replay parity](mobile/tests/check-gate-replay.cpp) compares the four
  shared-engine passes with fresh 1,024-position controls. On the first
  CheckPulseInputs fixture all 64 predictions, 9,723,904 logits, recurrent
  banks and corresponding KV slots matched bit for bit within each
  profile. Both G passes omitted 886,955 rows. F omitted zero.
- [JNI integration](mobile/tests/CheckGateTest.java) covers both schedules,
  cache reuse, interruption during sampling and before generation, invalid
  targets, single-pair reporting and partial checkpoints. The synthetic
  [guard test](mobile/tests/CheckPressure.java) reproduces a pause at T3
  with a qualifying T2. It also checks a single slow interval in isolation.
- On ARM64 under emulation the native sampler passed all row checks.
  The existing ARM regression compared 45,696 Q4 dots and 350,208 gate
  rows. A two-step A, F, G smoke test reproduced the earlier ARM64 output
  stream exactly. Emulation is used for correctness alone.
- [Free chat test](mobile/tests/CheckLongQ4.java) reached 512 visible
  tokens with G, five threads and 1,024 slots on the local x86-64 build.
  EOS may end other responses sooner.

## Repeated local measurements

Three sequential JVM test runs used the pinned 5B file and a prebuilt
cache on x86-64. The Java memory and thermal callbacks supplied fixed
values for testing. The measured intervals had zero recorded major faults.
Each row repeats the same sea-salt prompt. The middle four columns give
T2–T16 rates in tokens/s. The last two columns give mean up-projection
time in ms per position from the separate prompt sample.

| Run | F first | G second | G third | F last | F up | G up |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 12.66 | 13.23 | 11.64 | 10.25 | 11.64 | 14.79 |
| 2 | 9.30 | 9.36 | 10.86 | 10.94 | 15.23 | 15.79 |
| 3 | 13.98 | 11.35 | 11.39 | 9.14 | 10.66 | 12.45 |

G skipped 16.9% of the up rows during the fixed continuation. It agreed
with F on 14 of 16 choices. G won four of six whole-decoder pairs.
Its average rate was roughly 2.4% higher, while the paired changes ranged
from −18.8% to +24.6%. This spread precludes a reliable speed claim.
In the isolated prompt sample G skipped 16.5% of rows with 4.14% mean
relative product error and took longer in all 12 pairs. These samples
use different activations from the continuation. Neither measurement
predicts latency on physical ARM hardware. The chat default stays A.

Use the [reproduction commands](GATE-EVENTS.md#reproduction) to build the
JNI tests, Q4 cache and native reference comparison.
