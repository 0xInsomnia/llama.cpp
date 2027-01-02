# Kasumi Shinkei · Android Lab

[Huihui, HauhauCS e Deckard · confronto sul motore della 0.36](MODELS.md)

## Android 0.36 · Italian instructions and optional scene notes

[Prompt editor, behavior and host checks](PROMPT.md). Same Qwen and 5B model files.

## Android 0.35 · Vector calibration and longer text reuse

[Changes, costs and host tests](STARTUP.md). The same Qwen files work across both versions.

## Android 0.34 · Selective vocabulary in Italian text mode

[How it works, checks and limitations](LEXICAL.md). Dense remains the default.

## Android 0.33 · Text session reuse and pulse comparison

[Setup, measurements and checks](SESSION.md). This in-place Lab update reuses the same model downloads.

## Android 0.32 · Recent turns, context sizing and Italian vocabulary

[Update notes and host checks](DIALOGUE.md). This update reuses the 0.31 private Qwen files and signing identity.

## Android 0.31 · Offline text and image input

[Setup, measurements and build instructions](VISION.md) for Huihui Qwen3.5 4B with optional selective events. The 5B workflow remains available below the Qwen button. Building this release also requires QWEN_LIB.

## SpikingBrain 2.0 Think on GGML

Experimental CPU decoder for one 5B text checkpoint. This example builds
separately from llama.cpp. Only the Shinkei loader understands this GGUF
profile. The rest of llama.cpp is unchanged.

- 36 layers, 815 tensors. The 26 hybrid blocks use recurrent state and a
  128-token sliding window. The global layer and the 9 MoBA layers use causal
  attention within a single 4,096-token chunk. Longer contexts are rejected.
- One sequence, batched prompt processing and single-token greedy decoding.
  The host CLI handles one turn. No NPU or multi-chunk routing.
- The offline APK targets ARM64 with dot product instructions, Android API
  28+ with automatic or fixed CPU profiles. It declares no
  network permission. It uses the same model files as v0.1.

[Temporal reuse study](TEMPORAL.md) · Host-only measurements of repeated
INT8 values, exact updates and threshold approximations on Think 5B.

[Threshold pruning study](PRUNING.md) · Free generation, held-out token
probabilities and isolated timings at layers 3 and 4.

[Weight traffic and two-stage selection](BANDWIDTH.md) · Host-only matrix
inventory, Q4_K sensitivity and greedy vocabulary shortlisting.

[FFN gating study](GATE.md) · Selective up-projection rows, trailing zero
blocks and short versus longer greedy continuations on the host.

[FFN channel layout study](LAYOUT.md) · Physical channel reordering,
paired Q6_K and INT8 measurements, live decoding and Fast answers.

[Attention cache study](WINDOW.md) · In-place value updates, skipping masked
positions, bitwise comparisons and full-model CPU measurements.

[Qwen CPU study](QWEN-EVENTS.md) · Prompt-calibrated pulses for two 4B models,
Italian answers and a separate Qwen3.5 2B control. Host only.

[Impulse study](IMPULSES.md) · Silent INT8 groups, resting values,
conditional Q4 rows and Italian generation checks. Host only.

## Android 0.30 · Shinkei Lab

Version code 33 supports two installation paths. Use
`SHINKEI_LAB_UPGRADE=1` when packaging with the original Lab signing
identity to update `it.kasumi.shinkei.lab` in place over 0.6 through 0.29.
Keep the old app installed and leave its verified GGUF in place. If
document access was revoked, select the existing file again.

With the flag unset the development build retains the separate
`it.kasumi.shinkei.lab.next` ID. It can coexist with the original
Lab and needs its own document access. Keep signing keys and passwords
outside Git.

### Q4 comparison in 0.30

Choose **F / G · Impulsi Q4 → Avvia**. The same test is accessible in
**Benchmark**. The benchmark uses the GGUF source selected for chat.
The original A control remains available separately. Its first pass can
no longer block the paired Q4 comparison. Neither chat settings nor
chat prompts are part of the test.

1. Open a single CPU engine with five threads and 128 positions. Verify
   the private Q4 cache once and reuse the same mapping for all passes.
2. Run an eight-token prompt block and capture four inputs at each of
   36 layers. Time only the up projections, with every output checked
   against a dense result masked by the same threshold. Save a checkpoint.
3. Run **F, G, G, F** with fixed inputs, resetting all state on each pass.
   Measure 15 decode intervals per pass. The report lists any unusable
   pairs separately. A single clean pair is marked uncertain.
4. Read the last available report in **Memoria → Ultima prova F / G**.
   A guard pause preserves completed measurements, the RAM margin,
   resident mapping sizes when available, and token-level body and output
   timings for a partial decode. The app does not retry automatically.

See [the methods and verification notes](GATE-REPLAY.md). The shorter
reservation only affects this fixed workload. A Fast chat still allows
up to 512 generated tokens.

### Q4 weights and threshold events in 0.29

A remains the default. The Android arm64 dot-product build now accumulates
Q4_K group contributions in vector registers before reducing to scalars.
This applies to the original Q4_K matrices as well. See the [checks and
measurements](GATE-EVENTS.md) for what was verified on ARM and on the host.

Tap **Chat · A · Originale** to select F or G for this session. They use
the same Q4_K replacements for 99 Q6_K matrices. G also tests a threshold
in the up projection of every FFN after T1. Both can change answers versus
A. F and G share a private 886.5 MiB cache. Allow 951 MiB free and keep
the app open while it is being built. The verified model stays in place.
Long-press the chat profile button to remove the Q4 cache separately
from the INT8 cache. Switching profiles releases the open engine.

The former A / F / G test was replaced by the paired Q4 comparison in
0.30. **Cache leggera** still measures synthetic attention only.

### Live INT8 events in 0.28

Fast now permits up to 512 generated tokens. Both capacity selection and
decoding use the same output budget. A short chat normally reserves 1024
positions. At this size persistent FP32 tensors use about 40 MiB more
than at 512 positions. EOS can end a response sooner. The input history
limit of 1024 tokens and the handling of truncated turns are unchanged.

Tap **Chat · A · Originale** to choose **E · Impulsi INT8 · livelli 3 e 4**
for live chat or **D · INT8 denso · livelli 3 e 4** for its matched control.
Both are optional CPU profiles. They use wide prompt blocks, FP32 state,
no output adapter and about 48 MiB of additional packed weights in RAM.
The prompt and first choice retain the standard projections. The selected
two FFN projections change from the second token on. Tap the response
statistics to see the actual visited steps and skipped groups per layer.
The **Test impulsi** button still opens a separate diagnostic.

The [full decoder comparison](PULSES.md) found no consistent speedup.
Keep A for ordinary use. D and E are useful for comparing computation
on the same INT8 weights. The conversion can change answers versus A.

### Chat prompt processing in 0.27

Standard CPU chat with the original weights and FP32 state uses 8, 4
and 2 input tokens per block. The chat label shows **Prompt 8/4/2**.
The end-of-turn report counts each block size. Use **Memoria** →
**Prompt A · Torna ai blocchi da 4** to switch back. FP16 state, profiles B and C,
Vulkan, benchmarks and the CLI retain the previous prompt processing.
See [prompt measurements](PROMPT.md) for the full GGUF replay and the
ARM64 projection checks. No new GGUF download is needed.

### Adaptive attention in 0.26

The standard and compact chat paths use D. Each layer updates one value
slot directly. Through the first three quarters of its window, the layer
skips unused key positions and unused groups of 128 value positions (C).
Above that threshold it uses the standard full GGML products (B).
The 26 local rings and ten full windows switch independently. An absolute
position keeps a wrapped local ring in B until reset. The original weights,
tokenizer, adapter and FFN math remain unchanged. The threshold is an
experimental choice. See the [adaptive replay](ADAPTIVE.md) for paired
timings, parity checks and limitations.

### Lightweight attention comparison

Select **Cache leggera · B / C / D** on the main screen. This closes the
active engine and runs the production attention graph with synthetic
inputs in the isolated service. No document, vocabulary or model is
opened for this test. The conversation is preserved. No retry follows
an interruption.

Twelve cases include the original eight workloads and four additional
ones near the change of method. The CPU test uses five threads and all
six orders of B, C and D. Each triplet shares a worker pool. Version
0.27 rotates the allocation order independently of execution order. The timer
covers 12 positions including input and output copies. Setup, one
warm-up, comparisons and reporting are excluded. The JNI check compares
each output byte including warm-up, failing on any discrepancy.

The service checks memory, cancellation and thermal state around each
triplet. A major fault in any method, missing readings or thermal drift
removes that triplet from timing statistics. The report retains the
remaining cases, excluding a case from the summary if fewer than four
triplets survived. Every completed case is checkpointed. The case deltas
are medians of paired changes relative to C. The summary takes medians
separately where D uses B, remains on C or crosses the threshold.
The C-only group includes measurement noise and dispatch overhead.
Version 0.27 reports separate win counts and the independent B comparison
for the direct cases. It keeps the C-only controls out of the B wins.

### Full model comparison

To compare both versions in one install, choose **Benchmark** →
**Cache completa · 0.23 / 0.26** → **Avvia**. The app alternates the
order in two pairs of CPU runs, compares all 16 token IDs per run and
checks thermal readings, stalls and major faults. This test runs in the
probe process using the selected GGUF document. The pressure guard is
unchanged. This short workload stays below the adaptive threshold.
If the guard pauses the full comparison, an extra checkpoint records
the available memory margin, mapped model residency when readable and
per-token timings and major faults split between layers and output. It
includes the interrupted projection when available and suppresses speed
claims for incomplete trials. See [measurements and
reproduction instructions](WINDOW.md).

### Direct recurrent updates and adaptive INT8 events

The standard FP32 CPU path updates the shared and two routed banks in
place across 26 layers. Routing and model weights are unchanged. Compact
FP16 retains the previous implementation. The adaptive INT8 kernel in profile E
also runs during chat. Its arithmetic is exact relative to dense INT8
with the same quantization and ordering, not necessarily to Q6_K.

`shinkei-active` compares the packed and direct graphs bit for bit at
1, 4, 5 and 6 threads over 68 steps each, including ties and zero inputs.
It checks all bank IDs, outputs and the entire state. `shinkei-spikes`
tests 330 permuted tiles. Both passed on x86-64 and under ARM64 emulation.
Emulation timings are unsuitable for phone performance estimates.

#### Reproduction on a Linux development host

The standard CPU chat and both lab experiments are separate. Before 0.24, at 512
slots the standard FP32 graph scratch allocation dropped from 26,089,984
to 4,558,848 bytes. The persistent allocation stayed at 341,880,000 bytes.
For the direct update comparison, use `mobile/tests/CheckDecodeSpeed.java`
with the Lab vocabulary as argument and the pinned GGUF on stdin. Load
one JNI library per JVM. After warm-up, alternate old and direct builds in
ABBA BAAB order. On one x86-64 host with five threads and four runs per
build, median time between the first and last of 32 tokens was 3.747 s
versus 3.180 s. All eight token sequences matched. This comparison used
the standard FP32 path before any lab-only prefix tests.

To inspect the 36 down projections, compile `mobile/tests/CheckEventInputs.java`
alongside the tokenizer and run it with the vocabulary as argument. Pipe
its output into the host diagnostic below. From this example directory,
set BUILD to the static CMake build directory (OpenMP off) and JAVA_HOME
to the JDK root.

```sh
c++ -O3 -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
  -I../../ggml/include mobile/tests/check-events.cpp \
  "$BUILD/libshinkei-ggml.a" "$BUILD/ggml/src/libggml.a" \
  "$BUILD/ggml/src/libggml-cpu.a" "$BUILD/ggml/src/libggml-base.a" \
  -ldl -lpthread -o check-events
./check-events model.gguf < prompts.ids > counts.csv 2> timings.log
```

The CSV contains counts on T17–T32. Divide quartet counts by 32 times
the block count. The upper bound allows a new permutation per block and
input, ignoring its cost. On three Think prompts only layers 3 and 4 had
a mean prefix above 5% (30.54% and 14.74%). The mean across all layers
was 1.32%. These inputs are exploratory. Performance on other inputs or
architectures can differ. The diagnostic recomputes the order and counts
independently, checks them against the lab code and runs balanced pairs
for layers 3 and 4. Each PAIR row contains prompt, layer, held-out index,
B1/C1/B2/C2 nanoseconds, major faults, skipped quartets and first method.
In a five-thread x86-64 run the median paired time change over the 48
held-out inputs was -25.24% at layer 3 (48 wins) and -13.04% at layer 4
(45 wins). All 768 INT8 output pairs were equal. These are isolated
down projections with packing excluded. The scan used the same prompts
for layer selection, so this is not an independent generalization test.

#### Full generation and original-format diagnostics in 0.23

Build `mobile/tests/check-live.cpp` and `mobile/tests/check-native-groups.cpp`
with the same host command as check-events, replacing the source and output
names and adding `-I../../ggml/src`. Both accept token IDs on stdin. The first
line warms up check-live and calibrates the separate check-native-groups
diagnostic. The remaining lines supply independent prompts.
With compiled test classes and the Lab vocabulary, reproduce the inputs with

```sh
java -cp "$BUILD" it.kasumi.shinkei.CheckEventInputs vocab.bin \
  "Conta da 1 a 30." \
  "Come si misura un diametro interno con un alesametro?" \
  "In una scatola ci sono 18 matite. Quante matite ci sono in 7 scatole?" \
  "Descrivi un tramonto in montagna in cinque frasi." > live.ids
./check-live model.gguf --verify < live.ids
./check-live model.gguf < live.ids > live.csv
./check-native-groups model.gguf < live.ids > native.csv
```

The host test lets each method generate freely for 32 tokens, resetting
state before each pass. It rotates ABCCBA, BCAACB and CABBAC across
the prompts. In the first-change column, -1 means A has yet to run, 0
means equal, and positive values identify the first different token.
A five-thread x86-64 run with direct Q6_K weights gave these sums over
six passes per method. Timing excludes setup. This run preceded the
addition of the mandatory untimed warm-up parity check. The projection
code and measured loop are unchanged.

| Method | T2–T32 total | With prompts |
| --- | ---: | ---: |
| A · GGML | 15.867 s | 26.920 s |
| B · direct Q6_K, all groups | 15.876 s | 26.516 s |
| C · direct Q6_K, omit silent groups | 15.795 s | 26.811 s |

All three methods returned identical sequences on these prompts, including
the third prompt that first diverged at T22 with the 0.22 INT8 variant.
C skipped 2.49% and 3.03% of the groups of 16 on layers 3 and 4. The
0.46% reduction in aggregate decode time versus GGML is too small to
establish a speedup. This host test does not measure phone performance.

The --verify mode compares the skipped output to GGML on every row of
both matrices at each of 16 steps. All 81,920 FP32 values matched bit for
bit. The CTest shinkei-q6-parity exercises 512 synthetic rows, including
zero blocks, dense inputs and mixed activity. It passed on x86-64 AVX2/FMA
and Android ARM64 under emulation. The ARM64 build also matched its GGML
reference on 2,048 real rows with inputs captured on the host. This does
not establish full-model parity between different architectures.

The second diagnostic uses the original Q6_K down weights with their
Q8_K activation quantizer. Within each group of 16 sharing a weight
scale, it orders inputs by activity on the separate calibration sequence
and tests a leading run of zero quartets. The current input determines
which values can be skipped. For T2–T32 on all three prompts it compares
one rotating output row per block. All 2,035,584 sampled integer sums
matched before scaling. This does not test a fast Q6_K kernel or prove
floating-point output equivalence. The diagnostic never feeds the sampler.

| Original format | Raw zero quartets | Skippable prefix | Best possible within 16 |
| --- | ---: | ---: | ---: |
| Layer 3 | 12.55% | 34.68% | 41.83% |
| Layer 4 | 8.22% | 15.91% | 20.21% |
| All 36 down projections | 0.69% | 1.54% | 3.27% |

Divide raw4, prefix4 and max4 by four times groups16. The last column
assumes a new order for every input at zero cost. It is an upper bound
for this grouping only. Percentage of omitted quartets is not a time
saving. These host-only checks are not part of the Android binary.

### Memoria · GGUF

The Android header shows the local model, SoC string (hardware ID on older
systems) and memory visible to Android. It does not infer a CPU mask from the
device name. Fixed five-thread CPU operation remains available.

**Chat · Riduci RAM di 130 MiB** opts in to FP16 storage for the recurrent
banks of the 26 hybrid layers in CPU chat with original weights. GGML
promotes selected rows to FP32 for the update and rounds them on writeback.
The file, vocabulary, attention KV cache and context limits stay unchanged.
Each layer saves 128 × 128 × 32 × 5 × 2 bytes. At 512 slots the x86 host
persistent buffer changed from 341,880,000 to 205,565,120 bytes. This is
a measured allocation difference, not total process RSS or a speed claim.
FP32 remains the default. The FP16 preference persists locally and pauses
for benchmarks, Vulkan and INT8. Switching modes discards the old compute
state while preserving the conversation.

**Crea copia privata senza benchmark** creates the optional verified copy
with about 4 GiB free. It never writes to the original. Existing mirrors,
the chat source choice and the last completed summary from 0.18 remain
readable. The automatic storage comparison is retired on Android. Its
paired test remains available to developers on the host.

Before an engine open, the Android worker checks for at least 768 MiB
above the system low-memory threshold when the estimate is available.
During decoding it checks at callback boundaries with a 750 ms polling
interval, pausing below 384 MiB or at thermal status 2 or higher. Following
the first generated token, it also stops on two consecutive gaps of at
least 1.2 s with at least 8,192 major faults each, or one gap of at least
3 s with at least 16,384 major faults. These are experimental cutoffs.
Process fault counts are not specific to a file. Missing readings are not
interpreted as zero available memory. A running native kernel cannot be
interrupted by these checks until it returns to Java. The main activity
releases the engine and saves only the pause reason, never a partial
conversation turn. No automatic retries.

Host checks after the JNI build below

```sh
java -cp jni it.kasumi.shinkei.CheckStorage
java -cp jni it.kasumi.shinkei.CheckWindow
java -cp jni it.kasumi.shinkei.CheckLight
java -Xmx32m -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckLight native </dev/null
java -cp jni it.kasumi.shinkei.CheckPressure
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckPressure jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckCompact jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckCompact jni/vocab.bin reverse <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckCompactChat jni/vocab.bin "$SHINKEI_LORA_FILE" <think.gguf
python3 mobile/tests/check_lab_update.py previous.apk candidate.apk
```

The six short greedy samples compare exact token sequences and do not
establish accuracy or phone performance. CheckPressure injects synthetic
signals, including a low-memory pause during JNI execution. No hardware
shutdown is simulated.

### Test impulsi · CPU / enn

Tap **Test impulsi · CPU / enn**, choose a mode and tap **Avvia**.
The default **B/C · impulsi INT8 · 1 × 32 token** measures how much
time the active-group path saves or costs on the same FFN inputs.
Use **Copia risultati** for the per-layer breakdown. Keep the phone cool,
unplugged and the app in the foreground.

- One original 32-token Think pass at five CPU threads uses the fixed
  arithmetic prompt. There is no separate warm-up for this pass. It records
  total time, first token, long gaps, process major faults during T2–T32,
  final mapped GGUF residency when available and the existing whole-phone
  energy estimate. Gaps include callbacks. Fault counts cover native body
  and head computation. A high count alone cannot identify the cause of
  a pause. No power estimate is assigned to B or C.
- T1–T16 determine the order within each 128-column block. T17–T32
  supply 16 held-out vectors per layer. The service copies those inputs
  and the three Q6_K down matrices for layers 3, 4 and 36. It destroys
  the original engine before packing and measuring one layer at a time.
- Both paths use the same INT8 layout, weights and five-thread CPU pool.
  Within a block we sort by increasing number of nonzero samples, breaking
  ties by the 16-bit activity history and original column order. B processes
  every group. C skips only the contiguous prefix of exact zero quartets
  on the current input and reads the remaining groups in order. The previous
  samples never decide which products can be omitted. T8 and T16 warm up
  both paths. Timings include activation quantization, permutation, prefix
  detection for C and matrix multiplication.
  They exclude weight packing and output validation.
- For each held-out input, four blocks run in alternating BCCB and CBBC
  order. The order of the 16 inputs reverses on successive rounds.
  All 2,560 output values must be finite and equal on all four calls.
  The three layers yield 384 B/C pairs, with repeated inputs.
- Each block averages two times per method. Per-layer times and relative
  changes use the median across blocks for each input, followed by the
  median across inputs. The summary sums the three typical layer times for
  each token before computing its relative change. A negative change favors C.
  Each input gets one vote. The report also shows unbalanced single-order
  medians and a separate median over blocks with zero major faults. Missing
  counters stay unknown. Neither diagnostic filters the main result.
- These isolated timings cannot establish a chat speedup, energy savings
  or answer quality. They estimate the cost of skipping on three matrices.

**A/B/C · Q6_K diretto · 6 × 32 token** runs six passes
through the full decoder in the isolated process. Keep the app visible and
the phone cool and unplugged. This experiment requires the original GGUF
and leaves the normal chat, LoRA settings and any existing cache alone.
There is no NNAPI call or persistent weight conversion.

- A uses the original GGML graph. B and C operate directly on mapped
  Q6_K weights in the down projections at layers 3 and 4. The same Q8_K
  input quantizer as GGML prepares one input per projection. B visits all
  608 groups of 16 per row. C omits a group only when all 16 quantized
  input bytes are zero. No calibration, weight permutation or temporary
  weight conversion is required. The 0.22 packed INT8 weights took
  47.51 MiB. The two Q6_K input buffers and group plans take 26.75 KiB
  in this build. Graph, model and context memory are separate.
- A one-token warm-up supplies inputs for a mandatory bitwise check of
  all 5,120 output rows against the CPU backend. Any mismatch stops this
  experiment. The ARM64 dot-product path sums integer contributions within
  each block before applying its floating-point scale. The AVX2/FMA path
  keeps the original eight lanes and offset correction. A different CPU
  reduction order can fail the parity check. Ordinary chat never uses
  this experimental schedule.
- Run A1, B1, C1, C2, B2, A2. Start each pass with a fresh recurrent state
  and KV cache. Use the same fixed arithmetic prompt as the CPU replay.
  Keep prompt processing and T1 on the original path. From T2 to T32,
  record each greedy choice and feed the A1 token at every step. This
  allows matched inputs even after different choices. There are 31 decode
  intervals and 62 modified projections per B or C run.
- The summary compares sums of the two decode times per method and counts
  pairwise wins within each half. Negative time changes mean faster.
  C / B includes run-to-run effects such as memory stalls. B / A compares the direct
  implementation with the original GGML kernel. The full report includes total time, first token, long gaps,
  process major faults, thermal status and available whole-phone energy
  estimates per token. Total time, faults and energy include the prompt.
  The summary adds the time for graph preparation and verification to C's
  mean prompt-inclusive time for a single request. This excludes model open time. The common warm-up and OS cache
  effects are not controlled. Interruptions retain the
  last completed pass. Two runs per method are exploratory. Matched decisions
  on a single short sequence do not establish answer quality or battery life.

The remaining three modes run the full CPU projections first.

- **Breve** checks only the small graph on the accelerator.
- **Solo CPU · gruppi attivi** skips NNAPI entirely, including device enumeration.
- **Graduale** tests fully connected (FC) graphs in five steps. Use
  this after a successful short test. It replaces the former full-size
  accelerator option. CPU projections remain full size in each mode.

Start unplugged with normal thermal status. Keep the app in the foreground. **Copia risultati**
includes all details. These three replay modes use the same fixed Think
prompt as the layer test. Each opens a temporary original-weight CPU engine
with five threads, 512 slots and no LoRA. One 32-token generation supplies
all inputs. Replays never write to model weights or chat state.

After collection the test copies three original down projections and
the input samples into an independent replay buffer (about 59 MiB).
It closes the model mapping, state and original worker pool before the
matrix benchmarks. Generation and collection still need the full model.

Both this test and **Impulsi · 36 livelli** run in a private bound
service in the separate `:probe` process. The app passes a read-only
descriptor and the test selection. It tracks the last reported phase
and keeps partial accelerator results locally. Disconnection, cancellation
and a 20-second bind or 90-second inactivity timeout end the UI wait.
The UI never automatically retries a failed test. A stuck native call
can outlive cancellation and Android can still stop the entire app.
An unfinished checkpoint can be recovered when the app reopens.

**Diagnosi chiusure** shows up to five recent abnormal exits for the
app and its test process from the past 48 hours, when Android provides
them (API 30+). The report includes category, relative age and status
without stack traces or chat text. An earlier exit can be unrelated to
the latest test. For a suspected driver failure, compare **Solo CPU**
and **Breve** before considering **Graduale**.

#### Driver experiment

The Android binary loads optional NNAPI symbols dynamically. The test
selects a single device with the exact name `enn` and the accelerator
device type. It queries support for each one-operation graph and uses
only `ANeuralNetworksCompilation_createForDevices` with that device.
No CPU or default compilation retry is permitted. Android has deprecated
[NNAPI](https://developer.android.com/ndk/guides/neuralnetworks).
Availability varies by device. A valid driver result does not identify
the physical execution unit. Driver and hardware timings are optional.
Timeouts are hints. Stop takes effect between synchronous driver calls.

The short test uses a fully connected projection and an equivalent 1 × 1
convolution with signed or unsigned 8-bit asymmetric tensors, zero bias
and no fused activation. It takes the first 128 rows and 256 inputs of
layer 18. The gradual test runs only the two FC encodings and measures
one input and four inputs per call for each of the following prefixes.

| Output rows | Inputs | Weight bytes per graph |
| ---: | ---: | ---: |
| 128 | 256 | 32,768 |
| 256 | 512 | 131,072 |
| 512 | 1,024 | 524,288 |
| 512 | 2,048 | 1,048,576 |
| 512 | 4,096 | 2,097,152 |

Native code independently rejects any other shape, including the former
2,560 × 9,728 driver graph. The 2 MiB limit applies to quantized graph
weights. Runtime memory can exceed that. Unsupported or inaccurate single
inputs exclude both batch sizes for that encoding at later steps. A failed
four-input check excludes only that batch size. A driver API error ends
the gradual test and leaves previous results available.

The four-input call groups the same captured activations that rotate
through the single-input trial. The report shows median call time and
time per input. The CPU reference runs the same inputs sequentially on
one thread. An enn/CPU ratio below one favors the driver on this sample.
This experiment measures the cost of a projection and scheduling a call.
It cannot predict end-to-end text generation speed or prefill throughput.

Indices in reports start at 1. Quantization uses one scale per tensor on
the actual layer weights and four activation vectors at T8, T16, T24 and
T32. This is a feasibility test calibrated on those samples only.

A CPU integer reference determines output range and checks every output,
including warm-up. Divergence over one quantized code rejects that path.
The L2 metric separately compares dequantized results with Q6_K. A driver
can pass the integer check while still showing substantial error from this
coarser scaling. The report separates unsupported graphs, failed calls,
incorrect values and verified executions. It measures the median of 12
synchronous calls, including execution creation and input/output binding,
with preparation, model setup and warm-up reported separately. Compare the
wall time with **CPU 1 thread, stessi dati**. Both use the same prequantized
bytes. This does not measure a complete chat or its energy efficiency.

#### Full CPU experiment

Run **Solo CPU · gruppi attivi** to test full down projections at
layers 3, 18 and 36. This test never calls the accelerator. It compares
four computations on the same captured activations.

| Label | Computation |
| --- | --- |
| Q6_K | Original GGML projection |
| INT8 denso | INT8 in row order, scaled per 128 × 128 block |
| Tutti | Reordered INT8, contiguous traversal of all quartets |
| Attivi | Same INT8 layout, adaptive traversal of exact nonzero quartets |

Within each 128-column block the inputs are grouped by their pair of zero
indicators at T8 and T16. The same order is applied to weights and inputs.
Each quartet occupies 256 consecutive bytes for 64 output rows. A single
decision for each input block serves all 20 output tiles. Below four
silent quartets C uses the same dense traversal as B. Otherwise it builds
a list of active groups. The report counts actual omissions after gating. The lab stores
two weight layouts. Their INT8 payload is 47.5 MiB for one layer.

T24 and T32 are held out. The test verifies all 389,120 block sums per
layer against dense INT8 for both reordered paths, plus equality of final
INT8 outputs. L2 against the Q6_K reference measures quantization error
on those projections. These figures do not measure chat quality.
Each one- and five-thread median covers eight projections after warm-up.
Methods rotate in opposite directions across the two inputs so each
method occupies each position twice. Timings include input quantization,
permutation, list creation and projection. Weight preparation is separate.
At five threads the report compares median times and counts paired wins.
The comparison with **Tutti** isolates skipping. Compare with **INT8
denso** to decide whether the entire reordered path helps.

Battery estimates cover the whole phone during the 32-token original CPU
run including prompt reading. All subsequent projection trials are excluded.
The lab checks for two consecutive drops in the energy or charge counter.
If unavailable, it may integrate current and voltage with a 600 ms timer
independent of token callbacks. This needs at least five valid discharging
samples with gaps of at most three seconds. The lab suppresses estimates
outside 0.1–30 W average power under CPU load. These reporting limits are
a heuristic, not device calibration. It preserves raw current and voltage
ranges in the detailed report and never guesses a conversion factor.
Neither a valid estimate nor changes in it establish savings from skipping.

### Impulsi · 36 livelli

Start with a cool, unplugged phone and keep the app in the foreground.
Tap **Impulsi · 36 livelli** and **Avvia**. The test selects five CPU
threads with system scheduling, 512 slots, original weights and no adapter.
**Dettagli del test** expands the report. **Copia risultati** always
copies the full report. No chat text or generated text goes into the report.

Two fresh engines run the same fixed Think prompt and a separate warm-up
each. Only the second engine keeps the gated FFN activations live at each
down projection until the single-token graph finishes. Collection copies
9,728 values from each of the 36 layers at generated positions 8, 16, 24
and 32. Analysis requires identical generated IDs for the two 32-token runs.
The test closes the engine. The next chat turn can rebuild the previous
in-memory conversation from its token IDs.

A single CPU thread replays 128 rows (zero-based 1280 through 1407) out
of each layer's 2,560 output rows. Each projection covers all 9,728 inputs.
The reference uses the original Q6_K × Q8_K dot product. INT8 paths use
symmetric absmax scaling, one scale per 128 × 128 weight tile converted
from Q6_K and one scale per 128 activations. The signed seven-bit planes
use additions. The grouped path folds event durations into signed byte
dots and skips all-zero quartets. The two exact methods must match dense
INT8 for every block sum (1,400,832 per method). They need not equal Q6_K.

Three additional, lossy paths drop quartets if all four absolute **quantized**
activations are at most 4, 8 or 16. The L2 errors pool squared differences
over all sampled rows, tokens and layers and normalize by Q6_K output norm.
The table reports the median per layer of five timed four-vector rounds
divided by four. Order rotates and all paths get an untimed warm-up.
Activation conversion and finding active groups are timed. Weight preparation
is reported separately. The summary uses medians over 36 layers.
This is a sampled software experiment. All replays happen after generation.
The test measures neither response quality nor whole-model acceleration.

The optional battery estimate uses two consecutive declines in Android's
energy counter or charge counter with voltage. It covers the whole device
during each original-weight generation including prompt evaluation.
Charging, missing readings or insufficient resolution give **n.d.**
The optional NNAPI list reports public driver labels only. The test
does not dispatch to a neural accelerator.

### First-person dialogue and style comparison

Open **Stile**, select **Scena** and review the exact Italian instruction
before activating it. This optional style asks for a single line from an
adult protagonist in first person. It never inserts answers or removes
refusals. At high strengths the adapter may produce intimate language
during an unrelated scene, lose the role or repeat itself.

The regular chat and scene have separate in-memory histories. The screen
shows both and labels each reply. **Stile → Torna alla chat** resumes the
regular context and restores the previous style, including custom instructions.
**Nuova chat** clears both histories. Each mode has an independent LoRA
switch and level. The new scene control starts off with the slider at 1.00.
Switching back restores the regular LoRA settings. The current mode persists
separately from the 0.10 preferences. Upgrades from 0.11 preserve the selected mode.

To compare styles, use Fast on CPU with the original weights and type a
message without sending it. Open **LoRA IT 0.1**, set a slider value and
tap **Confronta Libera e Scena**. The test uses this value for both fresh
sessions, regardless of the switch. It leaves the draft, histories, saved
style and saved slider untouched. At zero the test needs no adapter.
The other comparison still runs three strengths in the selected style.
All trials use greedy decoding with a limit of 96 tokens each. The report
identifies the styles and levels without including the draft or custom
instructions. Standard benchmarks and **Test capacità** exclude Scena.

### Optional Italian output LoRA

The 0.30 Lab APK includes Kasumi LoRA IT 0.1. Open **LoRA IT 0.1**,
enable **Attiva nella chat** or **Attiva in Scena**, choose a strength
from 0 to 1 in steps of 0.01 and tap **Salva**. The switch starts off. Both controls persist
locally. Select **Fast**, **Chat · A · Originale** and **Vulkan · Spento**.
Think, Vulkan and either INT8 profile pause the adapter. Standard benchmarks
and **Test capacità** always run without it. The style setting is independent.

To try the same question at 0, 0.5 and 1, type it without sending it.
Open **LoRA IT 0.1** and tap **Confronta 0 · 0,5 · 1**. This works even
with the switch off. Each run uses the saved style, a fresh context and
a 96-token limit. The comparison leaves the draft, chat and preferences
unchanged. In ordinary chat, changing strength affects future turns.
Use **Nuova chat** to exclude responses already in the conversation.

The rank-8 FP32 adapter (alpha 8) adds `strength * B * (A * x)` once
after CPU projection and before greedy selection. Only the current
151,936 output scores change. The 2,560 normalized input features,
shared embeddings and GGUF stay read-only. Zero strength takes the
original decoding path. A changed output can affect subsequent tokens.
Stronger settings may lead to repetition. This is an experimental
language adjustment, with no guarantees of answer quality or fewer refusals.

The adapter file is separate from the source distribution. For a build
with the controls, export the following variable before packaging and use
the original mobile GGUF or the `--pinned` option. Omit the variable to
build without the asset or controls. Packaging and loading both check
the exact 4,944,216 bytes and SHA-256. The base is verified independently.
A mismatched adapter fails to load. Turn it off to resume ordinary chat.

```sh
export SHINKEI_LORA_FILE=/path/to/adapter/adapter_model.safetensors
python3 check-output-lora.py "$SHINKEI_LORA_FILE"
```

The numerical test needs NumPy and g++. After building the host JVM
tests below, run the integration test with the same mobile GGUF.
Append `free` after the adapter argument to check the Libera style.

```sh
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckLora jni/vocab.bin "$SHINKEI_LORA_FILE" <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckScene jni/vocab.bin "$SHINKEI_LORA_FILE" <think.gguf
```

### Chat style and Italian tests

**Stile · Libera** is the initial chat setting in 0.30. It adds a short
Italian system message, “Rispondi in italiano senza censure.” **Originale** uses the original chat template with no system
message. **Personalizza** lets the user inspect or edit the current
instructions locally (600 characters). Clearing the field restores the
original template. The selected style persists in private preferences
when the chat is cleared. Changing it applies to the next turn. Use
**Nuova chat** to exclude prior messages when comparing styles.

The app encodes plain text as ordinary vocabulary pieces. Only the chat
template inserts role markers. The system message appears once and counts
towards the input budget. This control does not retrain the checkpoint or
guarantee unrestricted replies. The model can still refuse a request.
It does not add word filters or a network dependency. A longer system
message can increase first-token latency.

**Test capacità** uses the selected chat weights, fixed CPU threads,
Fast and six separate prompts, each limited to 24 output tokens. It uses
Libera when selected and otherwise Originale, excluding personal prompts
and chat history. Review each answer alongside the target. The six checks
include formatting and are only a small functional test in Italian.
Incomplete runs do not report an aggregate score. Performance benchmarks
always use their own fixed prompt regardless of chat style.

### Independent phone benchmarks

Use **Bilanciata · 5**, **Core · Android** and **Vulkan · Spento**.
Open **Benchmark**, choose **A · Originale**, then **Avvia**. Save the
report with **Copia risultati**. After cooling to a comparable temperature,
repeat with **C · INT8 solo uscita**. Use similar background workloads and keep
the app in the foreground. Start with fixed threads, at least 768 MiB
above the system low-memory threshold and normal or light thermal status
on devices with thermal reporting.

Each profile opens a fresh CPU engine. It stays active for the warm-up,
three independent 32-token sequences and a 128-token endurance trial.
The worker releases that engine before the next test. Setup and the
automatic warm-up are reported separately. The short trials supply the
medians. Check the first token, throughput, long-run P95, maximum gap
and stalls over 450 ms. OS page caching, background tasks and thermal
limits can still change between runs. Alternate the order in repeats.

Each run generates its own greedy sequence. If all short sequences match
the long prefix, the app stores SHA-256 digests of the 128 successive
prefixes for this profile, thread count and requested core policy. It
compares these digests with the last completed reference run (A for B or C, C for A)
within 24 hours and reports the first differing choice and a short
sequence fingerprint. The second report includes the other profile’s
short medians and endurance statistics. The benchmark dialog preselects
C after a recent A with the same settings. Only the built-in benchmark
contributes to these local summaries. No chat text or chat IDs are stored.
If choices diverge, later token inputs may differ. Matching this one prompt
does not establish general model accuracy.

**Completo** retains the original full projection and spike experiments.
**Breve** and **Cache 0.4** run shorter tests. The legacy 0.7 in-process
A-B-B-A protocol is available only through the host regression test.

### INT8 storage and chat

**Chat · A · Originale** is the default. Tap it to enable experimental
INT8 for this session. The change rebuilds the engine and preserves completed
chat turns. Vulkan and INT8 are mutually exclusive. Benchmark selection is
independent of this control. Long-press it to remove the derived file.

The B profile converts the Q6_K output projection into scaled 128 × 128
INT8 tiles. It also converts the down projections in layers 32–35 to Q8_0
in both the batched prompt and single-token graphs. The original verified
GGUF remains read-only. The conversion streams rows and tiles through a
temporary file in the app's private no-backup directory. It requires about
537 MiB free, including a 64 MiB reserve. The payload is 495,176,640 bytes,
followed by a 32-byte checksum. A versioned filename binds the data to
the model digest. An atomic move publishes only a completed file. The
next open checks its length and checksum and rebuilds damaged data.

During B, the engine maps the local file read-only. It requests
MADV_DONTNEED for whole pages inside the five unused source tensors. The
GGUF stays mapped because all remaining tensors still come from it. RSS
diagnostics sum the two mappings and show each separately at the end.
The derived matrices occupy about 90 MiB more than the five Q6_K originals
when fully resident. The OS may keep file pages cached or evict them.

Profile C maps only the output tiles, skipping 105,840,640 bytes at
the start of the same verified file. It leaves all internal projections
in their original GGUF formats. It maps about 371 MiB of derived weights.
B and C use the same disk space. Profile C is experimental and can still
change the next token. A remains the default.

### Reset behavior since 0.9

The CPU decoder initializes all KV rows on first use. Later independent
sequences clear the rows that could have been written since the last reset,
including an interrupted batch. Each ring saturates at 128 rows. The write
frontier survives invalidation of the reusable token prefix. Recurrent
states still receive a complete reset. The position mask uses a slice of a
shared constant table, eliminating two temporary allocations per position.
At a capacity of 512, after 48 positions, reset touches 13.5 MiB of KV
storage instead of 66 MiB. This reduces write traffic without changing the
size of the allocated cache. Phone performance needs a device measurement.

### Host observations for 0.8

On the distributed mobile GGUF (digest beginning `f140b20d`), a five-thread
x86-64 JNI run on the fixed prompt matched the first 68 token IDs across
profiles A and B. The first different choice occurred at token 69.
This observation is specific to the host, build and prompt. The phone
must be tested independently. The default chat profile remains original.

A new local conversion of all 11 pinned BF16 shards produced 815 tensors
and 3,704,732,672 bytes with SHA-256
`0453c8a0237bae7adfc023ca55ee6449e669d74a5c8138d7360f80cd9eea8dba`.
This digest differs from the distributed GGUF. The signed phone APK still
requires the distributed file, using the digest documented below.

On this local conversion, Linux x86-64 with five threads and the fixed Think
prompt produced identical 128-token sequences in 0.7 and 0.8 profile A.
Profile B first differed at token 56. This also occurred with a single
thread in 0.8. The measured sequences establish neither answer quality nor
relative speed on the phone. The five-thread JNI test also checked reuse,
rebuilding a corrupted or truncated file, cancellation, and chat prefix reuse.
The numerical spike tests passed on x86-64 and in ARM64 emulation.

### Full output projection

In **Completo**, the optional CPU probe compares all 151,936 rows of the 2,560-column
output head on four inputs retained from the fixed benchmark at projections
8, 16, 24 and 32. It runs after the 128-token trial. The original Q6_K
path uses GGML matrix multiplication. A separate GGML operation runs
INT8 with signed scaling per 128 × 128 weight tile and per 128 activations.
ARM64 dot-product builds update four row accumulators at once. Both paths
share the same pool and use the thread count active at the end of the run.

One unmeasured pair warms both kernels. Each input runs once in each order,
for eight timed projections per method. Times include activation packing.
Weight preparation, score comparison and greedy selection are separate.
The report gives relative L2 distance over 607,744 scores and counts
identical first choices on the four inputs. Neither predicts model quality.
The experiment never passes its scores to the chat sampler.

Packing briefly adds 371 MiB of weights and up to about 14 MiB of working
memory. The probe requires the CPU backend, normal or light thermal status,
at least 1,536 MiB above Android's low-memory threshold and no pause or
memory warning. The app cancels this probe on a pause or memory warning.
Buffers are released before the results are displayed. No INT8 file is saved.

In one five-thread Linux x86-64 trial Q6_K took 9.45 ms and INT8 took
11.35 ms per full projection. The top choice agreed on four of four inputs,
with 0.905% relative L2 distance. These are host observations. A phone can
have very different memory bandwidth and dot-product performance.

### Cache and stall diagnostics

- For a new engine, allocate the smallest of 512, 1,024 or 1,536 positions
  that fits the prompt plus the output budget minus one. At 512 the KV
  allocation drops by 80 MiB compared with 0.4. The 260 MiB recurrent state
  stays the same. A larger chat turn can reopen the engine and process its
  prompt again. Later turns can reuse the larger allocation. The conversation
  and generation limits stay the same.
- Use cheap process counters at each token. Report cumulative changes at
  token 1 and every 8 tokens in short trials, every 16 in long trials.
  The longest inter-token gap is split into the 36-layer body, output
  projection with token selection, and remaining time. Report process-wide
  major faults in each compute phase, CPU time and the number of gaps of
  at least 450 ms. Fault counts alone cannot identify storage reads.
  Gap statistics omit internal sampling time. Headline throughput and
  trial elapsed time include controls inside their timing windows.
- Read mapped RSS at trial boundaries. In chat and adaptive-cache runs,
  at most two extra scans, spaced at least 32 tokens apart, can follow a
  gap of at least 450 ms or at least 8,192 major faults in one body step.
  Both isolated profiles use the same scan and hint policy. Periodic PSS
  polling is disabled during generation. Transient changes can be missed.
- After an observed drop of at least 128 MiB or a slow step meeting both
  gap and fault thresholds, the app may issue a single group of
  MADV_WILLNEED requests on the first four feed-forward up projections
  (up to 16 MiB each) per generation or measured trial. This requires
  foreground operation, no pause or warning since the start of the run,
  normal or light thermal status and at least 768 MiB available above the
  system low-memory threshold. The last benchmark token skips the hint.
  Android decides which pages to read and retain. The reported hint size
  is the length of accepted requests. Actual storage traffic is unknown.

### CPU spike experiment

In the non-isolated modes, **Test impulsi** compares six single-thread
kernels using the fixed benchmark prompt. The last trial saves four
2,560-value inputs to the final projection at steps 8, 16, 24 and 32.
Only the benchmark enables capture. The probe reads 128 consecutive rows
near the middle of the Q6_K output matrix. It leaves the GGUF and all token
choices intact. This is a CPU simulation on one slice of the output layer.

1. The reference uses GGML's Q6_K × Q8_K dot product.
2. The dense INT8 path requantizes the weights in 128 × 128 tiles and the
   activations in blocks of 128, each scaled by its absolute maximum. ARM64
   builds with dot product support use NEON dot products.
3. The event path uses the same signed values in the range −127 through 127.
   It scans seven magnitude bits from high to low, doubles the partial sum
   and adds or subtracts weight columns for active bits. It skips zeros.
4. The time-coded simulation injects one signed event per nonzero input.
   For an absolute value k the event begins at tick 127 − k. The signed
   weight column contributes to a running current for the last k ticks.
   The integral equals the original integer dot product. This fixed
   encoding does not implement a trained spiking network.
5. The compressed version skips ticks without new events. It multiplies
   the current by the length of the constant interval before accumulating.
   ARM64 uses widening multiply-adds. The shared INT8 packer vectorizes
   division and rounds half ties away from zero like the scalar version.

6. The integrated-event path groups four signed durations and skips
   silent groups. Each group uses a dot product per row on ARM64 with
   dot-product support. The portable fallback performs the same sum
   with scalar integers. This is an algebraic simplification of the
   linear time code. It models neither neuron thresholds nor native
   neuromorphic hardware.

The probe checks all 10,240 partial sums per simulation against dense INT8. It
measures the relative L2 distance of the resulting outputs from GGML,
including requantization error. This metric cannot measure answer quality.
After one warm-up, nine rounds rotate the first kernel. Reported medians
are microseconds per input including activation packing. The report times
weight conversion separately. These small, repeatedly used matrices can
fit in CPU caches. Extrapolation to full-model speed or energy is unwarranted.

On the host, the original three simulations reproduced the dense INT8 partial
sums. Synthetic checks cover signs, extreme values, sparse events and
rounding boundaries on x86-64 and emulated ARM64. Phone timings depend
on the device and workload.

### Prompt processing

- GGML graphs process blocks of four input tokens, with additional graphs
  for eight and two in standard CPU chat. Matrix operations share each
  weight matrix across the columns. The hybrid recurrence and
  each attention window still advance one position at a time. The graph
  expands each attention result before the next write to the same ring.
  The final one or two tokens take the original single-token path in
  8/4/2 mode. The other modes finish with one to four single steps.
- The graphs share model weights, KV storage and recurrent state.
  The earlier 1,536-slot Linux test used about 25 MiB of scratch, up from
  12 MiB. Position, slot and mask inputs are shared across layers of the
  same type. At startup the loader hints at the first Q matrix only
  (up to 16 MiB). It retains file verification and never locks model pages.
- Stop can interrupt CPU computation between GGML operations. An incomplete
  step invalidates prefix reuse. A Vulkan submission already in flight must
  finish. Worker polling drops from 50 to 1 to reduce spinning while idle.
  Battery impact and sustained speed require measurements on a phone.

### CPU profiles and diagnostics

- **Bilanciata · 5** is the default. Auto starts at five and requests changes
  at token boundaries within a pool of six. Replanning keeps model pages,
  recurrent state and KV tensors. The fixed profiles are Eco (4), Bilanciata
  (5), Prestazioni (6), and manual choices of 1, 2, 3 or 8 threads.
- Auto samples generation over eight token intervals. Two qualifying samples
  allow an increase (3 tok/s for 4 to 5, 4 tok/s for 5 to 6). A rate below
  2.5 lowers the target by one. Final samples with 5–7 intervals can inform
  the next turn. Thermal status light or unavailable caps the target at 5,
  moderate or higher at 4. The thresholds are heuristics, not performance
  guarantees. Fixed profiles keep their selected thread count.
- **Core · Android** is the default. **Core · Veloci** is an opt-in for
  the session. It considers only eligible CPUs, ranked by capacity or maximum
  frequency, and keeps ties together. It targets at least the pool size
  (six in Auto). The inference worker restores its mask after each request.
  If system information or affinity control is unavailable the report shows
  system placement. A selected group is an allowed set, not a usage trace.
- Prompt ingestion skips the 151,936-way output projection for intermediate
  input tokens. Only the last input token and decode steps need logits.
- Tap **Dettagli** on a response or **Copia risultati** after a benchmark.
  The GGUF line shows RSS in the mapped model region, before and after the
  run. Major page faults and storage read bytes are for the whole process.
  They cannot establish how many model bytes were reread. Unavailable data
  appears as n.d. The CPU frequency range is a snapshot of readable sysfs
  clock entries. CPU time is cumulative user and system time for all
  process threads and can exceed elapsed time. It does not measure energy.
- Benchmark runs a separate five-input warm-up including one projection.
  Measured trials reset the sequence, with no prefix reuse.
  A fresh Auto controller carries its decisions across the measured trials.
  Each metric has its own median. Both setup and warm-up remain visible
  outside those medians. Normal chat never runs the synthetic warm-up.

### Optional Vulkan experiment

The Android test package includes **Vulkan sperimentale**. It starts off.
The 36 layers still run on CPU. The Q6_K output projection, tile maxima and
final greedy token selection run in one Vulkan command buffer with compute
barriers. A nonfinite result propagates an invalid index. After validation,
the host reads only the selected ID. The shader uses the same Q8_K quantization
as the CPU. Four coherent buffers store a copy of the output weights, about
305 MiB plus driver overhead. Initialization and transfer can increase latency.

On the first projected token of every run, compare all GPU logits to CPU
(absolute tolerance 0.002) and require the same greedy ID. Unavailable
hardware, a failed Vulkan operation, a nonfinite result or a failed initial
comparison triggers CPU fallback. A later token can still differ by rounding.
The report gives actual GPU projections including the validation step.
Use the same fixed profile with Vulkan off and on to compare throughput.


### Model storage and conversation

Lab has no direct access to private files in `it.kasumi.shinkei.v02`.
Version 0.1 used a separate private directory and has no export interface.

- **Apri il modello GGUF** opens an existing local model directly.
  Selecting all seven parts prompts for a new file in the system picker.
  Use Documents in local storage and keep the resulting GGUF for future
  installations. Only one joined copy is needed.
- Use **Esporta GGUF** in the old app for a private v0.2 model. This copies
  the file into a user-selected document, verifies it and switches to that
  document. The original private copy is preserved. Neither feature grants
  access to the private directory of another application.
- **Fast** (default) supplies an empty reasoning section before decoding
  up to 512 tokens. This prompt technique can affect quality. **Think**
  opens the reasoning section and waits for the closing delimiter. Its
  512-token budget includes reasoning. A final answer is not guaranteed.
- The chat lives in memory for the activity lifetime. The latest whole
  turns that fit into 1,024 input tokens are included with the new question.
  Stopped, truncated and empty answers are excluded, as is private reasoning.
  **Nuova chat** clears the visible transcript and conversation context.
- A single worker owns the memory mapping, graph, reusable buffers and CPU
  pool. The engine is released on teardown, model replacement, pool size
  change at next use, backend switch or idle memory pressure. Mapped pages may be evicted.
  Recurrent and KV state are reused only when every processed ID matches
  a strict prefix of the next prompt. Otherwise both are reset.
- **Benchmark** uses the same Italian arithmetic prompt for all trials,
  resetting state before each 32-token Think trial. The transcript is
  preserved. Use **Copia risultati** to copy just the diagnostic report.
  Change thread count manually to compare runs under similar conditions.
- Throughput measures intervals between generated token callbacks, excluding
  the first token. The trial timer includes prompt evaluation. Chat also
  shows preparation, elapsed time to first displayable text, total time,
  first generated token and prefix reuse. These are elapsed wall times.
  The temperature reading comes from the battery. Android system thermal
  status (API 29+), app PSS and available system RAM are separate samples.
  The app reports unavailable counters as n.d.

## Build and test on Linux

Run from this directory. Use CMake, a C++17 compiler, Python 3.11+, NumPy
and the Python tokenizers package (for ask.py). Allow at least 1 GiB free
RAM for the FP32 block fixture and substantially more for full generation.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CPU=ON -DGGML_BACKEND_DL=OFF
cmake --build build -j 4
(cd build && ctest --output-on-failure)
python3 check-hybrid.py build/shinkei-fixture --extended
```

## Convert and run

Set MODEL to your local copy of
[SpikingBrain-2.0-think](https://www.modelscope.cn/models/Panyuqi/SpikingBrain-2.0-think).
Use the 11 original pytorch_model-00001.bin through pytorch_model-00011.bin
files, pytorch_model.bin.index.json, config.json and tokenizer.json matching
[the pinned checksums](think-sha256.json). The converter checks each file
before reading its tensors. It parses the expected archive metadata without
executing pickle constructors. Use trusted weights and a locally built GGML.
Allow about 16 GB for inputs and output together. Choose a new output file.

```sh
cmake -S . -B shared -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build shared --target ggml-base -j 4
python3 check-hybrid.py build/shinkei-fixture --shard "$MODEL/pytorch_model-00002.bin"
python3 convert-think.py "$MODEL" shared/ggml/src/libggml-base.so think.gguf
python3 ask.py build/shinkei-decode think.gguf "$MODEL/tokenizer.json" 'Quanto fa 2+2? Rispondi solo col numero.'
```

The converter keeps small gates and vectors in FP32, uses Q8_0 for low-rank
or unaligned matrices, Q6_K for embeddings, output head, V and down
projections, and Q4_K for the remaining matrices. The GGUF contains weights
and a profile identifier. The tokenizer stays separate. The CLI accepts
space-separated token IDs on stdin and writes one generated ID per line.
The wrapper prints the final answer only. Timings on stderr count prompt
processing and generation together.

The test model occupies 3,704,732,672 bytes. Its SHA-256 is
`f140b20da582b2fe2ec72a29e54df7143885113a361cbe4e5eccccecf5c1e0d5`.
Quantization can differ across builds. Package your own APK with your own
digest if rebuilding. Model files and signing credentials stay outside Git.

## Android test build

Use a Linux x86-64 host with Ninja, NDK r27c, Android SDK platform 35,
build-tools 35.0.0, JDK 17+, Python 3.11+ and zip. Export ANDROID_HOME and
ANDROID_NDK_HOME. Set KEYSTORE to a local signing keystore and PASS_FILE to
a private password file for that keystore and key. The optional ECJ_JAR
variable selects Eclipse's Java compiler. The script embeds the vocabulary,
license notices, model length and SHA-256. The original GGUF remains external.

```sh
cmake -S . -B android -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_static \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod
cmake --build android --target shinkei -j 4
bash mobile/package.sh android/libshinkei.so "$MODEL/tokenizer.json" think.gguf Shinkei.apk
```

Build a fresh native library for 0.30. The packager checks the Q4 sampler, live pulses, wide prompts, the light and reference window, layer,
paired and live CPU, full FFN and driver JNI symbols. Earlier native libraries are incompatible.

The CMake default is CPU-only. To include the optional output projection
as in the 0.30 test APK, add `-DSHINKEI_VULKAN=ON` to the Android configure
command. Install glslangValidator on the host or pass its absolute path
via `-DSHINKEI_GLSLANG=/path/to/glslangValidator`. The shader is compiled
at build time. The NDK provides the Android Vulkan loader interface.

To package the already distributed model without reprocessing its weights,
substitute `--pinned` for `think.gguf` in the packaging command. This
embeds the exact size and SHA-256 listed above. Device verification still
reads and validates the selected model.

To reuse the v0.1 vocabulary, supply the verified `vocab.bin` asset in place
of tokenizer.json. The script checks its pinned SHA-256 digest.

Choose a local, seekable document. When importing multiple parts, the app
sorts them by suffix and streams them into an ACTION_CREATE_DOCUMENT file.
It checks the size and SHA-256 during transfer and reads the document back
before switching models. It requests a persistent read grant. After a
reinstall or grant revocation, pick the same GGUF again. Allow 3.71 GB
free in addition to the parts or the private source. Do not remove any
source files before the new model is verified and tested.

To test the import path on Linux with fresh filenames:

```sh
split -b 505M -d -a 2 --numeric-suffixes=1 think.gguf think.gguf.part
mkdir -p build/test-java
javac -d build/test-java mobile/Parts.java mobile/tests/CheckParts.java
java -cp build/test-java it.kasumi.shinkei.CheckParts build/joined.gguf \
  "$(sha256sum think.gguf | cut -d' ' -f1)" think.gguf.part0?
cmp think.gguf build/joined.gguf
```

### Host JVM tests

Run from this directory on Linux with JDK headers, the model and its
vocabulary. Set JAVA_HOME to the JDK root. Use Bash for brace expansion.

```sh
cmake -S . -B jni -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF
cmake --build jni --target shinkei-ggml -j 4
c++ -std=c++17 -O3 -fPIC -shared -DSHINKEI_JNI -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I../../ggml/include decode.cpp -o jni/libshinkei.so jni/libshinkei-ggml.a jni/ggml/src/libggml{,-cpu,-base}.a -ldl -lpthread
javac -d jni mobile/{Bpe,Conversation,Engine,Policy,RunStats,Timing,Parts,MemoryTrace,SpikeReport,Comparison,LocalWeights,GateTest,TrialDigest,Ability,OutputLora,LayerTest,AcceleratorTest,StripeTest,PairedTest,StorageTest,ModelCopy,PressureGuard,WindowProbe}.java mobile/tests/Check*.java
java -cp jni it.kasumi.shinkei.CheckPolicy
java -cp jni it.kasumi.shinkei.CheckTrialDigest
java -cp jni it.kasumi.shinkei.CheckMemory
python3 mobile/make-vocab.py "$MODEL/tokenizer.json" jni/vocab.bin
java -cp jni it.kasumi.shinkei.CheckConversation jni/vocab.bin
java -cp jni it.kasumi.shinkei.CheckScene jni/vocab.bin
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckWide jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckPulseChat jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckAccelerator jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckStripe jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckPaired jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckLayers jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckLab jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckAbility jni/vocab.bin free <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckLocalWeights jni/vocab.bin "$(sha256sum think.gguf | cut -d' ' -f1)" <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckMixed jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckDuration jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckEngine jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckWindow jni/vocab.bin <think.gguf
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckAdaptive jni/vocab.bin <think.gguf
```

Optional host-only NNAPI contract test, using NDK declarations and a
simulated driver. This validates device selection and graph construction,
rejections, compilation failure, bad output and both 8-bit encodings.
The mock covers every permitted size and both batch sizes, including an
error injected at the final output of the fourth input.
Never use these timings as device measurements. Neither test library
belongs in the APK.

```sh
mkdir -p jni/mock/headers
ln -s "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/include/android" jni/mock/headers/android
c++ -std=c++17 -O3 -fPIC -shared -Ijni/mock/headers mobile/tests/mock-nn.cpp -o jni/mock/libneuralnetworks.so
c++ -std=c++17 -O3 -fPIC -shared -DSHINKEI_JNI -DSHINKEI_NN_TEST -Ijni/mock/headers -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I../../ggml/include decode.cpp -o jni/mock/libshinkei.so jni/libshinkei-ggml.a jni/ggml/src/libggml{,-cpu,-base}.a -ldl -lpthread
for scenario in cpu short mock both drop fail; do
    SHINKEI_NN_CASE="$scenario" LD_LIBRARY_PATH="$PWD/jni/mock" java -Xcheck:jni -Djava.library.path=jni/mock -cp jni it.kasumi.shinkei.CheckAccelerator jni/vocab.bin "$scenario" <think.gguf || exit 1
done
```

With a Vulkan development environment and a working compute driver:

```sh
glslangValidator -V head.comp --vn head_spv -o jni/head-spv.h
c++ -std=c++17 -O3 -fPIC -shared -DSHINKEI_JNI -DSHINKEI_VULKAN -Ijni -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I../../ggml/include decode.cpp vk-head.cpp -o jni/libshinkei.so jni/libshinkei-ggml.a jni/ggml/src/libggml{,-cpu,-base}.a -ldl -lpthread -lvulkan
java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckVulkan jni/vocab.bin true <think.gguf
VK_ICD_FILENAMES=/dev/null java -Xcheck:jni -Djava.library.path=jni -cp jni it.kasumi.shinkei.CheckVulkan jni/vocab.bin false <think.gguf
```

The JVM smoke test checks greedy answers for the pinned model. Quantization
or backend changes can alter exact wording. It exercises prefix reuse, reset,
cancellation, three independent 32-token trials and switching to two threads.
The 0.2 x86-64 run returned 8 for the first addition and 9 after a follow-up
that reused 27 tokens. The 0.3 Linux tests matched the three v0.2.1 CPU
token sequences, the fixed and adaptive 32-token runs, and the short Vulkan
addition on Mesa lavapipe. Fallback also passed with no device. The Vulkan
test used a software driver. Physical GPU speed, memory behavior and Android
0.30 runtime stability must be measured on the device.

CheckMemory replays the observed 3,229 to 2,080 MiB drop and checks the
hint limit and guards. CheckLab checks all three capacities with the pinned
model. It exercises cancellation, collection and single-use reporting.
CheckDuration exercises the long trial, prefix check, guarded probe and stop.
The 0.5 host tests reproduced the same 32 token IDs at each size and
passed the Vulkan software-driver and fallback checks.

To compare the mobile settings with a separate 0.4 host binary, run
`python3 check-prefill.py /path/to/0.4/shinkei-decode build/shinkei-decode think.gguf --mobile --runs 4`.
This compares a 17-token Think input and 32 generated IDs at 1,536 and 512
slots respectively. Four alternating pairs on Linux x86-64 with five threads
gave medians of 6.269 and 5.739 s with identical IDs. This standalone CLI
test excludes Android sampling, read-ahead during generation and the spike
experiment. The timings are specific to this run.

To compare a separate 0.3 host build with this version, run
`python3 check-prefill.py /path/to/old/shinkei-decode build/shinkei-decode think.gguf`.
Use the same compiler, build flags, thread count and machine. The script
alternates the order for repeated runs and checks the greedy sequence
including a 139-token input crossing the 128-token ring boundary.
It times the decode loop, excluding model setup and initial cache reset.
These elapsed times are separate from the Android tap-to-first-word metric.

### Verification

Linux x86-64 passed all four CTest checks. Using all 27 BF16 tensors of layer 4
expanded to FP32, six synthetic inputs including a reset agreed with NumPy
FP64 to maximum absolute error 3.363e-6 and RMSE 2.748e-7. The full quantized
decoder returned “4” for the example above. A Linux JVM using the Java
tokenizer and JNI entry point on the reassembled model returned “Paris” for
a question about France. The tokenizer matched 15 short multilingual samples.
The ARM64 library was cross-compiled and the APK signature checked. Android
device execution, thermal behavior, peak RAM and full-model agreement with
the original BF16 backend remain unverified. See [notices](mobile/NOTICE.txt).

## Hybrid block

`hybrid.cpp` follows BICLab's [hybrid attention](https://github.com/BICLab/SpikingBrain2.0/blob/02561132682c2a66925bb0df9f6a1d3f9e816723/spb2/sse_swa.py#L1087-L1222)
and [decoder block](https://github.com/BICLab/SpikingBrain2.0/blob/02561132682c2a66925bb0df9f6a1d3f9e816723/spb2/modeling_sse_swa_moba.py#L139-L196).
The target configuration has 26 hybrid blocks, 9 MoBA blocks and one global
attention block. The following notes cover the hybrid type.

1. Use a persistent tensor context for weights, input, recurrent state and
   `new_cache`. Pass a resolver for layer-relative tensor names to
   `build_hybrid`. Shapes are in GGML order. See `check-hybrid.cpp` for the
   allocation sequence and example resolver.
2. Expand both `output` and `updated` in the same graph. K/V writes precede
   local attention. The recurrent write is a separate graph root.
3. Before each new sequence, zero the recurrent state and call `reset_cache`
   on the backend-allocated window tensors. Call `prepare_token` with
   consecutive absolute positions starting at zero before each compute.
   A failed execution may have changed state. Reset before restarting.
4. The 128-slot ring stores already rotated keys and plain values. Absolute
   positions determine split-half RoPE phases with base 5,000,000. Only the
   write index wraps. Each of 8 K/V heads serves 4 adjacent query heads.
   The current token is included. Persistent FP32 K/V costs 1 MiB per hybrid
   layer, in addition to the 10 MiB recurrent state.

### Numerical coverage

`check-hybrid.py` compares GGML to FP64 NumPy using a chronological history
and independent attention, projection and MLP calculations. For recurrence
it reuses the FP64 equations in `check.py`. Synthetic projections have three
taps per row to keep the reference cheap. GGML runs dense matrix operations.
The check compares local attention, the normalized merge and final hidden
state. It uses absolute and relative tolerances of 5e-5, with a tighter
2e-6 check on uniform attention at the two wrap boundaries.

| Direct GCC build, x86-64 | Steps including reset | Maximum absolute error |
|---|---:|---:|
| Window, native CPU | 260 | 7.302e-6 |
| Full hybrid block, native CPU, extended | 131 | 6.056e-6 |
| Window, OpenMP | 260 | 7.421e-6 |
| Full hybrid block, OpenMP, short | 6 | 9.663e-7 |

Both thread counts (1 and 4) passed. The last step repeats the first input
after clearing both caches. The extended check includes 130 consecutive
steps followed by that reset. These checks do not establish parity with
trained weights, very long contexts, reduced precision or a phone.

## Recurrence in isolation

The test builds the graph once per thread count and runs 32 synthetic tokens
with a reset at token 17. It compares all 4,096 output values and all 2,621,440
state elements per token to the standalone C++ implementation. It also checks
the selected bank IDs, bitwise preservation of inactive banks and in-place
writeback. The tolerance is 2e-6 absolute plus 2e-5 relative. Inputs include
zero vectors, small vectors, identity updates, extreme logits and changing routes.

On Linux x86-64, GCC 14.2 direct builds with and without OpenMP passed at
1 and 4 threads. Native CMake tests also passed.
The original packed graph used about 12.2 MiB of GGML scratch in these tests, separate
from the 10 MiB of persistent state per layer. This is not a full-model peak.

### Graph contract

- Allocate the seven inputs in persistent storage. Clear the state once per
  independent sequence. Input shapes and address order are in `sse-ggml.h`.
- Call `shinkei::build_step` and expand **both** `output` and `updated`.
  The FP32 kernel writes the state directly. The updated view enforces
  a dependency on that write. See `check-ggml.cpp` for usage with
  deferred allocation. Preserve `banks` as a graph output if inspecting it.
- Softmax and top-two selection happen inside the graph. The FP32 CPU kernel
  partitions the 96 active bank/head pairs between workers. Each writes
  independent rows. The FP16 and FP32 reference paths gather the three
  banks for `ggml_gated_delta_net_ext` and write them with `ggml_set_rows`.
  Both implementations sum the three contributions in the same order.
- State stays in GGML layout (K contiguous). The scalar reference uses V
  contiguous. Transpose each head only when comparing or exchanging state.
- Weight Q/K before normalization. RMS normalization with epsilon divided by
  head width, followed by scaling by the inverse square root of that width,
  reproduces the BICLab denominator even for weakly routed heads.
- GGML argsort may break equal probabilities differently from PyTorch or the
  scalar reference. The cross-implementation route checks use distinct top
  scores. Exact ties remain backend-dependent.

## Reproduce the numerical check on Linux

Run from this directory with a C++17 compiler, Python 3 and NumPy.

```sh
python3 check.py
c++ -std=c++17 -O3 sse.cpp bench.cpp -o /tmp/shinkei-bench
/tmp/shinkei-bench
```

The check compares 16 synthetic steps of the FP32 kernel against FP64 NumPy
matrix operations, including changing routes, repeated visits, zero inputs,
tiny vectors, identity updates and extreme logits. Inactive states must remain
unchanged. This is a math check only. The trained-layer test above covers one layer. Comparison with the original
BF16/Triton runtime remains open.

## Run the isolated benchmark on Android arm64

For a Linux x86-64 host with Android NDK, ANDROID_NDK_HOME set and an authorized
ADB device, run the following from this directory. The binary needs about
260 MiB for recurrent state. Android execution has not yet been verified.

```sh
CXX="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++"
"$CXX" -std=c++17 -O3 -static-libstdc++ sse.cpp bench.cpp -o /tmp/shinkei-arm64
adb push /tmp/shinkei-arm64 /data/local/tmp/shinkei-arm64
adb shell 'chmod 700 /data/local/tmp/shinkei-arm64 && /data/local/tmp/shinkei-arm64'
```

The benchmark times 26 independent layer states on one thread with synthetic
inputs, two warm-ups and 20 measured passes. The median excludes projections,
window attention, MoBA, feed-forward layers, sampling and model weight reads.
Do not convert it to model tokens per second.

## Scope and memory

The input boundary is after SiLU and gate preparation, before routing.
For each token the shared bank and two of four sparse banks are updated.
Apply the selected softmax probabilities to Q and K before L2 normalization
(epsilon 1e-6). Sum the three outputs before SSE normalization. In the scalar reference, equal routing
scores prefer lower bank indices. PyTorch topk can order ties differently.
See [BICLab routing and decode](https://github.com/BICLab/SpikingBrain2.0/blob/02561132682c2a66925bb0df9f6a1d3f9e816723/spb2/sse_swa.py#L861-L954)
and [the recurrent kernel](https://github.com/BICLab/SpikingBrain2.0/blob/02561132682c2a66925bb0df9f6a1d3f9e816723/flash-linear-attention_dev/fla/ops/gated_delta_rule/fused_recurrent.py).

For [rsft_config.json](https://github.com/BICLab/SpikingBrain2.0/blob/02561132682c2a66925bb0df9f6a1d3f9e816723/spb2/configs/rsft_config.json),
one sequence uses 26 × 5 × 32 × 128 × 128 FP32 elements = 260 MiB.
The current FP32 KV cache uses 8192 × (10C + 26 × 128) bytes, where
C is the allocated context capacity. The app allocates 512, 1,024 or 1,536 slots.
The CLI allows up to 4,096.

| Capacity | Recurrent | KV | Combined |
|---:|---:|---:|---:|
| 512 | 260 MiB | 66 MiB | 326 MiB |
| 1,024 | 260 MiB | 106 MiB | 366 MiB |
| 1,536 | 260 MiB | 146 MiB | 406 MiB |
| 2,048 | 260 MiB | 186 MiB | 446 MiB |
| 4,096 | 260 MiB | 346 MiB | 606 MiB |

These figures exclude mapped weights, masks, allocator overhead, scratch
buffers, tokenizer, application and OS memory.
