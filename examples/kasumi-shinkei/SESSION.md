# Shinkei Lab 0.33 · Text session reuse

The ARM64 Lab APK uses version code 36 and the existing Lab certificate.
Install over 0.32, keeping the [private model files](VISION.md) and original 5B workflow.
The 5B library, vocabulary, adapter and model verification files match 0.32 byte for byte.
The new APK has SHA-256 `f56a1c460e674ab8e7a66e412d14ee3d66e5ecc707cc49fad36468aa03dcefae`.

## Reusing a text sequence

The worker can retain one loaded model and its recurrent and attention states in memory.
The text template includes the same empty thinking prefix in historical assistant turns
that the model consumed for generation. The app retokenizes the new prompt and reuses a
sequence only when every evaluated token ID matches the beginning of that prompt, the
mode and thread count still match, and there are at least eight new tokens.
Context changes including trimmed history or changed system hints cause a fresh pass.
The retained answer may include approximations made by the selected event policy.
Different batching and floating point order can alter predictions. Exact prefix matching
does not guarantee identical logits.

The text state is cleared on new chat, mode change, backgrounding, stop, low-memory
warnings and after 90 seconds of inactivity. Image requests use a separate short-lived
context and keep the original image prompt format. The existing 16-turn UI history,
512-token history allowance and 2,048-token context bounds remain in force. Reuse
reduces repeated work at the cost of retaining memory while the chat is active.

## Experimental pulse path

The prompt calibration reads a view of the up projection and avoids a full output copy.
For selected layers the fused decode operator assigns tiles of 128 rows through a
shared atomic counter. Workers can take additional tiles after finishing their first
assignment. The scheduler resets counters before each synchronous decode.
Dense is still the default. The separate **Confronta · 4 × 32** button runs a warm-up
and two pairs in opposite order on one local text prompt. The reference token IDs
come from the first dense run. The report compares T2 through T33 and flags changed
predictions, inconsistent results, major faults and thermal uncertainty. It does
not measure free-response quality or require a photo. Opening the comparison clears
the retained native sequence and preserves the visible transcript.

## Host results

Run `bash mobile/vision/test-series.sh` with absolute BUILD and Q35 paths as in the
[host setup](VISION.md). Only the text model is required. Recompute the saved results
with `python3 mobile/vision/series-report.py`. All results below are from x86-64 CPU
tests with five threads. The Galaxy S24 UI, memory use, sustained speed and thermal
behavior have not been tested with this build.

The [dense](mobile/vision/results/series/dense.csv) and
[event](mobile/vision/results/series/events.csv) checks each compare six short turns
with an independent cold run of the same updated code. Each mode gave matching
answers in all six pairs and recalled the code at turn five. At turn six, 164 of 190
input tokens were already evaluated. The early dense checks overlapped with a build.
The host load varied and several calls had major faults. These timings do not isolate
the effect of prefix reuse from the saved model load.

The median paired reduction in first-token time was 76.16% for the ten follow-ups
and 75.97% for the six follow-ups with zero recorded major faults on both sides.
This is latency before a reply starts. The comparison does not imply a corresponding
change in tokens per second.

Two 48-step tests compare D (dense), S (static event partitions) and B (dynamic tiles).
The [machining prompt](mobile/vision/results/series/bench.csv) ran DSBBSD after an
eight-step warm-up. The [story prompt](mobile/vision/results/series/reverse.csv)
ran BDSSDB after generating a dense reference. In each test all modes consumed the
same input IDs. Both scheduling variants gave the same decisions and omission counts.
No major faults were recorded during those decode intervals.

| Prompt | B time relative to D, first and second pair | Up rows skipped | Top choice agreement with D |
| --- | --- | --- | --- |
| Machining | -20.86%, +0.22% | 5.79% | 47/48 |
| Story | -3.97%, -1.19% | 5.97% | 48/48 |

An independent host JNI run of the Android trial on the machining prompt took
4.411, 4.428, 4.797 and 4.180 seconds for the four decode intervals in D/B/B/D
order. Total B time was 7.4% longer, with 32/32 matching first choices. That
run used OpenJDK and simulated normal thermal readings. The Java report logic
also has synthetic rejection tests in `tests/CheckPulseTrial.java`.

Across these tests the sign and magnitude vary. There is no established
sustained decode speedup. Avoid interpreting omitted rows as a percentage of
total computation, energy or physical memory traffic.
