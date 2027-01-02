# Shinkei Lab 0.35 · Activation cost and long text turns

Android ARM64, version code 38. The original Lab certificate and package are
unchanged. Install over 0.34 and keep the existing [model files](VISION.md).
The 5B library, vocabulary, adapter and model verification files match 0.34.
APK SHA-256 `22660b8054f9e9376abc10fd0d569058a886ac11354cd75ecfa531434448af53`.

## Changes

* The optional [Italian event path](LEXICAL.md) calibrates the FFN with the
  same vector SiLU as single-token inference. The operator uses one reusable
  512-float buffer (2 KiB) on the single decoder. The sample size, error
  budget, activity threshold and vocabulary policy stay unchanged. SIMD math
  can round differently than scalar exp, so other prompts can change decisions.
  An experimental multi-worker histogram showed substantial timing variance
  and higher median cost here. It was left out of the app.
* During an active text chat both modes try to continue the exact previous token
  sequence before applying the cold-start 512-token history budget. The sequence
  must match in full, have at least eight new tokens and leave room for the entire
  requested output. There is still a 2,048-token context and a 768-token reply
  budget in the UI. The 16-turn UI history, 90-second idle expiry and existing
  [release triggers](SESSION.md) still apply. The model can now see older context
  on a cache hit, so restarting a chat or losing the retained state can change
  an answer. Images keep their previous context policy.
* The four-run comparison now reports mean time including the first token
  separately from post-prompt generation. A major fault during preparation
  invalidates the combined time without disqualifying an otherwise clean
  decode measurement. The warm-up and initial model load are excluded.
  The two pairs are a short diagnostic, not a sustained speed test.

## Measurements

All measurements are from a shared x86-64 CPU host. Device speed, RAM,
battery use and thermal behavior on the Galaxy S24 remain unmeasured.

The [0.34 profile](mobile/vision/results/startup/profile.csv) used wall-clock
instrumentation around vocabulary preparation and inside the calibration
callback. The first event trial spent 10.91 ms building the vocabulary lists
and 138.50 ms in calibration callbacks in 8.72 s to the first token. Vocabulary
preparation fell below 0.01 ms in the second event trial. Most of the start
time lies outside those two operations.

In the [isolated synthetic comparison](mobile/vision/results/startup/fit.csv)
each iteration group covers 31 fits with 24 positions. Six groups per mode
after warm-up gave median times of 83.26 ms scalar and 43.95 ms vectorized,
a 47.2% reduction in that operation. Across 48 additional samples with 8 to 24
positions there were zero differences in layer eligibility, means or active
threshold tables on the host.

The [actual 4B comparison](mobile/vision/results/startup/start.csv) uses the CNC
request with the same model loaded, a new context per pass, five threads and
the same vocabulary policy. W is warm-up, S scalar and F vectorized. The two
measured pairs agreed on all five predictions, 14 active layers and 64,851
omitted up rows per four decode steps. First-token times varied from 3.74 to
8.66 s. Each mode won once. This test cannot establish a stable latency gain.

The [long-turn test](mobile/vision/results/startup/history.csv) sent a synthetic
579-token prompt with the code 73, then asked for the code. The old history
selection would have omitted that exchange, as checked with the same tokenizer.
The new decoder reused 580 of 604 tokens and returned 73. The follow-up took
2.83 seconds to the first token. The first turn and follow-up are different
requests, so their times cannot be used to calculate a speedup.

A separate fresh request reused zero tokens. It also exposed a model error.
Given “Scrivi solo 5.” the model began a numbered list and hit the test's
12-token cap.
The dense JNI check produced the same 12 tokens. With the more explicit
“Scrivi solo la cifra 5.” dense returned 5. This ambiguity still exists.

## Reproduction

Set absolute BUILD and Q35 paths as in [VISION.md](VISION.md), then run
`bash mobile/vision/test-startup.sh` for the CPU tests. The older profile
is included separately for context. The long-history fixture is synthetic.
Android chat and the vision projector were not exercised on a physical phone.
The Java checks in mobile/tests/CheckPulseTrial.java cover opposed total and
decode results as well as startup faults. The host JNI warm-up also checked
that the native result carries the new tenth field.
