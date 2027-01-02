# Shinkei Lab 0.34 · Selective output projection

Android ARM64, version code 37. Install over 0.33 with the existing Lab certificate.
No changes to the private [4B model and projector files](VISION.md), the 5B library,
tokenizer, adapter or 5B verification assets. APK SHA-256
`0bb69070159ba1b36cd636e9360ed35c6a438a4b3f4cdcbb022fe108bd447123`.

## How the experiment works

Dense remains the default. **Impulsi IT · Lab** combines the [0.33 event path](SESSION.md)
with a second, approximate shortcut in the Qwen3.5 text decoder.
The 4B model shares its input embedding with the output projection. Each greedy
choice normally reads 248,320 Q6_K rows of width 2,560. The new operator can
omit 104,132 of these rows on a selected step. It computes the other rows with
the CPU Q6_K dot product, writing negative infinity for omitted scores.
This is conditional computation on existing weights. No spiking network was trained.

* The first prediction uses the full vocabulary. The decoder also scans all rows every
  eighth step and on the next step after a lead of 0.5 logit or less.
* A candidate from the optional set within four logits of the winner on a full scan
  keeps the full vocabulary awake for the remainder of that answer.
* The two sets are built once from decoded token bytes. Controls, end markers and
  incomplete byte fragments stay available. The optional set covers specified ranges
  of other scripts. See [the exact rules](mobile/vision/lexical.h).
* The text and recent history are checked for those scripts and a short list of
  translation and language markers. Image requests always use the full vocabulary.
  The FFN shortcut can still operate on an image answer when enabled.

This heuristic can miss a sudden language switch, a symbol or a word. A later
refresh cannot fix an earlier wrong choice. Use dense for translation, mixed scripts
or comparisons requiring the full vocabulary. The switch is optional and resets
the retained text state when changed. The displayed percentages refer to separate
matrices and cannot be added or interpreted as a speedup.

## Host experiments

The [CNC sweep](mobile/vision/results/lexical/cnc-sweep.csv) tests the FFN alone.
Risk is recorded in thousandths of the calibration product norm. All runs replayed
the same dense inputs. The 3.5% setting matched 32/32 greedy choices. At 6% the
match was 31/32, falling to 29/32 at 9% and 12%. The latter skipped 27.64% of up
rows versus 5.74% at 3.5%. The app retains the 3.5% setting. This measures a
calibration target and gives no bound on final model error. Only the complete
first case of that sweep is included. Later interrupted or concurrent timings
were excluded.

The [OpenJDK JNI replay](mobile/vision/results/lexical/cnc-jni.csv) runs the app's
native comparison, with the real Q4_K_M file, five x86-64 CPU threads and simulated
thermal levels. After warm-up, the order was dense, combined, combined, dense.
The two combined runs matched all 32 reference choices each, skipped 5.74% of up
rows and 32.76% of vocabulary rows, and recorded zero major decode faults.
Post-prompt generation took 2.3% longer in one pair and 13.3% less in the other,
or 5.9% less in aggregate. Including the time to the first token reverses the result.
The separate two-turn chat returned OK then 73 with 59 of 83 input tokens reused.

The [story replay](mobile/vision/results/lexical/story.csv) used 24 predictions per
trial in the order combined, dense, vocabulary only, vocabulary only, dense,
combined. Each pass matched all 24 reference choices. Combined skipped
5.94% of the up rows and 29.70% of vocabulary rows.
Summed decode times for the two trials per mode were 24.43 s dense, 21.45 s
vocabulary only (-12.2%) and 18.09 s combined (-25.9%).
Host load and clock rates were uncontrolled. These two short sequences do not
establish a stable speed advantage, answer quality or throughput on the Galaxy S24.

## Reproduction

Use the model and prerequisites in [VISION.md](VISION.md). Set absolute BUILD
and Q35 paths and run `bash mobile/vision/test-lexical.sh`. With JAVA_HOME
set to a Linux JDK the script also runs the JNI replay. Case 0 is CNC, case 1
the story and case 2 Python. The script runs all cases sequentially, including
the additional cases outside the reported samples. The vocabulary check covers
the partition, control tokens, script and translation fallback, low-margin refresh
and the persistent full-scan switch. Android's **Confronta · 4 × 32** uses the
CNC sequence and reports post-prompt times separately from first-token latency.

