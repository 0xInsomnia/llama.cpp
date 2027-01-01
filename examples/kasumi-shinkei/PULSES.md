# Shinkei Lab 0.28 · Live INT8 events on CPU

## What runs in a chat

Use **Chat · A · Originale** to select D or E. Both profiles run on CPU
and keep the same verified Think 5B GGUF. The setting lasts for this app
session. Reopening the engine packs two matrices into working memory.
No converted weights or chat text are written to disk.

| Profile | FFN down projection at layers 3 and 4, starting at T2 |
|---|---|
| A, default | Original GGML Q6_K |
| D | Dense grouped INT8, all groups |
| E | Same INT8, omit groups with no active duration when profitable |

D and E use the same wide prompt schedule, adaptive attention and FP32
state as standard chat. Other projections, prompt processing and the
first output choice use the standard kernels. Reusing an earlier prefix
can carry forward the effect of prior generated tokens. Switching the
profile closes the engine. A new engine rebuilds the conversation state.

The 0.27 chat did not run the lab's INT8 event comparison during decoding.
The new [schedule](pulse-decode.h) executes inside generation. It shares
the CPU graph's input and destination buffers and replans when threads
change. Counters reset on every call. The report counts FFN evaluations,
including a possible final EOS evaluation. It shows the two actual
skipped-group ratios. Those ratios concern just these projections.

## Meaning of an event

For an INT8 activation with signed value x, the linear time code has one
onset at 127 − |x| if x is nonzero. Its sign determines the sign of the
weight contribution. Integrating over the remaining ticks gives x times
the weight. The production implementation uses that identity directly.
Four signed durations share a dot product. If at least 4 of the 32 groups
in a 128-input block are silent, E builds a list of the active groups.
Otherwise it uses the dense loop. No nonzero quantized value is dropped.
This is sparse INT8 arithmetic, with no simulation loop over time or
trained spiking neurons. It is separate from the model's recurrent banks.

A fixed ordering within each block groups often-silent channels together.
It comes from the first 16 tokens of a separate counting task. Only the
current input can authorize a skip. The shipped order contains integer
indices and each block is checked for a complete permutation. The two
INT8 conversions change the original Q6_K weights and activation scales,
so A can produce different answers.

## Measured effect

The [six Fast prompts](mobile/tests/CheckPulseInputs.java) use the default
Italian instructions. Each of three engines runs once for warm-up. Two
sweeps run the six permutations and then reverse both sample and method
order. Each pass feeds the same reference IDs to all modes. The timed
interval runs from T1 to T32, i.e. 31 generated steps, including the
harness copying logits. Opening, packing, warm-up and prompt time are
excluded. These [host measurements](mobile/tests/pulse-chat.csv) use
five threads on x86-64 with 1,024 cache positions. They cannot establish
a speedup or a slowdown on the S24.

| Sample | A sum | D sum | E sum | Median E vs A time | Median E vs D time |
|---|---:|---:|---:|---:|---:|
| All 12 triplets | 27.350 s | 27.992 s | 28.793 s | +4.11% | +4.75% |
| 6 triplets without major faults | 13.694 s | 13.709 s | 14.521 s | +4.11% | +9.75% |

The fault-free set is the entire second sweep. Its order and cache history
are confounded with fault status. E won 4/12 versus A and 4/12 versus D.
This small sample gives no reason to make E the default.

D and E matched on every logit, top choice, processed prefix, recurrent
bank and KV tensor. A and E agreed on the top choice at 181/186 positions
after T1 in each sweep. Repeating the six tasks does not double the number
of independent positions. These comparisons do not score complete answers.

E skipped 34.895% of groups at layer 3 and 13.445% at layer 4. Each INT8
matrix has 23.75 MiB of codes. Skipping about 11.48 MiB per generated
step leaves 36.02 MiB of INT8 codes versus 38.96 MiB of original Q6_K
weights. The net 2.95 MiB is only about 0.09% of the [whole decoder
matrix payload](BANDWIDTH.md). These are logical weights, excluding scales
stored separately, indexing and other overhead. They do not measure memory
bus traffic. E still needs the entire packed 47.5 MiB plus bookkeeping.

## Reproduction and tests

Use the [static Linux setup](WINDOW.md#reproduce) and the pinned model.
Run from this directory in Bash. The summary without arguments uses the
committed rows. The order generation is optional and prints a fresh
include file for comparison with the committed one.

```bash
set -eu
javac -encoding UTF-8 -d "$BUILD" mobile/{Bpe,Conversation}.java mobile/tests/Check{Pulse,Pruning}Inputs.java
java -cp "$BUILD" it.kasumi.shinkei.CheckPulseInputs vocab.bin > "$BUILD/fast.ids"
java -cp "$BUILD" it.kasumi.shinkei.CheckPruningInputs vocab.bin > "$BUILD/fixture.ids"
for name in make-pulse-order check-pulses; do
  c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
      -I../../ggml/include -I../../ggml/src "mobile/tests/$name.cpp" \
      "$BUILD/libshinkei-ggml.a" "$BUILD/ggml/src/libggml"{,-cpu,-base}.a \
      -ldl -lpthread -o "$BUILD/$name"
done
"$BUILD/make-pulse-order" think.gguf < "$BUILD/fixture.ids" > "$BUILD/pulse-order.inc"
cmp pulse-order.inc "$BUILD/pulse-order.inc"
"$BUILD/check-pulses" think.gguf < "$BUILD/fast.ids" > "$BUILD/pulses.csv"
python3 mobile/tests/summarize-pulses.py "$BUILD/pulses.csv"
```

The [ARM64 check](mobile/tests/check-pulse-arm.cpp) uses actual packed
weights and synthetic inputs with a range of silence levels. On QEMU,
389,120 integer sums matched in the dense, sparse and explicit time-coded
versions. Build like the [ARM64 projection test](PROMPT.md#reproduce) using
the new source file. No emulator timing is used. The Android package
retains the 0.27 signer, pinned vocabulary, adapter and model digest.
Code 31 has 27 checked JNI symbols. APK SHA-256 is
`05e43e2e7ad0c4dc460d7801be888a6f83be52d463465d5babf0ab5f7607ebff`.

The [desktop JNI test](mobile/tests/CheckPulseChat.java) produced 512
visible Fast tokens with E on an English programming task, with 511 calls
per selected projection. Two other requests ended naturally after 53 and
122 tokens. The cap allows longer answers without forcing their length.
The JNI test also checked changing thread counts, cancellation, reusing a
prefix, and reopening A without stale pulse counters. Seven CTest cases
passed. There was no physical S24 run of 0.28 during these checks.
