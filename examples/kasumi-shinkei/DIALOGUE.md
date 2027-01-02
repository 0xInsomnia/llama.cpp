# Shinkei Lab 0.32

Install in place over 0.31. The Lab package and signing certificate are unchanged.
Qwen uses the same [two GGUF files](VISION.md), SHA-256 checks and private filenames.
The native 5B library and its vocabulary, adapter and model verification assets are unchanged.
The APK has version code 35 and SHA-256
`ff969fe7d69bd2cf88029f8ff241394ed318245723be2ae2666611050ce7d934`.

## Conversation handling

There was no four-message limit in 0.31. It sent only one prior turn, reserved the full
768 output slots even when the remaining capacity was smaller, and could finish with
no visible answer if the first prediction was an end token. The original stall could
not be attributed to a specific cause without a device trace.

The Qwen screen now keeps the last 16 completed pairs in activity memory. A new chat
clears them. Only the newest contiguous suffix that fits within a 512-token history
budget and the 2,048-token context is sent. Whole turns are dropped from the oldest
end. A single long answer may leave no usable history. Counts beside **Memoria**
show the number included and the number available. The model still reprocesses its
input each time, so first-token latency can grow with the selected history.
Images remain separate from this transcript. The final image budget uses actual
multimodal tokens and can evict additional history.

The decoder can reduce its answer limit from 768 to as few as 64 when the request
alone is large. It reports an explicit error if even that would overflow. Only a
blank native generation can trigger one automatic dense retry with a clarification
instruction. Memory and thermal protections still stop generation. The app now
distinguishes Android memory warnings, leaving the foreground and manual cancellation.
An elapsed-time indicator covers preparation up to the first streamed text.

## Host regression checks

The old dense Q4 model invented both tested definitions on standalone prompts.
Local, whole-word hints now disambiguate two Italian slang terms in the current
question. Model weights have not changed. The new text instruction also asks the model
to seek clarification. These checks cover known examples and do not establish an
improvement in general Italian knowledge.

Three standalone text checks passed on the updated CPU build with a 64-token cap.
The two definitions gave the anatomical meaning and the oral-sex meaning respectively.
The adjective describing a car was interpreted as a compliment. In the 0.31 comparison
the cap was 36 and the third response was truncated after an incorrect interpretation.

A Linux OpenJDK test using the native bridge and real 4B model sent six short prompts
in sequence, alternating dense and selective decoding. The initial prompt assigned
the number 73. Answers were OK, 5, 7, blu, 73 and 17. The fifth answer recovered the
number from the first prompt. Retained turn counts progressed from zero to five.
A separate Java test rotates 128 synthetic exchanges. The C++ test uses synthetic
token counts for budget boundaries. No Android device run is implied.

From the mobile directory with a JDK and a C++17 compiler, run the boundary tests
in a separate build directory.

```sh
mkdir -p "$BUILD"
javac -encoding UTF-8 -d "$BUILD" RecentTurns.java tests/CheckRecentTurns.java
java -cp "$BUILD" it.kasumi.shinkei.CheckRecentTurns
c++ -std=c++17 vision/check-dialogue.cpp -o "$BUILD/check-dialogue"
"$BUILD/check-dialogue"
```

Use the [0.31 build instructions](VISION.md) to rebuild both the Qwen runtime and APK.
