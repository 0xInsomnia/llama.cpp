# Shinkei Lab 0.31 · Qwen3.5 4B

The Android release adds a separate offline text and still-image screen.
It leaves the original 5B engine, adapter, vocabulary and model data in place.
The historical [Qwen study](QWEN-EVENTS.md) describes the text-only host work before this integration.

## On the phone

Install the ARM64 Lab update over 0.30. It uses version code 34, package
`it.kasumi.shinkei.lab` and the existing Lab certificate. Select **Qwen3.5 · 4B / Chat e immagini**.
Download and import the first file for text and both for photos. The buttons open the external browser.
The application has no Internet permission. A browser download and a private copy of both files
temporarily occupy about 6.15 GB together. Allow 6.5 GB free. The APK contains neither model file.

| Import | Bytes | SHA-256 |
| --- | ---: | --- |
| [Text Q4_K_M](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/resolve/9d3aebb998fcf084086a3d1c60c31035fcfbf8e1/Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf) | 2,707,514,688 | `423f10b6ec2d99c3378143d7cd3b80eb4887b3ed92103103ac59173b404f4f7c` |
| [Vision Q8_0](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/resolve/9d3aebb998fcf084086a3d1c60c31035fcfbf8e1/Huihui-Qwen3.5-4B-abliterated.mmproj-Q8_0.gguf) | 366,894,720 | `650e2af8754b8b10e21debdbaf352cab43cd2435ec8ed56b893b9b581ae4a95c` |

Both GGUF files come from the same
[Huihui quantization revision](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/tree/9d3aebb998fcf084086a3d1c60c31035fcfbf8e1).
The import checks length and SHA-256 before replacing a private copy.
The button inside the setup panel removes just the two internal Qwen files.
No original photo is copied to storage. The selected image stays in memory until removed, replaced or the screen is destroyed.

Use **Foto** to select an image and **Invia** to ask about it.
The app retains one preceding text exchange, reprocesses the selected photo on each turn,
uses greedy Fast decoding with a 2,048-token context and reserves up to 768 generated tokens.
If the context would overflow, shorten the question or use **Nuova chat**.
The app decodes the phone image to at most 768 pixels on the longer edge and uses a target
budget of 196 to 256 image tokens. The vision component is loaded only with image input,
then released before text generation. It supports a single still image. Video, camera streaming,
image generation and voice are outside this build.

The model is an abliterated derivative. This names the modification and provides no
guarantee about refusals or downstream accuracy. The image instruction asks for literal
transcription when requested. An earlier low-resolution run miscounted a group of four and
produced HTML instead of the two short codes. The revised prompt and resolution were
tuned on these fixtures. Treat them as regression checks.

## Event policy

**Impulsi selettivi** is off by default. The new path uses the 3.5% local product-error
budget of the text experiment. It calibrates on the final text block with at least eight
positions and dense prompt computation. In multimodal inference the projection and
image input stay dense. The last text chunk supplies the calibration. The final model
layer always stays dense.

A histogram collected alongside the error estimates predicts the share of silent rows.
Only layers predicting at least 12% silence use the fused kernel for single-token decode.
Other layers retain stock matrix multiplication. This is a heuristic. A preliminary 20%
cutoff kept all layers dense on several short prompts. The app counts skipped rows
against all 32 up projections. It estimates the missing up values from prompt means.
The threshold can change answers. It does not convert the network into a trained spiking model.

**Controllo automatico** in the file panel constructs two different colored circles locally
and checks both execution paths with a 12-token cap. It has a copyable diagnostic report.
The two inputs differ, so use this for functionality only. The first-token time includes
model initialization. Throughput counts subsequent calls including a possible end token.
Faults cover the request. Stop, backgrounding and Android memory warnings request cancellation.
A running vision operation can take time to reach a cancellation point.

## Build and verification

Build against this fork with CMake, Ninja, NDK r27c and Android API 28 for an ARM64 CPU
with dot product and FP16. From the mobile directory use a separate absolute build directory.

```bash
export BUILD=/absolute/path/to/arm64-build
bash vision/build-android.sh
export QWEN_LIB="$BUILD/libkasumi35.so"
```

Follow the existing [packaging instructions](README.md) with the 0.30 5B library,
pinned vocabulary, Lab signing environment, optional adapter and Android 35 build tools.
The package step checks the JNI entry points of both engines. The original signed APK
and this release share a certificate. No signing material is stored here.

To run the native harness on Linux set BUILD to a separate absolute directory,
Q35 and EYE to the local file paths, install Pillow and DejaVu Sans Bold, then run
`bash mobile/vision/test-host.sh` from this example. The fixtures are synthesized offline.
The two passes use five host threads and one attempt per input with greedy decoding.
The raw output columns are filename, text, tokens, cap status, selected layers, skipped rows,
decode steps, first-token seconds, subsequent seconds and major faults.
The runs were sequential by policy on a shared machine with varying background load.
Do not infer a speedup or S24 throughput from them.

## Lab 0.31 checks

The [selective run](mobile/vision/results/result.12) returned both colors, both three-character codes,
both square counts, the stock-cutting answer and the sorted digits correctly. The test
used 19 post-prompt decode calls including stop predictions. It skipped 409,782 of 5,603,328
possible up rows (7.31%). Between 15 and 19 of the 31 eligible layers selected the event
kernel per input. The first output token comes from dense prompt processing in both paths.
Most answers are very short, so this gives limited evidence about longer generations.
A smoke test on these examples cannot establish general OCR accuracy or compare model intelligence.

The host JNI smoke test used the native bridge with a matching Java signature on OpenJDK
and checked early cancellation, malformed RGB input and streaming a short answer.
The signed ARM64 package passed signature and alignment checks. Its 5B library,
vocabulary and adapter match the previous release byte for byte. The phone UI,
thermal behavior, actual memory pressure and token throughput remain unverified.

APK SHA-256 for the distributed Lab build
`d348a7657eba171c1370a824468bd718d7c80135dfb6a62b5132452b6ad8018d`.

The [dense control](mobile/vision/results/result-1) passed the same six image and two
text checks. The recorded answer text and stop status matched in all eight cases.
To verify the saved results, run `python3 ../report.py` from `mobile/vision/results`.
