#!/usr/bin/env bash
# Package the ARM64 CPU library and tokenizer for local testing on Android.
set -euo pipefail
if [ "$#" -ne 4 ]; then
    echo "Usage: bash package.sh libshinkei.so tokenizer.json|vocab.bin think.gguf|--pinned output.apk" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
jar=${ANDROID_JAR:-"$ANDROID_HOME/platforms/android-35/android.jar"}
export PATH="${BUILD_TOOLS:-$ANDROID_HOME/build-tools/35.0.0}:$PATH"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work"/{classes,dex,assets,lib/arm64-v8a}
if [[ -n ${ECJ_JAR:-} ]]; then
    java -jar "$ECJ_JAR" -proc:none -8 -warn:none -classpath "$jar" -d "$work/classes" "$src"/*.java
else
    javac -source 8 -target 8 -encoding UTF-8 -bootclasspath "${BUILD_TOOLS:-$ANDROID_HOME/build-tools/35.0.0}/core-lambda-stubs.jar:$jar" -d "$work/classes" "$src"/*.java
fi
d8 --min-api 28 --lib "$jar" --output "$work/dex" "$work"/classes/it/kasumi/shinkei/*.class
if [[ "$2" == *.bin ]]; then
    echo "d03fd2df521a5a5790b5989a372797356bb6cd2b379c0b8289a17eec3cd18f56  $2" | sha256sum -c -
    cp "$2" "$work/assets/vocab.bin"
else
    python3 "$src/make-vocab.py" "$2" "$work/assets/vocab.bin"
fi
cp "$src/NOTICE.txt" "$src/Apache-2.0.txt" "$work/assets/"
cp "$src"/vision/{kasumi-it,scena-it}.txt "$work/assets/"
# Include the additional native dependencies in the app notices.
root=$(realpath "$src/../../..")
cat "$root"/vendor/hash/{xxhash/LICENSE,rotate-bits/LICENSE.md,sha256/LICENSE} >> "$work/assets/NOTICE.txt"
head -32 "$root/vendor/wuffs/LICENSE" >> "$work/assets/NOTICE.txt"
python3 - "$3" "$work/assets" <<'PY'
from pathlib import Path
import hashlib, struct, sys
model, dest = map(Path, sys.argv[1:])
if str(model) == "--pinned":
    # Rebuild the app for the already distributed mobile GGUF.
    size = 3704732672
    digest = "f140b20da582b2fe2ec72a29e54df7143885113a361cbe4e5eccccecf5c1e0d5"
else:
    size = model.stat().st_size
    with model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
(dest / "model.sha256").write_text(digest + "\n")
(dest / "model.size").write_bytes(struct.pack(">Q", size))
PY
# The separately supplied LoRA is optional. Reject a wrong base or payload
# before packaging. The app repeats both checks on the actual device bytes.
if [[ -n ${SHINKEI_LORA_FILE:-} ]]; then
    python3 - "$SHINKEI_LORA_FILE" "$work/assets" <<'PYLORA'
import hashlib, sys
from pathlib import Path
src, dest = map(Path, sys.argv[1:])
if (dest / "model.sha256").read_text().strip() != "f140b20da582b2fe2ec72a29e54df7143885113a361cbe4e5eccccecf5c1e0d5":
    raise SystemExit("Kasumi IT 0.1 requires the pinned mobile GGUF")
if src.stat().st_size != 4944216:
    raise SystemExit("Incorrect Kasumi IT 0.1 length")
raw = src.read_bytes()
if hashlib.sha256(raw).hexdigest() != "b12a8fef70b1da4e8b507d4bca37b4144215546c3ae6eb1b8992b91c8153905e":
    raise SystemExit("Incorrect Kasumi IT 0.1 digest")
(dest / "kasumi-it-01.safetensors").write_bytes(raw)
PYLORA
fi
native="$work/lib/arm64-v8a/libshinkei.so"
# 0.30 requires Q4, live pulses, wide prefill, the reference window, compact state, the paired and live CPU comparisons, full FFN and driver probes.
strip="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
"$strip" --strip-unneeded "$1" -o "$native"
"${strip%/*}/llvm-nm" -D --defined-only "$native" > "$work/symbols"
for method in sampleGates q4File enablePulses createWide sampleAdaptive createReference createCompact layerProbe stripedFFN pairedFFN stripeInfo ennBounded saveReplay stopReplay closeReplay; do
    grep " Java_it_kasumi_shinkei_Engine_${method}$" "$work/symbols"
done
# Separate CPU runtime for Qwen. Keep the 5B JNI library unchanged.
vision="$work/lib/arm64-v8a/libkasumi35.so"
"$strip" --strip-unneeded "${QWEN_LIB:?Set QWEN_LIB}" -o "$vision"
"${strip%/*}/llvm-nm" -D --defined-only "$vision" > "$work/vision-symbols"
for method in generate cancel release measure; do
    grep " Java_it_kasumi_shinkei_Vision_${method}$" "$work/vision-symbols"
done
aapt2 compile --dir "$src/res" -o "$work/res.zip"
# The original Lab signing identity supports an in-place Lab update.
# Leave the separate developer build intact unless explicitly selected.
variant=()
if [[ ${SHINKEI_LAB_UPGRADE:-0} == 1 ]]; then
    variant=(--rename-manifest-package it.kasumi.shinkei.lab)
fi
aapt2 link "${variant[@]}" "$work/res.zip" -I "$jar" --manifest "$src/AndroidManifest.xml" -A "$work/assets" -o "$work/unsigned.apk"
(cd "$work" && zip -q unsigned.apk lib/arm64-v8a/*.so && cd dex && zip -q ../unsigned.apk classes.dex)
zipalign -f -P 16 4 "$work/unsigned.apk" "$work/aligned.apk"
apksigner sign --ks "${KEYSTORE:?Set KEYSTORE}" --ks-pass "file:${PASS_FILE:?Set PASS_FILE}" --out "$4" "$work/aligned.apk"
apksigner verify --verbose "$4"
