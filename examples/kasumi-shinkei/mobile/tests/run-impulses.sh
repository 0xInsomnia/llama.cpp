#!/usr/bin/env bash
# From examples/kasumi-shinkei, with a matching local GGUF and BPE table.
set -euo pipefail
umask 077
: "${BUILD:?Set BUILD to the static CMake build directory}"
: "${JAVA_HOME:?Set JAVA_HOME to a JDK}"
echo "f140b20da582b2fe2ec72a29e54df7143885113a361cbe4e5eccccecf5c1e0d5  think.gguf" | sha256sum -c -
echo "d03fd2df521a5a5790b5989a372797356bb6cd2b379c0b8289a17eec3cd18f56  vocab.bin" | sha256sum -c -
mkdir -p "$BUILD"
out=$(mktemp -d "$BUILD/impulses.XXXXXXXX")
private=$(mktemp -d "$out/raw.XXXXXXXX")
trap 'rm -rf -- "$private"' EXIT
echo "Results in $out"
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF
cmake --build "$BUILD" --target shinkei-ggml -j 4
for name in build-q4 capture-impulses scan-pulse-rest check-impulses; do
    c++ -O3 -march=native -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
        -I../../ggml/include -I../../ggml/src "mobile/tests/$name.cpp" \
        "$BUILD/libshinkei-ggml.a" "$BUILD/ggml/src/libggml"{,-cpu,-base}.a \
        -ldl -lpthread -o "$private/$name"
done
javac -encoding UTF-8 -d "$private" mobile/{Bpe,Conversation}.java mobile/tests/Check{PulseInputs,ImpulseItalian}.java
italian() { java -cp "$private" it.kasumi.shinkei.CheckImpulseItalian vocab.bin "$1"; }
italian calibrate > "$private/cal.ids"
italian free > "$private/free.ids"
italian tone > "$private/tone.ids"
java -cp "$private" it.kasumi.shinkei.CheckPulseInputs vocab.bin > "$private/pulses.ids"
cache="$private/cache.bin"
"$private/build-q4" think.gguf "$cache"
python3 - "$cache" <<'PY'
import hashlib,sys
with open(sys.argv[1],"rb") as f:
    digest=hashlib.file_digest(f,"sha256").digest()
with open(sys.argv[1],"ab") as f:
    f.write(digest)
PY
cat "$private/cal.ids" "$private/pulses.ids" | "$private/capture-impulses" think.gguf "$cache" "$private/trace.bin"
python3 mobile/tests/fit-impulses.py "$private/trace.bin" "$private/fit" > "$out/impulse-products.csv"
"$private/scan-pulse-rest" "$private/trace.bin" > "$out/impulse-rest.csv"
run_profile() { "$private/check-impulses" think.gguf "$cache" "$private/fit" "$@"; }
head -1 "$private/pulses.ids" | run_profile verify G H P30
run_profile fixed F G H P30 < "$private/pulses.ids" > "$out/impulse-replay.csv"
run_profile free F H < "$private/free.ids" | italian decode > "$out/impulse-italian.txt"
run_profile tone F H < "$private/tone.ids" | italian decode > "$out/impulse-tone.txt"
python3 mobile/tests/summarize-impulses.py "$out"
