#!/usr/bin/env bash
# Requires the CPU-only static mtmd build described in test-series.sh.
set -euo pipefail
: "${BUILD:?absolute host build directory}" "${Q35:?absolute Q4_K_M model path}" "${JAVA_HOME:?Linux JDK}"
cd "$(dirname "$0")"
root=$(realpath ../../../..)
echo "423f10b6ec2d99c3378143d7cd3b80eb4887b3ed92103103ac59173b404f4f7c  $Q35" | sha256sum -c -
run=$(mktemp -d "$BUILD/profile.XXXXXXXX")
mkdir -p "$run/jit/classes"
ln -s "$Q35" "$run/jit/q35.bin"
"$JAVA_HOME/bin/javac" -encoding UTF-8 -d "$run/jit/classes" jni/Vision.java ../{RecentTurns,PromptProfile,PulseTrial}.java ../tests/CheckPromptProfile.java
"$JAVA_HOME/bin/java" -cp "$run/jit/classes" it.kasumi.shinkei.CheckPromptProfile "$PWD"
lib="$JAVA_HOME/lib/server"
c++ -O3 -march=native -std=c++17 -I"$root"/{include,ggml/include,tools/mtmd} \
    -DSHINKEI_JNI_TEST -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" vision.cpp jni/main.cpp \
    -Wl,--wrap=ggml_swiglu_split,--wrap=ggml_mul_mat_ext "$BUILD"/tools/mtmd/libmtmd.a "$BUILD"/src/libllama.a \
    "$BUILD"/ggml/src/libggml{,-cpu,-base}.a "$BUILD"/vendor/hash/libvendor-hash.a \
    "$BUILD"/vendor/wuffs/libvendor-wuffs.a -lpthread -ldl -L"$lib" -Wl,-rpath,"$lib" -ljvm -o "$run/jit/runner"
export PROFILE_DIR="$PWD"
(cd "$run" && jit/runner | tee profile.tsv)
