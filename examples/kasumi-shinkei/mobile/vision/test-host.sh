#!/usr/bin/env bash
# From an independent Linux build, never overwrite the model files.
set -euo pipefail
: "${BUILD:?absolute output directory}" "${Q35:?absolute path to Q4_K_M}" "${EYE:?absolute path to mmproj-Q8_0}"
cd "$(dirname "$0")"
root=$(realpath ../../../..)
echo "423f10b6ec2d99c3378143d7cd3b80eb4887b3ed92103103ac59173b404f4f7c  $Q35" | sha256sum -c -
echo "650e2af8754b8b10e21debdbaf352cab43cd2435ec8ed56b893b9b581ae4a95c  $EYE" | sha256sum -c -
cmake -S "$root" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
    -DBUILD_SHARED_LIBS=OFF -DGGML_CPU_REPACK=OFF -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" \
    -DMTMD_VIDEO=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$BUILD" --target mtmd -j "${JOBS:-5}"
run=$(mktemp -d "$BUILD/vision.XXXXXXXX")
c++ -O3 -march=native -std=c++17 -I"$root"/{include,ggml/include,tools/mtmd} vision.cpp \
    -Wl,--wrap=ggml_swiglu_split,--wrap=ggml_mul_mat_ext "$BUILD"/tools/mtmd/libmtmd.a "$BUILD"/src/libllama.a \
    "$BUILD"/ggml/src/libggml{,-cpu,-base}.a "$BUILD"/vendor/hash/libvendor-hash.a \
    "$BUILD"/vendor/wuffs/libvendor-wuffs.a -lpthread -ldl -o "$run/vision"
here=$PWD
cd "$run"
echo "Results in $run"
python3 "$here/fixtures.py" > inputs
for p in .12 -1; do
    ./vision "$Q35" "$EYE" "$p" 12 5 < inputs > "result$p" 2> "log$p"
done
python3 "$here/report.py"
