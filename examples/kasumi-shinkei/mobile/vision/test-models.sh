#!/usr/bin/env bash
# The independent Linux CPU configuration is shared with test-host.sh.
set -euo pipefail
: "${BUILD:?absolute path to the host build}" "${WEIGHTS:?absolute path to the six files in models.sha256}"
cd "$(dirname "$0")"
root=$(realpath ../../../..)
(cd "$WEIGHTS" && sha256sum -c -) < models.sha256
cmake -S "$root" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMON=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_MTMD=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_CPU_REPACK=OFF \
    -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DMTMD_VIDEO=OFF
cmake --build "$BUILD" --target mtmd -j "${JOBS:-5}"
run=$(mktemp -d "$BUILD/models.XXXXXXXX")
c++ -O3 -march=native -std=c++17 -I"$root"/{include,ggml/include,tools/mtmd} -DSHINKEI_COMPARE_MODELS vision.cpp \
    -Wl,--wrap=ggml_swiglu_split,--wrap=ggml_mul_mat_ext "$BUILD"/tools/mtmd/libmtmd.a "$BUILD"/src/libllama.a \
    "$BUILD"/ggml/src/libggml{,-cpu,-base}.a "$BUILD"/vendor/hash/libvendor-hash.a \
    "$BUILD"/vendor/wuffs/libvendor-wuffs.a -lpthread -ldl -o "$run/models"
echo "Results in $run"
run_case() {
    local name=$1 mode=$2 label=${3:-$2}
    "$run/models" "$WEIGHTS/$name.gguf" "$PWD" "$mode" 5 "$WEIGHTS/${name}eye.gguf" \
        > "$run/$name-$label.tsv" 2> "$run/$name-$label.log"
}
for mode in bench photo; do
    for name in q4 hau deck; do run_case "$name" "$mode"; done
done
for name in q4 hau deck; do
    for mode in fresh short dense events; do run_case "$name" "$mode"; done
done
for name in deck hau q4; do run_case "$name" bench repeat; done
for name in q4 hau deck; do
    for mode in solo role; do run_case "$name" "$mode"; done
done
python3 models-report.py "$run"
