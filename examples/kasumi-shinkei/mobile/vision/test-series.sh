#!/usr/bin/env bash
# The independent Linux CPU configuration is shared with test-host.sh.
set -euo pipefail
: "${BUILD:?absolute path to the host build}" "${Q35:?absolute path to the Q4_K_M file}"
cd "$(dirname "$0")"
root=$(realpath ../../../..)
echo "423f10b6ec2d99c3378143d7cd3b80eb4887b3ed92103103ac59173b404f4f7c  $Q35" | sha256sum -c -
cmake -S "$root" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMON=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_MTMD=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_CPU_REPACK=OFF \
    -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DMTMD_VIDEO=OFF
cmake --build "$BUILD" --target mtmd -j "${JOBS:-5}"
run=$(mktemp -d "$BUILD/series.XXXXXXXX")
c++ -O3 -march=native -std=c++17 -I"$root"/{include,ggml/include,tools/mtmd} -DSHINKEI_SERIES vision.cpp \
    -Wl,--wrap=ggml_swiglu_split,--wrap=ggml_mul_mat_ext "$BUILD"/tools/mtmd/libmtmd.a "$BUILD"/src/libllama.a \
    "$BUILD"/ggml/src/libggml{,-cpu,-base}.a "$BUILD"/vendor/hash/libvendor-hash.a \
    "$BUILD"/vendor/wuffs/libvendor-wuffs.a -lpthread -ldl -o "$run/series"
echo "Results in $run"
for mode in dense events bench reverse; do
    "$run/series" "$Q35" "$mode" > "$run/$mode.csv" 2> "$run/$mode.log"
done
python3 series-report.py "$run"
