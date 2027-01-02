#!/usr/bin/env bash
# Run from examples/kasumi-shinkei. Input models are never modified.
set -euo pipefail
umask 077
: "${BUILD:?Set BUILD to a separate directory}"
: "${Q2:?Set Q2 to the Qwen3.5 2B GGUF}"
: "${Q4:?Set Q4 to the Huihui 2507 GGUF}"
: "${Q35:?Set Q35 to the Huihui Qwen3.5 4B GGUF}"
verify_model() {
    local actual
    actual=$(sha256sum < "$1")
    test "${actual%% *}" = "$2" || { echo "Wrong model: $1" >&2; exit 1; }
}
verify_model "$Q2" aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223
verify_model "$Q4" b1324e2f1bd2e0610d591f54f93e38d90b187f69d1f215f4cace349eade678d7
verify_model "$Q35" 423f10b6ec2d99c3378143d7cd3b80eb4887b3ed92103103ac59173b404f4f7c
if [[ -n ${REPAIRED:-} ]]; then
    verify_model "$REPAIRED" 83fdaf659d24233db97a0bfbedeb6372e6ac7370db1478448844dcded9cbc561
fi
cmake -S ../.. -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMON=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DBUILD_SHARED_LIBS=OFF -DGGML_CPU_REPACK=OFF -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG"
cmake --build "$BUILD" --target llama -j 4
out=$(mktemp -d "$BUILD/qwen.XXXXXXXX")
echo "Results in $out"
t=mobile/tests/qwen
build_probe() {
    local target=$1
    shift
    c++ "$@" -O3 -march=native -Wno-deprecated-declarations -std=c++17 -I../../include -I../../ggml/include \
    "$t/probe.cpp" -DSHINKEI_EVENTS -Wl,--wrap=ggml_swiglu_split "$BUILD/src/libllama.a" \
    "$BUILD/ggml/src/libggml"{,-cpu,-base}.a -ldl -lpthread -o "$out/$target"
}
build_probe probe
build_probe fused -DSHINKEI_FUSED
build_probe probe35 -DSHINKEI_QWEN35 -DSHINKEI_FUSED
exe="$out/probe"
for name in ability free fixed; do python3 "$t/fixtures.py" "$name" >"$out/$name.in"; done
run_probe() {
    "$exe" "$1" 4 "$2" < "$out/$3.in" > "$out/$4" 2> "$out/$4.log"
}
head -1 "$out/fixed.in" | "$out/probe" "$Q4" 4 verify > "$out/verify.txt" 2> "$out/verify.log"
run_probe "$Q4" compare fixed compare.csv
run_probe "$Q4" ability ability q4-ability.tsv
run_probe "$Q4" ability-events ability q4-events-ability.tsv
run_probe "$Q4" free free q4-free.tsv
run_probe "$Q4" events free q4-events-free.tsv
run_probe "$Q2" ability ability q2-ability.tsv
run_probe "$Q2" free free q2-free.tsv
run_probe "$Q2" think2 ability q2-think.tsv
if [[ -n ${REPAIRED:-} ]]; then run_probe "$REPAIRED" free free repaired-free.tsv; fi
exe="$out/fused"
head -1 "$out/fixed.in" | "$exe" "$Q4" 4 verify > "$out/verify-fused.txt" 2> "$out/verify-fused.log"
run_probe "$Q4" compare fixed compare-fused.csv
exe="$out/probe35"
head -1 "$out/fixed.in" | "$exe" "$Q35" 4 verify > "$out/verify35.txt" 2> "$out/verify35.log"
run_probe "$Q35" compare fixed compare35.csv
run_probe "$Q35" ability ability q35-ability.tsv
run_probe "$Q35" ability-events ability q35-events-ability.tsv
run_probe "$Q35" free free q35-free.tsv
run_probe "$Q35" events free q35-events-free.tsv
python3 "$t/report.py" "$out"
