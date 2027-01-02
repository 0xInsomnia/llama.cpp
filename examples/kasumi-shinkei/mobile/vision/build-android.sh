#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_NDK_HOME:?}" "${BUILD:?absolute build path}"
root=$(realpath ../../../..)
cmake -G Ninja -S "$root" -B "$BUILD" \
 -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
 -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_static \
 -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG -ffunction-sections -fdata-sections" \
 -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -ffunction-sections -fdata-sections" \
 -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_CPU_REPACK=OFF \
 -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_CCACHE=OFF -DGGML_BACKEND_DL=OFF \
 -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
 -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_MTMD=ON -DMTMD_VIDEO=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build "$BUILD" --target mtmd -j "${JOBS:-5}"
tc="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
"$tc/aarch64-linux-android28-clang++" -std=c++17 -O3 -fPIC -shared -static-libstdc++ \
 -march=armv8.2-a+dotprod+fp16 -fvisibility=hidden -I"$root"/{include,ggml/include,tools/mtmd} \
 -Wl,--wrap=ggml_swiglu_split,--wrap=ggml_mul_mat_ext,--gc-sections,--exclude-libs,ALL,-z,max-page-size=16384,-z,defs \
 vision.cpp "$BUILD"/tools/mtmd/libmtmd.a "$BUILD"/src/libllama.a "$BUILD"/ggml/src/libggml{,-cpu,-base}.a \
 "$BUILD"/vendor/hash/libvendor-hash.a "$BUILD"/vendor/wuffs/libvendor-wuffs.a -llog -landroid -ldl -o "$BUILD/libkasumi35.so"
