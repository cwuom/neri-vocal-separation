#!/usr/bin/env bash
# Build the app's libexecutorch.so: ExecuTorch v1.5.1 plus the SME1 packing patch (cpu/patch-xnnpack.py), only for arm64 phones with SME and without SME2
# Usage: cpu/build-jni.sh <work dir> <python with torch and executorch>
# Downloads the executorch source if the work dir does not have it, and the fbjni 0.7.0 AAR from Maven Central
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
work=$(mkdir -p "$1" && cd "$1" && pwd -P); py=$2
src="$work/executorch"; out="$work/android-jni"
NDK=${ANDROID_NDK:-$HOME/Library/Android/sdk/ndk/30.0.16248370}
if ! test -d "$src/.git"; then
    git clone --depth 1 --branch v1.5.1 https://github.com/pytorch/executorch.git "$src"
fi
test "$(git -C "$src" rev-parse HEAD)" = 3b60683923245cf472b7323426920e15623ba361
test -f "$src/backends/xnnpack/third-party/XNNPACK/CMakeLists.txt" || git -C "$src" submodule update --init --jobs 5 --depth 1 -- \
    backends/xnnpack/third-party/{FP16,FXdiv,XNNPACK,cpuinfo,pthreadpool} third-party/{flatbuffers,flatcc,gflags,json,pocketfft}
"$py" -I "$here/patch-xnnpack.py" "$src/backends/xnnpack/third-party/XNNPACK"
fbjni="$out/extension/android/third-party/fbjni/fbjni.aar"
mkdir -p "$(dirname "$fbjni")"
test -f "$fbjni" || curl -fsSL https://repo.maven.apache.org/maven2/com/facebook/fbjni/fbjni/0.7.0/fbjni-0.7.0.aar -o "$fbjni"
echo "7e319ae110ac5e5ef18904170aea5c3e753e915d196699d7fd39d36c8e1dfe36  $fbjni" | shasum -a 256 -c -
# the library keeps source paths; make them relative so the build folder does not leak out
flags="-ffile-prefix-map=$src=executorch -ffile-prefix-map=$out=build -ffile-prefix-map=$NDK=ndk"
cmake -S "$src" -B "$out" --preset android-arm64-v8a -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DPYTHON_EXECUTABLE="$py" \
    -DANDROID_PLATFORM=android-26 -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
    -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=OFF -DEXECUTORCH_BUILD_KERNELS_LLM=OFF \
    -DEXECUTORCH_BUILD_EXTENSION_LLM=OFF -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=OFF -DEXECUTORCH_BUILD_EXTENSION_TRAINING=OFF \
    -DXNNPACK_ENABLE_ARM_SME=ON -DXNNPACK_ENABLE_ARM_SME2=ON
cmake --build "$out" --target executorch_jni -j5
mkdir -p "$work/jni-out"
"$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip "$out/extension/android/libexecutorch_jni.so" -o "$work/jni-out/libexecutorch.so"
shasum -a 256 "$work/jni-out/libexecutorch.so"
