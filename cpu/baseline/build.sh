#!/usr/bin/env bash
set -euo pipefail
: "${ANDROID_NDK:?Use Android NDK 28.2.13676358}"
: "${PYTHON_EXECUTABLE:?Use Python 3.12 with torch 2.15.0, executorch 1.6.0}"
here=$(cd "$(dirname "$0")" && pwd -P)
out="$here/out"
src="$here/executorch"
export TMPDIR="$here"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export SOURCE_DATE_EPOCH=1715212800
export PATH="$(dirname "$PYTHON_EXECUTABLE"):$PATH"
if ! test -d "$src/.git"; then
    git clone --depth 1 --branch v1.5.1 https://github.com/pytorch/executorch.git "$src"
fi
cd "$src"
test "$(git rev-parse HEAD)" = 3b60683923245cf472b7323426920e15623ba361
git submodule update --init --jobs 5 --depth 1 -- backends/xnnpack/third-party/{FP16,FXdiv,XNNPACK,cpuinfo,pthreadpool} third-party/{flatbuffers,flatcc,gflags,json,pocketfft} kernels/optimized/third-party/eigen
if ! test -f "$here/25302.patch"; then
    curl -fsSL https://github.com/pytorch/executorch/pull/25302.patch -o "$here/25302.patch"
fi
echo "02ef3f85ad41a89359e9788e16dc6192f8a3eda14450b998083f1a7ce556d5ac  $here/25302.patch" | shasum -a 256 -c -
if ! git apply --reverse --check -C1 "$here/25302.patch" 2>/dev/null; then
    git apply -C1 "$here/25302.patch"
fi
fbjni="$out/extension/android/third-party/fbjni/fbjni.aar"
mkdir -p "$(dirname "$fbjni")"
if ! test -f "$fbjni"; then
    curl -fsSL https://repo.maven.apache.org/maven2/com/facebook/fbjni/fbjni/0.7.0/fbjni-0.7.0.aar -o "$fbjni"
fi
echo "7e319ae110ac5e5ef18904170aea5c3e753e915d196699d7fd39d36c8e1dfe36  $fbjni" | shasum -a 256 -c -
flags="-ffile-prefix-map=$(pwd -P)=executorch -ffile-prefix-map=$out=build -ffile-prefix-map=$ANDROID_NDK=ndk"
cmake . --preset android-arm64-v8a -G Ninja -B "$out" \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
    -DPYTHON_EXECUTABLE="$PYTHON_EXECUTABLE" \
    -DANDROID_PLATFORM=android-26 -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
    -DEXECUTORCH_BUILD_DEVTOOLS=OFF \
    -DEXECUTORCH_BUILD_KERNELS_LLM=OFF \
    -DEXECUTORCH_BUILD_EXTENSION_LLM=OFF \
    -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=OFF \
    -DEXECUTORCH_BUILD_EXTENSION_TRAINING=OFF \
    -DEXECUTORCH_BUILD_EXTENSION_IMAGE=OFF \
    -DXNNPACK_ENABLE_ARM_SME=OFF \
    -DXNNPACK_ENABLE_ARM_SME2=OFF
cmake --build "$out" --target executorch_jni -j5
"$ANDROID_NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip "$out/extension/android/libexecutorch_jni.so" -o "$here/libexecutorch.so"
shasum -a 256 "$here/libexecutorch.so"
