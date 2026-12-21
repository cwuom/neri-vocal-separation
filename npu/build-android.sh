#!/bin/bash
# Build the runner for the phone (CPU + real Hexagon backend). Run npu/build-htp.sh first; its generated interface files are needed
# Usage: npu/build-android.sh <llama.cpp source dir>
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=$1; OUT=$PWD/build/npu/android; SDK=$PWD/build/npu/sdk/6.7.0.0; IFACE=$PWD/build/npu/htp-v81
NDK=$(ls -d ~/Library/Android/sdk/ndk/* | sort -V | tail -1)
# the libraries keep source paths; make them relative so the build folder does not leak out
SRC=$(cd "$SRC" && pwd -P); MAP="-ffile-prefix-map=$SRC=llama.cpp -ffile-prefix-map=$PWD=nvs"
cmake -S "$SRC/ggml" -B "$OUT" -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16 -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_C_FLAGS="$MAP" -DCMAKE_CXX_FLAGS="-DGGML_USE_HEXAGON $MAP" > "$OUT.log" 2>&1 || { tail -20 "$OUT.log"; exit 1; }
cmake --build "$OUT" -j 4 >> "$OUT.log" 2>&1 || { grep -E "error" -A3 "$OUT.log" | head -30; exit 1; }
BIN=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin; H=$SRC/ggml/src/ggml-hexagon
INC=(-I"$SRC/ggml/include" -I"$SRC/ggml/src" -I"$H" -I"$H/htp" -I"$IFACE" -isystem "$SDK/incs" -isystem "$SDK/incs/stddef" -isystem "$SDK/utils/examples")
mkdir -p "$OUT/hex"
for f in ggml-hexagon htp-kparams htp-opnode htp-fusion htp-lower htp-repack htp-drv; do
  "$BIN/aarch64-linux-android28-clang++" $MAP -std=c++17 -O2 -fPIC -DNDEBUG -march=armv8.2-a+dotprod+fp16 "${INC[@]}" -c "$H/$f.cpp" -o "$OUT/hex/$f.o" &
done; wait
"$BIN/aarch64-linux-android28-clang" $MAP -O2 -fPIC "${INC[@]}" -c "$IFACE/htp_iface_stub.c" -o "$OUT/hex/iface.o"
for p in "runner.cpp runner-android" "blocks_speed.cpp blocks-speed"; do
  read -r from to <<< "$p"
  "$BIN/aarch64-linux-android28-clang++" $MAP -std=c++17 -O2 -I"$SRC/ggml/include" "npu/$from" "$OUT"/hex/*.o -o "build/npu/$to" -static-libstdc++ \
    -L"$OUT/src" -L"$OUT/src/ggml-cpu" -Wl,--start-group -lggml -lggml-base -lggml-cpu -Wl,--end-group -llog -ldl -lm
  "$BIN/llvm-strip" "build/npu/$to"
done
# library for the app. Exports only the JNI entry points; the C++ runtime is linked statically to avoid clashing with the app's or ExecuTorch's copy
printf '{ global: Java_*; local: *; };\n' > "$OUT/exports.map"
"$BIN/aarch64-linux-android28-clang++" $MAP -std=c++17 -O2 -fPIC -fvisibility=hidden -shared -I"$SRC/ggml/include" npu/nvs_npu.cpp "$OUT"/hex/*.o -o build/npu/libnvsnpu.so -static-libstdc++ \
  -L"$OUT/src" -L"$OUT/src/ggml-cpu" -Wl,--start-group -lggml -lggml-base -lggml-cpu -Wl,--end-group -llog -ldl -lm \
  -Wl,--version-script="$OUT/exports.map" -Wl,--gc-sections -Wl,-z,max-page-size=16384 -Wl,-soname,libnvsnpu.so -Wl,--build-id=none
"$BIN/llvm-strip" --strip-unneeded build/npu/libnvsnpu.so
"$BIN/llvm-readelf" -d build/npu/libnvsnpu.so | grep NEEDED
ls -l build/npu/runner-android build/npu/blocks-speed build/npu/libnvsnpu.so
