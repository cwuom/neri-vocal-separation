#!/bin/bash
# Build cpu/et_bench.cpp for the phone. Symbols are kept so simpleperf can show the hot spots. Build ExecuTorch in build/cpu-src/android-out first, see cpu/README.md
set -euo pipefail
cd "$(dirname "$0")/.."
NDK=$(ls -d ~/Library/Android/sdk/ndk/* | sort -V | tail -1); BIN=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin
E=build/cpu-src/executorch; O=build/cpu-src/android-out; OUT=${1:-build/cpu-src/et_bench}
A=$(find $O -name "*.a" | grep -v "xnnpack_backend\|gtest\|gflags" | tr '\n' ' ')
"$BIN/aarch64-linux-android28-clang++" -std=c++17 -O2 -g -I"$E/.." -I"$O/../" -I"$E/runtime/core/portable_type/c10" -I"$E/backends/xnnpack/third-party/pthreadpool/include" -DC10_USING_CUSTOM_GENERATED_MACROS \
  cpu/et_bench.cpp -o "$OUT" -Wl,--whole-archive $O/backends/xnnpack/libxnnpack_backend.a -Wl,--no-whole-archive \
  -Wl,--start-group $A -Wl,--end-group -static-libstdc++ -llog -ldl -lm
ls -la "$OUT"
