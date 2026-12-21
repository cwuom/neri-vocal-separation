#!/bin/bash
# Build the test app without gradle. Run npu/build-android.sh first. Usage: npu/app-check/build.sh <llama.cpp source dir>
set -euo pipefail
cd "$(dirname "$0")"
SRC=$1; ROOT=$PWD/../..; OUT=$ROOT/build/npu/android; W=$ROOT/build/npu/app-check; SDK=~/Library/Android/sdk
NDK=$(ls -d $SDK/ndk/* | sort -V | tail -1); BIN=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin; T=$SDK/build-tools/37.0.0; JAR=$SDK/platforms/android-37.0/android.jar
rm -rf "$W"; mkdir -p "$W/classes"
"$BIN/aarch64-linux-android28-clang++" -std=c++17 -O2 -fPIC -Dmain=runner_main -I"$SRC/ggml/include" -c ../runner.cpp -o "$W/runner.o"
"$BIN/aarch64-linux-android28-clang++" -shared -std=c++17 -O2 jni.cpp "$W/runner.o" "$OUT"/hex/*.o -o "$W/libnvsrunner.so" -static-libstdc++ -Wl,-z,max-page-size=16384 -Wl,--gc-sections \
  -L"$OUT/src" -L"$OUT/src/ggml-cpu" -Wl,--start-group -lggml -lggml-base -lggml-cpu -Wl,--end-group -llog -ldl -lm
"$BIN/llvm-strip" --strip-unneeded "$W/libnvsrunner.so"
javac -source 11 -target 11 -nowarn -cp "$JAR" -d "$W/classes" src/dev/nvs/npucheck/Main.java 2>/dev/null
"$T/d8" --min-api 28 --lib "$JAR" --output "$W" "$W"/classes/dev/nvs/npucheck/*.class
"$T/aapt2" link -I "$JAR" --manifest AndroidManifest.xml -o "$W/raw.apk"
(cd "$W" && zip -q raw.apk classes.dex)
"$T/zipalign" -f 4 "$W/raw.apk" "$W/aligned.apk"
"$T/apksigner" sign --ks ~/.android/debug.keystore --ks-pass pass:android --out "$W/npu-check.apk" "$W/aligned.apk"
ls -l "$W/npu-check.apk" "$W/libnvsrunner.so"
