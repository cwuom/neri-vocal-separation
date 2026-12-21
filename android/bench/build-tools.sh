#!/bin/bash
# Build the two helpers of phone_speed.py and phone_energy.py into build/android/: wake_hold.jar and libhwcap_mask.so. Needs JAVA_HOME, the Android SDK and ANDROID_NDK.
#   adb push build/android/wake_hold.jar build/android/libhwcap_mask.so /data/local/tmp/nvs-bench/
set -euo pipefail
cd "$(dirname "$0")/../.."
export JAVA_HOME=${JAVA_HOME:?Set JAVA_HOME to a JDK, we used 21}
SDK=${ANDROID_HOME:-~/Library/Android/sdk}; OUT=build/android; T=$OUT/wake
B=$(ls -d "$SDK"/build-tools/* | sort -V | tail -1); P=$(ls -d "$SDK"/platforms/android-* | sort -V | tail -1)
rm -rf $T; mkdir -p $T
"$JAVA_HOME/bin/javac" --release 11 -cp "$P/android.jar" -d $T android/bench/WakeHold.java
"$B/d8" --min-api 28 --lib "$P/android.jar" --output $OUT/wake_hold.jar $(find $T -name "*.class")
rm -rf $T
"${ANDROID_NDK:?Set ANDROID_NDK}"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android28-clang -O2 -shared -fPIC android/bench/hwcap_mask.c -o $OUT/libhwcap_mask.so -ldl
ls -l $OUT/wake_hold.jar $OUT/libhwcap_mask.so
