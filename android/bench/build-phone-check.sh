#!/bin/bash
# Build EtBench and PhoneCheck into build/android/et/phone_check.jar. Needs JAVA_HOME and the unpacked Android packages in third_party/et-android, see cpu/README.md
set -euo pipefail
cd "$(dirname "$0")/../.."
export JAVA_HOME=${JAVA_HOME:?Set JAVA_HOME to a JDK, we used 21}
SDK=~/Library/Android/sdk; E=third_party/et-android; T=build/android/et/new
B=$(ls -d $SDK/build-tools/* | sort -V | tail -1); P=$(ls -d $SDK/platforms/android-* | sort -V | tail -1)
rm -rf $T; mkdir -p $T
"$JAVA_HOME/bin/javac" --release 11 -cp $E/et/classes.jar:$E/fbjni/classes.jar:$E/nativeloader.jar -d $T android/bench/EtBench.java android/bench/PhoneCheck.java \
  $(find android/bench/stub -name "*.java")
"$B/d8" --min-api 28 --lib "$P/android.jar" --output build/android/et/phone_check.jar $(find $T -name "*.class") $E/et/classes.jar $E/fbjni/classes.jar $E/nativeloader.jar $E/kotlin-stdlib.jar 2>&1 | grep -i error || true
rm -rf $T; ls -l build/android/et/phone_check.jar
