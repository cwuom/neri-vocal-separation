# CPU runtime

The CPU models run on ExecuTorch 1.5.1 with XNNPACK. Release `vocal-separation-v4` has four CPU packages, all named `nvs-runtime-executorch-1.5.1-...`:

| Package | For | `libexecutorch.so` | SHA-256 |
|---|---|---|---|
| `...-arm64-v8a.zip` | most phones | unchanged from the official `executorch-android` 1.5.1 | `fdc7a5f29c8d9e62789dfa6a988585e43149d1682c7d04d230f77c7d7ee46f6a` |
| `...-arm64-v8a-sme.zip` | phones with SME and without SME2 | `build-jni.sh` | `0114f65921eef8fd8ddb47fe32a3b3d6abf9ed81804a89988bd5b63fea09b9db` |
| `...-arm64-v8a-baseline.zip` | older arm64 CPUs without LSE atomics | `baseline/build.sh` | `71f5ead5c8c8e726b4f3a397cfb6f8c6f836d3c83e37963f79077313e39895fc` |
| `...-x86_64.zip` | x86_64 | unchanged from the official package | `017c46b98ac9e52acc6ced3f0a4e52146e22e81cc5fb15b1f81320ffee460b6c` |

`libc++_shared.so` and `libfbjni.so` in all arm64 packages are the ones from fbjni 0.7.0 on Maven Central.

## What the two builds change

**SME.** Before each 8-bit matrix multiply, the input is quantized and repacked. On a OnePlus 15 this took 16.7% of the single-thread CPU time of the Ultra tier, in a KleidiAI function that uses plain NEON. [fast_pack_sme1.h](fast_pack_sme1.h) does the same work on the matrix unit with SME1 instructions only. [patch-xnnpack.py](patch-xnnpack.py) puts it into XNNPACK. At run time it is used only if the CPU has SME and the block shape fits; otherwise the original function runs. Set `NVS_SME1_PACK=0` to turn it off.

**Baseline.** [baseline/build.sh](baseline/build.sh) applies the patch from ExecuTorch pull request 25302 and switches SME off. [baseline/check-arm64.sh](baseline/check-arm64.sh) disassembles the result and fails on any LSE instruction without a run-time guard and on any SME instruction. Both scripts are copied unchanged from the release package.

## Build

You need git, CMake, Ninja, curl and Python 3.12 with torch 2.15.0 and executorch 1.6.0. Both scripts download ExecuTorch v1.5.1, its submodules, KleidiAI and the fbjni AAR.

The SME library uses NDK 30.0.16248370. Set `ANDROID_NDK` if it is not in the default macOS folder. The result is `build/cpu-src/jni-out/libexecutorch.so`.

```bash
cpu/build-jni.sh build/cpu-src "$(which python)"
```

The baseline library uses NDK 28.2.13676358. The script works in its own folder, so copy it out of the repository first.

```bash
mkdir -p build/cpu-baseline && cp cpu/baseline/*.sh build/cpu-baseline/
ANDROID_NDK=/path/to/ndk/28.2.13676358 PYTHON_EXECUTABLE="$(which python)" build/cpu-baseline/build.sh
ANDROID_NDK=/path/to/ndk/28.2.13676358 build/cpu-baseline/check-arm64.sh build/cpu-baseline/libexecutorch.so
```

Compare with the SHA-256 values above. The GNU build ID can differ between build folders; then compare the `.text` section. For the baseline library its SHA-256 is `d8bcf91e0dbc1e55c34e98d9e6c8a86a37bfa58547704c03a66601d73e6961a8`. We have not checked that another machine reproduces the SME library bit for bit.

## Check that the output is byte-identical

**The packing function alone.** `pack_bench_sme1` compares every output byte with KleidiAI for 8 widths, including odd ones (37, 70, 1025), all-zero, all-positive and all-negative rows and blocks that are not full, then times both. It must end with `all byte-identical`.

```bash
"$ANDROID_NDK"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android28-clang -O2 -march=armv8.2-a+sme cpu/pack_bench_sme1.c build/cpu-src/android-jni/kleidiai/libkleidiai.a -o build/cpu-src/pack_bench_sme1 -lm
adb push build/cpu-src/pack_bench_sme1 /data/local/tmp/ && adb shell /data/local/tmp/pack_bench_sme1
```

We did not keep the original compile line. This one passes a syntax check but has not been used for a full build.

**The whole library.** Put these files in `third_party/et-android/`, all from Maven Central, then build the test jar:

| Path | From |
|---|---|
| `et/` | unpacked AAR `org.pytorch:executorch-android:1.5.1` |
| `fbjni/` | unpacked AAR `com.facebook.fbjni:fbjni:0.7.0` |
| `nativeloader.jar` | `com.facebook.soloader:nativeloader:0.10.5` |
| `kotlin-stdlib.jar` | `org.jetbrains.kotlin:kotlin-stdlib:1.9.23` |

```bash
android/bench/build-phone-check.sh
```

On the phone make two folders, `official` and `sme`, in `/data/local/tmp/nvs-bench/cpu/`. Each holds `libc++_shared.so`, `libfbjni.so`, one `libexecutorch.so` and the model. Push `phone_check.jar` next to them and run:

```bash
adb shell 'cd /data/local/tmp/nvs-bench/cpu && for d in official sme; do CLASSPATH=phone_check.jar LD_LIBRARY_PATH=$d app_process . EtBench $d/nvs-p-v5.pte 1 1,4,1024,768 3 1 7.67; done'
```

The two `crc` values must be equal. They cover every output value of the first run. Use shape `1,4,2048,256` for `nvs-m-v1.pte`. To compare with PyTorch as well, use `PhoneCheck` in the same jar; its reference files come from `npu/export_gguf.py --ref`.

We got equal checksums for `nvs-m-v1` (1 and 4 threads), `nvs-p-v5` (three pieces of real music, 4 threads) and the two published lyric alignment models (1, 2 and 4 threads). `nvs-p-v5` differed from PyTorch by 39.7, 38.3 and 37.6 dB on the three pieces, the same as on a Mac; that difference comes from the 8-bit arithmetic of the CPU model.

## Measured effect of the SME build

OnePlus 15 (Snapdragon 8 Elite Gen 5), one thread, 7.7 second window, a test model with the same structure as `nvs-p-v5`:

| | Before | After |
|---|---|---|
| Packing function alone, 8 widths | | 1.5 to 1.8 times faster |
| Native test program: CPU cycles per window, two rounds | 4.38 / 4.37 G | 4.06 / 4.06 G (7.3% fewer) |
| Native test program: instructions per window | 14.28 G | 11.33 G (20.7% fewer) |
| App library through Java: cycles of the whole process, three rounds | 18.68 / 18.84 / 18.82 G | 17.91 / 17.43 / 17.74 G (5.7% fewer) |
| App library through Java: median time per window, three rounds | 2361 / 2355 / 2418 ms | 2240 / 2183 / 2261 ms (5.1% less) |

With `NVS_SME1_PACK=0` the new library is as slow as the official one, so the gain comes from the packing function. The Java runs load the model, warm up once and time three windows. They were pinned to the two big cores with `taskset c0`. Cycles come from `simpleperf stat -e cpu-cycles:u,instructions:u`. Prefer cycles to time: the phone lowers its clock when it gets warm.

For profiling without Java there is [et_bench.cpp](et_bench.cpp). It needs a second ExecuTorch build. These are the settings from our CMake cache:

```bash
cmake -S build/cpu-src/executorch -B build/cpu-src/android-out --preset android-arm64-v8a \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" -DPYTHON_EXECUTABLE="$(which python)" \
  -DANDROID_PLATFORM=android-28 -DCMAKE_BUILD_TYPE=Release -DEXECUTORCH_BUILD_ANDROID_JNI=OFF -DEXECUTORCH_BUILD_DEVTOOLS=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_IMAGE=OFF -DEXECUTORCH_BUILD_EXTENSION_LLM=OFF -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=OFF -DEXECUTORCH_BUILD_EXTENSION_TRAINING=OFF \
  -DEXECUTORCH_BUILD_KERNELS_LLM=OFF -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=OFF -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=OFF
cmake --build build/cpu-src/android-out -j5 && cpu/build-et-bench.sh
```

## Limits

- The SME build was tested on one phone, the OnePlus 15. It has not been run on a phone with SME2.
- Without pinning to the big cores, times vary so much that the gain is hard to see. With 4 threads we saw no difference. The Standard tier and the lyric models did not get faster.
- Phones without SME gain nothing. They run the original function.
- Our log has no speed measurement of the baseline build.
- The SME library leaves out the optimized kernels and the LLM and training extensions. The published models do not need them.

## SME2 version

[fast_pack.h](fast_pack.h) is an earlier version that needs SME2. It is not in any release. On a Mac with an M5, one thread, `nvs-p-v4` went from 1257 to 1073 ms per window (14.6% less, faster in all 12 rounds) with identical output. The packing function alone was 1.2 to 1.7 times faster. [pack_bench.c](pack_bench.c) checks the function. [cpu_swap.py](cpu_swap.py) swaps it into the executorch 1.6.0 Python package in memory and times the whole model:

```bash
mkdir -p build/cpu && clang -O2 -march=armv8.6-a+sme2 -shared cpu/fast_pack_lib.c -o build/cpu/libfastpack.dylib
python cpu/cpu_swap.py nvs-p-v4.pte 12
```

This compile line is also new and only syntax-checked.
