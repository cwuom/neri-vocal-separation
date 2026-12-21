# Running the Ultra tier on Qualcomm NPUs

This uses the ggml Hexagon backend of llama.cpp, not Qualcomm's QNN runtime. The network is in [net.h](net.h) and matches the graph in `nvs/pooled.py` one to one; pre/post-processing runs on the CPU, all matrix multiplies and attention in between go to the NPU. Weights are 16-bit float.

The code builds for Hexagon v73, v75, v79, v81 and v85. Only v75 (Snapdragon 8 Gen 3) and v81 (Snapdragon 8 Elite Gen 5) were run on phones. A normal app can use it without root; its manifest needs the line `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`.

## What is in the release

The runtime id in `vocal-separation-v4` is `nvs-npu-3`. Only the v81 package has the libraries built from the code here, with the faster attention kernel. The v73, v75 and v79 packages still hold the files of `nvs-npu-2`, because the new ones have not been checked on such phones. There is no v85 package.

| Package | File | SHA-256 |
|---|---|---|
| v81 | `libggml-htp-v81.so` | `1260b680f1c2c38507ab59da5e22fc9058e531e4a8a63bdb231aefba1a23276c` |
| v81 | `libnvsnpu.so` | `362f7b76d94877469c32165bd13e15b0fd628495ee3562ffb0ed246847e72fac` |
| v73 | `libggml-htp-v73.so` | `ef6caef37064a0dad205d349cadb4859fc62ed6596f497ba24e71d171c0d951b` |
| v75 | `libggml-htp-v75.so` | `2f60b68cf9c8e9ebae3a04085752e460a79b2ca4c242ff99dca9cf14a7c59af9` |
| v79 | `libggml-htp-v79.so` | `795a9d1f9fe77735faa9d408c60fc134d4f86822916e89a29b46fe59bff65194` |
| v73, v75, v79 | `libnvsnpu.so` | `db60f1d167a8ad8c7d58e0f86be760acaf2f6268728b46a05515322354c0f714` |

- Rebuilding an NPU library from the same source gave the same file on our machine. The v81 library needs the patched source tree, the v73, v75 and v79 ones a tree without `patch-htp.py`.
- `libnvsnpu.so` built from this repository will not match the SHA-256: its error messages were Chinese in the release and are English here. The code is the same as in the v81 package.
- The older `libnvsnpu.so` was built before `net.h` could keep 8-bit matrices and before build paths were removed, so it cannot be reproduced exactly from here.

## Building

You need the Android NDK (we used 30.0.16248370; the script takes the newest one installed), Docker, and Hexagon SDK 6.7.0.0 downloaded from Qualcomm yourself, placed in `build/npu/sdk/6.7.0.0/`. The scripts were written on macOS; on other systems change the NDK path.

Get the llama.cpp source at the commit we used. The empty file is needed because `ggml/` is built on its own. Run the patch once, on a clean tree.

```bash
git clone https://github.com/ggml-org/llama.cpp build/npu/llama.cpp && git -C build/npu/llama.cpp checkout 3c7ab9acc22eb04a9bed6729c39138600eed5818
touch build/npu/llama.cpp/ggml/ggml.pc.in
python3 -I npu/patch-htp.py build/npu/llama.cpp npu
```

```bash
docker build --platform linux/amd64 -t nvs-hexagon:22.04 npu/docker
```

```bash
for v in v73 v75 v79 v81 v85; do npu/build-htp.sh "$PWD/build/npu/llama.cpp" $v; done
```

```bash
npu/build-android.sh "$PWD/build/npu/llama.cpp"
```

The results are `build/npu/htp-<arch>/libggml-htp-<arch>.so` for the NPU, and `libnvsnpu.so` (for the app) and `runner-android` (command line) in `build/npu/`.

## Changes to the backend

**Clocks.** `htp-idle-clocks.patch` lets the NPU drop its clocks and sleep when it has no work. Upstream stays locked at the top frequency from session open to close, wasting energy between chunks during playback. `build-htp.sh` applies it.

**Small attention problems.** Band attention is 384 small problems per call (48 frames, 8 heads), each 52 queries by 52 keys. The stock matrix unit path handles them from one thread, and the stock vector path copies the keys and values again for every query row. `patch-htp.py` adds a vector kernel ([fa-resident.inc](fa-resident.inc)) where each thread loads one whole problem into on-chip memory, computes it, writes it back and prefetches the next.

Operator time per 7.7 second window on a OnePlus 15 (v81), older weights `nvs-p-v2` with the same structure, random input:

| | Keys | Before | After |
|---|---|---|---|
| Band attention | 52 | 108.1 ms | 54.6 ms |
| Local time attention, 36 groups | 128 | 42.9 ms | 42.7 ms (not changed) |
| Local time attention, 48 groups | 128 | 19.0 ms | 19.0 ms (not changed) |
| Other attention | 192, 384 | 45.4 ms | 44.9 ms (not changed) |
| **All operators** | | **504 ms** | **444 ms (12% less)** |

With newer weights, old and new runtime in turn for three rounds: network median 537 / 524 / 516 ms before, 456 / 463 / 455 ms after. The difference from PyTorch stayed the same (50.1 and 50.3 dB).

The new kernel is used only for up to 64 keys. With 128 keys it was slower than the matrix unit path (57.3 instead of 42.9 ms, and 25.4 instead of 19.0 ms). These environment variables of the phone process change the choice:

| Variable | Default | Effect |
|---|---|---|
| `NVS_FA_RESIDENT` | 1 | 0 turns the new kernel off |
| `NVS_FA_RES_KV` | 64 | largest number of keys for the new kernel |
| `NVS_FA_BR_UP` | 0 | 1 pads 52 query rows to one block of 64 on the matrix unit path; band attention took 82.6 ms this way |

`GGML_HEXAGON_PROFILE=1` prints the time of each operator.

## Weights and checks

The first command writes the weights, one window of input and the PyTorch output for it. `deploy_768.pt` comes from `scripts/export/ultra_graph.py`. The input is random unless you pass a real spectrum with `--spec`.

```bash
python npu/export_gguf.py --model build/my_v1/deploy_768.pt --out build/npu/model-f16.gguf --half --ref build/npu/ref
```

```bash
adb shell mkdir -p /data/local/tmp/nvs-bench/npu
adb push build/npu/runner-android build/npu/model-f16.gguf build/npu/ref.in.f32 build/npu/ref.out.f32 build/npu/libnvsnpu.so build/npu/htp-v81/libggml-htp-v81.so /data/local/tmp/nvs-bench/npu/
```

```bash
adb shell 'cd /data/local/tmp/nvs-bench/npu && ADSP_LIBRARY_PATH=$PWD GGML_HEXAGON_LIBHTP_DIR=$PWD ./runner-android --model model-f16.gguf --ref ref --device HTP0 --repeat 5 --json'
```

The output includes the difference from the PyTorch reference. On random input it is about 50 dB on the OnePlus 15; on a Xiaomi 14 Pro (v75, old kernel) it was 44.9 dB.

To test the `libnvsnpu.so` that goes into the app, use `PhoneCheck`. Build `phone_check.jar` as described in [cpu/README.md](../cpu/README.md) and push it to the same folder.

```bash
adb shell 'cd /data/local/tmp/nvs-bench/npu && CLASSPATH=phone_check.jar app_process . PhoneCheck npu $PWD model-f16.gguf 5 ref'
```

With the released v81 libraries and the `nvs-p-v5` weights, three pieces of real music gave 64.8, 64.6 and 63.6 dB against PyTorch, at 502, 506 and 514 ms per 7.68 seconds of audio.

`mix_gguf.py` turns selected matrices into 8 bits. With mask head layers 0 and 1 converted, the file shrinks from 210.4 to 166.1 MB. The difference from PyTorch falls from about 64 to 51 to 56 dB on real music, and from 50.3 to 32.4 dB on random input; speed is 1 to 2% lower. The release does not use it.

[app-check/](app-check/) is a one-screen test app to confirm that a normal app can open the NPU. [package.sh](package.sh) packs the per-generation libraries and weights into the on-demand download format of NeriPlayer. It puts the new `libnvsnpu.so` into every package, unlike the release, and its archives have other timestamps, so compare the files inside, not the archives.
