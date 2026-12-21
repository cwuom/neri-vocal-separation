#!/bin/bash
# Build the NPU-side library libggml-htp-<arch>.so. The SDK compiler is an x86 Linux program, so it runs in a container
# Usage: npu/build-htp.sh <llama.cpp source dir> [v73|v75|v79|v81|v85]
set -euo pipefail
cd "$(dirname "$0")/../build/npu"
V=${2:-v81}
mkdir -p "htp-$V"
# drop clocks and allow sleep when idle; upstream stays locked at the top frequency for the whole session
SRC=$(mktemp -d "$PWD/htp-src.XXXXXX")
trap 'rm -rf "$SRC"' EXIT
cp -R "$1/ggml" "$SRC/ggml"
patch -s -p1 -d "$SRC/ggml/src/ggml-hexagon/htp" < ../../npu/htp-idle-clocks.patch
docker run --rm --platform linux/amd64 -v "$PWD/sdk/6.7.0.0:/sdk:ro" -v "$SRC:/src:ro" -v "$PWD/htp-$V:/out" -e V="$V" nvs-hexagon:22.04 sh -ec '
export HEXAGON_SDK_ROOT=/sdk HEXAGON_TOOLS_ROOT=/sdk/tools/HEXAGON_Tools/21.0.04
cp -r /src/ggml /tmp/ggml
H=/tmp/ggml/src/ggml-hexagon/htp
sed -i "s/VERSION 3.22.2/VERSION 3.22.1/" $H/CMakeLists.txt
cmake -G Ninja -S $H -B /tmp/b -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=$H/cmake-toolchain.cmake -DHEXAGON_SDK_ROOT=/sdk -DHEXAGON_TOOLS_ROOT=$HEXAGON_TOOLS_ROOT -DHEXAGON_HTP_DEBUG=OFF -DDSP_VERSION=$V -DPREBUILT_LIB_DIR=toolv21_$V > /tmp/cmake.log 2>&1 || { tail -30 /tmp/cmake.log; exit 1; }
ninja -C /tmp/b -j 4 > /tmp/ninja.log 2>&1 || { grep -E "error|FAILED" -A5 /tmp/ninja.log | head -40; exit 1; }
cp /tmp/b/libggml-htp-$V.so /out/
find /tmp/b -name "htp_iface*" -exec cp {} /out/ \;
$HEXAGON_TOOLS_ROOT/Tools/bin/hexagon-readelf -d /out/libggml-htp-$V.so | grep NEEDED || true
grep -o "\-l[a-z_]*\|[^ ]*\.a" /tmp/b/build.ninja | sort | uniq -c
'
ls -la "htp-$V"
