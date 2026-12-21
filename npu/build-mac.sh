#!/bin/bash
# Build the runner on a Mac: the CPU checks the numbers; HTP0 is a simulated device that computes nothing, used to find unsupported ops
# Usage: npu/build-mac.sh <llama.cpp source dir> <simulation build dir>
set -euo pipefail
cd "$(dirname "$0")/.."
clang++ -std=c++17 -O2 -I"$1/ggml/include" npu/runner.cpp -o build/npu/runner-mac -L"$2/src" -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$2/src" -Wl,-rpath,"$2/src/ggml-hexagon"
