#!/bin/bash
# Package the NPU files the app imports: runtime archives, 16-bit weights and a manifest with NPU info
# Usage: npu/package.sh <old manifest.json> <output manifest name> <model id> <weights.gguf> [model.pte]    result in build/npu/release
# After changing the runtime, update the SHA-256 hard-coded in KaraokeNpuCatalog in the app
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=build/npu/release
RUNTIME=nvs-npu-3
# one archive per NPU generation; the app downloads only the one for its chip. Release vocal-separation-v4 has the new libraries only in v81, see README.md
ARCHS="v73 v75 v79 v81 v85"
MODEL=$3; GGUF=$4; PTE=${5:-}
mkdir -p $OUT
rm -f $OUT/*.zip
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cp build/npu/libnvsnpu.so "$T/"
for V in $ARCHS; do cp build/npu/htp-$V/libggml-htp-$V.so "$T/"; done
touch -t 202612180000 "$T"/*.so          # fixed time, so the same files give the same checksum on every packaging
(cd "$T" && shasum -a 256 *.so)
for V in $ARCHS; do
    (cd "$T" && zip -X -9 -q $RUNTIME-$V.zip libnvsnpu.so libggml-htp-$V.so)
    mv "$T/$RUNTIME-$V.zip" $OUT/
done
cp "$GGUF" "$OUT/$MODEL-f16.gguf"
"${PYTHON:-python3}" - "$1" "$OUT/$2" "$MODEL" "$RUNTIME" "$PTE" "$ARCHS" <<'P'
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[2]); r = out.parent
model, runtime, pte, archs = sys.argv[3:7]
m = json.loads(pathlib.Path(sys.argv[1]).read_text())
entry = lambda p: {"file": p.name, "size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
for x in m["models"]:
    if x["tier"] == "ultra":
        x["id"] = model
        if pte:
            x.update(entry(pathlib.Path(pte)))
        x["npu"] = {**entry(r / f"{model}-f16.gguf"), "memoryMb": 340}
m["npuRuntime"] = {"id": runtime, "packages": {v: entry(r / f"{runtime}-{v}.zip") for v in archs.split()}}
out.write_text(json.dumps(m, ensure_ascii=False, indent=2))
P
ls -l $OUT
