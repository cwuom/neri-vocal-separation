"""Separate real music with the exported .pte following the app's pipeline and compare with the original PyTorch model on the training machine. Install the export deps first.

App pipeline: per-window loudness normalization -> STFT (without the top bin) -> .pte -> iSTFT -> crossfade of adjacent windows.
  python scripts/export/check_song.py --pte export/pooled_512_i8.pte --deploy build/pooled/deploy_512.pt --wav mix.wav --overlap 0.12 --out build/pooled/out
"""

from __future__ import annotations

import argparse
import pathlib
import time
import wave


import numpy as np
import torch
from executorch.runtime import Runtime

from nvs.infer import chunk_gain, overlap_add
from nvs.stft import istft_ri, stft_ri


def read_wav(path: str) -> torch.Tensor:
    with wave.open(path) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels()).T
    return torch.from_numpy(x.astype(np.float32) / 32768)


def write_wav(path: pathlib.Path, x: torch.Tensor) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(44100)
        w.writeframes((x.clamp(-1, 1) * 32767).round().short().T.contiguous().numpy().tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pte", required=True)
    ap.add_argument("--deploy", required=True)
    ap.add_argument("--wav", nargs="+", required=True)
    ap.add_argument("--overlap", type=float, default=0.12)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ref = torch.load(args.deploy, map_location="cpu", weights_only=False).eval()
    n = (ref.frames - 1) * 441
    method = Runtime.get().load_program(args.pte).load_method("forward")

    def run(net):
        def fn(x: torch.Tensor) -> torch.Tensor:
            g = chunk_gain(x)
            return torch.cat([istft_ri(net(stft_ri(one[None] * gg, 2048, 441, 1024)), n, 2048, 441) / gg for one, gg in zip(x, g)])
        return lambda w: overlap_add(fn, w, n, int(n * (1 - args.overlap)), 1)

    with torch.inference_mode():
        for path in args.wav:
            mix = read_wav(path)
            t0 = time.perf_counter()
            got = run(lambda s: method.execute([s])[0].clone())(mix)
            dt = time.perf_counter() - t0
            want = run(ref)(mix)
            snr = float(10 * torch.log10(want.pow(2).sum() / (got - want).pow(2).sum()))
            print(f"{pathlib.Path(path).name}: {mix.shape[1] / 44100:.1f} s, took {dt:.1f} s, diff from float model {snr:.1f} dB, all finite {bool(torch.isfinite(got).all())}", flush=True)
            if args.out:
                out = pathlib.Path(args.out)
                out.mkdir(parents=True, exist_ok=True)
                write_wav(out / (pathlib.Path(path).stem + "_vocals.wav"), got)
                write_wav(out / (pathlib.Path(path).stem + "_inst.wav"), mix - got)


if __name__ == "__main__":
    main()
