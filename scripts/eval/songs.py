"""Whole-song evaluation: compares several models at once, against the true stems, not some teacher's output. Needs a CUDA GPU.

Besides whole-song scores, it looks at things an average does not show:
- false removal (false): among whole seconds without vocals, the share where the model's "vocals" are above -20 dB relative to the accompaniment;
- leftover (bleed), missing (loss): what is extra or lacking in the accompaniment, in dB per cell of a 512-bin mel spectrogram, then averaged. Very quiet cells count too, so a smaller loss does not mean that much more instrument is back; read with accompaniment.py;
- local: with vocals, how many dB the error is below the accompaniment in each 0.25 s, worst 5% taken;
- sibilance hf_*: in frames where vocal highs cover backing highs, how many dB the accompaniment gains or loses at 6 to 16 kHz.

  python scripts/eval/songs.py --models base runs/my_v1/last.pt runs/my_v1/last.pt@int8 --set valid --out results/my_v1_valid.json
  python scripts/eval/songs.py --models duality bs1297 fuse:mean fuse:high+agree --set soft --out results/fuse_soft.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from nvs import ROOT
from nvs.audio import load_source
from nvs.evaluation import Clean, build, chunk_sdr, local_error, lower_priority, median_or_none, musdb_dirs
from nvs.fuse import fuse
from nvs.infer import overlap_add
from nvs.losses import sdr_db

SR = 44100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="base (the public pruned model), a teacher name duality / bs1297 / kim, runs/<run>/x.pt (append @int8 for 8-bit); join with + to average; fuse:<rule> is the two-teacher fusion in nvs/fuse.py")
    ap.add_argument("--set", choices=["valid", "test", "soft", "sealed"], default="valid")
    ap.add_argument("--out", default="")
    ap.add_argument("--vram-fraction", type=float, default=0.36)
    a = ap.parse_args()
    free = torch.cuda.mem_get_info()[0] / 1e9
    assert free > 5.5, f"only {free:.1f} GB of GPU memory left, not competing with other jobs"
    torch.cuda.set_per_process_memory_fraction(a.vram_fraction)
    lower_priority()
    torch.set_num_threads(4)
    dev = torch.device("cuda")
    parts = lambda m: ("duality", "bs1297") if m.startswith("fuse:") else m.split("+")
    single = sorted({s for m in a.models for s in parts(m)})
    nets = {}
    for k in single:                                       # only one model at a time stays on the GPU
        net, *_rest = nets[k] = build(k, dev)
        net.to("cpu")
        torch.cuda.empty_cache()
        print(k, f"{sum(p.numel() for p in net.parameters()) / 1e6:.0f} M parameters, window {_rest[1] / SR:.1f} s", flush=True)

    def outputs(mix):
        """yields (name, vocals) one by one; finished vocals wait in main memory, or a long song with many models does not fit on the GPU"""
        est = {}
        for k, (net, fn, size, step, batch) in nets.items():
            net.to(dev)
            with torch.inference_mode():
                est[k] = overlap_add(fn, mix, size, step, batch).cpu()
            net.to("cpu")
            torch.cuda.empty_cache()
        for m in a.models:
            v = [est[s].to(dev) for s in parts(m)]
            yield m, fuse(*v, mix, m[5:]) if m.startswith("fuse:") else sum(v) / len(v)

    dirs = musdb_dirs(a.set)
    clean = Clean(dev)
    win = torch.hann_window(4096, device=dev)
    hz = torch.arange(2049, device=dev) * SR / 4096
    top = (hz >= 6000) & (hz < 16000)
    hf = lambda w: torch.stft(w, 4096, 1024, window=win, return_complex=True)[:, top].abs().pow(2).mean((0, 1)) + 1e-9
    rows = {m: [] for m in a.models}
    quiet = {m: [] for m in a.models}
    t0 = time.time()
    for i, d in enumerate(dirs):
        mix, voc = (torch.from_numpy(load_source(d / f"{n}.wav")).to(dev) for n in ("mixture", "vocals"))
        n = min(mix.shape[1], voc.shape[1])
        mix, voc = mix[:, :n], voc[:, :n]
        acc = mix - voc
        hv, ha = hf(voc), hf(acc)
        sib = (hv > ha) & (hv > hv.max() * 1e-3)
        k = n // SR * SR
        power = lambda w: w[:, :k].square().mean(0).reshape(-1, SR).mean(1)
        pv, pm = power(voc), power(acc)
        q = (pm > 1e-6) & (pv < pm * 1e-6)
        for m, est in outputs(mix):
            b, l = clean(mix - est, acc, voc)
            gap = 10 * torch.log10(hf(mix - est) / ha)[sib]
            c = chunk_sdr(*(t.float().cpu().numpy() for t in (est, voc, mix - est, acc)))
            quiet[m] += (10 * torch.log10((power(est) + 1e-12) / (pm + 1e-12)))[q].tolist()
            rows[m].append({"id": d.name, "usdr_v": float(sdr_db(est[None], voc[None])), "csdr_v": median_or_none(c), "bleed": b, "loss": l,
                            "local": float(np.percentile(loc, 95)) if (loc := local_error(est, voc, acc)) else None,
                            "hf_more": float(gap.clamp_min(0).mean()) if sib.any() else None, "hf_less": float(-gap.clamp_max(0).mean()) if sib.any() else None,
                            "hf_bad": float((gap > 6).float().mean() * 100) if sib.any() else None})
        print(f"{i + 1}/{len(dirs)} {d.name} {time.time() - t0:.0f} s  " + "  ".join(f"{m} {rows[m][-1]['usdr_v']:.2f}" for m in a.models), flush=True)
    out = {}
    if a.set in ("soft", "sealed"):                        # the two kinds of backing are reported separately
        for kind in ("soft", "full"):
            for m in a.models:
                r = [x for x in rows[m] if x["id"].startswith(kind)]
                print(kind, m, {k: round(float(np.mean([x[k] for x in r if x[k] is not None])), 3) for k in ("usdr_v", "bleed", "loss", "local", "hf_more", "hf_bad")}, flush=True)
    for m in a.models:
        g = lambda k: [r[k] for r in rows[m] if r[k] is not None and r[k] == r[k]]
        v = np.array(quiet[m] or [-99.0])                  # when quiet_s is 0 this set has no whole second where false removal can be judged, so false means nothing
        s = {k: round(float(np.mean(g(k))), 3) for k in ("usdr_v", "bleed", "loss", "local", "hf_more", "hf_less", "hf_bad")}
        s |= {"csdr_v": round(float(np.median(g("csdr_v"))), 3), "false": round(float((v > -20).mean() * 100), 2), "false_loud": round(float((v > -10).mean() * 100), 2), "quiet_s": len(quiet[m])}
        out[m] = {"summary": s, "rows": rows[m]}
        print(m, s, flush=True)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
