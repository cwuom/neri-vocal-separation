"""Evaluates the accompaniment specifically: "ripple, holes, muffling, thinning" that average scores do not show. Needs true stems; uses the GPU if there is one.

  python scripts/eval/accompaniment.py --models base runs/my_v1/last.pt --json results/my_v1_acc.json
    python scripts/eval/accompaniment.py --models base runs/my_v1/last.pt --clips build/listen       # also export loudness-matched listening clips

Two 30 s segments from each of the 14 validation songs: light = loudest vocals over the quietest backing, busy = vocals present and backing loudest. Picked from the true stems only, never from model output.
The first model is the baseline; the others are printed as differences from it. Metric meanings are in nvs/judge.py; in the body table 0 means all instruments are still there.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics

import soundfile as sf
import torch

from nvs import ROOT
from nvs.audio import load_source
from nvs.evaluation import build, lower_priority, musdb_dirs
from nvs.infer import overlap_add
from nvs.judge import EDGES, Judge, thickness

SR, HOP, SEC, PAD = 44100, 1024, 30, 4
KEYS = ("sdr", "M", "hole_mid", "hole_air", "bump_mid", "bump_air", "extra", "missing", "attack_loss")


def level(x: torch.Tensor) -> torch.Tensor:
    """Per-frame energy from 300 Hz to 8 kHz, in dB"""
    z = torch.stft(x, 4096, HOP, window=torch.hann_window(4096), return_complex=True).abs().pow(2).mean(0)
    return 10 * torch.log10(z[28:743].sum(0) + 1e-9)


def spans(voc: torch.Tensor, acc: torch.Tensor) -> dict[str, int]:
    v, a = level(voc), level(acc)
    sung = v > v.quantile(0.95) - 30
    w = SEC * SR // HOP
    total = lambda s: torch.nn.functional.avg_pool1d(s.float()[None, None], w, 1)[0, 0]
    light = int(total(sung & (v > a + 10) & (a > a.quantile(0.95) - 40)).argmax())
    score = total(torch.where(sung, 10 ** (a / 10), torch.zeros_like(a)))
    score[max(0, light - w): light + w] = -1                          # the two segments do not overlap
    return {"light": light * HOP, "busy": int(score.argmax()) * HOP}


def table(title: str, heads: list[str], rows: dict[str, list]) -> None:
    print(f"\n{title:24s}" + " ".join(h.rjust(11) for h in heads))
    for name, v in rows.items():
        print(f"{name[-24:]:24s}" + " ".join((" " * 11 if x is None else f"{x:+11.2f}") for x in v), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="same syntax as songs.py, the first is the baseline")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", default="")
    ap.add_argument("--clips", default="")
    a = ap.parse_args()
    lower_priority()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = []
    for d in musdb_dirs("valid")[: a.limit or None]:
        mix, voc = (torch.from_numpy(load_source(d / f"{n}.wav")).float() for n in ("mixture", "vocals"))
        n = min(mix.shape[1], voc.shape[1])
        mix, voc = mix[:, :n], voc[:, :n]
        for kind, lo in spans(voc, mix - voc).items():
            p, q = max(0, lo - PAD * SR), min(n, lo + (SEC + PAD) * SR)      # compute 4 extra seconds on each side so the segment start is not left without context
            items.append({"id": f"{d.name}/{kind}", "mix": mix[:, p:q].clone(), "voc": voc[:, p:q].clone(), "cut": slice(lo - p, lo - p + SEC * SR)})
    judge, out = Judge(SR), {}
    for m in a.models:
        net, fn, size, step, batch = build(m, dev)
        net.to(dev)
        rows = out[m] = {}
        for it in items:
            with torch.inference_mode():
                est = overlap_add(fn, it["mix"].to(dev), size, step, batch).float().cpu()
            acc, true, voc = ((x[:, it["cut"]]) for x in (it["mix"] - est, it["mix"] - it["voc"], it["voc"]))
            rows[it["id"]] = {"judge": judge(acc, true, voc), "body": thickness(acc, true, voc)}
            if a.clips:
                for name, x in (("true", true), (m.replace("/", "_"), acc)):
                    f = ROOT / a.clips / it["id"].replace("/", "_") / f"{name}.flac"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(f, (x * 0.1 / float(x.pow(2).mean().sqrt())).clamp(-1, 1).T.numpy(), SR, subtype="PCM_24")
        del net, fn
        print(m, "done", flush=True)
    first = out[a.models[0]]
    for part, note in (("light", "loud vocals, quiet backing"), ("rest", "rest of the sung time")):
        def cell(m, k):
            v = [(r["judge"][part][k], first[i]["judge"][part][k]) for i, r in out[m].items() if k in r["judge"].get(part, {}) and k in first[i]["judge"].get(part, {})]
            return statistics.fmean(x - (0 if m == a.models[0] else y) for x, y in v) if v else None
        table(note, list(KEYS), {m: [cell(m, k) for k in KEYS] for m in a.models})
    for kind in ("light", "busy"):
        table(f"body dB ({kind})", [f"{p}-{q}" for p, q in zip(EDGES, EDGES[1:])],
              {m: [statistics.median(r["body"]["all"][i]["keep"] for k, r in out[m].items() if k.endswith(kind)) for i in range(len(EDGES) - 1)] for m in a.models})
    if a.json:
        f = ROOT / a.json
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
