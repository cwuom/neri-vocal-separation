"""Later stages of the Ultra model: training on clips chosen for a purpose, with losses aimed at damage in the accompaniment. Needs a CUDA GPU with 16 GB
(with less free memory it falls back to one window at a time and accumulates more).

  python scripts/train/finetune.py --run e43_gap --data data/gap/a --epochs 3                              stored clips, the answer is the output of the teacher
  python scripts/train/finetune.py --run e46c_l0 --init runs/mix/d80c.pt --online 4800 --seed 46 --dip 1 --still 0.3      windows made on the fly, exact answers

The gradients of the losses differ by orders of magnitude. So every extra loss is rescaled, window by window, to a fixed multiple of the gradient of the main loss.
Without this the penalties had 17 times the gradient of the main loss, and the total error was hardly trained at all.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time

import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from nvs import ROOT
from nvs.evaluation import build
from nvs.infer import overlap_add
from nvs.losses import agree_target, bright, dip_loss, hole_loss, quiet_loss, separation_loss, silence_loss, spill_loss
from nvs.memory import cap_to_free
from nvs.muon import Muon
from nvs.ultra import build_ultra, forward, load_ultra, lr_at

WARMUP = 40
PER_WINDOW_GB = 6.6      # measured peak per 768-frame window


class Clips(Dataset):
    """Stored clips <id>.mix / .voc / .big.flac (mix, true vocals, vocals of the teacher). data: a folder with list.jsonl, or a .json file with paths in training order"""

    def __init__(self, data: str, epochs: int, seed: int) -> None:
        root = ROOT / data
        self.root, self.order, self.seed = root, [], seed
        if root.suffix == ".json":
            self.root, self.order = ROOT, json.loads(root.read_text(encoding="utf-8"))
            return
        ids = [json.loads(line)["id"] for line in (root / "list.jsonl").open(encoding="utf-8")]
        for e in range(epochs):
            part = ids[:]
            random.Random(f"{seed}/{e}").shuffle(part)
            self.order += part

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, i: int) -> dict:
        rng = random.Random(f"{self.seed}:{i}")
        flip, sign = rng.random() < 0.5, rng.choice((-1.0, 1.0))         # swapped channels, inverted phase: free variation
        out = {}
        for k in ("mix", "voc", "big"):
            x = torch.from_numpy(sf.read(self.root / f"{self.order[i]}.{k}.flac", dtype="float32")[0].T.copy()) * sign
            out[k] = x.flip(0) if flip else x
        return out


def freeze_except_low_heads(model: torch.nn.Module, top_hz: float) -> None:
    """Train only the output heads of the bands that end below top_hz. Everything above stays exactly as it was"""
    top = model.freqs_per_band.float().cpu()
    top = (top * torch.arange(top.shape[1])).amax(1) * 44100 / 2048      # highest bin of every band
    low = {i for i, hz in enumerate(top.tolist()) if hz <= top_hz}
    for name, p in model.named_parameters():
        m = re.match(r"mask_estimators\.\d+\.to_freqs\.(\d+)\.", name)
        p.requires_grad_(bool(m and int(m[1]) in low))
    print(f"training {len(low)} output heads up to {top_hz:.0f} Hz, {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f} M parameters", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default="", help="stored clips (scripts/data/mine_gap.py): a folder, or a .json list of paths")
    ap.add_argument("--online", type=int, default=0, help="instead of stored clips, make this many windows on the fly (nvs/online.py); their answers are exact")
    ap.add_argument("--init", default="runs/ab6_soup/mean70.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--muon", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--truth", action="store_true", help="with --data: the answer of the main loss is the true vocals, not the output of the teacher")
    ap.add_argument("--hf", type=float, default=0.5, help="gradient of the pre-emphasized loss, as a multiple of the main loss")
    ap.add_argument("--pen", type=float, default=0.5, help="gradient of the penalties together (0.3 holes + 0.8 spill + 0.3 quiet places + --still), as a multiple of the main loss")
    ap.add_argument("--still", type=float, default=0.0, help="weight, inside --pen, of the penalty for output where nobody sings")
    ap.add_argument("--dip", type=float, default=0.0, help="gradient of the loss on the worst level errors, as a multiple of the main loss")
    ap.add_argument("--teach", type=float, default=0.0, help="with --online: share of windows from real FMA songs; the large teacher answers them during training")
    ap.add_argument("--agree", action="store_true", help="with --teach: trust the teacher only where both teachers agree, from 100 Hz to --agree-hi; elsewhere keep the output of --init")
    ap.add_argument("--agree-hi", type=float, default=700.0)
    ap.add_argument("--low-heads", type=float, default=0.0, help="train only the output heads of the bands below this many Hz")
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=8)
    a = ap.parse_args()
    if bool(a.data) == bool(a.online):
        raise SystemExit("give either --data or --online")
    if a.agree and not a.teach or a.teach and not a.online:
        raise SystemExit("--agree needs --teach, and --teach needs --online")
    run = ROOT / "runs" / a.run
    run.mkdir(parents=True, exist_ok=True)
    room = cap_to_free(0.95)
    print("GPU memory", room, flush=True)
    if a.batch > 1 and room["vram_cap_gb"] < PER_WINDOW_GB * a.batch + 0.4:
        a.batch, a.accum = 1, a.accum * a.batch
        print(f"not enough memory, now {a.batch} window at a time, {a.accum} per step", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    if a.online:
        from nvs.online import Online

        ds, a.truth = Online(a.online, a.seed, a.teach), True
    else:
        ds = Clips(a.data, a.epochs, a.seed)
    steps = len(ds) // (a.batch * a.accum)
    if steps < 1:
        raise SystemExit(f"{len(ds)} windows are not enough for one step")
    model, first = load_ultra(ROOT / a.init, dev)
    cfg = first["cfg"]
    model.train().requires_grad_(True)
    if a.low_heads:
        freeze_except_low_heads(model, a.low_heads)
    ema = build_ultra(cfg).to(dev).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    start = load_ultra(ROOT / a.init, dev)[0].requires_grad_(False) if a.agree else None
    if a.teach:
        tnet, teacher, tsize, tstep, _ = build("bs1297", dev)
        tnet.to(dev).requires_grad_(False)
    train = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    ends = [p for n, p in train if p.ndim > 1 and (n.startswith("band_split") or n.endswith(".0.4.weight"))]      # these stay with AdamW, see scripts/train/ultra.py
    skip = {id(p) for p in ends}
    groups = [{"params": [p for _, p in train if p.ndim <= 1], "weight_decay": 0.0}, {"params": ends, "weight_decay": 0.01}]
    opts = [torch.optim.AdamW([g for g in groups if g["params"]], lr=a.lr, betas=(0.9, 0.99), fused=True),
            Muon([p for _, p in train if p.ndim > 1 and id(p) not in skip], lr=a.muon, weight_decay=0.01, momentum=0.95)]
    save = lambda name, step: torch.save({"cfg": cfg, "ema": ema.state_dict(), "model": ema.state_dict(), "args": vars(a), "step": step, "steps": steps}, run / name)
    norm = lambda d: d.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12)
    feed = iter(DataLoader(ds, batch_size=a.batch, num_workers=6, prefetch_factor=4, pin_memory=True, drop_last=True))
    print(f"{len(ds)} windows, {steps} steps", flush=True)
    acc, t0 = {}, time.perf_counter()
    log = (run / "log.jsonl").open("a", encoding="utf-8")
    for s in range(steps):
        for o, base in zip(opts, (a.lr, a.muon)):
            for group in o.param_groups:
                group["lr"] = lr_at(s, base, WARMUP, steps)
        for _ in range(a.accum):
            b = {k: x.to(dev, non_blocking=True) for k, x in next(feed).items()}
            if a.teach and bool(b["teach"].any()):                          # real songs: the teacher answers now, with the same overlap as in labelling
                with torch.no_grad():
                    for j in b["teach"].nonzero()[:, 0].tolist():
                        b["voc"][j] = overlap_add(teacher, b["mix"][j], tsize, tstep, 1)
                        if start is not None:
                            c, gc = forward(start, b["mix"][j:j + 1])
                            b["voc"][j], share = agree_target(b["voc"][j], b["duo"][j], c[0] / gc[0], hi=a.agree_hi)
                            acc.setdefault("trust", []).append(share)
                        b["big"][j] = b["voc"][j]
            est, g = forward(model, b["mix"])
            view = est.detach().requires_grad_(True)
            voc, big, inst = b["voc"] * g, b["big"] * g, (b["mix"] - b["voc"]) * g
            goal = voc if a.truth else big
            loss = {"main": separation_loss(view, goal, 10.0)[0], "hf": separation_loss(bright(view), bright(goal), 10.0)[0],
                    "pen": 0.3 * hole_loss(view, voc, inst) + 0.8 * spill_loss(view, voc, inst, range_db=50.0) + 0.3 * quiet_loss(b["mix"] * g - view, inst)}
            if a.still:
                loss["pen"] = loss["pen"] + a.still * silence_loss(view, voc, inst)
            if a.dip:
                loss["dip"] = dip_loss(b["mix"] * g - view, inst)
            d = {k: torch.autograd.grad(x, view)[0] for k, x in loss.items()}
            push = d["main"] + sum(d[k] * (w * norm(d["main"]) / norm(d[k])) for k, w in (("hf", a.hf), ("pen", a.pen), ("dip", a.dip)) if w)
            if not torch.isfinite(push).all():
                raise SystemExit("the gradient is not finite")
            est.backward(push / a.accum)
            with torch.no_grad():
                for k, x in loss.items():
                    acc.setdefault(k, []).append(float(x.detach()))
                sung = voc.pow(2).mean((1, 2)) > 1e-6                     # windows without vocals are logged on their own: how loud the mistake is
                err, whole = (est - voc).pow(2).sum((1, 2)), inst.pow(2).sum((1, 2))
                acc.setdefault("sdr", []).extend((10 * torch.log10(voc.pow(2).sum((1, 2)) / err))[sung].tolist())
                acc.setdefault("still_db", []).extend((10 * torch.log10(err / whole + 1e-9))[~sung].tolist())
        total = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - min(a.ema, (1.0 + s) / (10.0 + s)))
        acc.setdefault("grad", []).append(float(total))
        if (s + 1) % 50 == 0 or s + 1 == steps:
            line = json.dumps({"step": s + 1, **{k: round(sum(v) / len(v), 4) for k, v in acc.items() if v}, "seconds": round(time.perf_counter() - t0)})
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            acc = {}
    save("last.pt", steps)


if __name__ == "__main__":
    main()
