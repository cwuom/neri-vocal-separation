"""Fine-tunes the Ultra model: starts from the public pruned model, the structure stays, only the weights change. Needs a CUDA GPU with about 7 GB.

  python scripts/train/ultra.py --run my_v1 --manifest data/manifests/fma_full.jsonl data/manifests/musdb_train.jsonl --steps 3000
  python scripts/train/ultra.py --run my_v1 --resume --steps 6000

The full recipe of the released model is in scripts/train/reproduce_v5.py and docs/training.md. The window is the one used on phones: 768 frames (7.7 s).
A file named STOP in runs/<run>/ makes the script save and leave at the next log line.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import statistics
import sys
import time

import torch
from torch.utils.data import DataLoader

from nvs import ROOT
from nvs.adv import Disc, busy, disc_loss, gen_losses
from nvs.config import SAMPLE_RATE
from nvs.data import AugConfig, QuietDataset, TrainDataset, ValDataset, load_manifest, share_alike
from nvs.evaluation import Clean
from nvs.losses import bright, hole_loss, local_loss, quiet_loss, sdr_db, separation_loss, silence_loss, spill_loss
from nvs.memory import cap_to_free
from nvs.muon import Muon
from nvs.ultra import SHIFTED_FFT, build_ultra, forward, load_base, lr_at

HOP = 441


@torch.inference_mode()
def validate(model, loader) -> dict:
    sdrs, leak, bleed, lost = [], [], [], []
    clean = Clean(torch.device("cuda"))
    for batch in loader:
        mix, ref = batch["mix"].cuda(), batch["vocals"].cuda()
        est, g = forward(model, mix)
        est = est / g
        active = ref.pow(2).mean(dim=(1, 2)).sqrt() > 10.0 ** (-50.0 / 20.0)
        sdrs += sdr_db(est[active], ref[active]).tolist()
        for e, r, m in zip(est[active], ref[active], mix[active]):
            b, l = clean(m - e, m - r, r)
            if b == b and l == l:
                bleed.append(b); lost.append(l)
        leak += (10.0 * torch.log10(est[~active].pow(2).mean(dim=(1, 2)) + 1e-12)).tolist()
    return {"val_n": len(sdrs), "val_sdr": round(statistics.median(sdrs), 3), "val_sdr_mean": round(statistics.fmean(sdrs), 3),
            "val_silence_leak_db": round(statistics.fmean(leak), 1) if leak else None,
            "inst_bleed_db": round(statistics.fmean(bleed), 3), "inst_loss_db": round(statistics.fmean(lost), 3)}


@torch.inference_mode()
def false_vocals(model, loader) -> dict:
    """How loud the output is in whole seconds without vocals. Same definition as "false" in scripts/eval/songs.py, but only on sampled windows"""
    db = []
    for batch in loader:
        mix, ref = batch["mix"].cuda(), batch["vocals"].cuda()
        est, g = forward(model, mix)
        n = mix.shape[-1] // SAMPLE_RATE * SAMPLE_RATE
        power = lambda x: x[..., :n].square().mean(1).reshape(x.shape[0], -1, SAMPLE_RATE).mean(-1)
        pv, pm, pe = power(ref), power(mix - ref), power(est / g)
        quiet = (pm > 1e-6) & (pv < pm * 1e-6)
        db += (10 * torch.log10((pe[quiet] + 1e-12) / pm[quiet])).tolist()
    v = torch.tensor(db)
    return {"seconds": len(db), "false_pct": round(float((v > -20).float().mean()) * 100, 2), "leak_db": round(float(10 * torch.log10((10 ** (v / 10)).mean())), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", default="data/musetric-student")
    ap.add_argument("--manifest", nargs="*", default=["data/manifests/fma_full.jsonl"])
    ap.add_argument("--init", default="", help="start from the weights of another checkpoint; default: the public pruned model")
    ap.add_argument("--target", default="", help="scores to match, such as fma:13.491,musdb:11.702. With it, the best checkpoint and the gates look at the set that is furthest behind")
    ap.add_argument("--gates", default="", help="step:threshold, separated by commas. Without --target the lowest mean score, with it the largest allowed gap in dB; the run stops when it misses one")
    ap.add_argument("--quiet", type=float, default=0.0, help="weight of the compressed-magnitude loss on accompaniment and vocals; punishes leftovers in quiet places")
    ap.add_argument("--hole", type=float, default=0.0, help="weight of the penalty for collapsed loud partials in the accompaniment; only on samples with an exact answer")
    ap.add_argument("--spill", type=float, default=0.0, help="counterpart of --hole: weight of the penalty for extra energy in the accompaniment. With --hole alone the model escapes by leaving more voice in")
    ap.add_argument("--spill-range", type=float, default=50.0, help="extra energy counts down to this many dB below the loudest bin of the frame; 30 misses more than half of the voice left above 1 kHz")
    ap.add_argument("--local", type=float, default=0.0, help="weight of the error relative to the accompaniment at the same time and pitch")
    ap.add_argument("--bright", type=float, default=0.0, help="weight of a second separation loss after pre-emphasis, for sibilants left in the accompaniment")
    ap.add_argument("--adv", type=float, default=0.0, help="discriminator: its gradient on the accompaniment is this many times that of all other losses; only on samples with an exact answer")
    ap.add_argument("--match", type=float, default=2.0, help="weight of feature matching relative to fooling the discriminator")
    ap.add_argument("--adv-start", type=int, default=200, help="for this many steps only the discriminator learns")
    ap.add_argument("--adv-sec", type=float, default=3.0, help="seconds the discriminator sees per sample")
    ap.add_argument("--adv-lr", type=float, default=2e-4)
    ap.add_argument("--silence", type=float, default=0.0, help="weight of the penalty, in dB, for output where nobody sings")
    ap.add_argument("--no-vocals", type=float, default=0.08, help="share of samples without vocals; the remixed ones follow --clean-inst")
    ap.add_argument("--over", type=float, default=1.0, help="how much harder extra energy in the accompaniment is punished than missing energy")
    ap.add_argument("--real-weight", type=float, default=25.0, help="draw tracks with true stems (MUSDB) this many times more often")
    ap.add_argument("--p-real", type=float, default=0.0, help="share of true stems among the drawn vocals, by sung seconds; the factor is computed from it and --real-weight is ignored")
    ap.add_argument("--clean-inst", type=float, default=0.0, help="remix: probability that the accompaniment is a track without vocals or a true stem")
    ap.add_argument("--no-sa", action="store_true", help="leave out FMA tracks under ShareAlike licences; required with dry vocals (CC BY-NC-SA)")
    ap.add_argument("--labels", default="", help="manifest with new labels (scripts/data/relabel.py). With it, vocals come only from this manifest and from true stems")
    ap.add_argument("--clean", default="", help="manifest of tracks that both teachers found free of vocals. With it, clean accompaniment comes only from here and from true stems")
    ap.add_argument("--dry", default="", help="manifest of dry studio vocals (scripts/data/singers.py)")
    ap.add_argument("--p-dry", type=float, default=0.0, help="share of samples with dry vocals")
    ap.add_argument("--p-dry-sparse", type=float, default=0.5, help="share of the dry-vocal samples that get a soft, thin accompaniment")
    ap.add_argument("--soft", default="", help="manifest of the synthetic development set with dry vocals (scripts/data/soft_set.py), added to validation")
    ap.add_argument("--score", default="", help="validation sets that decide the best checkpoint, separated by commas; default all. The answers of fma come from the old teacher and must not count when labels are compared")
    ap.add_argument("--hard", default="", help="passages the model took for a voice (output of scripts/data/mine_false.py), used with --p-hard")
    ap.add_argument("--p-hard", type=float, default=0.0, help="share of samples whose accompaniment is such a passage")
    ap.add_argument("--hard-ok", default="", help="passages checked to have no vocals, {track: [seconds]}; with it only these are used")
    ap.add_argument("--hard-db", type=float, default=-25.0, help="only seconds in which the mistake is louder than this")
    ap.add_argument("--remix", type=float, default=0.5, help="probability that vocals and accompaniment come from different tracks")
    ap.add_argument("--shifted", type=float, default=0.0, help="share of batches with the bin spacing of 48 kHz songs")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--stop-at", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=768, help="window length for training and validation in frames of 10 ms; the app uses 768")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--muon", type=float, default=1e-4, help="learning rate of Muon for 2-D weights; the rest uses AdamW and --lr. 0: AdamW for everything")
    ap.add_argument("--accum", type=int, default=4, help="batches per update; steps count updates")
    ap.add_argument("--limit-val", type=int, default=0, help="only the first validation windows, for comparing settings")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--keep-every", type=int, default=0, help="also save the averaged weights as step<n>.pt every so many steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    chunk = (args.chunk - 1) * HOP
    run_dir = ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    last = run_dir / "last.pt"
    dev = torch.device("cuda")
    print("GPU memory", cap_to_free(0.95), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    train_entries = load_manifest([str(ROOT / m) for m in args.manifest], str(ROOT / "data"), "train")
    val_entries = load_manifest([str(ROOT / m) for m in args.manifest], str(ROOT / "data"), "val")
    real = [e for e in val_entries if e["id"].startswith("musdb/")]
    pseudo = [e for e in val_entries if not e["id"].startswith("musdb/")]
    if args.no_sa:
        train_entries = [e for e in train_entries if not share_alike(e)]
    elif args.dry:
        raise SystemExit("the dry vocals are CC BY-NC-SA and cannot be combined with CC BY-SA tracks: add --no-sa")
    is_clean = lambda e: bool(e.get("act")) and max(e["act"]) < AugConfig().clean_db
    for e in train_entries:
        if e["id"].startswith("musdb/"):
            e["weight"], e["real"] = args.real_weight, True
        elif (args.clean if is_clean(e) else args.labels):
            e["weight"] = 0.0                              # no longer drawn from the first manifest, but kept, because the mined passages look their track up here
    for m in (args.labels, args.clean, args.dry):
        if m:
            train_entries += load_manifest([str(ROOT / m)], str(ROOT / "data"), "train")
    if args.p_real:                                        # with a small manifest a fixed factor lets true stems take over: at 25 the new labels were down to a tenth
        sung = lambda e: sum(d >= AugConfig().active_db for d in e.get("act") or []) if not e.get("dry") else 0
        others = sum(sung(e) * e.get("weight", 1.0) for e in train_entries if not e.get("real"))
        weight = args.p_real / (1 - args.p_real) * others / sum(sung(e) for e in train_entries if e.get("real"))
        for e in train_entries:
            if e.get("real"):
                e["weight"] = weight
        print(f"factor for true stems {weight:.2f}", flush=True)
    assert not args.no_sa or not any(share_alike(e) for e in train_entries), "a manifest holds FMA tracks under ShareAlike"
    val_sets = {"fma": ValDataset(pseudo, chunk)}
    if real:
        val_sets["musdb"] = ValDataset(real, chunk, per_track=12)
    if args.soft:
        val_sets["soft"] = ValDataset(load_manifest([str(ROOT / args.soft)], str(ROOT / "data"), "val"), chunk, per_track=3)
    if args.limit_val:
        val_sets = {k: torch.utils.data.Subset(v, range(min(args.limit_val, len(v)))) for k, v in val_sets.items()}
    loaders = {k: DataLoader(v, batch_size=args.batch, num_workers=4) for k, v in val_sets.items()}
    quiet_loader = DataLoader(QuietDataset(real, chunk), batch_size=args.batch, num_workers=4) if real and not args.limit_val else None

    target = {a: float(b) for a, b in (t.split(":") for t in args.target.split(",") if t)}

    def check(m) -> dict:
        """One record per validation set; score is the mean of their mean SDR and picks the best checkpoint"""
        out = {k: validate(m, l) for k, l in loaders.items()}
        rec = {"score": round(statistics.fmean(v["val_sdr_mean"] for k, v in out.items() if not args.score or k in args.score.split(",")), 3), **out}
        if quiet_loader:
            rec["no_vocals"] = false_vocals(m, quiet_loader)
        if target:
            # gap of the set that is furthest behind its target; a mean would hide it
            rec["gap"] = round(max(t - out[k]["val_sdr_mean"] for k, t in target.items()), 3)
        return rec
    log_path = run_dir / "log.jsonl"

    def log(rec: dict) -> None:
        line = json.dumps(rec, ensure_ascii=False)
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    ck = torch.load(last, map_location="cpu", weights_only=True) if args.resume and last.exists() else None
    step, best = 0, float("-inf")
    gates = [(int(a), float(b)) for a, b in (g.split(":") for g in args.gates.split(",") if g)]
    if ck:
        model, cfg = build_ultra(ck["cfg"]).to(dev), ck["cfg"]
        model.load_state_dict(ck["model"])
        step = int(ck["step"])
        if ck["args"].get("chunk", 512) == args.chunk:
            best = float(ck["best"])
        else:
            # another window length: old scores do not compare, so measure the current weights again
            ref_model = build_ultra(cfg).to(dev).eval()
            ref_model.load_state_dict(ck["ema"])
            log({"step": step, "what": "before training on, new window length", "chunk": args.chunk, **check(ref_model)})
            del ref_model
    elif args.init:
        first = torch.load(ROOT / args.init, map_location="cpu", weights_only=True)
        model, cfg = build_ultra(first["cfg"]).to(dev), first["cfg"]
        model.load_state_dict(first["model"])
        log({"step": 0, "what": "before training", **check(model.eval())})
    else:
        model, cfg = load_base(ROOT / args.base, dev)
        log({"step": 0, "what": "public pruned model", **check(model)})
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.run}: {n_params / 1e6:.1f} M parameters, {len(train_entries)} training tracks / {sum(int(e['frames']) for e in train_entries) / SAMPLE_RATE / 3600:.0f} hours, starting at step {step}", flush=True)
    # the input maps and the last layer of the mask heads stay with AdamW, as is usual; every band has its own shape, so Muon could not batch them and would be slowest here
    ends = [p for n, p in model.named_parameters() if p.ndim > 1 and (n.startswith("band_split") or n.endswith(".0.4.weight"))] if args.muon else []
    skip = {id(p) for p in ends}
    decay = [p for p in model.parameters() if p.ndim > 1 and id(p) not in skip]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    opts = [torch.optim.AdamW([{"params": rest, "weight_decay": 0.0}, {"params": ends if args.muon else decay, "weight_decay": 0.01}], lr=args.lr, betas=(0.9, 0.99), fused=True)]
    if args.muon:
        flat = [p for p in decay if p.ndim == 2]
        assert len(flat) == len(decay) and len(ends) == 120, (len(flat), len(decay), len(ends))
        opts.append(Muon(flat, lr=args.muon, weight_decay=0.01, momentum=0.95))
    base_lr = [args.lr, args.muon]
    ema = build_ultra(cfg).to(dev).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    if ck:
        ema.load_state_dict(ck["ema"])
        for o, saved in zip(opts, ck["opt"] if isinstance(ck["opt"], list) else [ck["opt"]], strict=True):
            o.load_state_dict(saved)
    e_params, m_params = list(ema.parameters()), list(model.parameters())

    def save(path: pathlib.Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"cfg": cfg, "model": model.state_dict(), "ema": ema.state_dict(), "opt": [o.state_dict() for o in opts], "step": step, "best": best, "args": vars(args),
                    **({"disc": disc.state_dict(), "d_opt": d_opt.state_dict()} if args.adv else {})}, tmp)
        tmp.replace(path)

    hard = ()
    if args.hard:
        mined = json.loads((ROOT / args.hard).read_text(encoding="utf-8"))
        hard = tuple((tid, sec) for m in mined.values() for tid, rows in m["hot"].items() for sec, db in rows if db > args.hard_db)
        if args.hard_ok:
            ok = {t: set(s) for t, s in json.loads((ROOT / args.hard_ok).read_text(encoding="utf-8")).items()}
            hard = tuple((t, s) for t, s in hard if int(s) in ok.get(t, ()))
        print(f"{len(hard)} s of hard passages from {len({t for t, _ in hard})} tracks", flush=True)
    ds = TrainDataset(train_entries, chunk, max(0, args.steps - step) * args.batch * args.accum, seed=args.seed * 1_000_003 + step,
                      aug=AugConfig(p_remix=args.remix, p_clean_inst=args.clean_inst, p_no_vocals=args.no_vocals, p_hard=args.p_hard, hard=hard, p_dry=args.p_dry, p_dry_sparse=args.p_dry_sparse))
    print(f"{ds.n_clean} tracks usable as clean accompaniment", flush=True)
    loader = DataLoader(ds, batch_size=args.batch, drop_last=True, num_workers=args.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    model.train()
    if args.adv:
        disc = Disc().to(dev)
        d_opt = torch.optim.AdamW(disc.parameters(), lr=args.adv_lr, betas=(0.8, 0.99), weight_decay=0.01, fused=True)
        if ck and "disc" in ck:
            disc.load_state_dict(ck["disc"])
            d_opt.load_state_dict(ck["d_opt"])
        crop_rng, n_seen = random.Random(args.seed * 7919 + step), 0
    names = ("loss", "quiet", "bright", "silence", "local", "hole", "spill", "adv", "match", "disc", "sdr")
    acc, n_acc, bad, stopped, t_log = dict.fromkeys(names, 0.0), 0, 0, False, time.perf_counter()
    micro = 0
    for batch in loader:
        mix, ref = batch["mix"].to(dev, non_blocking=True), batch["vocals"].to(dev, non_blocking=True)
        for o, lr in zip(opts, base_lr):
            for group in o.param_groups:
                group["lr"] = lr_at(step, lr, args.warmup, args.steps)
        n_fft = SHIFTED_FFT if random.Random(f"{args.seed}/{step}/{micro}").random() < args.shifted else 2048      # decided by the seed, so runs being compared get the same batches
        est, g = forward(model, mix, n_fft)
        loss, _ = separation_loss(est, ref * g, 10.0)
        if args.bright:
            h, _ = separation_loss(bright(est), bright(ref * g), 10.0)
            acc["bright"] += float(h.detach())
            loss = loss + args.bright * h
        if args.silence:
            s = silence_loss(est, ref * g, (mix - ref) * g)
            acc["silence"] += float(s.detach())
            loss = loss + args.silence * s
        exact = bool(batch["exact"].all())                     # labels of a teacher have collapsed partials and errors of this size themselves
        if args.local and exact:
            s = local_loss(est, ref * g, (mix - ref) * g)
            acc["local"] += float(s.detach())
            loss = loss + args.local * s
        if args.hole and exact:
            view = est * 1.0                                   # a sample with a very soft accompaniment has gradients tens of times larger; limited on its own so that it cannot steer the whole step
            view.register_hook(lambda d: d * (0.1 / d.norm().clamp_min(0.1)))
            h = hole_loss(view, ref * g, (mix - ref) * g)
            acc["hole"] += float(h.detach())
            loss = loss + args.hole * h
        if args.spill and exact:
            view = est * 1.0
            view.register_hook(lambda d: d * (0.1 / d.norm().clamp_min(0.1)))
            h = spill_loss(view, ref * g, (mix - ref) * g, range_db=args.spill_range)
            acc["spill"] += float(h.detach())
            loss = loss + args.spill * h
        if args.quiet:
            q = quiet_loss(mix * g - est, (mix - ref) * g, over=args.over) + 0.5 * quiet_loss(est, ref * g)
            acc["quiet"] += float(q.detach())
            loss = loss + args.quiet * q
        if args.adv and exact and torch.isfinite(loss):
            size, inst = int(args.adv_sec * SAMPLE_RATE), (mix - ref)[0] * g[0]
            at = busy(ref[0] * g[0], inst, size, crop_rng)
            if at is not None:
                level = 0.1 / inst[:, at: at + size].pow(2).mean().sqrt()          # every accompaniment at the same level, or the discriminator cannot see soft ones
                truth = inst[None, :, at: at + size] * level
                fake = truth + (ref * g - est)[:1, :, at: at + size] * level        # the mix minus the estimated vocals
                d = disc_loss(disc(truth), disc(fake.detach()))
                (d / args.accum).backward()
                acc["disc"] += float(d.detach())
                n_seen += 1
                if step >= args.adv_start:
                    disc.requires_grad_(False)
                    a, m = gen_losses(disc(truth), disc(fake))
                    # the two gradients differ by orders of magnitude and keep changing, so their ratio is fixed: this one is adv times that of the other losses
                    base = torch.autograd.grad(loss, est, retain_graph=True)[0]
                    push = torch.autograd.grad(a + args.match * m, est)[0]
                    push = push * (args.adv * base.norm() / push.norm().clamp_min(1e-12))
                    if torch.isfinite(push).all():
                        loss = loss + (est * push).sum() - (est.detach() * push).sum()
                    disc.requires_grad_(True)
                    acc["adv"] += float(a.detach())
                    acc["match"] += float(m.detach())
        micro += 1
        if torch.isfinite(loss):
            (loss / args.accum).backward()
            if micro % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            if args.adv and n_seen:
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                d_opt.step()
                d_opt.zero_grad(set_to_none=True)
                n_seen = 0
            with torch.no_grad():
                torch._foreach_lerp_(e_params, m_params, 1.0 - min(args.ema, (1.0 + step) / (10.0 + step)))
                has_v = ref.pow(2).mean(dim=(1, 2)) > 1e-6
                if has_v.any():
                    acc["sdr"] += float(sdr_db(est[has_v] / g[has_v], ref[has_v]).mean())
            acc["loss"] += float(loss.detach())
            n_acc, bad = n_acc + 1, 0
        else:
            bad += 1
            model.zero_grad(set_to_none=True)
            if bad >= 20:
                sys.exit("the loss was not finite for 20 steps in a row")
        del est, loss
        step += 1
        if step % args.log_every == 0 or step == args.steps:
            dt = time.perf_counter() - t_log
            log({"step": step, "lr": round(opts[-1].param_groups[0]["lr"], 8), **{k: round(v / max(1, n_acc) / (1 if k in ("loss", "sdr") else args.accum), 4) for k, v in acc.items()},
                 "steps_per_s": round(args.log_every / dt, 2), "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
            acc, n_acc, t_log = {k: 0.0 for k in acc}, 0, time.perf_counter()
            if (run_dir / "STOP").exists():
                (run_dir / "STOP").unlink()
                stopped = True
            stopped |= bool(args.stop_at and step >= args.stop_at)
        if step % args.val_every == 0 or step == args.steps or stopped:
            rec = {"step": step, **check(ema)}
            now = -rec["gap"] if target else rec["score"]
            if now > best:
                best, rec["best"] = now, True
                save(run_dir / "best.pt")
            log(rec)
            missed = [g for g in gates if step - args.val_every < g[0] <= step and now < (-g[1] if target else g[1])]
            if missed:
                print(f"missed a gate: {now} dB at step {step}, wanted {missed[0]}; stopping", flush=True)
                stopped = True
            t_log = time.perf_counter()
        if step % args.save_every == 0 or step == args.steps or stopped:
            save(last)
        if args.keep_every and step % args.keep_every == 0:
            torch.save({"cfg": cfg, "model": ema.state_dict(), "step": step}, run_dir / f"step{step}.pt")
        if stopped:
            break
    print(f"finished at step {step}, best validation score {best:.3f} dB", flush=True)


if __name__ == "__main__":
    main()
