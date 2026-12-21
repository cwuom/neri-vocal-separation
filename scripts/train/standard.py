"""Training (distillation or supervised). Run it on the machine with the CUDA GPU.

Example:
  python scripts/train/standard.py --run m_v1 --tier M --manifest data/manifests/fma.jsonl --steps 300000 --batch 8 --amp
    python scripts/train/standard.py --run m_v1 --resume          # continue from runs/m_v1/last.pt

Put an empty file named STOP under runs/<run>/ and training saves and exits at the next log step.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import statistics
import sys
import time


import torch
from torch.utils.data import DataLoader

from nvs import ROOT
from nvs.checkpoint import _tuplify, config_from_dict, load_checkpoint, save_checkpoint
from nvs.config import SAMPLE_RATE, TIERS
from nvs.data import AugConfig, TrainDataset, ValDataset, load_manifest
from nvs.infer import forward_wave
from nvs.losses import sdr_db, separation_loss
from nvs.memory import cap_to_free
from nvs.model import build_model, set_fast_attention
from nvs.stft import chunk_samples


MAX_SKIPPED_IN_ROW = 20


def lr_at(step: int, base: float, warmup: int, total: int, floor: float = 0.02) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t)))


class Ema:
    """Exponential moving average of the weights. Evaluation and export both use it."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self._ema = list(self.model.parameters())
        self._src = list(model.parameters())

    @torch.no_grad()
    def update(self, step: int) -> None:
        # update all parameters in one call; saves hundreds of small GPU calls compared with a per-parameter loop
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        torch._foreach_lerp_(self._ema, self._src, 1.0 - d)

    @torch.no_grad()
    def sync_buffers(self, model: torch.nn.Module) -> None:
        """Normalization statistics are not averaged, the current model's are used. Synced only before validation and saving."""
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


@torch.inference_mode()
def validate(model: torch.nn.Module, loader: DataLoader, cfg, device: torch.device, amp: bool) -> dict:
    sdrs: list[float] = []
    leak: list[float] = []
    for batch in loader:
        mix = batch["mix"].to(device)
        ref = batch["vocals"].to(device)
        est, g = forward_wave(model, mix, cfg, amp)
        est = est / g
        active = ref.pow(2).mean(dim=(1, 2)).sqrt() > 10.0 ** (-50.0 / 20.0)
        if active.any():
            sdrs += sdr_db(est[active], ref[active]).tolist()
        if (~active).any():   # clips without vocals: measure how much the model leaks
            leak += (10.0 * torch.log10(est[~active].pow(2).mean(dim=(1, 2)) + 1e-12)).tolist()
    out = {"val_n": len(sdrs)}
    if sdrs:
        out["val_sdr"] = round(statistics.median(sdrs), 3)
        out["val_sdr_mean"] = round(statistics.fmean(sdrs), 3)
    if leak:
        out["val_silence_leak_db"] = round(statistics.fmean(leak), 1)
    return out


def parse_set(items: list[str]) -> dict:
    """--set n_dual=6 --set dims=[64,128,192]"""
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            out[k] = _tuplify(json.loads(v))
        except json.JSONDecodeError:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name; outputs go to runs/<run>/")
    ap.add_argument("--tier", default="M", choices=list(TIERS))
    ap.add_argument("--set", action="append", default=[], help="override model config, e.g. --set n_dual=6")
    ap.add_argument("--manifest", nargs="*", default=[])
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--stft-weight", type=float, default=10.0, help="weight of the spectral loss. At 10 it is about the same magnitude as the waveform loss")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--p-remix", type=float, default=0.5)
    ap.add_argument("--mem-fraction", type=float, default=0.95, help="GPU memory cap as a fraction of total; further tightened to the free memory at startup")
    ap.add_argument("--frames", type=int, default=0, help="frames per training clip, 0 = the model's window. Validation always uses the full window")
    ap.add_argument("--init", default="", help="initialize from another checkpoint's weights (optimizer and step count start over)")
    ap.add_argument("--no-cudnn-benchmark", action="store_true", help="disable cuDNN algorithm autotuning (it briefly takes a lot of GPU memory at startup)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-at", type=int, default=0, help="save and exit at this step; the LR schedule still follows --steps. Continue later with --resume")
    args = ap.parse_args()

    run_dir = ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    last = run_dir / "last.pt"
    ck = load_checkpoint(last) if args.resume and last.exists() else None
    if ck:
        # on resume keep the old settings, only total steps may change; new arguments missing from the checkpoint take defaults
        saved = {**vars(args), **ck["args"], "resume": True, "stop_at": args.stop_at}
        if "--steps" in sys.argv:
            # longer or shorter is fine: the cosine LR is rescheduled to the new total. It cannot be below the steps already trained
            saved["steps"] = max(int(ck["step"]) + 1, args.steps)
        args = argparse.Namespace(**saved)
        cfg = config_from_dict(ck["cfg"])
    else:
        if not args.manifest:
            ap.error("--manifest is required")
        cfg = TIERS[args.tier].with_(**parse_set(args.set))
    (run_dir / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mem = {}
    if device.type == "cuda":
        mem = cap_to_free(args.mem_fraction)
        torch.backends.cudnn.benchmark = not args.no_cudnn_benchmark
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    model = build_model(cfg).to(device)
    set_fast_attention(model)      # changes the implementation, not the result; not recorded in checkpoints, export has it off by default
    decay, no_decay = [], []
    for p in model.parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.99), fused=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    ema = Ema(model, args.ema)
    step, best = 0, float("-inf")
    if args.init and not ck:
        init = load_checkpoint(args.init)
        model.load_state_dict(init["model"])
        ema.model.load_state_dict(init["ema"])
    if ck:
        model.load_state_dict(ck["model"])
        ema.model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, best = int(ck["step"]), float(ck.get("best", best))

    chunk = chunk_samples(cfg.frames, cfg.hop)
    train_chunk = chunk_samples(args.frames or cfg.frames, cfg.hop)
    train_entries = load_manifest(args.manifest, args.data_root, "train")
    val_entries = load_manifest(args.manifest, args.data_root, "val")
    hours = sum(int(e["frames"]) for e in train_entries) / SAMPLE_RATE / 3600
    n_params = sum(p.numel() for p in model.parameters())
    print(f"run {args.run}: {cfg.name} tier, {n_params / 1e6:.2f} M params, device {device}, "
          f"{len(train_entries)} training tracks / {hours:.1f} hours, {len(val_entries)} validation tracks, starting at step {step}", flush=True)
    if mem:
        print(f"GPU memory: {mem['vram_total_gb']} GB total, {mem['vram_others_gb']} GB used by other programs, cap for this process {mem['vram_cap_gb']} GB", flush=True)

    remaining = max(0, args.steps - step)
    train_ds = TrainDataset(train_entries, train_chunk, remaining * args.batch, seed=args.seed * 1_000_003 + step,
                            aug=AugConfig(p_remix=args.p_remix))
    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    if args.workers > 0:
        kw["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, batch_size=args.batch, drop_last=True, **kw)
    val_loader = None
    if val_entries:
        val_loader = DataLoader(ValDataset(val_entries, chunk), batch_size=args.batch,
                                num_workers=min(4, args.workers), persistent_workers=False)

    # feature magnitude before the attention layers. Steady growth is an early sign of instability; half precision tops out at 65504
    act_peak = [torch.zeros((), device=device)]
    if model.training:
        model.down2.register_forward_hook(
            lambda _m, _i, o: act_peak.__setitem__(0, torch.maximum(act_peak[0], o.detach().abs().amax().float())))

    log_path = run_dir / "log.jsonl"

    def log(rec: dict) -> None:
        line = json.dumps(rec, ensure_ascii=False)
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save(path: pathlib.Path) -> None:
        ema.sync_buffers(model)
        save_checkpoint(path, model=model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(),
                        scaler=scaler.state_dict(), step=step, best=best, cfg=cfg, args=vars(args))

    model.train()
    # a forward pass that overflows writes NaN into the batch-norm statistics for good, so keep a copy every step to restore
    bn_stats = [b for n, b in model.named_buffers() if n.endswith(("running_mean", "running_var"))]
    bn_backup = [b.clone() for b in bn_stats]
    acc = {"loss": 0.0, "l_wave": 0.0, "l_spec": 0.0, "sdr": 0.0}
    n_acc, skipped, skipped_in_row = 0, 0, 0
    t_log = time.perf_counter()
    t_data = 0.0
    t_wait = time.perf_counter()
    stopped = False
    for batch in train_loader:
        t_data += time.perf_counter() - t_wait
        mix = batch["mix"].to(device, non_blocking=True)
        ref = batch["vocals"].to(device, non_blocking=True)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, args.lr, args.warmup, args.steps)
        torch._foreach_copy_(bn_backup, bn_stats)
        est, g = forward_wave(model, mix, cfg, args.amp)
        loss, parts = separation_loss(est, ref * g, args.stft_weight)
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            ema.update(step)
            acc["loss"] += float(loss.detach())
            acc["l_wave"] += parts["l_wave"]
            acc["l_spec"] += parts["l_spec"]
            with torch.no_grad():
                has_v = ref.pow(2).mean(dim=(1, 2)) > 1e-6
                if has_v.any():
                    acc["sdr"] += float(sdr_db(est[has_v] / g[has_v], ref[has_v]).mean())
            n_acc += 1
            skipped_in_row = 0
        else:
            skipped += 1
            skipped_in_row += 1
            # no backward pass, so the graph is not freed automatically; keeping it to the next step would double GPU memory
            del est, g, loss, parts
            torch._foreach_copy_(bn_stats, bn_backup)
            if skipped_in_row >= MAX_SKIPPED_IN_ROW:
                print(f"step {step}: loss was not finite for {skipped_in_row} steps in a row, stopping (last.pt is from before the problem)", flush=True)
                sys.exit(3)
        step += 1

        if step % args.log_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t_log
            rec = {"step": step, "lr": round(opt.param_groups[0]["lr"], 7)}
            rec.update({k: round(v / max(1, n_acc), 4) for k, v in acc.items()})
            rec.update({"steps_per_s": round(args.log_every / dt, 2), "samples_per_s": round(args.log_every * args.batch / dt, 1),
                        "data_wait": round(t_data / dt, 3), "skipped": skipped, "act_peak": round(float(act_peak[0]), 1)})
            act_peak[0] = torch.zeros((), device=device)
            if device.type == "cuda":   # peak GPU memory within each log interval
                rec["vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                torch.cuda.reset_peak_memory_stats()
            log(rec)
            acc = {k: 0.0 for k in acc}
            n_acc, t_data = 0, 0.0
            t_log = time.perf_counter()
            if (run_dir / "STOP").exists():
                (run_dir / "STOP").unlink()
                stopped = True
            if args.stop_at and step >= args.stop_at:
                stopped = True

        if val_loader is not None and (step % args.val_every == 0 or step == args.steps or stopped):
            ema.sync_buffers(model)
            rec = {"step": step, **validate(ema.model, val_loader, cfg, device, args.amp)}
            if rec.get("val_sdr", float("-inf")) > best:
                best = rec["val_sdr"]
                save(run_dir / "best.pt")
                rec["best"] = True
            log(rec)
            t_log = time.perf_counter()
        if step % args.save_every == 0 or step == args.steps or stopped:
            save(last)
        if stopped:
            print(f"stopped at step {step} as requested, saved", flush=True)
            break
        t_wait = time.perf_counter()
    print(f"finished at step {step}" + (f", best validation SDR {best:.3f} dB" if best > float("-inf") else ""), flush=True)


if __name__ == "__main__":
    main()
