"""Difference spectrograms of two passages chosen by a fixed rule: the song whose improvement is closest to the median, and the song with the largest
improvement, among songs with at least 50 overlapped cells. Within a song, the clip with the most cells and its busiest 5 s are shown.

  python repro/figures/spectrogram.py --clips DIR [DIR ...]

Every clip folder holds ref.* (true accompaniment), voc.* (true vocals) and the accompaniment of each model. The audio is not part of the repository.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]
from style import DIV, SEQ, TWO, plt, save

LO, HI, SPAN, HOP, NFFT, SR = 5, 84, 500, 441, 2048, 44100
FILES = {"ref": "ref", "voc": "voc", "v4": "now", "v5": "e60c", "teacher": "big"}      # file names used when the clips were exported


def level(folder: pathlib.Path, stem: str) -> np.ndarray:
    f = next(folder.glob(f"{stem}.*"))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    x = np.pad(np.frombuffer(raw, np.float32).reshape(-1, 2).T.astype(float), ((0, 0), (NFFT // 2, NFFT // 2)), mode="reflect")
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)
    at = np.arange(NFFT)[None] + HOP * np.arange(1 + (x.shape[1] - NFFT) // HOP)[:, None]
    return 10 * np.log10((np.abs(np.fft.rfft(x[:, at] * w)) ** 2).sum(0).T + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", type=pathlib.Path, required=True)
    a = ap.parse_args()
    songs = json.loads((HERE.parents[1] / "results/clips61_songs.json").read_text(encoding="utf-8"))
    where = {d.name: d for s in a.clips for d in s.iterdir() if d.is_dir()}
    gain = {s: r["v5"]["weakened"] - r["v4"]["weakened"] for s, r in songs.items() if r["v4"]["cells_overlapped"] >= 50}
    mid = float(np.median([r["v5"]["weakened"] - r["v4"]["weakened"] for r in songs.values() if r["v4"]["weakened"] is not None]))
    picks = (min(gain, key=lambda s: abs(gain[s] - mid)), min(gain, key=lambda s: gain[s]))
    fig, axes = plt.subplots(4, 2, figsize=(TWO, 5.6), sharex=True, sharey=True)
    letters = iter("abcdefgh")
    for col, song in enumerate(picks):
        best, P = -1, None
        for c in songs[song]["clips"]:
            L = {k: level(where[c], f) for k, f in FILES.items()}
            n = ((L["voc"] > L["ref"] - 10) & (L["ref"] > L["ref"][LO:HI].max() - 40))[LO:HI].sum(0)
            t = int(np.argmax(np.convolve(n, np.ones(SPAN), "valid")))
            if n[t:t + SPAN].sum() > best:
                best, P, t0, name = n[t:t + SPAN].sum(), L, t, c
        view = np.s_[LO:HI, t0:t0 + SPAN]
        ext, top = (0, SPAN * HOP / SR, LO * SR / NFFT, HI * SR / NFFT), P["ref"][view].max()
        quiet = np.maximum.reduce([P[k] for k in ("ref", "v4", "v5", "teacher")])[view] < top - 40
        for r, k in enumerate(("ref", "v4", "v5", "teacher")):
            ax = axes[r, col]
            if k == "ref":
                spec = ax.imshow(P[k][view] - top, origin="lower", aspect="auto", extent=ext, cmap=SEQ, vmin=-50, vmax=0, rasterized=True)
                text = f"true accompaniment ({'median song' if col == 0 else 'most improved song'})"
            else:
                diff = ax.imshow(np.where(quiet, 0, (P[k] - P["ref"])[view]), origin="lower", aspect="auto", extent=ext, cmap=DIV, vmin=-9, vmax=9, interpolation="nearest", rasterized=True)
                text = f"{ {'v4': 'nvs-p-v4', 'v5': 'nvs-p-v5', 'teacher': 'teacher (1297)'}[k]} $-$ truth, {songs[song][k]['weakened']:.0f} % weakened"
            ax.set_title(rf"$\mathbf{{({'aceg'[r] if col == 0 else 'bdfh'[r]})}}$ {text}", loc="left", pad=3)
            for s in ax.spines.values():
                s.set_visible(True)
        axes[3, col].set_xlabel("time (s)")
        print(song, name, "from", t0 * HOP / SR, "s")
    for ax in axes[:, 0]:
        ax.set_ylabel("frequency (Hz)")
    fig.subplots_adjust(left=0.08, right=0.9, top=0.96, bottom=0.07, hspace=0.27, wspace=0.05)
    for im, box, ticks, label in ((spec, (0.915, 0.765, 0.012, 0.195), (-50, -25, 0), "level (dB)"), (diff, (0.915, 0.07, 0.012, 0.65), (-9, -6, -3, 0, 3, 6, 9), "difference (dB): blue weaker, red stronger than the truth")):
        bar = fig.colorbar(im, cax=fig.add_axes(box))
        bar.set_ticks(ticks)
        bar.set_label(label)
        bar.outline.set_linewidth(0.5)
    save(fig, "spectrogram")


if __name__ == "__main__":
    main()
