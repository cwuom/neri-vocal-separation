"""Filter FMA tracks by license using its metadata; write the download list and the input manifest for teacher inference.

Keeps only licenses that allow commercial use and derivatives (CC0 / public domain / CC BY / CC BY-SA); drops "non-commercial" or "no derivatives" terms.

Example:
  python scripts/data/select_fma.py --tracks data/fma/meta/fma_metadata/tracks.csv --zip-prefix fma_large
    # full-length tracks (fma_full.zip), writes fma_full_members.txt / fma_full_sources.jsonl:
  python scripts/data/select_fma.py --tracks ... --zip-prefix fma_full --audio-dir fma_full/audio --name fma_full --id-prefix fmafull
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sys

from nvs import ROOT


# "common law": FMA's "public domain / recording protected by common law" class: the composition is public domain, the recording is not, so unusable
BLOCK = ("noncommercial", "non-commercial", "noderiv", "no deriv", "sampling", "fma-limited", "orphan", "download only", "common law")
ALLOW = ("attribution", "cc0", "public domain", "creative commons zero")


def allowed(lic: str) -> bool:
    s = lic.lower()
    return bool(s) and not any(b in s for b in BLOCK) and any(a in s for a in ALLOW)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True, help="tracks.csv from fma_metadata")
    ap.add_argument("--zip-prefix", default="fma_large", help="top-level directory name inside the ZIP")
    ap.add_argument("--audio-dir", default="fma/audio", help="where extracted audio lives, relative to the data root")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "manifests"))
    ap.add_argument("--all-licenses", action="store_true", help="no license filtering (statistics only)")
    ap.add_argument("--name", default="fma", help="file name prefix of the output manifests")
    ap.add_argument("--id-prefix", default="fma", help="prefix of track ids")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="exclude tracks longer than this (0 = no limit). Very long ones are mostly full concerts or mixes")
    ap.add_argument("--stats-only", action="store_true", help="print statistics only, write no manifest")
    args = ap.parse_args()

    csv.field_size_limit(1 << 30)
    with open(args.tracks, encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        top, sub, _ = next(r), next(r), next(r)     # two header rows + one "track_id" row
        col = {(a, b): k for k, (a, b) in enumerate(zip(top, sub))}
        c_lic, c_dur, c_br = col[("track", "license")], col[("track", "duration")], col[("track", "bit_rate")]
        stat = collections.Counter()
        secs = collections.Counter()
        keep, durs, est_bytes = [], [], 0.0
        for row in r:
            tid, lic = int(row[0]), row[c_lic].strip()
            dur = float(row[c_dur] or 0)
            stat[lic or "(none)"] += 1
            secs[lic or "(none)"] += dur
            if (args.all_licenses or allowed(lic)) and not (args.max_minutes and dur > args.max_minutes * 60):
                keep.append((tid, lic))
                durs.append(dur)
                est_bytes += dur * float(row[c_br] or 0) / 8.0
    print("licenses (tracks / total hours / kept):")
    for lic, n in stat.most_common():
        print(f"  {n:>7}  {secs[lic] / 3600:>8.0f} h  {'keep' if allowed(lic) else '    '}  {lic}")
    durs.sort()
    if durs:
        q = lambda f: durs[min(len(durs) - 1, int(f * len(durs)))] / 60
        print(f"kept tracks total {sum(durs) / 3600:.0f} hours, estimated from metadata bitrates: {est_bytes / 1e9:.1f} GB")
        print(f"duration (min): median {q(0.5):.1f}, 90% {q(0.9):.1f}, 99% {q(0.99):.1f}, max {durs[-1] / 60:.0f}")
        for m in (10, 20, 30, 60):
            n = sum(1 for d in durs if d > m * 60)
            print(f"  over {m} min: {n} tracks, {sum(d for d in durs if d > m * 60) / 3600:.0f} hours")
    if args.stats_only:
        return
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    members, sources = [], []
    for tid, lic in keep:
        name = f"{tid:06d}"
        members.append(f"{args.zip_prefix}/{name[:3]}/{name}.mp3\n")
        sources.append(json.dumps({"id": f"{args.id_prefix}/{name}", "src": f"{args.audio_dir}/{name[:3]}/{name}.mp3", "license": lic}, ensure_ascii=False) + "\n")
    (out / f"{args.name}_members.txt").write_text("".join(members), encoding="utf-8")
    (out / f"{args.name}_sources.jsonl").write_text("".join(sources), encoding="utf-8")
    print(f"kept {len(keep)} / {sum(stat.values())} tracks, manifests written to {out}", file=sys.stderr)
    print(f"kept {len(keep)} / {sum(stat.values())} tracks")


if __name__ == "__main__":
    main()
