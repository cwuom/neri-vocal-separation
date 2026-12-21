"""List artist, title and license of the FMA tracks used in training, to ship as attribution when the model is released

  python scripts/data/credits.py --out build/release/nvs-p-v4-training-data.csv
"""
import argparse
import csv
import json
from pathlib import Path

from nvs import ROOT


def read_tracks(path: Path) -> dict[int, dict[str, str]]:
    # tracks.csv has three header rows: groups, column names, and a third row with only track_id
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        groups, names, _ = next(rows), next(rows), next(rows)
        columns = [f"{g}.{n}" for g, n in zip(groups, names)]
        wanted = {"artist.name": "artist", "track.title": "title", "album.title": "album", "track.license": "license"}
        index = {columns.index(c): key for c, key in wanted.items()}
        return {int(row[0]): {key: row[i] for i, key in index.items()} for row in rows if row and row[0].isdigit()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default="data/fma/meta/fma_metadata/tracks.csv")
    ap.add_argument("--manifest", default="data/manifests/fma_full.jsonl")
    ap.add_argument("--split", default="train", help="list only the tracks of this split")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tracks = read_tracks(ROOT / args.tracks)
    entries = [json.loads(line) for line in (ROOT / args.manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = sorted(int(e["id"].split("/")[1]) for e in entries if e.get("split") == args.split)
    missing = [i for i in ids if i not in tracks]
    if missing:
        raise SystemExit(f"{len(missing)} tracks have no metadata, e.g. {missing[:5]}")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fma_track_id", "artist", "title", "album", "license"])
        for i in ids:
            t = tracks[i]
            writer.writerow([i, t["artist"], t["title"], t["album"], t["license"]])
    licences: dict[str, int] = {}
    for i in ids:
        licences[tracks[i]["license"]] = licences.get(tracks[i]["license"], 0) + 1
    print(f"{len(ids)} tracks -> {out}")
    for name, count in sorted(licences.items(), key=lambda kv: -kv[1]):
        print(f"  {count:6d}  {name}")


if __name__ == "__main__":
    main()
