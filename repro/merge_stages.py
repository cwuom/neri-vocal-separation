"""Collects the measurements after every stage into repro/results/stages.json, which repro/figures/stages.py and Section 5.6 of docs/report.md use.

  python repro/merge_stages.py

Reads three files in repro/results: songs_stages.json (scripts/eval/songs.py), notes_stages_songs.json (scripts/eval/sustained_notes.py) and
leaked_phrases_stages.json (scripts/eval/leaked_phrases.py), all on the 14 validation songs. In the first one the checkpoint paths were replaced by stage names.
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent / "results"
SONG = {"usdr_v": "sdr_vocals", "loss": "missing_db", "bleed": "added_db", "hf_less": "treble_loss_db", "false": "false_removal_pct", "false_loud": "false_removal_loud_pct",
        "quiet_s": "seconds_without_vocals"}
NOTE = {"weakened": "weakened_pct", "flutter": "flutter_db", "excess_low": "excess_low_db", "excess_mid": "excess_mid_db", "excess_high": "excess_high_db"}


def main() -> None:
    songs, notes, leaks = (json.loads((HERE / f"{n}.json").read_text(encoding="utf-8")) for n in ("songs_stages", "notes_stages_songs", "leaked_phrases_stages"))
    out = {}
    for stage, v in songs.items():
        rows = [r[stage] for r in notes.values() if r[stage]["cells_overlapped"] >= 20]
        out[stage] = {**{b: round(v["summary"][a], 3) for a, b in SONG.items()}, **{b: round(float(np.median([r[a] for r in rows])), 3) for a, b in NOTE.items()},
                      "leaked_half_seconds": leaks[stage]["heard"] if stage in leaks else None}
    note = "14 validation songs of MUSDB18-HQ; means over songs; held notes and excess energy: medians over the 13 songs with at least 20 overlapped cells"
    (HERE / "stages.json").write_text(json.dumps({"set": note, "stages": out}, indent=1) + "\n", encoding="utf-8")
    print(len(out), "models")


if __name__ == "__main__":
    main()
