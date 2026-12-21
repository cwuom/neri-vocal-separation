"""Measure whole-phone energy from battery current (experiments E24, E25): locked, screen off, unplugged; run several models in turn and compare the extra J/s of audio.

The power rail counters sometimes stick at 0 (all afternoon on 2026-12-17, cause unknown), so use battery current. It updates every 5 to 10 s; run each model 70 s+.
Screen off with a wake lock (WakeHold.java), like the app playing with the screen off; without one the system sleeps at times. A lit lock screen is no good either:
face unlock keeps starting the camera. Starts only while locked, and waits while the phone is in use.
Whole-phone energy includes memory and other chips, closer to the drain users feel than the CPU rail alone.
Idle power to subtract comes from the idle stretch of each round. Rounds are interleaved; per-round values are reported; rounds with phone use are discarded.

  python3 android/bench/phone_energy.py --device <serial> --rounds 3 --seconds 75 nvs-m-v1.pte nvs-p-v5.pte

The phone needs, in /data/local/tmp/nvs-bench/: the models, phone_check.jar (build-phone-check.sh), wake_hold.jar (build-tools.sh) and the three libraries of the CPU package.

npu:<dir>:<gap ms> runs the Ultra tier in nvs-bench/npu on the NPU, runtime from that dir, weights npu/model-f16.gguf, pausing this long after each chunk.
Whether the NPU really rests between chunks only shows with pauses; e.g. npu:npu:6870 matches playback speed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics as st
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from power_trace import parse

R = "/data/local/tmp/nvs-bench"
TRACE = "/data/misc/perfetto-traces/nvs-power.pftrace"
CFG = """buffers {{ size_kb: 8192 fill_policy: RING_BUFFER }}
data_sources {{ config {{ name: "android.power" android_power_config {{ battery_poll_ms: 500 battery_counters: BATTERY_COUNTER_CURRENT battery_counters: BATTERY_COUNTER_VOLTAGE }} }} }}
duration_ms: {}
"""


def light(model: str) -> bool:
    return model.startswith(("nvs_S", "nvs_M", "nvs_L", "nvs-m"))


def frames(model: str) -> int:
    """Window length in frames of the Ultra tier, 10 ms per frame. The released files have 768; for others put the number into the file name"""
    return 768 if model.startswith("nvs-p-") else next((n for n in (1024, 768) if str(n) in model), 512)


def window(model: str) -> float:
    """Seconds of audio covered by one inference, read from the file name"""
    if model.startswith("npu:"):
        return 7.67
    return 5.944 if light(model) else (frames(model) - 1) * 0.01


def command(model: str, threads: int, runs: int) -> str:
    w = window(model)
    if model.startswith("npu:"):
        _, lib, gap = model.split(":")
        d, n = f"{R}/{lib}", f"{R}/npu"
        return (f"LD_LIBRARY_PATH={n} ADSP_LIBRARY_PATH={d} GGML_HEXAGON_LIBHTP_DIR={d} {n}/runner-android --model {n}/model-f16.gguf --ref {n}/ref "
                f"--device HTP0 --repeat {runs} --gap {gap} --json")
    shape = "1,4,2048,256" if light(model) else f"1,4,1024,{frames(model)}"
    return f"CLASSPATH={R}/phone_check.jar LD_LIBRARY_PATH={R} app_process {R} EtBench {R}/{model} {threads} {shape} {runs} 0 {w}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--device", required=True, help="serial number from adb devices")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=75.0)
    ap.add_argument("--idle", type=float, default=45.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-other-cpu", type=float, default=40.0, help="if other processes use more CPU seconds than this, the phone was in use and the round is discarded")
    ap.add_argument("--max-rounds", type=int, default=0, help="max rounds to reach --rounds valid ones, default twice that")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sh = lambda c: subprocess.run(["adb", "-s", a.device, "shell", c], capture_output=True, text=True).stdout
    if "true" in sh("dumpsys battery | grep powered"):
        sys.exit("phone is charging, cannot measure")
    runs, rows = {}, []
    if "isKeyguardShowing=true" not in sh("dumpsys window"):
        sys.exit("lock the screen first")
    # trial runs need the wake lock too: a locked phone sleeps between chunks, adb may drop and nothing comes back
    warm = subprocess.Popen(["adb", "-s", a.device, "shell", f"CLASSPATH={R}/wake_hold.jar app_process {R} WakeHold {60 * len(a.models)}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    for m in a.models:                                     # run each a few times and size the run count by the fastest: clocks are not up yet at first, the median would give too few
        text = sh(f"cd {R} && {command(m, a.threads, 5)} 2>&1")
        found = [l for l in text.splitlines() if l.startswith("{")]
        if not found:
            sys.exit(f"{m} trial run returned nothing: {text[-400:]!r}")
        j = json.loads(found[0])
        gap = int(m.split(":")[2]) if m.startswith("npu:") else 0
        runs[m] = max(3, int(a.seconds * 1000 / (j["min_ms"] + gap)))
        print(m, "trial", j["min_ms"], "ms, per round", runs[m], "runs", flush=True)
    warm.terminate(); sh("pkill -f WakeHold")
    good = 0
    for r in range(a.max_rounds or 2 * a.rounds):
        if good >= a.rounds:
            break
        for _ in range(60):                                # wait while the phone is in use, do not interrupt
            if "isKeyguardShowing=true" in sh("dumpsys window"):
                break
            time.sleep(20)
        else:
            sys.exit("phone stayed in use, stopping")
        total = a.idle + sum(a.seconds * 1.8 + 15 for _ in a.models)
        p = subprocess.Popen(["adb", "-s", a.device, "shell", f"perfetto --txt -c - -o {TRACE}"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
        awake = subprocess.Popen(["adb", "-s", a.device, "shell", f"CLASSPATH={R}/wake_hold.jar app_process {R} WakeHold {int(total)} & sleep 2; input keyevent KEYCODE_SLEEP; wait"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.stdin.write(CFG.format(int(total * 1000))); p.stdin.close()
        time.sleep(a.idle)
        spans = []
        for m in (a.models if good % 2 == 0 else a.models[::-1]):
            out = sh(f"cd {R} && cut -d' ' -f1 /proc/uptime; head -1 /proc/stat; {command(m, a.threads, runs[m])} 2>&1; cut -d' ' -f1 /proc/uptime; head -1 /proc/stat").splitlines()
            j = json.loads([l for l in out if l.startswith("{")][0])
            up = [float(l) for l in out if l.replace(".", "", 1).isdigit()]
            cpu = [list(map(int, l.split()[1:9])) for l in out if l.startswith("cpu ")]
            busy = sum(b - c for k, (c, b) in enumerate(zip(*cpu)) if k not in (3, 4)) / 100
            spans.append((m, up[0], up[-1], j, busy))
        sh("pkill -INT perfetto"); p.wait(); awake.terminate(); sh("pkill -f WakeHold"); time.sleep(1)
        local = pathlib.Path(__file__).resolve().parents[2] / "build/energy.pftrace"
        subprocess.run(["adb", "-s", a.device, "pull", TRACE, str(local)], capture_output=True)
        batt = [(t / 1e9, c, v) for t, c, _, v in parse(str(local))[2]]
        # OnePlus reports mA, Xiaomi reports uA as Android specifies; a median in mA never exceeds 20000
        per_amp = 1000 if st.median(abs(c) for _, c, _ in batt) < 20000 else 1e6
        watt = lambda lo, hi: st.fmean([abs(c) / per_amp * v / 1e6 for t, c, v in batt if lo <= t <= hi])
        idle = watt(batt[0][0] + 10, spans[0][1] - 1)
        quiet = all(busy - (t1 - t0) * a.threads <= a.max_other_cpu for _, t0, t1, _, busy in spans)
        good += quiet
        for m, t0, t1, j, busy in spans:
            w = watt(t0 + 15, t1)
            audio = runs[m] * window(m)
            row = {"round": r, "valid": quiet, "model": m, "ms": j["median_ms"], "x_realtime": round(window(m) * 1000 / j["median_ms"], 2), "seconds": round(t1 - t0, 1),
                   "idle_w": round(idle, 3), "run_w": round(w, 3), "j_per_audio_s": round((w - idle) * (t1 - t0) / audio, 3), "other_cpu_s": round(busy - (t1 - t0) * a.threads, 1)}
            rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
    for m in a.models:
        v = [x["j_per_audio_s"] for x in rows if x["model"] == m and x["valid"]]
        print(f"{m:32s} {st.fmean(v):.3f} J per second of audio (valid rounds {v})" if v else f"{m} no valid data")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
