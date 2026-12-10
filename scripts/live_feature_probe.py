import ast
import csv
import time
import serial
import numpy as np
import pandas as pd

from pathlib import Path
from collections import deque
from datetime import datetime

PORT = "/dev/cu.SLAB_USBtoUART"
BAUD = 921600

WINDOW = 3.0
UPDATE = 0.5
MIN_PACKETS = 90

PHASES = [
    "stationary",
    "movement",
    "stationary",
    "movement",
    "stationary"
]

DURATION = 20

def parse(line):
    try:
        row = next(csv.reader([line]))

        if len(row) != 25 or row[0] != "CSI_DATA":
            return None

        x = np.asarray(
            ast.literal_eval(row[24]),
            dtype=float
        )

        if len(x) != 384:
            return None

        return np.hypot(x[0::2], x[1::2])

    except (ValueError, IndexError, SyntaxError, StopIteration):
        return None


def features(a):

    r = a[:, 64:128]

    mask = r.std(axis=0) > 1e-8
    r = r[:, mask]

    if r.shape[1] < 2:
        return None

    diff = np.diff(r, axis=0)

    log = np.log1p(a[:, 2:])
    log -= log.mean(axis=1, keepdims=True)

    log = log[:, log.std(axis=0) > 1e-8]

    if log.shape[1] < 2:
        return None

    c = np.corrcoef(log.T)
    c = c[np.triu_indices_from(c, k=1)]
    c = c[np.isfinite(c)]

    if not len(c):
        return None

    return {
        "diff_abs": np.abs(diff).mean(),
        "diff_rms": np.sqrt(np.mean(diff**2)),
        "temporal_std": r.std(axis=0).mean(),
        "spatial_std": r.std(axis=1).std(),
        "log_corr_std": c.std()
    }


rows = []
window = deque()

with serial.Serial(
    PORT, BAUD, timeout=0.1, exclusive=True
) as ser:

    time.sleep(2)
    ser.reset_input_buffer()

    input("Switch robot OFF. Press Return when ready: ")

    for n in [3, 2, 1]:
        print(n, flush=True)
        time.sleep(1)

    ser.reset_input_buffer()

    start = time.monotonic()
    previous = None
    last_update = start
    last_phase = -1

    while True:

        raw = ser.readline()
        now = time.monotonic()
        elapsed = now-start

        phase = int(elapsed // DURATION)

        if phase >= len(PHASES):
            break

        label = PHASES[phase]
        phase_elapsed = elapsed-phase*DURATION

        if phase != last_phase:

            print(
                "\n===== " +
                ("MOVE ROBOT" if label == "movement"
                 else "SWITCH ROBOT OFF") +
                " — 20 SECONDS =====",
                flush=True
            )

            print("\a", end="", flush=True)
            last_phase = phase

        a = parse(raw.decode(errors="replace").strip())

        if a is None:
            continue

        if previous is not None and now-previous > 0.15:
            window.clear()

        previous = now
        window.append((now, a))

        while window and now-window[0][0] > WINDOW:
            window.popleft()

        if now-last_update < UPDATE:
            continue

        last_update = now

        if len(window) < MIN_PACKETS:
            continue

        if now-window[0][0] < 2.85:
            continue

        f = features(
            np.stack([p[1] for p in window])
        )

        if f is None:
            continue

        rows.append({
            "elapsed": elapsed,
            "phase": phase+1,
            "phase_elapsed": phase_elapsed,
            "label": label,
            "packets": len(window),
            **f
        })

        print(
            f"{phase_elapsed:5.1f}s | "
            f"ABS={f['diff_abs']:.3f} | "
            f"RMS={f['diff_rms']:.3f} | "
            f"TSTD={f['temporal_std']:.3f} | "
            f"SSTD={f['spatial_std']:.3f} | "
            f"CORR={f['log_corr_std']:.4f}",
            flush=True
        )

print("\n===== COMPLETE — SWITCH ROBOT OFF =====")

df = pd.DataFrame(rows)

if df.empty:
    raise SystemExit("No usable windows collected.")

out = Path("data/house_model/stable40/live_probe")
out.mkdir(parents=True, exist_ok=True)

path = out / (
    datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
)

df.to_csv(path, index=False)

d = df[df.phase_elapsed >= 5]

cols = [
    "diff_abs",
    "diff_rms",
    "temporal_std",
    "spatial_std",
    "log_corr_std"
]

print("\n===== PHASE MEDIANS =====")
print(
    d.groupby(["phase", "label"])[cols]
    .median().round(5).to_string()
)

print("\n===== FEATURE DISTRIBUTIONS =====")

for col in cols:
    print("\n", col)
    print(
        d.groupby("label")[col]
        .agg(["count", "min", "median", "max"])
        .round(5).to_string()
    )

print("\n===== USABLE WINDOWS PER PHASE =====")
print(d.groupby(["phase", "label"]).size())

print("\nSaved:", path)
