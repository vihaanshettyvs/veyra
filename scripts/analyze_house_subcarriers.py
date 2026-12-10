import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scripts.live_csi_inference import parse_packet

ROOT = Path("data/house_model/controlled/development")
OUT = Path("data/house_model/subcarrier_analysis")
OUT.mkdir(parents=True, exist_ok=True)

SESSIONS = [
    "20261209T190208331060Z",
    "20261209T191444474610Z",
    "20261209T191833575493Z",
]

ratios = []
active_masks = []

for sid in SESSIONS:
    folder = ROOT / sid
    meta = json.loads(
        (folder / "session.json").read_text()
    )

    start, move, stop = [
        datetime.fromisoformat(c["utc"])
        for c in meta["cues"]
    ]

    move_t = (move - start).total_seconds()
    stop_t = (stop - start).total_seconds()

    times, packets = [], []

    with (folder / "raw.csv").open() as f:
        for line in f:
            try:
                timestamp = datetime.fromisoformat(
                    line.split(",", 1)[0]
                )

                amp = parse_packet(line.strip())

                if amp is None:
                    continue

                times.append(
                    (timestamp - start).total_seconds()
                )

                packets.append(amp)

            except (ValueError, IndexError):
                continue

    t = np.asarray(times)
    a = np.stack(packets)

    active = a.mean(axis=0) > 0.05

    delta = np.abs(np.diff(a, axis=0))
    td = t[1:]

    gaps = np.diff(t)

    valid = (gaps > 0) & (gaps < 1)

    moving = (
        (t[:-1] >= move_t + 2)
        & (td <= stop_t - 2)
        & valid
    )

    stationary = (
        (
            (t[:-1] >= 2)
            & (td <= move_t - 2)
        )
        |
        (
            (t[:-1] >= stop_t + 2)
            & (td <= t[-1] - 2)
        )
    ) & valid

    m = delta[moving].mean(axis=0)
    s = delta[stationary].mean(axis=0)

    ratio = (m + 1e-6) / (s + 1e-6)
    ratio[~active] = np.nan

    ratios.append(ratio)
    active_masks.append(active)

    overall = np.sqrt(
        np.mean(delta[:, active] ** 2, axis=1)
    )

    overall[~valid] = np.nan

    smooth = pd.Series(overall).rolling(
        9, min_periods=4
    ).median()

    fig, axes = plt.subplots(
        4, 1, figsize=(14, 13),
        constrained_layout=True
    )

    fig.suptitle(sid)

    a_plot = a.copy()
    a_plot[:, ~active] = np.nan

    im = axes[0].pcolormesh(
        t,
        np.arange(a.shape[1]),
        a_plot.T,
        shading="auto",
        cmap="viridis",
    )

    fig.colorbar(im, ax=axes[0])
    axes[0].set_title("Normalized CSI amplitude")
    axes[0].set_ylabel("Amplitude index")

    delta_plot = delta.copy()
    delta_plot[:, ~active] = np.nan
    delta_plot[~valid] = np.nan

    im = axes[1].pcolormesh(
        td,
        np.arange(a.shape[1]),
        delta_plot.T,
        shading="auto",
        cmap="magma",
        vmin=0,
        vmax=np.nanpercentile(delta_plot, 98),
    )

    fig.colorbar(im, ax=axes[1])
    axes[1].set_title("Packet-to-packet variation")
    axes[1].set_ylabel("Amplitude index")

    axes[2].plot(td, overall, alpha=0.35)
    axes[2].plot(td, smooth, linewidth=2)
    axes[2].set_title("Overall CSI variation")
    axes[2].set_ylabel("RMS change")

    for ax in axes[:3]:
        ax.axvline(move_t, linestyle="--", color="green")
        ax.axvline(stop_t, linestyle="--", color="red")
        ax.set_xlim(0, 80)
        ax.set_xlabel("Elapsed seconds")

    axes[3].plot(ratio)
    axes[3].axhline(1, linestyle="--")
    axes[3].set_title("Movement / stationary variation ratio")
    axes[3].set_xlabel("Amplitude index")
    axes[3].set_ylabel("Ratio")

    path = OUT / f"{sid}.png"

    fig.savefig(path, dpi=140)
    plt.close(fig)

    print(f"\n===== {sid} =====")
    print("Packets:", len(t))
    print("Active indices:", active.sum())
    print("Gaps >= 1 second:", (gaps >= 1).sum())
    print("Maximum packet gap:", round(gaps.max(), 3))
    print("Moving differences:", moving.sum())
    print("Stationary differences:", stationary.sum())

    print("\nPACKETS PER 5 SECONDS")

    for sec in range(0, 80, 5):
        count = ((t >= sec) & (t < sec+5)).sum()
        print(f"{sec:02d}-{sec+5:02d}s: {count}")

    print("\nTOP 10 SENSITIVE INDICES")

    ranked = np.argsort(
        np.nan_to_num(ratio, nan=-1)
    )[::-1][:10]

    for idx in ranked:
        print(f"Index {idx:3d}: {ratio[idx]:.3f}x")

    print("Plot saved:", path)

r = np.stack(ratios)
common = np.all(np.stack(active_masks), axis=0)

df = pd.DataFrame({
    "index": np.arange(r.shape[1]),
    "session_1": r[0],
    "session_2": r[1],
    "session_3": r[2],
    "minimum_ratio": np.min(r, axis=0),
    "mean_ratio": np.mean(r, axis=0),
})

df = df[common].sort_values(
    "minimum_ratio", ascending=False
)

print("\n===== CONSISTENT SUBCARRIER RESPONSE =====")

print(df.head(20).to_string(
    index=False,
    float_format="%.3f"
))

for threshold in [1.0, 1.1, 1.2, 1.5, 2.0]:
    count = (df["minimum_ratio"] > threshold).sum()
    print(f"Above {threshold:.1f}x in ALL sessions: {count}")

df.to_csv(
    OUT / "subcarrier_consistency.csv",
    index=False
)

print("\n===== ANALYSIS COMPLETE =====")
