import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scripts.live_csi_inference import parse_packet

ROOT = Path(
    "data/house_model/link_diagnostics/"
    "20261209T175646387844Z"
)

meta = json.loads(
    (ROOT / "session.json").read_text()
)

start = datetime.fromisoformat(
    meta["cues"][0]["utc"]
)

cues = [
    (
        (datetime.fromisoformat(c["utc"]) - start)
        .total_seconds(),
        c["cue"]
    )
    for c in meta["cues"]
]

times, packets = [], []

with (ROOT / "raw.csv").open() as f:
    for line in f:
        try:
            stamp = datetime.fromisoformat(
                line.split(",", 1)[0]
            )

            amp = parse_packet(line.strip())

            if amp is None:
                continue

            times.append(
                (stamp - start).total_seconds()
            )
            packets.append(amp)

        except (ValueError, IndexError):
            continue

t = np.asarray(times)
a = np.stack(packets)

active = a.mean(axis=0) > 0.05
a = a[:, active]

delta = np.sqrt(
    np.mean(np.diff(a, axis=0)**2, axis=1)
)

td = t[1:]
gaps = np.diff(t)
delta[(gaps >= 1) | (gaps <= 0)] = np.nan

baseline = a[
    (t >= 2) & (t <= 8)
].mean(axis=0)

distance = np.sqrt(
    np.mean((a - baseline)**2, axis=1)
)

smooth = pd.Series(delta).rolling(
    5, min_periods=3
).median()

print("===== HAND LINK ANALYSIS =====")
print("Valid packets:", len(t))
print("Active amplitude indices:", active.sum())
print("Maximum packet gap:", gaps.max())

print("\n===== PHASE STATISTICS =====")

end = (
    datetime.fromisoformat(meta["end"]) - start
).total_seconds()

for i, (begin, cue) in enumerate(cues):

    finish = (
        cues[i+1][0]
        if i+1 < len(cues)
        else end
    )

    mask = (
        (t >= begin + 1)
        & (t <= finish - 1)
    )

    dm = (
        (t[:-1] >= begin + 1)
        & (td <= finish - 1)
        & np.isfinite(delta)
    )

    print(
        f"{begin:5.1f}-{finish:5.1f}s "
        f"{cue:35s} "
        f"packets={mask.sum():3d} "
        f"change={np.mean(delta[dm]):.5f} "
        f"baseline_distance="
        f"{np.mean(distance[mask]):.5f}"
    )

print("\n===== INDIVIDUAL TRANSITIONS =====")

for when, cue in cues[1:]:

    before = delta[
        (td >= when - 3)
        & (td < when - 0.5)
        & np.isfinite(delta)
    ]

    event = delta[
        (td >= when - 0.5)
        & (td <= when + 2)
        & np.isfinite(delta)
    ]

    if not len(before) or not len(event):
        continue

    base = np.median(before)
    peak = np.max(event)

    print(
        f"{when:5.1f}s {cue:35s} "
        f"before={base:.5f} "
        f"peak={peak:.5f} "
        f"ratio={peak/(base+1e-8):.2f}x"
    )

print("\n===== HAND-IN VS LOCAL BASELINE =====")

for cycle in range(3):

    entry = cues[1 + cycle*2][0]
    exit_ = cues[2 + cycle*2][0]

    before = a[
        (t >= entry-5) & (t <= entry-1)
    ]

    inside = a[
        (t >= entry+1) & (t <= exit_-1)
    ]

    after = a[
        (t >= exit_+1) & (t <= exit_+5)
    ]

    if min(len(before), len(inside), len(after)) == 0:
        continue

    b = before.mean(axis=0)
    h = inside.mean(axis=0)
    c = after.mean(axis=0)

    def rms(x):
        return np.sqrt(np.mean(x**2))

    print(
        f"Cycle {cycle+1}: "
        f"hand_in_shift={rms(h-b):.5f} "
        f"clear_to_clear_shift={rms(c-b):.5f}"
    )

fig, axes = plt.subplots(
    3, 1, figsize=(14, 10),
    constrained_layout=True
)

im = axes[0].pcolormesh(
    t,
    np.flatnonzero(active),
    a.T,
    shading="auto",
    cmap="viridis",
)

fig.colorbar(im, ax=axes[0])
axes[0].set_title("Normalized CSI amplitude")
axes[0].set_ylabel("Amplitude index")

axes[1].plot(td, delta, alpha=.4)
axes[1].plot(td, smooth, linewidth=2)
axes[1].set_title("Packet-to-packet CSI variation")
axes[1].set_ylabel("RMS change")

axes[2].plot(t, distance)
axes[2].set_title("Distance from initial clear-link baseline")
axes[2].set_ylabel("RMS distance")

for ax in axes:
    for cycle in range(3):
        entry = cues[1 + cycle*2][0]
        exit_ = cues[2 + cycle*2][0]

        ax.axvspan(
            entry, exit_,
            color="orange",
            alpha=.15
        )

        ax.axvline(
            entry, color="green",
            linestyle="--"
        )

        ax.axvline(
            exit_, color="red",
            linestyle="--"
        )

    ax.set_xlim(0, 55)
    ax.set_xlabel("Elapsed seconds")

path = ROOT / "hand_link_analysis.png"

fig.savefig(path, dpi=150)
plt.close(fig)

print("\nPlot saved:", path)
print("===== ANALYSIS COMPLETE =====")
