import ast
import csv
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime

ROOT = Path("data/house_model/stable40")

FILES = {
    "robot": ROOT / "development/20261209T202216453016Z/raw.csv",
    "human": ROOT / "human_control/20261209T202627815682Z/raw.csv"
}

WINDOW = 3.0
MIN_PACKETS = 90

def load(path):
    times, amplitudes = [], []

    with path.open() as f:
        for row in csv.reader(f):
            try:
                if len(row) != 26 or row[1] != "CSI_DATA":
                    continue

                t = datetime.fromisoformat(
                    row[0].replace("Z", "+00:00")
                ).timestamp()

                x = np.asarray(
                    ast.literal_eval(row[25]),
                    dtype=float
                )

                if len(x) != 384:
                    continue

                a = np.hypot(x[0::2], x[1::2])

                # Preserve original region boundaries.
                a[:2] = np.nan

                times.append(t)
                amplitudes.append(a)

            except (ValueError, IndexError, SyntaxError):
                continue

    t = np.asarray(times)
    return t-t[0], np.asarray(amplitudes)


def features(w):
    mask = (
        np.isfinite(w).all(axis=0)
        & (np.nanstd(w, axis=0) > 1e-8)
    )

    w = w[:, mask]

    if w.shape[1] < 2:
        return {}

    diff = np.diff(w, axis=0)

    c = np.corrcoef(w.T)
    c = c[np.triu_indices_from(c, k=1)]
    c = c[np.isfinite(c)]

    return {
        "temporal_std": w.std(axis=0).mean(),
        "diff_rms": np.sqrt(np.mean(diff**2)),
        "diff_abs": np.abs(diff).mean(),
        "corr_mean": c.mean() if len(c) else np.nan,
        "corr_std": c.std() if len(c) else np.nan,
        "spatial_std": w.std(axis=1).std(),
        "temporal_iqr": np.mean(
            np.percentile(w, 75, axis=0)
            - np.percentile(w, 25, axis=0)
        )
    }


rows = []

for session, path in FILES.items():

    t, a = load(path)

    print(
        f"{session}: {len(t)} packets, "
        f"{t[-1]:.2f}s"
    )

    global_norm = a / np.maximum(
        np.nanmean(a, axis=1, keepdims=True), 1e-8
    )

    regions = {
        "all": slice(0, 192),
        "region1": slice(0, 64),
        "region2": slice(64, 128),
        "region3": slice(128, 192),
        "region23": slice(64, 192)
    }

    for region, sl in regions.items():

        raw = a[:, sl]

        local_norm = raw / np.maximum(
            np.nanmean(raw, axis=1, keepdims=True),
            1e-8
        )

        log_amp = np.log1p(raw)
        log_centered = log_amp - np.nanmean(
            log_amp, axis=1, keepdims=True
        )

        representations = {
            "raw": raw,
            "global_norm": global_norm[:, sl],
            "local_norm": local_norm,
            "log_centered": log_centered
        }

        for representation, data in representations.items():

            for label, start, end in [
                ("stationary", 2, 18),
                ("movement", 22, 58),
                ("stationary", 62, 78)
            ]:

                for s in np.arange(
                    start, end-WINDOW+0.001, WINDOW
                ):

                    idx = (t >= s) & (t < s+WINDOW)

                    if idx.sum() < MIN_PACKETS:
                        continue

                    if np.max(np.diff(t[idx])) > 0.15:
                        continue

                    for name, value in features(
                        data[idx]
                    ).items():

                        rows.append({
                            "session": session,
                            "label": label,
                            "start": s,
                            "feature": (
                                region + "/" +
                                representation + "/" + name
                            ),
                            "value": value
                        })

df = pd.DataFrame(rows).dropna()

def evaluate(d, threshold, direction):

    still = d[d.label == "stationary"].value
    move = d[d.label == "movement"].value

    if direction == "higher":
        sr = (still < threshold).mean()
        mr = (move >= threshold).mean()
    else:
        sr = (still >= threshold).mean()
        mr = (move < threshold).mean()

    return (sr+mr)/2, sr, mr


results = []

for name, d in df.groupby("feature"):

    tests = []

    for train, test in [
        ("robot", "human"),
        ("human", "robot")
    ]:

        tr = d[d.session == train]
        te = d[d.session == test]

        if tr.label.nunique() != 2 or te.label.nunique() != 2:
            break

        values = np.sort(tr.value.unique())

        thresholds = (
            values[:-1] + values[1:]
        ) / 2

        if not len(thresholds):
            break

        candidates = []

        for threshold in thresholds:
            for direction in ["higher", "lower"]:
                ba, _, _ = evaluate(
                    tr, threshold, direction
                )
                candidates.append(
                    (ba, threshold, direction)
                )

        _, threshold, direction = max(
            candidates, key=lambda x: x[0]
        )

        ba, sr, mr = evaluate(
            te, threshold, direction
        )

        tests.append((ba, sr, mr, direction))

    if len(tests) != 2:
        continue

    results.append({
        "feature": name,
        "robot_to_human": tests[0][0],
        "human_to_robot": tests[1][0],
        "mean_BA": np.mean([x[0] for x in tests]),
        "worst_BA": min(x[0] for x in tests),
        "still_recall": np.mean([x[1] for x in tests]),
        "move_recall": np.mean([x[2] for x in tests]),
        "same_direction": tests[0][3] == tests[1][3]
    })

r = pd.DataFrame(results).sort_values(
    ["worst_BA", "mean_BA"],
    ascending=False
)

print("\n===== TOP 20 FEATURES =====")
print(r.head(20).round(4).to_string(index=False))

print("\n===== CONSISTENT DIRECTION FEATURES =====")
print(
    r[r.same_direction].head(15)
    .round(4).to_string(index=False)
)

print("\n===== ORIGINAL CORRELATION FEATURE =====")
print(
    r[r.feature == "all/global_norm/corr_std"]
    .round(4).to_string(index=False)
)

df.to_csv(ROOT / "representation_features.csv", index=False)
r.to_csv(ROOT / "representation_results.csv", index=False)

print("\nAnalysis saved.")
