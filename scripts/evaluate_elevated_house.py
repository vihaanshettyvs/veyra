import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import confusion_matrix
from sklearn.base import clone

from scripts.live_csi_inference import (
    parse_packet,
    extract_window_features,
)

ROOT = Path("data/house_model/controlled/development")

SESSIONS = [
    "20261209T190208331060Z",
    "20261209T191444474610Z",
    "20261209T191833575493Z",
]

WINDOWS = [20, 30, 40, 60, 90, 120]

FEATURES = [
    "norm_std_mean",
    "norm_std_median",
    "norm_std_p90",
    "norm_std_max",
    "norm_iqr_mean",
    "diff_abs_mean",
    "diff_rms",
    "diff_p90",
    "subcarrier_corr_mean",
    "subcarrier_corr_std",
    "spatial_std_fluctuation",
]

MODELS = {
    "logistic_01": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=2000,
        ),
    ),
    "logistic_1": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1,
            class_weight="balanced",
            max_iter=2000,
        ),
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
    ),
    "decision_tree": DecisionTreeClassifier(
        max_depth=2,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
    ),
}

def dt(value):
    return datetime.fromisoformat(value)

segments = []

print("===== LOADING ELEVATED SESSIONS =====")

for sid in SESSIONS:
    folder = ROOT / sid
    meta = json.loads(
        (folder / "session.json").read_text()
    )

    assert meta["completed"], sid

    start, move, stop = [
        dt(c["utc"]) for c in meta["cues"]
    ]
    end = dt(meta["end"])

    bounds = [
        (start, move, "stationary"),
        (move, stop, "movement"),
        (stop, end, "stationary"),
    ]

    phase_packets = [[], [], []]

    with (folder / "raw.csv").open() as f:
        for line in f:
            try:
                timestamp = dt(line.split(",", 1)[0])
                amp = parse_packet(line.strip())

                if amp is None:
                    continue

                for i, (a, b, label) in enumerate(bounds):
                    if (
                        (timestamp - a).total_seconds() >= 2
                        and
                        (b - timestamp).total_seconds() >= 2
                    ):
                        phase_packets[i].append(
                            (timestamp, amp)
                        )
                        break
            except (ValueError, IndexError):
                continue

    for i, packets in enumerate(phase_packets):
        label = bounds[i][2]
        segments.append((sid, label, packets))

        print(
            sid,
            "phase", i + 1,
            label,
            "packets:", len(packets)
        )

results = []

for size in WINDOWS:
    X, y, groups = [], [], []

    for sid, label, packets in segments:

        for i in range(0, len(packets)-size+1, size):
            chunk = packets[i:i+size]

            gaps = [
                (chunk[j][0]-chunk[j-1][0]).total_seconds()
                for j in range(1, len(chunk))
            ]

            if max(gaps, default=0) >= 1:
                continue

            try:
                row = extract_window_features(
                    np.stack([p[1] for p in chunk])
                )

                values = (
                    [row[f] for f in FEATURES]
                    if isinstance(row, dict)
                    else row
                )

                if not np.all(np.isfinite(values)):
                    continue

                X.append(values)
                y.append(label)
                groups.append(sid)

            except ValueError:
                continue

    X = pd.DataFrame(X, columns=FEATURES)
    y = np.asarray(y)
    groups = np.asarray(groups)

    print(f"\n===== WINDOW {size} =====")
    print(pd.crosstab(groups, y))

    if len(set(groups)) != 3:
        continue

    for name, estimator in MODELS.items():
        folds = []

        for train, test in LeaveOneGroupOut().split(
            X, y, groups
        ):
            if (
                len(set(y[train])) != 2
                or len(set(y[test])) != 2
            ):
                continue

            model = clone(estimator)
            model.fit(X.iloc[train], y[train])
            pred = model.predict(X.iloc[test])

            tn, fp, fn, tp = confusion_matrix(
                y[test],
                pred,
                labels=["stationary", "movement"],
            ).ravel()

            movement = tp / (tp + fn)
            stationary = tn / (tn + fp)
            ba = (movement + stationary) / 2

            folds.append((movement, stationary, ba))

        if len(folds) != 3:
            continue

        a = np.asarray(folds)

        results.append({
            "window": size,
            "model": name,
            "samples": len(y),
            "movement_recall": a[:, 0].mean(),
            "stationary_recall": a[:, 1].mean(),
            "balanced_accuracy": a[:, 2].mean(),
            "worst_fold_ba": a[:, 2].min(),
            "fold_1_ba": a[0, 2],
            "fold_2_ba": a[1, 2],
            "fold_3_ba": a[2, 2],
        })

print("\n===== FINAL RANKING =====")

if not results:
    raise SystemExit("No valid three-fold evaluations.")

df = pd.DataFrame(results).sort_values(
    ["balanced_accuracy", "worst_fold_ba"],
    ascending=False,
)

print(df.to_string(index=False, float_format="%.3f"))

out = Path("data/house_model/elevated_evaluation.csv")
df.to_csv(out, index=False)

print("\nSaved:", out)
print("Existing models unchanged.")
