from pathlib import Path
from datetime import datetime
from collections import Counter
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import confusion_matrix

from scripts.live_csi_inference import (
    parse_packet,
    extract_window_features,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path("data/house_model")

WINDOWS = [30, 40, 60, 90, 120]

def load_sessions():
    sessions = []

    for meta_path in sorted(
        ROOT.glob("controlled/development/*/session.json")
    ):
        meta = json.loads(meta_path.read_text())

        if not meta.get("completed"):
            continue

        raw_path = meta_path.parent / "raw.csv"

        if not raw_path.exists():
            continue

        condition = meta["condition"]
        cues = meta.get("cues", [])

        if condition == "stop_move_stop":
            origin = datetime.fromisoformat(cues[0]["utc"])
            move = next(
                c["elapsed"] for c in cues if c["cue"] == "MOVE"
            )
            stop = next(
                c["elapsed"] for c in cues if c["cue"] == "STOP"
            )

        elif condition in ("stationary", "continuous_movement"):
            origin = datetime.fromisoformat(meta["start"])

        else:
            continue

        packets = []

        for line in raw_path.open(errors="replace"):
            amp = parse_packet(line)

            if amp is None:
                continue

            try:
                timestamp = datetime.fromisoformat(
                    line.partition(",")[0]
                )

                if timestamp.tzinfo is None:
                    timestamp = timestamp.astimezone()

                elapsed = (timestamp - origin).total_seconds()

            except (ValueError, TypeError):
                continue

            if elapsed < 2:
                label = None

            elif condition == "stationary":
                label = "stationary"

            elif condition == "continuous_movement":
                label = "movement"

            elif elapsed < move - 2:
                label = "stationary"

            elif move + 2 <= elapsed < stop - 2:
                label = "movement"

            elif elapsed >= stop + 2:
                label = "stationary"

            else:
                label = None

            packets.append((elapsed, label, amp))

        group = meta_path.parent.name

        print(
            group,
            condition,
            "packets:", len(packets),
            "labels:", dict(Counter(p[1] for p in packets)),
            flush=True,
        )

        if packets:
            sessions.append((group, packets))

    return sessions


def build_dataset(sessions, window):
    rows = []

    for group, packets in sessions:
        step = window

        for start in range(0, len(packets)-window+1, step):
            chunk = packets[start:start+window]

            labels = {p[1] for p in chunk}

            if len(labels) != 1 or None in labels:
                continue

            times = np.array([p[0] for p in chunk])
            gaps = np.diff(times)

            if np.any(gaps >= 1) or np.any(gaps < 0):
                continue

            try:
                features = extract_window_features(
                    np.stack([p[2] for p in chunk])
                )
            except ValueError:
                continue

            if not np.isfinite(list(features.values())).all():
                continue

            rows.append({
                **features,
                "label": chunk[0][1],
                "group": group,
            })

    return pd.DataFrame(rows)


def main():
    print("===== LOADING CONTROLLED HOUSE SESSIONS =====")
    sessions = load_sessions()

    if len(sessions) < 3:
        raise SystemExit("Insufficient controlled sessions")

    results = []

    candidates = {
        "logistic_C01": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000),
        ),
        "logistic_C1": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1, max_iter=2000),
        ),
        "forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=4,
            min_samples_leaf=3,
            random_state=42,
            class_weight="balanced",
        ),
        "tree": DecisionTreeClassifier(
            max_depth=2,
            min_samples_leaf=3,
            random_state=42,
            class_weight="balanced",
        ),
    }

    for window in WINDOWS:
        data = build_dataset(sessions, window)

        if data.empty or data.group.nunique() < 3:
            continue

        features = [
            c for c in data.columns
            if c not in ("label", "group")
        ]

        X = data[features]
        y = data.label
        groups = data.group

        print(f"\n===== WINDOW {window} =====")
        print("Samples:", len(data))
        print(data.groupby(["group", "label"]).size())

        for name, estimator in candidates.items():
            matrix = np.zeros((2, 2), dtype=int)
            valid = True

            for train, test in LeaveOneGroupOut().split(
                X, y, groups
            ):
                if y.iloc[train].nunique() < 2:
                    valid = False
                    break

                model = clone(estimator)
                model.fit(X.iloc[train], y.iloc[train])

                pred = model.predict(X.iloc[test])

                matrix += confusion_matrix(
                    y.iloc[test],
                    pred,
                    labels=["stationary", "movement"],
                )

            if not valid:
                continue

            tn, fp, fn, tp = matrix.ravel()

            if tp+fn == 0 or tn+fp == 0:
                continue

            recall = tp / (tp+fn)
            specificity = tn / (tn+fp)
            balanced = (recall+specificity)/2

            results.append({
                "window": window,
                "model": name,
                "samples": len(data),
                "recall": recall,
                "specificity": specificity,
                "balanced": balanced,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            })

            print(
                name,
                f"recall={recall:.3f}",
                f"specificity={specificity:.3f}",
                f"balanced={balanced:.3f}",
                matrix.tolist(),
                flush=True,
            )

    if not results:
        raise SystemExit("No valid evaluation results")

    results = pd.DataFrame(results).sort_values(
        "balanced", ascending=False
    )

    print("\n===== ALL CANDIDATES RANKED =====")
    print(results.to_string(index=False))

    output = ROOT / "window_optimization_results.csv"
    results.to_csv(output, index=False)

    print("\nSaved:", output)
    print("No existing model modified.")


if __name__ == "__main__":
    main()
