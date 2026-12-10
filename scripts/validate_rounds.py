from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, balanced_accuracy_score
)

from scripts.live_csi_inference import parse_packet, extract_window_features

DATA = Path("data/nov19_anika/raw")

LABELS = {
    "additional_moving": "movement",
    "normal_movement": "movement",
    "trusted_entry": "movement",
    "additional_stationary": "no_movement",
    "normal_stationary": "no_movement",
    "normal_stationary_two": "no_movement",
}

X, y, rounds, sources = [], [], [], []

for path in sorted(DATA.glob("*.log")):
    stem = path.stem
    label = next(
        (v for prefix, v in LABELS.items() if stem.startswith(prefix)),
        None
    )
    if label is None:
        continue

    round_id = int(stem.rsplit("_r", 1)[1])
    window = deque(maxlen=25)

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            amp = parse_packet(line.strip())
            if amp is None:
                continue
            window.append(amp)

            if len(window) == 25 and (
                sum(1 for _ in [0]) == 1
            ):
                # Predict one window every 12 packets.
                packet_count = getattr(window, "_unused", None)

    # Re-read and extract windows with explicit packet counting.
    window.clear()
    count = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            amp = parse_packet(line.strip())
            if amp is None:
                continue
            count += 1
            window.append(amp)
            if len(window) == 25 and (count - 25) % 12 == 0:
                feat = extract_window_features(np.asarray(window))
                X.append([feat[k] for k in (
                    "norm_std_mean", "norm_std_median", "norm_std_p90",
                    "norm_std_max", "norm_iqr_mean", "diff_abs_mean",
                    "diff_rms", "diff_p90", "subcarrier_corr_mean",
                    "subcarrier_corr_std", "spatial_std_fluctuation"
                )])
                y.append(label)
                rounds.append(round_id)
                sources.append(path.name)

X = np.asarray(X)
y = np.asarray(y)
rounds = np.asarray(rounds)
sources = np.asarray(sources)

print(f"Total windows: {len(y)}")
print(f"Feature matrix: {X.shape}")

all_true, all_pred = [], []

for held_out in sorted(set(rounds)):
    train = rounds != held_out
    test = rounds == held_out

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X[train], y[train])
    pred = model.predict(X[test])

    all_true.extend(y[test])
    all_pred.extend(pred)

    print(f"\n===== HELD-OUT ROUND {held_out} =====")
    print("Windows:", int(test.sum()))
    print("Balanced accuracy:",
          f"{balanced_accuracy_score(y[test], pred):.1%}")
    print(classification_report(
        y[test], pred,
        labels=["no_movement", "movement"],
        zero_division=0
    ))

print("\n===== COMBINED ROUND-BASED VALIDATION =====")
print("Confusion matrix (rows=true, columns=predicted):")
print(confusion_matrix(
    all_true, all_pred,
    labels=["no_movement", "movement"]
))
print(classification_report(
    all_true, all_pred,
    labels=["no_movement", "movement"],
    zero_division=0
))
print("Balanced accuracy:",
      f"{balanced_accuracy_score(all_true, all_pred):.1%}")
print("\nNo model files were saved or changed.")
