from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from scripts.live_csi_inference import parse_packet, extract_window_features

DATA = Path("data/nov19_anika/raw")
WINDOW_SIZE = 200
STEP_SIZE = 100

FEATURES = [
    "norm_std_mean", "norm_std_median", "norm_std_p90",
    "norm_std_max", "norm_iqr_mean", "diff_abs_mean",
    "diff_rms", "diff_p90", "subcarrier_corr_mean",
    "subcarrier_corr_std", "spatial_std_fluctuation",
]

GROUPS = {
    "all_11": FEATURES,
    "strongest_5": [
        "norm_std_mean", "norm_std_median",
        "subcarrier_corr_mean", "subcarrier_corr_std",
        "spatial_std_fluctuation",
    ],
    "temporal_3": [
        "diff_abs_mean", "diff_rms", "diff_p90",
    ],
    "non_temporal_8": [
        name for name in FEATURES
        if name not in {"diff_abs_mean", "diff_rms", "diff_p90"}
    ],
}

LABELS = {
    "additional_moving": "movement",
    "normal_movement": "movement",
    "trusted_entry": "movement",
    "additional_stationary": "no_movement",
    "normal_stationary": "no_movement",
    "normal_stationary_two": "no_movement",
}

X, y, rounds = [], [], []

for path in sorted(DATA.glob("*.log")):
    label = next(
        (v for prefix, v in LABELS.items()
         if path.stem.startswith(prefix)),
        None,
    )
    if label is None:
        continue

    round_id = int(path.stem.rsplit("_r", 1)[1])

    packets = [
        parse_packet(line.strip())
        for line in path.read_text(errors="ignore").splitlines()
    ]
    packets = [p for p in packets if p is not None]

    count = 0
    for start in range(0, len(packets) - WINDOW_SIZE + 1, STEP_SIZE):
        window = np.asarray(packets[start:start + WINDOW_SIZE])
        feat = extract_window_features(window)
        X.append([feat[name] for name in FEATURES])
        y.append(label)
        rounds.append(round_id)
        count += 1

    print(f"{path.name}: {count} windows")

X = np.asarray(X)
y = np.asarray(y)
rounds = np.asarray(rounds)

print("\nTotal windows:", len(y))
print("Classes:", dict(Counter(y)))
print("Feature matrix:", X.shape)

if len(set(rounds)) < 2 or len(set(y)) != 2:
    raise SystemExit("Not enough rounds or classes for validation.")

print("\n===== PHASE 2 FEATURE ABLATION =====")

for group_name, selected in GROUPS.items():
    indices = [FEATURES.index(name) for name in selected]
    all_true, all_pred = [], []

    print(f"\n--- {group_name} ({len(selected)} features) ---")

    for held_out in sorted(set(rounds)):
        train = rounds != held_out
        test = rounds == held_out

        if len(set(y[train])) != 2 or len(set(y[test])) != 2:
            print(f"Round {held_out}: skipped (missing class)")
            continue

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
        )

        model.fit(X[train][:, indices], y[train])
        pred = model.predict(X[test][:, indices])

        score = balanced_accuracy_score(y[test], pred)
        print(f"Held-out round {held_out}: {score:.1%}")

        all_true.extend(y[test])
        all_pred.extend(pred)

    if all_true:
        print("Combined balanced accuracy:",
              f"{balanced_accuracy_score(all_true, all_pred):.1%}")
        print("Confusion matrix (rows=true, columns=predicted):")
        print(confusion_matrix(
            all_true, all_pred,
            labels=["no_movement", "movement"],
        ))

print("\nNo model files were saved or changed.")
