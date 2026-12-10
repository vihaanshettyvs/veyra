from pathlib import Path
from collections import deque
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from scripts.live_csi_inference import parse_packet, extract_window_features

LABELS = {
    "additional_moving": "movement",
    "normal_movement": "movement",
    "trusted_entry": "movement",
    "additional_stationary": "no_movement",
    "normal_stationary": "no_movement",
    "normal_stationary_two": "no_movement",
}
FEATURES = [
    "norm_std_mean", "norm_std_median", "norm_std_p90",
    "norm_std_max", "norm_iqr_mean", "diff_abs_mean",
    "diff_rms", "diff_p90", "subcarrier_corr_mean",
    "subcarrier_corr_std", "spatial_std_fluctuation"
]

for size in (200,):
    X, y, rounds = [], [], []

    for path in sorted(Path("data/nov19_anika/raw").glob("*.log")):
        label = next(
            (v for k, v in LABELS.items() if path.stem.startswith(k)), None
        )
        if label is None:
            continue

        round_id = int(path.stem.rsplit("_r", 1)[1])
        packets = [
            parse_packet(line.strip())
            for line in path.read_text(errors="ignore").splitlines()
        ]
        packets = [p for p in packets if p is not None]

        step = max(12, size // 2)
        for start in range(0, len(packets) - size + 1, step):
            feat = extract_window_features(
                np.asarray(packets[start:start + size])
            )
            X.append([feat[k] for k in FEATURES])
            y.append(label)
            rounds.append(round_id)

    X, y, rounds = np.asarray(X), np.asarray(y), np.asarray(rounds)
    truth, predictions = [], []

    for held_out in sorted(set(rounds)):
        train, test = rounds != held_out, rounds == held_out
        model = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42
        )
        model.fit(X[train], y[train])
        predictions.extend(model.predict(X[test]))
        truth.extend(y[test])

    print(
        f"Window {size:3d} | samples {len(y):3d} | "
        f"balanced accuracy {balanced_accuracy_score(truth, predictions):.1%}"
    )

print("Comparison complete. Existing model untouched.")
