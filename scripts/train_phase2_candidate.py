from pathlib import Path
from collections import Counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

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
    "subcarrier_corr_std", "spatial_std_fluctuation",
]

X, y = [], []
recording_counts = Counter()

for path in sorted(Path("data/nov19_anika/raw").glob("*.log")):
    label = next(
        (v for k, v in LABELS.items() if path.stem.startswith(k)), None
    )
    if label is None:
        print(f"Skipping: {path.name}")
        continue

    packets = [
        parse_packet(line.strip())
        for line in path.read_text(errors="ignore").splitlines()
    ]
    packets = [p for p in packets if p is not None]

    windows = 0
    for start in range(0, len(packets) - 200 + 1, 100):
        features = extract_window_features(np.asarray(packets[start:start+200]))
        X.append([features[name] for name in FEATURES])
        y.append(label)
        windows += 1

    recording_counts[label] += 1
    print(f"{path.name}: {len(packets)} packets, {windows} windows, {label}")

if not X or len(set(y)) != 2:
    raise SystemExit("Training aborted: insufficient data or missing class.")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=4,
    class_weight="balanced",
    random_state=42,
)
model.fit(np.asarray(X), np.asarray(y))

output = Path("Veyra_BLE/veyra_csi_phase2_candidate.joblib")
joblib.dump({
    "model": model,
    "features": FEATURES,
    "target": "movement_vs_no_movement",
    "classes": list(model.classes_),
    "window_size": 200,
    "step_size": 100,
    "training_recordings": sum(recording_counts.values()),
    "training_windows": len(X),
}, output)

print("\n===== PHASE 2 CANDIDATE =====")
print("Recordings:", sum(recording_counts.values()))
print("Windows:", len(X))
print("Class counts:", dict(Counter(y)))
print("Model:", output)
print("Original model untouched.")
