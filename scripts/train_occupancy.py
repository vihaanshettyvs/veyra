import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/nov19_anika/parsed"
OUTPUT = ROOT / "models"
OUTPUT.mkdir(exist_ok=True)

WINDOW_SIZE = 25
STEP_SIZE = 12
EVENT_START_SECONDS = 15

FILES = {
    "normal_stationary_r1": ("normal_occupancy", 0),
    "normal_stationary_two_r1": ("normal_occupancy", 0),
    "normal_stationary_two_r2": ("normal_occupancy", 0),
    "normal_stationary_two_r3": ("normal_occupancy", 0),
    "normal_movement_r1": ("normal_occupancy", 0),
    "normal_movement_r2": ("normal_occupancy", 0),
    "normal_movement_r3": ("normal_occupancy", 0),
    "additional_moving_r1": ("additional_person_present", 15),
    "additional_moving_r2": ("additional_person_present", 15),
    "additional_moving_r3": ("additional_person_present", 15),
    "additional_stationary_r1": ("additional_person_present", 15),
    "additional_stationary_r2": ("additional_person_present", 15),
    "additional_stationary_r3": ("additional_person_present", 15),
    "trusted_entry_r1": ("normal_occupancy", 0),
    "trusted_entry_r2": ("normal_occupancy", 0),
    "trusted_entry_r3": ("normal_occupancy", 0),
}

def parse_amplitude(csi_string, first_word_invalid):
    values = np.asarray(ast.literal_eval(csi_string), dtype=np.float32)

    if first_word_invalid:
        values = values[4:]

    if len(values) % 2:
        raise ValueError(f"Odd CSI value count: {len(values)}")

    pairs = values.reshape(-1, 2)
    amplitude = np.sqrt(pairs[:, 0] ** 2 + pairs[:, 1] ** 2)

    mean_value = amplitude.mean()
    if mean_value > 0:
        amplitude = amplitude / mean_value

    return amplitude

def extract_features(window):
    active = window.mean(axis=0) > 0.05
    data = window[:, active]

    if data.shape[1] < 2:
        raise ValueError("Not enough active subcarriers")

    differences = np.diff(data, axis=0)
    std = data.std(axis=0)

    correlation = np.corrcoef(data.T)
    upper = correlation[np.triu_indices_from(correlation, k=1)]
    upper = np.nan_to_num(upper, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "norm_std_mean": float(std.mean()),
        "norm_std_median": float(np.median(std)),
        "norm_std_p90": float(np.percentile(std, 90)),
        "norm_std_max": float(std.max()),
        "norm_iqr_mean": float(np.mean(
            np.percentile(data, 75, axis=0) -
            np.percentile(data, 25, axis=0)
        )),
        "diff_abs_mean": float(np.abs(differences).mean()),
        "diff_rms": float(np.sqrt(np.mean(differences ** 2))),
        "diff_p90": float(np.percentile(np.abs(differences), 90)),
        "subcarrier_corr_mean": float(upper.mean()),
        "subcarrier_corr_std": float(upper.std()),
        "spatial_std_fluctuation": float(data.std(axis=1).std()),
    }

all_windows = []
recording_summary = []

for stem, (scenario_label, event_start) in FILES.items():
    path = DATA / f"{stem}_parsed.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing recording: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Empty recording: {path}")

    amplitudes = [
        parse_amplitude(value, bool(invalid))
        for value, invalid in zip(
            df["csi_values"], df["first_word_invalid"]
        )
    ]

    matrix = np.vstack(amplitudes)

    if len(set(map(len, amplitudes))) != 1:
        raise ValueError(f"Inconsistent CSI lengths in {stem}")

    timestamps = pd.to_datetime(df["timestamp"])
    elapsed = (timestamps - timestamps.iloc[0]).dt.total_seconds().to_numpy()

    before_count = 0
    after_count = 0

    for start in range(0, len(matrix) - WINDOW_SIZE + 1, STEP_SIZE):
        end = start + WINDOW_SIZE
        midpoint = float(np.mean(elapsed[start:end]))

        # Additional-person recordings change label only after entry.
        if scenario_label == "additional_person_present":
            label = (
                "additional_person_present"
                if midpoint >= event_start
                else "normal_occupancy"
            )
        else:
            label = "normal_occupancy"

        features = extract_features(matrix[start:end])
        features["filename"] = stem
        features["label"] = label
        features["window_start_seconds"] = float(elapsed[start])
        features["window_midpoint_seconds"] = midpoint

        all_windows.append(features)

        if label == "additional_person_present":
            after_count += 1
        else:
            before_count += 1

    recording_summary.append({
        "recording": stem,
        "packets": len(df),
        "windows": before_count + after_count,
        "normal_windows": before_count,
        "additional_windows": after_count,
    })

features_df = pd.DataFrame(all_windows)
feature_columns = [
    "norm_std_mean", "norm_std_median", "norm_std_p90",
    "norm_std_max", "norm_iqr_mean", "diff_abs_mean",
    "diff_rms", "diff_p90", "subcarrier_corr_mean",
    "subcarrier_corr_std", "spatial_std_fluctuation",
]

features_path = OUTPUT / "occupancy_features.csv"
features_df.to_csv(features_path, index=False)

print("\n===== RECORDING SUMMARY =====")
print(pd.DataFrame(recording_summary).to_string(index=False))

print("\n===== WINDOW LABEL COUNTS =====")
print(features_df["label"].value_counts().to_string())

X = features_df[feature_columns]
y = features_df["label"]
groups = features_df["filename"]

# Find a recording-level split containing both classes in train and test.
chosen_split = None
for seed in range(100):
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=seed
    )
    train_idx, test_idx = next(splitter.split(X, y, groups))

    if (
        y.iloc[train_idx].nunique() == 2
        and y.iloc[test_idx].nunique() == 2
    ):
        chosen_split = (train_idx, test_idx)
        break

if chosen_split is None:
    raise RuntimeError(
        "Could not create a recording-level split containing both classes."
    )

train_idx, test_idx = chosen_split

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    min_samples_leaf=2,
)

model.fit(X.iloc[train_idx], y.iloc[train_idx])
predictions = model.predict(X.iloc[test_idx])

print("\n===== HELD-OUT RECORDING EVALUATION =====")
print("Training recordings:", groups.iloc[train_idx].nunique())
print("Testing recordings:", groups.iloc[test_idx].nunique())
print("Test recordings:", sorted(groups.iloc[test_idx].unique()))
print("Accuracy:", round(accuracy_score(y.iloc[test_idx], predictions), 4))

print("\nClassification report:")
print(classification_report(
    y.iloc[test_idx],
    predictions,
    labels=["normal_occupancy", "additional_person_present"],
    zero_division=0,
))

print("Confusion matrix:")
print(confusion_matrix(
    y.iloc[test_idx],
    predictions,
    labels=["normal_occupancy", "additional_person_present"],
))

bundle = {
    "model": model,
    "features": feature_columns,
    "classes": list(model.classes_),
    "target": "occupancy_state",
    "window_size": WINDOW_SIZE,
    "step_size": STEP_SIZE,
    "event_start_seconds": EVENT_START_SECONDS,
    "training_recordings": sorted(groups.iloc[train_idx].unique()),
    "testing_recordings": sorted(groups.iloc[test_idx].unique()),
    "warning": (
        "Initial small-dataset prototype. Not validated for real-world "
        "intrusion detection."
    ),
}

model_path = OUTPUT / "veyra_occupancy_model.joblib"
joblib.dump(bundle, model_path)

print("\nSaved features:", features_path)
print("Saved model:", model_path)
print("\nThis is an initial prototype, not a deployment-ready detector.")
