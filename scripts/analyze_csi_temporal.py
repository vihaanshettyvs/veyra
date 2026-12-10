from pathlib import Path
import numpy as np
import pandas as pd

from scripts.live_csi_inference import parse_packet, extract_window_features

WINDOW = 120

FEATURES = [
    "norm_std_mean",
    "diff_rms",
    "spatial_std_fluctuation",
]

calibration_file = Path(
    "data/house_model/stationary_noise/stationary_20261209_002123.csv"
)

calibration = pd.read_csv(calibration_file)

# Measure normal changes between consecutive stationary windows.
stationary_deltas = calibration[FEATURES].diff().abs().dropna()

delta_thresholds = {
    feature: stationary_deltas[feature].quantile(0.95)
    for feature in FEATURES
}

print("\n===== STATIONARY TEMPORAL-CHANGE THRESHOLDS =====")
for feature, threshold in delta_thresholds.items():
    print(f"{feature}: {threshold:.5f}")

def extract_recording(path, condition):
    packets = []

    with open(path) as file:
        for line in file:
            amp = parse_packet(line.strip())
            if amp is not None:
                packets.append(amp)

    rows = []

    for start in range(0, len(packets) - WINDOW + 1, WINDOW):
        features = extract_window_features(
            np.vstack(packets[start:start + WINDOW])
        )
        features["window"] = len(rows) + 1
        features["recording"] = path.name
        features["condition"] = condition
        rows.append(features)

    return rows

all_rows = []

# New stationary calibration recordings.
for i, row in calibration.iterrows():
    item = row.to_dict()
    item["window"] = i + 1
    item["recording"] = "new_stationary_calibration"
    item["condition"] = "stationary"
    all_rows.append(item)

# Existing raw recordings.
folders = {
    "empty": "empty",
    "stationary": "stationary",
    "movement": "robot_motion",
}

for condition, folder_name in folders.items():
    folder = Path("data/house_model") / folder_name

    for path in sorted(folder.glob("*.csv")):
        if condition == "movement" and not path.stem.startswith(
            ("movement_", "entry_")
        ):
            continue

        all_rows.extend(extract_recording(path, condition))

df = pd.DataFrame(all_rows)

# Calculate temporal changes separately within each recording.
delta_rows = []

for recording, group in df.groupby("recording", sort=False):
    group = group.sort_values("window").copy()

    for feature in FEATURES:
        group[f"delta_{feature}"] = group[feature].diff().abs()

    group["features_over_threshold"] = sum(
        group[f"delta_{feature}"] > delta_thresholds[feature]
        for feature in FEATURES
    )

    delta_rows.append(group)

result = pd.concat(delta_rows, ignore_index=True)

output = Path("data/house_model/temporal_analysis")
output.mkdir(parents=True, exist_ok=True)

result.to_csv(output / "temporal_comparison.csv", index=False)

print("\n===== TEMPORAL CHANGE BY CONDITION =====")

for condition in ["empty", "stationary", "movement"]:
    subset = result[result["condition"] == condition].copy()

    # Exclude first window of each recording (no previous window).
    subset = subset.dropna(subset=["delta_norm_std_mean"])

    if subset.empty:
        continue

    triggered = subset["features_over_threshold"] >= 2

    print(f"\n{condition.upper()}")
    print("Transitions:", len(subset))
    print("2+ features with unusually large change:",
          int(triggered.sum()), "/", len(subset))

    for feature in FEATURES:
        col = f"delta_{feature}"
        print(
            f"{col}: "
            f"median={subset[col].median():.5f}, "
            f"p95={subset[col].quantile(0.95):.5f}"
        )

    print("\nBy recording:")
    for name, group in subset.groupby("recording"):
        count = int((group["features_over_threshold"] >= 2).sum())
        print(
            f"{name:28s} "
            f"{count}/{len(group)} transitions"
        )

print("\nSaved:", output / "temporal_comparison.csv")
