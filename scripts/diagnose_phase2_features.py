from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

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

rows = []

for path in sorted(Path("data/nov19_anika/raw").glob("*.log")):
    label = next(
        (v for k, v in LABELS.items() if path.stem.startswith(k)),
        None,
    )
    if label is None:
        continue

    packets = [
        parse_packet(line.strip())
        for line in path.read_text(errors="ignore").splitlines()
    ]
    packets = [p for p in packets if p is not None]

    count = 0
    for start in range(0, len(packets) - 200 + 1, 100):
        features = extract_window_features(np.asarray(packets[start:start + 200]))
        rows.append({
            "recording": path.stem,
            "label": label,
            **features,
        })
        count += 1

    print(f"{path.name}: {count} windows ({label})")

df = pd.DataFrame(rows)

if df.empty:
    raise SystemExit("No labelled windows found.")

output = Path("data/processed/phase2_feature_diagnostics.csv")
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print("\n===== FEATURE COMPARISON =====")
print("Windows:", len(df))
print("Classes:", dict(Counter(df["label"])))
print("\nClass means:")
print(df.groupby("label")[FEATURES].mean().T.round(5))

print("\nStandardised mean differences:")
for feature in FEATURES:
    movement = df.loc[df.label == "movement", feature]
    stationary = df.loc[df.label == "no_movement", feature]

    pooled_std = np.sqrt(
        (movement.var(ddof=1) + stationary.var(ddof=1)) / 2
    )
    difference = (
        movement.mean() - stationary.mean()
    ) / pooled_std if pooled_std > 0 else 0

    print(f"{feature:28s} {difference:+.3f}")

print("\nSaved:", output)
