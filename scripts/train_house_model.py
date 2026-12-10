from pathlib import Path
from datetime import datetime
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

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

FILES = [
    Path("data/house_model/fast_calibration_120_20261208_233622.csv"),
    Path("data/house_model/alternating_test/alternating_20261208_235706.csv"),
]

frames = []

for path in FILES:
    if not path.exists():
        raise SystemExit(f"Missing training file: {path}")

    df = pd.read_csv(path)

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing features {missing}")

    if "condition" not in df.columns:
        raise SystemExit(f"{path}: missing condition column")

    df = df.copy()
    df["label"] = df["condition"].map({
        "stationary": "stationary",
        "moving": "movement",
    })

    df = df.dropna(subset=["label"] + FEATURES)
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

X = data[FEATURES]
y = data["label"]

if set(y.unique()) != {"stationary", "movement"}:
    raise SystemExit(f"Unexpected labels: {y.value_counts().to_dict()}")

if len(data) != 36:
    raise SystemExit(
        f"Expected 36 labelled windows, found {len(data)}. "
        "Check the input files before training."
    )

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        C=0.1,
        max_iter=2000,
        random_state=42
    )),
])

model.fit(X, y)

output = Path("Veyra_BLE/veyra_house_candidate.joblib")
output.parent.mkdir(parents=True, exist_ok=True)

bundle = {
    "model": model,
    "features": FEATURES,
    "window_size": 120,
    "step_size": 20,
    "model_type": "house_csi_logistic_regression",
    "training_rows": len(data),
    "class_counts": y.value_counts().to_dict(),
    "training_sources": [str(p) for p in FILES],
    "created": datetime.now().isoformat(),
}

joblib.dump(bundle, output)

print("\n===== VEYRA HOUSE MODEL TRAINED =====")
print("Training windows:", len(data))
print("\nClass counts:")
print(y.value_counts().to_string())
print("\nFeatures:", len(FEATURES))
print("Window size: 120 packets")
print("Refresh step: 20 packets")
print("Model:", output)
print("Saved size:", f"{output.stat().st_size:,}", "bytes")
print("\nPROVISIONAL CANDIDATE SAVED.")
print("This is not yet independently validated.")
