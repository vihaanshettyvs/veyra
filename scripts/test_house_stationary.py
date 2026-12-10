from pathlib import Path
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd

from scripts.live_csi_inference import parse_packet, extract_window_features

MODEL_PATH = "Veyra_BLE/veyra_house_candidate.joblib"
WINDOW = 120

FILES = [
    *sorted(Path("data/house_model/empty").glob("*.csv")),
    *sorted(Path("data/house_model/stationary").glob("*.csv")),
]

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["features"]

if bundle["window_size"] != WINDOW:
    raise SystemExit("Window-size mismatch!")

results = []

print("\n===== STATIONARY HOUSE CHALLENGE TEST =====")

for path in FILES:
    packets = []

    with path.open("r", errors="ignore") as f:
        for line in f:
            amp = parse_packet(line.strip())
            if amp is not None:
                packets.append(amp)

    windows = [
        packets[i:i + WINDOW]
        for i in range(0, len(packets) - WINDOW + 1, WINDOW)
    ]

    predictions = []

    for index, window in enumerate(windows, 1):
        row = extract_window_features(np.vstack(window))
        sample = pd.DataFrame(
            [[row[name] for name in features]],
            columns=features
        )

        probabilities = model.predict_proba(sample)[0]
        classes = [str(c) for c in model.classes_]
        movement_probability = float(
            probabilities[classes.index("movement")]
        )
        prediction = str(model.predict(sample)[0])

        predictions.append(movement_probability)
        results.append((path.name, index, prediction, movement_probability))

        print(
            f"{path.name} W{index:02d} | "
            f"Prediction={prediction:10s} | "
            f"P(movement)={movement_probability:.3f}"
        )

    if predictions:
        print(
            f"  FILE SUMMARY: {sum(p >= 0.5 for p in predictions)}"
            f"/{len(predictions)} predicted movement | "
            f"mean P(movement)={np.mean(predictions):.3f}\n"
        )

print("===== OVERALL RESULT =====")
print("Stationary windows tested:", len(results))
print(
    "Predicted movement:",
    sum(pred == "movement" for _, _, pred, _ in results)
)
print(
    "Predicted stationary:",
    sum(pred == "stationary" for _, _, pred, _ in results)
)
