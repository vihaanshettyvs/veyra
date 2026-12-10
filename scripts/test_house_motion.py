from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from scripts.live_csi_inference import (
    parse_packet,
    extract_window_features,
)

MODEL_PATH = "Veyra_BLE/veyra_house_candidate.joblib"
WINDOW = 120

FOLDERS = [
    Path("data/house_model/robot_motion"),
    Path("data/house_model/robot_exit"),
]

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["features"]

print("\n===== VEYRA MOVEMENT CHALLENGE =====")

for folder in FOLDERS:
    print(f"\n===== {folder.name.upper()} =====")

    for path in sorted(folder.glob("*.csv")):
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

        if not windows:
            print(f"{path.name}: {len(packets)} packets; insufficient for a window")
            continue

        movement_probs = []

        for index, window in enumerate(windows, 1):
            row = extract_window_features(np.vstack(window))
            sample = pd.DataFrame(
                [[row[name] for name in features]],
                columns=features
            )

            probs = model.predict_proba(sample)[0]
            classes = [str(c) for c in model.classes_]
            p_move = float(probs[classes.index("movement")])
            prediction = str(model.predict(sample)[0])

            movement_probs.append(p_move)

            print(
                f"{path.name} W{index:02d} | "
                f"{prediction:10s} | P(movement)={p_move:.3f}"
            )

        print(
            f"FILE SUMMARY: "
            f"{sum(p >= 0.5 for p in movement_probs)}/{len(movement_probs)} "
            f"movement predictions | "
            f"mean P(movement)={np.mean(movement_probs):.3f}"
        )

print("\n===== CHALLENGE COMPLETE =====")
