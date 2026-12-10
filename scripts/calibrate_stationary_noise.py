import csv
import json
import time
from pathlib import Path
from datetime import datetime
from statistics import median

import serial
import numpy as np

from scripts.live_csi_inference import parse_packet, extract_window_features

PORT = "/dev/cu.SLAB_USBtoUART"
BAUD = 115200
WINDOW = 120
TOTAL_WINDOWS = 30

FEATURES = [
    "norm_std_mean",
    "diff_rms",
    "spatial_std_fluctuation",
]

out_dir = Path("data/house_model/stationary_noise")
out_dir.mkdir(parents=True, exist_ok=True)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_path = out_dir / f"stationary_{stamp}.csv"
json_path = out_dir / f"summary_{stamp}.json"


def read_window(ser):
    packets = []
    while len(packets) < WINDOW:
        raw = ser.readline()
        if not raw:
            continue
        amp = parse_packet(raw.decode("utf-8", errors="ignore").strip())
        if amp is not None:
            packets.append(amp)

    return extract_window_features(np.vstack(packets))


def main():
    print("\nVEYRA — STATIONARY NOISE CALIBRATION")
    print("Windows:", TOTAL_WINDOWS)
    print("Packets per window:", WINDOW)
    input(
        "\nKeep the robot completely stationary. "
        "Keep the surroundings undisturbed. Press ENTER to begin..."
    )

    rows = []

    with serial.Serial(PORT, BAUD, timeout=1) as ser:
        time.sleep(2)
        ser.reset_input_buffer()

        for i in range(TOTAL_WINDOWS):
            features = read_window(ser)
            row = {"window": i + 1}

            for feature in FEATURES:
                row[feature] = features[feature]

            rows.append(row)

            print(
                f"{i+1:02d}/{TOTAL_WINDOWS} | "
                f"STD={features['norm_std_mean']:.5f} | "
                f"DIFF={features['diff_rms']:.5f} | "
                f"Spatial={features['spatial_std_fluctuation']:.5f}"
            )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["window"] + FEATURES)
        writer.writeheader()
        writer.writerows(rows)

    summary = {}

    for feature in FEATURES:
        values = [r[feature] for r in rows]
        med = median(values)
        mad = median([abs(x - med) for x in values])

        summary[feature] = {
            "median": med,
            "mad": mad,
            "p95": float(np.percentile(values, 95)),
            "maximum": max(values),
        }

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nCALIBRATION COMPLETE")
    print(json.dumps(summary, indent=2))
    print("\nSaved CSV:", csv_path)
    print("Saved summary:", json_path)


if __name__ == "__main__":
    main()
