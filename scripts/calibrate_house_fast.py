import csv
import time
from pathlib import Path
from datetime import datetime

import serial
import numpy as np

from scripts.live_csi_inference import parse_packet, extract_window_features

PORT = "/dev/cu.SLAB_USBtoUART"
BAUD = 115200
WINDOW = 120
SAMPLES = 10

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

output_dir = Path("data/house_model")
output_dir.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output = output_dir / f"fast_calibration_120_{timestamp}.csv"

rows = []

def collect_phase(ser, label):
    print(f"\nPrepare robot: {label.upper()}")
    input(f"When ready, press ENTER to capture {SAMPLES} windows...")

    ser.reset_input_buffer()

    for sample in range(1, SAMPLES + 1):
        packets = []

        while len(packets) < WINDOW:
            raw = ser.readline()

            if not raw:
                continue

            amp = parse_packet(
                raw.decode("utf-8", errors="ignore").strip()
            )

            if amp is not None:
                packets.append(amp)

        features = extract_window_features(np.vstack(packets))

        row = {
            "condition": label,
            "sample": sample,
            "packet_count": len(packets),
        }

        row.update(features)
        rows.append(row)

        print(
            f"{label.upper()} {sample}/{SAMPLES} | "
            f"STD={features['norm_std_mean']:.5f} | "
            f"DIFF={features['diff_rms']:.5f}"
        )

    print(f"Completed {label}: {SAMPLES} windows")


try:
    print("VEYRA 120-PACKET HOUSE CALIBRATION")
    print("Keep ESP32 positions unchanged.")
    print("Each sample uses 120 fresh, non-overlapping packets.")

    with serial.Serial(PORT, BAUD, timeout=1) as ser:
        time.sleep(2)

        collect_phase(ser, "stationary")

        print("\nNow prepare the robot for continuous movement.")
        input("Press ENTER when ready for the moving phase...")

        collect_phase(ser, "moving")

    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["condition", "sample", "packet_count"] + FEATURES
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nCALIBRATION COMPLETE")
    print("Total windows:", len(rows))
    print("Saved:", output)

except KeyboardInterrupt:
    print("\nCalibration interrupted. No complete CSV saved.")

except Exception as exc:
    print("ERROR:", exc)
