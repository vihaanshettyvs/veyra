import csv
import time
import serial
import numpy as np

from pathlib import Path
from datetime import datetime
from scripts.live_csi_inference import parse_packet, extract_window_features

PORT = "/dev/cu.SLAB_USBtoUART"
BAUD = 115200

WINDOW = 120
DURATION = 60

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

SESSIONS = [
    ("stationary", 1),
    ("moving", 1),
    ("stationary", 2),
    ("moving", 2),
]

output_dir = Path("data/house_model/alternating_test")
output_dir.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output = output_dir / f"alternating_{timestamp}.csv"

columns = [
    "condition", "session", "window",
    "elapsed_seconds", "packet_count"
] + FEATURES

total_windows = 0

print("\nVEYRA ALTERNATING CSI EXPERIMENT")
print("4 sessions | 60 seconds each | 120 packets per window")
print("Keep ESP32 positions and channel unchanged.")
print("Output:", output)

try:
    with serial.Serial(PORT, BAUD, timeout=1) as ser:
        time.sleep(2)

        with open(output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            f.flush()

            for condition, session in SESSIONS:
                print("\n" + "=" * 45)
                print(f"SESSION: {condition.upper()} #{session}")
                print("=" * 45)

                if condition == "stationary":
                    print("Keep the robot completely still.")
                else:
                    print("Move the robot continuously and naturally.")

                input("Press ENTER when ready to start the 60-second capture...")

                ser.reset_input_buffer()

                packets = []
                window_number = 0
                start = time.monotonic()
                deadline = start + DURATION

                while time.monotonic() < deadline:
                    raw = ser.readline()

                    if not raw:
                        continue

                    amp = parse_packet(
                        raw.decode("utf-8", errors="ignore").strip()
                    )

                    if amp is None:
                        continue

                    packets.append(amp)

                    if len(packets) == WINDOW:
                        window_number += 1

                        features = extract_window_features(
                            np.vstack(packets)
                        )

                        elapsed = time.monotonic() - start

                        row = {
                            "condition": condition,
                            "session": session,
                            "window": window_number,
                            "elapsed_seconds": round(elapsed, 2),
                            "packet_count": len(packets),
                        }
                        row.update(features)

                        writer.writerow(row)
                        f.flush()

                        total_windows += 1

                        print(
                            f"{condition.upper()} #{session} | "
                            f"Window {window_number} | "
                            f"STD={features['norm_std_mean']:.5f} | "
                            f"DIFF={features['diff_rms']:.5f} | "
                            f"Spatial={features['spatial_std_fluctuation']:.5f}"
                        )

                        packets = []

                print(
                    f"Session complete: {window_number} full windows. "
                    f"{len(packets)} leftover packets discarded."
                )

    print("\nEXPERIMENT COMPLETE")
    print("Total full windows:", total_windows)
    print("Saved:", output)

except KeyboardInterrupt:
    print("\nExperiment interrupted.")
    print("Completed windows already saved:", total_windows)
    print("Partial dataset:", output)

except Exception as exc:
    print("ERROR:", repr(exc))
    print("Completed windows already saved:", total_windows)
    print("Partial dataset:", output)
