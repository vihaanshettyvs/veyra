import csv
import json
import time
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime
from collections import deque
from statistics import median

import serial
import numpy as np

from scripts.live_csi_inference import (
    parse_packet,
    extract_window_features,
)

# Hardware and dashboard
PORT = "/dev/cu.SLAB_USBtoUART"
BAUD = 115200
DASHBOARD_URL = "http://127.0.0.1:5000/api/csi"

# Detection settings
WINDOW = 120
STEP = 20
BASELINE_WINDOWS = 8

BASELINE_MULTIPLIER = 1.20
POSITIVE_REQUIRED = 2
NEGATIVE_REQUIRED = 3

FEATURES = [
    "norm_std_mean",
    "diff_rms",
    "spatial_std_fluctuation",
]

output_dir = Path("data/house_model/adaptive_test")
output_dir.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
baseline_file = output_dir / f"baseline_{timestamp}.json"
log_file = output_dir / f"live_{timestamp}.csv"


def post_dashboard(state):
    payload = {
        "state": state,
        "level": 75 if state == "movement" else 10,
    }

    request = urllib.request.Request(
        DASHBOARD_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.status
    except Exception as exc:
        print("DASHBOARD POST FAILED:", exc)
        return None


def read_window(ser):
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

    return extract_window_features(np.vstack(packets))


def main():
    print("\n======================================")
    print(" VEYRA ADAPTIVE CSI DETECTOR")
    print("======================================")
    print("Window:", WINDOW)
    print("Update step:", STEP)
    print("Baseline windows:", BASELINE_WINDOWS)
    print("Dashboard:", DASHBOARD_URL)

    input(
        "\nKeep the robot completely stationary. "
        "Press ENTER when the house is ready for baseline calibration..."
    )

    baseline_values = {
        feature: [] for feature in FEATURES
    }

    positive_streak = 0
    negative_streak = 0
    state = "uncertain"

    try:
        with serial.Serial(PORT, BAUD, timeout=1) as ser:
            time.sleep(2)
            ser.reset_input_buffer()

            print("\nCOLLECTING STATIONARY BASELINE...")

            for i in range(BASELINE_WINDOWS):
                features = read_window(ser)

                for feature in FEATURES:
                    baseline_values[feature].append(
                        features[feature]
                    )

                print(
                    f"Baseline {i+1}/{BASELINE_WINDOWS} | "
                    f"STD={features['norm_std_mean']:.5f} | "
                    f"DIFF={features['diff_rms']:.5f} | "
                    f"Spatial={features['spatial_std_fluctuation']:.5f}"
                )

            baseline = {
                feature: median(values)
                for feature, values in baseline_values.items()
            }

            thresholds = {
                feature: baseline[feature] * BASELINE_MULTIPLIER
                for feature in FEATURES
            }

            calibration = {
                "created": timestamp,
                "baseline_medians": baseline,
                "thresholds": thresholds,
                "multiplier": BASELINE_MULTIPLIER,
                "window": WINDOW,
                "step": STEP,
            }

            with open(baseline_file, "w") as f:
                json.dump(calibration, f, indent=2)

            print("\nBASELINE COMPLETE")
            for feature in FEATURES:
                print(
                    f"{feature}: baseline={baseline[feature]:.5f} | "
                    f"threshold={thresholds[feature]:.5f}"
                )

            print("\nLIVE MONITORING STARTED")
            print("Move the robot naturally to test detection.")
            print("Press Ctrl+C to stop.")

            packets = deque(maxlen=WINDOW)
            new_packets = 0
            reading = 0

            with open(log_file, "w", newline="") as f:
                columns = [
                    "reading",
                    "state",
                    "norm_std_mean",
                    "diff_rms",
                    "spatial_std_fluctuation",
                    "positive_streak",
                    "negative_streak",
                ]

                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                f.flush()

                while True:
                    raw = ser.readline()

                    if not raw:
                        continue

                    amp = parse_packet(
                        raw.decode("utf-8", errors="ignore").strip()
                    )

                    if amp is None:
                        continue

                    packets.append(amp)
                    new_packets += 1

                    if len(packets) < WINDOW or new_packets < STEP:
                        continue

                    new_packets = 0
                    reading += 1

                    features = extract_window_features(
                        np.vstack(packets)
                    )

                    # Both primary features must exceed
                    # their calibrated thresholds.
                    positive = (
                        features["norm_std_mean"] >=
                        thresholds["norm_std_mean"]
                        and
                        features["diff_rms"] >=
                        thresholds["diff_rms"]
                    )

                    if positive:
                        positive_streak += 1
                        negative_streak = 0
                    else:
                        negative_streak += 1
                        positive_streak = 0

                    previous_state = state

                    if positive_streak >= POSITIVE_REQUIRED:
                        state = "movement"
                    elif negative_streak >= NEGATIVE_REQUIRED:
                        state = "uncertain"

                    status = post_dashboard(state)

                    print(
                        f"Reading {reading:04d} | "
                        f"STD={features['norm_std_mean']:.5f} | "
                        f"DIFF={features['diff_rms']:.5f} | "
                        f"Spatial={features['spatial_std_fluctuation']:.5f} | "
                        f"Positive={positive_streak} | "
                        f"Negative={negative_streak} | "
                        f"Dashboard={state} | "
                        f"POST={status}"
                    )

                    writer.writerow({
                        "reading": reading,
                        "state": state,
                        "norm_std_mean": features["norm_std_mean"],
                        "diff_rms": features["diff_rms"],
                        "spatial_std_fluctuation":
                            features["spatial_std_fluctuation"],
                        "positive_streak": positive_streak,
                        "negative_streak": negative_streak,
                    })
                    f.flush()

                    if state != previous_state:
                        print(f"\n*** STATE CHANGED: {previous_state} -> {state} ***\n")

    except KeyboardInterrupt:
        print("\nDetector stopped safely.")
        print("Live log:", log_file)
        print("Baseline:", baseline_file)

    except Exception as exc:
        print("\nERROR:", repr(exc))
        print("Any completed log data has been preserved.")
        print("Baseline:", baseline_file)


if __name__ == "__main__":
    main()
