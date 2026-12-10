import argparse
import ast
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import serial

WINDOW_SIZE = 200
STEP_SIZE = 100

def parse_packet(line):
    try:
        row = next(csv.reader([line]))

        # Recordings have a timestamp prefix; live serial packets do not.
        if len(row) == 26 and row[1].strip() == "CSI_DATA":
            offset = 1
        elif len(row) == 25 and row[0].strip() == "CSI_DATA":
            offset = 0
        else:
            return None

        expected = int(row[offset + 22])
        values = np.asarray(
            ast.literal_eval(row[offset + 24]), dtype=np.float32
        )

        if len(values) != expected or len(values) != 384:
            return None

        # Match the training feature extractor exactly.
        values = values[4:]
        pairs = values.reshape(-1, 2)
        amp = np.sqrt(pairs[:, 0] ** 2 + pairs[:, 1] ** 2)
        mean_val = amp.mean()

        if not np.isfinite(mean_val) or mean_val <= 0:
            return None

        return amp / mean_val
    except (ValueError, SyntaxError, TypeError, IndexError, StopIteration):
        return None


def extract_window_features(win_amp):
    active_mask = win_amp.mean(axis=0) > 0.05
    w = win_amp[:, active_mask]

    if w.shape[1] < 2:
        raise ValueError("Not enough active subcarriers")

    pkt_diff = np.diff(w, axis=0)
    subcarrier_temp_std = w.std(axis=0)
    corr_matrix = np.corrcoef(w.T)
    upper_tri = np.nan_to_num(
        corr_matrix[np.triu_indices_from(corr_matrix, k=1)], nan=0.0
    )

    return {
        "norm_std_mean": float(subcarrier_temp_std.mean()),
        "norm_std_median": float(np.median(subcarrier_temp_std)),
        "norm_std_p90": float(np.percentile(subcarrier_temp_std, 90)),
        "norm_std_max": float(subcarrier_temp_std.max()),
        "norm_iqr_mean": float(np.mean(
            np.percentile(w, 75, axis=0) - np.percentile(w, 25, axis=0)
        )),
        "diff_abs_mean": float(np.abs(pkt_diff).mean()),
        "diff_rms": float(np.sqrt(np.mean(pkt_diff ** 2))),
        "diff_p90": float(np.percentile(np.abs(pkt_diff), 90)),
        "subcarrier_corr_mean": float(upper_tri.mean()),
        "subcarrier_corr_std": float(upper_tri.std()),
        "spatial_std_fluctuation": float(w.std(axis=1).std()),
    }


def send_prediction(url, state):
    payload = json.dumps({
        "state": state,
        "level": 55 if state == "motion" else 10
    }).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=3) as response:
        response.read()


def main():
    parser = argparse.ArgumentParser(
        description="VEYRA live ESP32 CSI motion inference"
    )
    parser.add_argument("--port", required=True, help="ESP32 receiver serial port")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument(
        "--model",
        default="Veyra_BLE/veyra_csi_phase2_candidate.joblib"
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:5000/api/csi"
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        sys.exit(f"Model file not found: {model_path}")

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_names = bundle["features"]

    expected_features = [
        "norm_std_mean", "norm_std_median", "norm_std_p90",
        "norm_std_max", "norm_iqr_mean", "diff_abs_mean",
        "diff_rms", "diff_p90", "subcarrier_corr_mean",
        "subcarrier_corr_std", "spatial_std_fluctuation",
    ]

    if list(feature_names) != expected_features:
        sys.exit("Model feature order does not match the live extractor.")

    if not {"movement", "no_movement"}.issubset(set(bundle["classes"])):
        sys.exit(f"Unexpected model classes: {bundle['classes']}")

    print(f"Model loaded: {model_path}")
    print(f"Serial port: {args.port} at {args.baud} baud")
    print(f"Dashboard endpoint: {args.url}")
    print("Waiting for valid CSI packets. Press Ctrl+C to stop.")

    packets = deque(maxlen=WINDOW_SIZE)
    valid_count = 0
    rejected_count = 0
    since_prediction = 0

    try:
        with serial.Serial(args.port, args.baud, timeout=1) as connection:
            while True:
                raw = connection.readline()
                if not raw:
                    continue

                line = raw.decode("utf-8", errors="ignore").strip()
                amplitude = parse_packet(line)

                if amplitude is None:
                    rejected_count += 1
                    continue

                packets.append(amplitude)
                valid_count += 1
                since_prediction += 1

                if len(packets) < WINDOW_SIZE or since_prediction < STEP_SIZE:
                    continue

                since_prediction = 0

                try:
                    features = extract_window_features(
                        np.vstack(packets)
                    )
                    sample = pd.DataFrame(
                        [[features[name] for name in feature_names]],
                        columns=feature_names,
                    )

                    prediction = str(model.predict(sample)[0])
                    probabilities = model.predict_proba(sample)[0]
                    class_index = list(model.classes_).index(prediction)
                    confidence = float(probabilities[class_index])

                    # Motion classification is NOT an occupancy verdict.
                    state = (
                        "movement" if prediction == "movement"
                        else "stationary"
                    )

                    print(
                        f"CSI #{valid_count}: {prediction} "
                        f"({confidence:.1%}) -> {state}"
                    )

                    try:
                        send_prediction(args.url, state)
                    except (urllib.error.URLError, TimeoutError, OSError) as exc:
                        print(f"Dashboard update failed: {exc}")

                except (ValueError, FloatingPointError) as exc:
                    print(f"Could not extract window features: {exc}")

    except serial.SerialException as exc:
        sys.exit(f"Serial connection failed: {exc}")
    except KeyboardInterrupt:
        print("\nStopped.")
        print(f"Valid packets: {valid_count}")
        print(f"Rejected packets: {rejected_count}")


if __name__ == "__main__":
    main()
