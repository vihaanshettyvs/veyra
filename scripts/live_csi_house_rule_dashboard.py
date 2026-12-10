import argparse
import json
import urllib.request
import serial
import numpy as np

from collections import deque
from scripts.live_csi_inference import parse_packet, extract_window_features

parser = argparse.ArgumentParser()
parser.add_argument("--port", default="/dev/cu.SLAB_USBtoUART")
parser.add_argument("--baud", type=int, default=115200)
parser.add_argument("--url", default="http://127.0.0.1:5000/api/csi")
args = parser.parse_args()

WINDOW = 200
STEP = 20

STD_THRESHOLD = 0.065
DIFF_THRESHOLD = 0.095

packets = deque(maxlen=WINDOW)
valid = 0
since_prediction = 0

def send_state(state):
    payload = json.dumps({
        "state": state,
        "level": 75 if state == "movement" else 10
    }).encode()

    req = urllib.request.Request(
        args.url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=3) as response:
        response.read()

print("VEYRA HOUSE-CALIBRATED LIVE DETECTOR")
print("Window:", WINDOW, "| Refresh:", STEP)
print("Movement thresholds:")
print("norm_std_mean >=", STD_THRESHOLD)
print("diff_rms >=", DIFF_THRESHOLD)
print("Dashboard:", args.url)
print("\nWaiting for CSI...\n")

try:
    with serial.Serial(args.port, args.baud, timeout=1) as ser:
        while True:
            raw = ser.readline()
            if not raw:
                continue

            amp = parse_packet(raw.decode("utf-8", errors="ignore").strip())
            if amp is None:
                continue

            packets.append(amp)
            valid += 1
            since_prediction += 1

            if len(packets) < WINDOW or since_prediction < STEP:
                continue

            since_prediction = 0
            f = extract_window_features(np.vstack(packets))

            moving = (
                f["norm_std_mean"] >= STD_THRESHOLD
                and f["diff_rms"] >= DIFF_THRESHOLD
            )

            state = "movement" if moving else "uncertain"

            try:
                send_state(state)
                print(
                    f"Packets {valid} | "
                    f"STD={f['norm_std_mean']:.5f} | "
                    f"DIFF={f['diff_rms']:.5f} | "
                    f"Dashboard={state} | POST OK"
                )
            except Exception as exc:
                print("POST FAILED:", exc)

except KeyboardInterrupt:
    print("\nStopped. Valid packets:", valid)
except serial.SerialException as exc:
    print("SERIAL ERROR:", exc)
