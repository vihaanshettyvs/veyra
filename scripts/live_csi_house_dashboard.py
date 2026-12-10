"""Stream predictions from a miniature-house bundle to the local Flask server."""
import argparse
from collections import deque
import json
import os
import subprocess
import time
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
import serial
from scripts.live_csi_inference import parse_packet, extract_window_features


def post(url, state, score=None):
    payload = json.dumps({"state": state, "score": score}).encode()
    try:
        with urlopen(Request(url, payload, {"Content-Type": "application/json"}), timeout=1):
            pass
    except OSError as exc:
        print("Dashboard update failed:", exc, flush=True)


def monitor(ser, bundle, url):
    window = deque(maxlen=bundle["window_size"])
    since = valid = rejected = 0
    previous = None
    features, model = bundle["features"], bundle["model"]
    while True:
        raw = ser.readline()
        now = time.monotonic()
        if previous is not None and now - previous > 1:
            window.clear()
            since = 0
            previous = None
            post(url, "disconnected")
        amp = parse_packet(raw.decode(errors="replace").strip()) if raw else None
        if amp is None:
            rejected += bool(raw)
            continue
        if previous is None:
            post(url, "uncertain")
        previous = now
        window.append(amp)
        valid += 1
        since += 1
        if len(window) < window.maxlen or since < bundle["step_size"]:
            continue
        since = 0
        try:
            row = extract_window_features(np.stack(window))
            sample = pd.DataFrame([row], columns=features)
            score = float(model.predict_proba(sample)[0, list(model.classes_).index("movement")])
            if not np.isfinite(score):
                raise ValueError("nonfinite score")
            state = "movement" if score > .5 else "stationary" if score < .5 else "uncertain"
            post(url, state, score)
            print(f"{state} movement_score={score:.3f} valid={valid} rejected={rejected}", flush=True)
        except ValueError as exc:
            print("Unusable window:", exc, flush=True)
            post(url, "uncertain")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=os.getenv("VEYRA_SERIAL", "/dev/cu.SLAB_USBtoUART"))
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--model", default="Veyra_BLE/veyra_house_development.joblib")
    parser.add_argument("--url", default=f"http://127.0.0.1:{os.getenv('VEYRA_PORT','5000')}/api/csi")
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    if not bundle.get("model_type","").startswith("house_") or set(bundle["model"].classes_) != {"stationary","movement"}:
        raise SystemExit("A binary miniature-house CSI bundle is required")
    try:
        while True:
            if os.path.exists(args.port) and subprocess.run(["lsof", "-t", args.port], capture_output=True).stdout:
                raise SystemExit(f"Receiver already in use: {args.port}")
            try:
                with serial.Serial(args.port, args.baud, timeout=.25, exclusive=True) as ser:
                    ser.reset_input_buffer()
                    monitor(ser, bundle, args.url)
            except serial.SerialException as exc:
                print("Serial unavailable:", exc, flush=True)
                post(args.url, "disconnected")
                time.sleep(2)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
