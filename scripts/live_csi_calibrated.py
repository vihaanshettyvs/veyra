import os
import ast
import csv
import json
import time
import serial
import numpy as np

from collections import deque
from urllib.request import Request, urlopen

PORT = "/dev/cu.SLAB_USBtoUART"
BAUD = 921600
URL = "http://127.0.0.1:5012/api/csi"

WINDOW = 3.0
UPDATE = 0.5
MIN_PACKETS = 75
MAX_GAP = 0.25

CALIBRATION_SECONDS = 20
MIN_CALIBRATION_WINDOWS = 20

MOVE_THRESHOLD = 0.45
STILL_THRESHOLD = 0.30

REQUIRED = {
    "movement": 2,
    "stationary": 6,
    "uncertain": 2
}


def post(state, score=None):
    payload = {"state": state}

    if score is not None:
        payload["score"] = float(score)

    try:
        req = Request(
            URL,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urlopen(req, timeout=0.5):
            pass

        return "OK"

    except OSError:
        return "OFFLINE"


def parse(line):
    try:
        row = next(csv.reader([line]))

        if len(row) != 25 or row[0] != "CSI_DATA":
            return None

        x = np.asarray(
            ast.literal_eval(row[24]),
            dtype=float
        )

        if len(x) != 384:
            return None

        return np.hypot(x[0::2], x[1::2])

    except (ValueError, IndexError,
            SyntaxError, StopIteration):
        return None


def features(a):

    r = a[:, 64:128]
    r = r[:, r.std(axis=0) > 1e-8]

    if r.shape[1] < 2:
        return None

    diff = np.diff(r, axis=0)

    f = np.array([
        np.abs(diff).mean(),
        np.sqrt(np.mean(diff**2)),
        r.std(axis=0).mean(),
        r.std(axis=1).std()
    ])

    if not np.isfinite(f).all():
        return None

    return f


def monitor(ser):

    window = deque()
    calibration = []
    baseline = None

    previous = None
    last_update = time.monotonic()
    start = last_update

    state = "uncertain"
    candidate = None
    streak = 0
    packets = 0

    while True:

        raw = ser.readline()
        now = time.monotonic()

        a = parse(
            raw.decode(errors="replace").strip()
        )

        if a is not None:

            if previous is not None:
                if now-previous > MAX_GAP:
                    window.clear()
                    state = "uncertain"
                    candidate = None
                    streak = 0

            previous = now
            packets += 1
            window.append((now, a))

        while window and now-window[0][0] > WINDOW:
            window.popleft()

        if now-last_update < UPDATE:
            continue

        last_update = now

        if (
            len(window) < MIN_PACKETS
            or window[-1][0]-window[0][0] < 2.85
            or previous is None
            or now-previous > MAX_GAP
        ):
            state = "uncertain"
            candidate = None
            streak = 0
            post(state)
            print("Insufficient CSI — uncertain")
            continue

        f = features(
            np.stack([p[1] for p in window])
        )

        if f is None:
            state = "uncertain"
            candidate = None
            streak = 0
            post(state)
            continue

        if baseline is None:

            if now-start >= 5:
                calibration.append(f)

            post("uncertain")

            print(
                f"Calibrating | "
                f"{now-start:.1f}s | "
                f"Windows={len(calibration)}"
            )

            if (
                now-start >= CALIBRATION_SECONDS
                and len(calibration)
                    >= MIN_CALIBRATION_WINDOWS
            ):
                baseline = np.median(
                    calibration, axis=0
                )

                if np.any(baseline <= 1e-8):
                    raise RuntimeError(
                        "Invalid calibration baseline"
                    )

                print("\n===== BASELINE READY =====")
                print(baseline.round(5))
                print("LIVE DETECTION STARTED\n")

            continue

        ratios = f / baseline

        score = float(
            np.median(
                np.abs(
                    np.log(
                        np.maximum(ratios, 1e-8)
                    )
                )
            )
        )

        if score >= MOVE_THRESHOLD:
            prediction = "movement"
        elif score < STILL_THRESHOLD:
            prediction = "stationary"
        else:
            prediction = "uncertain"

        if prediction == candidate:
            streak += 1
        else:
            candidate = prediction
            streak = 1

        if streak >= REQUIRED[prediction]:
            state = prediction

        # Dashboard display score, not probability.
        display_score = min(score / 0.90, 1.0)

        status = post(state, display_score)

        print(
            f"Packets={packets:6d} | "
            f"Window={len(window):3d} | "
            f"Deviation={score:.4f} | "
            f"Candidate={candidate:10s} | "
            f"State={state:10s} | "
            f"POST={status}",
            flush=True
        )


try:
    with serial.Serial(
        PORT, BAUD,
        timeout=0.1,
        exclusive=True
    ) as ser:

        time.sleep(2)

        print("===== VEYRA CALIBRATED CSI =====")
        print("Switch robot OFF.")
        print("Remain stationary during calibration.")

        if os.getenv("VEYRA_AUTO_CALIBRATE") != "1":
            input("Press Return when ready: ")

        for n in [3, 2, 1]:
            print(n, flush=True)
            time.sleep(1)

        ser.reset_input_buffer()
        monitor(ser)

except KeyboardInterrupt:
    print("\nDetector stopped.")

finally:
    post("disconnected")
