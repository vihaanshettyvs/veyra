import argparse
import json
import time
import serial
import numpy as np

from collections import deque
from urllib.request import Request, urlopen

from scripts.live_csi_inference import (
    parse_packet,
    extract_window_features
)

WINDOW_SECONDS = 3.0
UPDATE_SECONDS = 0.5

MOVE_THRESHOLD = 0.650
STILL_THRESHOLD = 0.660

MOVE_REQUIRED = 5
STILL_REQUIRED = 2
UNCERTAIN_REQUIRED = 2
MIN_PACKETS = 90
MAX_GAP = 0.15


def post(url, state, score=None):
    payload = {"state": state}

    if score is not None:
        payload["score"] = float(score)

    try:
        req = Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urlopen(req, timeout=0.5):
            pass

        return True

    except OSError:
        return False


def monitor(ser, url):

    window = deque()

    state = "uncertain"
    candidate = None
    streak = 0

    valid = rejected = 0
    previous = None
    last_update = time.monotonic()

    print("Waiting for first 3-second window...")
    post(url, "uncertain")

    while True:

        raw = ser.readline()
        now = time.monotonic()

        amp = (
            parse_packet(raw.decode(errors="replace").strip())
            if raw else None
        )

        if previous is not None and now-previous > MAX_GAP:

            window.clear()
            candidate = None
            streak = 0
            state = "uncertain"

            if now-last_update >= UPDATE_SECONDS:
                post(url, state)
                last_update = now

        if amp is None:
            rejected += bool(raw)
            continue

        previous = now
        valid += 1

        window.append((now, amp))

        while window and now-window[0][0] > WINDOW_SECONDS:
            window.popleft()

        if now-last_update < UPDATE_SECONDS:
            continue

        last_update = now

        if (
            len(window) < MIN_PACKETS
            or now-window[0][0] < 2.85
        ):
            post(url, "uncertain")
            continue

        a = np.stack([p[1] for p in window])

        try:
            f = extract_window_features(a)
            corr = float(f["subcarrier_corr_std"])

            if not np.isfinite(corr):
                raise ValueError("Invalid feature")

        except ValueError:
            state = "uncertain"
            candidate = None
            streak = 0
            post(url, state)
            continue

        if corr < MOVE_THRESHOLD:
            prediction = "movement"

        elif corr > STILL_THRESHOLD:
            prediction = "stationary"

        else:
            prediction = "uncertain"

        if prediction == candidate:
            streak += 1

        else:
            candidate = prediction
            streak = 1

        required = {
            "movement": MOVE_REQUIRED,
            "stationary": STILL_REQUIRED,
            "uncertain": UNCERTAIN_REQUIRED
        }[prediction]

        if streak >= required:
            state = candidate

        # Heuristic movement score, not probability.
        score = float(np.clip(
            0.5 + (0.6554-corr)/0.12,
            0, 1
        ))

        ok = post(url, state, score)

        print(
            f"Packets={valid:6d} | "
            f"Window={len(window):3d} | "
            f"CORR_STD={corr:.5f} | "
            f"Candidate={prediction:10s} | "
            f"State={state:10s} | "
            f"Score={score:.3f} | "
            f"POST={'OK' if ok else 'OFFLINE'}",
            flush=True
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--port",
        default="/dev/cu.SLAB_USBtoUART"
    )

    parser.add_argument(
        "--baud",
        type=int,
        default=921600
    )

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:5012/api/csi"
    )

    args = parser.parse_args()

    print("===== VEYRA STABLE40 LIVE DETECTOR =====")
    print("Serial:", args.port)
    print("Baud:", args.baud)
    print("Window:", WINDOW_SECONDS)
    print("Refresh:", UPDATE_SECONDS)
    print("Movement threshold:", MOVE_THRESHOLD)
    print("Stationary threshold:", STILL_THRESHOLD)

    try:
        with serial.Serial(
            args.port,
            args.baud,
            timeout=0.1,
            exclusive=True
        ) as ser:

            time.sleep(2)
            ser.reset_input_buffer()

            monitor(ser, args.url)

    except KeyboardInterrupt:
        print("\nDetector stopped.")

    finally:
        post(args.url, "disconnected")


if __name__ == "__main__":
    main()
