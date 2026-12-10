import time
import json
import csv
from pathlib import Path
from datetime import datetime
from urllib.request import urlopen
from collections import Counter

URL = "http://127.0.0.1:5012/api/dashboard"

PHASES = [
    "stationary",
    "movement",
    "stationary",
    "movement",
    "stationary",
    "movement"
]

DURATION = 20
INTERVAL = 0.5
TRANSITION_BUFFER = 5

out = Path("data/house_model/stable40/validation")
out.mkdir(parents=True, exist_ok=True)

path = out / (
    "live_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
)

rows = []

input("Keep robot stationary. Press Return when ready: ")

for n in [3, 2, 1]:
    print(n, flush=True)
    time.sleep(1)

start = time.monotonic()

with path.open("w", newline="") as file:

    writer = csv.DictWriter(file, fieldnames=[
        "elapsed", "phase", "phase_elapsed",
        "expected", "predicted", "score",
        "csi_online", "ble_online", "trusted",
        "alert", "fresh"
    ])

    writer.writeheader()

    for i, expected in enumerate(PHASES):

        print(
            "\n===== " +
            ("MOVE ROBOT" if expected == "movement"
             else "KEEP ROBOT STILL") +
            " — 20 SECONDS =====",
            flush=True
        )

        print("\a", end="", flush=True)

        phase_start = time.monotonic()
        next_poll = phase_start

        while time.monotonic()-phase_start < DURATION:

            now = time.monotonic()
            elapsed = now-phase_start

            try:
                with urlopen(URL, timeout=0.4) as response:
                    d = json.load(response)

                room = d["room"]
                system = d["system"]

                fresh = (
                    d["now"] -
                    system["esp32"]["last_packet"]
                ) < 2

                row = {
                    "elapsed": round(now-start, 3),
                    "phase": i+1,
                    "phase_elapsed": round(elapsed, 3),
                    "expected": expected,
                    "predicted": room["state"],
                    "score": room.get("score"),
                    "csi_online": system["esp32"]["online"],
                    "ble_online": system["ble"]["online"],
                    "trusted": d["trusted"]["detected"],
                    "alert": d["alert"]["active"],
                    "fresh": fresh
                }

            except Exception:
                row = {
                    "elapsed": round(now-start, 3),
                    "phase": i+1,
                    "phase_elapsed": round(elapsed, 3),
                    "expected": expected,
                    "predicted": "unavailable",
                    "score": None,
                    "csi_online": False,
                    "ble_online": False,
                    "trusted": False,
                    "alert": False,
                    "fresh": False
                }

            rows.append(row)
            writer.writerow(row)
            file.flush()

            print(
                f"{elapsed:5.1f}s | "
                f"Expected={expected:10s} | "
                f"Detected={row['predicted']:11s} | "
                f"Score={row['score']}",
                flush=True
            )

            next_poll += INTERVAL
            time.sleep(max(0, next_poll-time.monotonic()))

print("\n===== COMPLETE — STOP ROBOT =====")

evaluated = [
    r for r in rows
    if r["phase_elapsed"] >= TRANSITION_BUFFER
]

def correct(r):
    return (
        r["predicted"] == r["expected"]
        and r["fresh"]
        and r["csi_online"]
    )

print("\n===== VALIDATION RESULTS =====")

recalls = []

for expected in ["stationary", "movement"]:

    subset = [
        r for r in evaluated
        if r["expected"] == expected
    ]

    n = sum(correct(r) for r in subset)
    recall = n/len(subset) if subset else 0
    recalls.append(recall)

    print(f"\n{expected.upper()}")
    print("Evaluated readings:", len(subset))
    print("Correct:", n)
    print(f"Recall: {100*recall:.2f}%")
    print("Predictions:", dict(Counter(
        r["predicted"] if r["fresh"]
        else "stale_or_unavailable"
        for r in subset
    )))

print(
    f"\nBalanced accuracy: "
    f"{100*sum(recalls)/2:.2f}%"
)

print("\n===== PHASE RESPONSE LATENCY =====")

for i, expected in enumerate(PHASES):

    subset = [r for r in rows if r["phase"] == i+1]

    latency = next(
        (r["phase_elapsed"] for r in subset if correct(r)),
        None
    )

    print(
        f"Phase {i+1} | {expected:10s} | "
        f"First correct state: "
        f'{str(latency)+"s" if latency is not None else "MISSED"}'
    )

print("\n===== SYSTEM RELIABILITY =====")

for key in ["csi_online", "ble_online", "trusted", "fresh"]:
    print(f"{key}: {100*sum(r[key] for r in rows)/len(rows):.2f}%")

print("Active alert readings:", sum(r["alert"] for r in rows))
print("\nSaved:", path)
