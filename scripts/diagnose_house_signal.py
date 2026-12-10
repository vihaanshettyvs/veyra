from pathlib import Path
from datetime import datetime
import csv
import ast
import json
import numpy as np
import pandas as pd

ROOT = Path("data/house_model")

def parse_raw(line):
    try:
        row = next(csv.reader([line]))

        if len(row) != 26 or row[1] != "CSI_DATA":
            return None

        ts = datetime.fromisoformat(row[0])
        rssi = float(row[4])

        values = np.asarray(
            ast.literal_eval(row[25]),
            dtype=np.float64
        )

        if len(values) != 384:
            return None

        pairs = values[4:].reshape(-1, 2)
        amp = np.linalg.norm(pairs, axis=1)

        if amp.mean() <= 0:
            return None

        return ts, rssi, amp

    except (ValueError, SyntaxError, IndexError, TypeError):
        return None


for folder in sorted(
    ROOT.glob("controlled/development/*")
):
    meta = json.loads(
        (folder / "session.json").read_text()
    )

    condition = meta["condition"]

    if condition == "stop_move_stop":
        origin = datetime.fromisoformat(
            meta["cues"][0]["utc"]
        )
        move = next(
            c["elapsed"] for c in meta["cues"]
            if c["cue"] == "MOVE"
        )
        stop = next(
            c["elapsed"] for c in meta["cues"]
            if c["cue"] == "STOP"
        )
    else:
        origin = datetime.fromisoformat(meta["start"])

    rows = []
    previous = None
    previous_label = None
    previous_time = None

    for line in (folder / "raw.csv").open():
        packet = parse_raw(line)

        if packet is None:
            continue

        ts, rssi, amp = packet
        elapsed = (ts - origin).total_seconds()

        if elapsed < 2:
            continue

        if condition == "stationary":
            label = "stationary"

        elif condition == "continuous_movement":
            label = "movement"

        elif elapsed < move - 2:
            label = "stationary"

        elif move + 2 <= elapsed < stop - 2:
            label = "movement"

        elif elapsed >= stop + 2:
            label = "stationary"

        else:
            previous = None
            continue

        norm = amp / amp.mean()

        row = {
            "label": label,
            "rssi": rssi,
            "raw_mean": amp.mean(),
            "raw_std": amp.std(),
            "raw_p90": np.percentile(amp, 90),
        }

        if (
            previous is not None
            and previous_label == label
            and 0 < elapsed - previous_time < 1
        ):
            row["raw_change"] = np.sqrt(
                np.mean((amp - previous)**2)
            )

            row["normalized_change"] = np.sqrt(
                np.mean(
                    (norm - previous / previous.mean())**2
                )
            )

        previous = amp
        previous_label = label
        previous_time = elapsed
        rows.append(row)

    df = pd.DataFrame(rows)

    print("\n===== SESSION", folder.name, "=====")
    print("Condition:", condition)

    for label, group in df.groupby("label"):
        print("\nLABEL:", label)
        print(
            group.drop(columns="label")
            .describe()
            .loc[["mean", "std", "50%", "max"]]
            .round(4)
            .to_string()
        )

print("\n===== DIAGNOSTIC COMPLETE =====")
