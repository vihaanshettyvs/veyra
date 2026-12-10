"""Record a stationary / moving / stationary sequence with timestamped operator cues."""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.record_house_segment import open_receiver
from scripts.live_csi_inference import parse_packet

PHASES = (("START — KEEP STILL", 20), ("MOVE", 40), ("STOP", 20))


def now():
    return datetime.now(timezone.utc)


def capture(ser, folder, phases=PHASES):
    manifest = folder / "session.json"
    metadata = dict(condition="stop_move_stop", role="development", port=ser.port, baud=ser.baudrate,
                    completed=False, cues=[], ground_truth="Operator notes required")
    manifest.write_text(json.dumps(metadata, indent=2))
    valid = rejected = 0
    with (folder / "raw.csv").open("x") as out:
        ser.reset_input_buffer()
        start = time.monotonic()
        deadline = start
        for cue, duration in phases:
            metadata["cues"].append(dict(cue=cue, utc=now().isoformat(), elapsed=time.monotonic()-start))
            print(f"\a{cue} — {duration} seconds", flush=True)
            manifest.write_text(json.dumps(metadata, indent=2))
            deadline += duration
            while time.monotonic() < deadline:
                raw = ser.readline()
                if raw:
                    line = raw.decode(errors="replace").strip()
                    out.write(f"{now().isoformat(timespec='milliseconds')},{line}\n")
                    if parse_packet(line) is None:
                        rejected += 1
                    else:
                        valid += 1
    metadata.update(end=now().isoformat(), completed=True, valid=valid, rejected=rejected)
    manifest.write_text(json.dumps(metadata, indent=2))
    print(f"\aCOMPLETE — {valid} valid packets", flush=True)
    return metadata


def main():
    with open_receiver(os.getenv("VEYRA_SERIAL", "/dev/cu.SLAB_USBtoUART")) as ser:
        input("Keep the robot still. Press Return when ready: ")
        for second in (3, 2, 1):
            print(second, flush=True)
            time.sleep(1)
        folder = Path(os.getenv("VEYRA_DATA_DIR", "data/house_model/controlled/development")) / now().strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir(parents=True, exist_ok=False)
        metadata = capture(ser, folder)
    metadata["operator_notes"] = input("Describe the route, actual starts/stops, any delays or stalls: ")
    (folder / "session.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
