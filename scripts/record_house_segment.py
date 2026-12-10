"""Save one confirmed, fixed-condition segment with host arrival times and raw CSI."""
import argparse
import json
import os
import subprocess
import termios
import time
from datetime import datetime, timezone
from pathlib import Path
import serial
from serial.tools import list_ports
from scripts.live_csi_inference import parse_packet


def open_receiver(preferred):
    ports = list(list_ports.comports())
    first = next((port for port in ports if port.device == preferred), None)
    paths = [preferred]
    if first and first.vid and first.pid and first.location:
        paths.extend(port.device for port in ports if port.device != preferred
                     and (port.vid, port.pid, port.location) == (first.vid, first.pid, first.location))
    for path in paths:
        tty = path.replace("/dev/cu.", "/dev/tty.")
        if subprocess.run(["lsof", "-t", path, tty], capture_output=True).stdout:
            raise SystemExit(f"Receiver in use at {path}. Finish the other session first.")
    for path in paths:
        ser = None
        print(f"Checking {path} at {int(os.getenv('VEYRA_BAUD', '115200'))} baud...", flush=True)
        try:
            ser = serial.Serial(path, int(os.getenv('VEYRA_BAUD', '115200')), exclusive=True, timeout=.2)
            ser.reset_input_buffer()
            deadline = time.monotonic() + 6
            while time.monotonic() < deadline:
                raw = ser.readline().decode(errors="replace").strip()
                if raw and parse_packet(raw) is not None:
                    print(f"Valid CSI received on {path}.", flush=True)
                    return ser
            print("No valid CSI packets within 6 seconds.", flush=True)
        except (OSError, termios.error) as error:
            print(f"{path}: {error}", flush=True)
        if ser is not None:
            ser.close()
    raise SystemExit("Receiver check failed. No recording started.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition", choices=["empty", "stationary", "continuous_movement", "entry", "exit", "stop"])
    p.add_argument("--position", required=True)
    p.add_argument("--role", choices=["development", "final_test"], required=True)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--port", default=os.getenv("VEYRA_SERIAL", "/dev/cu.SLAB_USBtoUART"))
    args = p.parse_args()
    if args.seconds <= 0:
        p.error("duration must be positive")
    with open_receiver(args.port) as ser:
        args.port = ser.port
        print(f"Prepare {args.condition} at {args.position}.")
        input("Press Return to begin the countdown: ")
        for second in (3, 2, 1):
            print(second, flush=True)
            time.sleep(1)
        ser.reset_input_buffer()
        start = datetime.now(timezone.utc)
        folder = Path("data/house_model/controlled") / args.role / start.strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir(parents=True, exist_ok=False)
        metadata = dict(vars(args), start=start.isoformat(), completed=False,
                        ground_truth="Operator confirmation required after capture")
        manifest = folder / "session.json"
        manifest.write_text(json.dumps(metadata, indent=2))
        valid = rejected = 0
        start_clock = time.monotonic()
        print("START", flush=True)
        with (folder / "raw.csv").open("x") as out:
            while time.monotonic() - start_clock < args.seconds:
                line = ser.readline()
                if not line:
                    continue
                stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                raw = line.decode(errors="replace").strip()
                out.write(f"{stamp},{raw}\n")
                if parse_packet(raw) is None:
                    rejected += 1
                else:
                    valid += 1
        metadata.update(end=datetime.now(timezone.utc).isoformat(), completed=True, valid=valid, rejected=rejected)
        print("COMPLETE", valid, "valid packets", flush=True)
        manifest.write_text(json.dumps(metadata, indent=2))
        metadata["operator_notes"] = input("Actual condition, pauses and transition times relative to START: ")
        manifest.write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
