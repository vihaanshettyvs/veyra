"""Check for a repeatable radio response with a stationary robot and timed hand crossings."""
import argparse
import json
import os
import time
from pathlib import Path

from scripts.record_house_segment import open_receiver
from scripts.record_house_transitions import capture, now


def main():
    parser = argparse.ArgumentParser(description="Time a diagnostic on the house CSI link")
    parser.add_argument("--transmitter-check", action="store_true")
    args = parser.parse_args()
    if args.transmitter_check:
        condition = "transmitter_power_check"
        phases = [("KEEP TRANSMITTER ON", 10), ("UNPLUG TRANSMITTER POWER", 10),
                  ("RESTORE TRANSMITTER POWER", 25)]
    else:
        condition = "hand_link_check"
        phases = [("HANDS CLEAR", 10)]
        for _ in range(3):
            phases.extend([("HAND IN — hold at antenna height", 5), ("HAND OUT — keep clear", 10)])
    with open_receiver(os.getenv("VEYRA_SERIAL", "/dev/cu.SLAB_USBtoUART")) as receiver:
        input("Park robot; keep hand clear. Press Return when ready: ")
        for second in (3, 2, 1):
            print(second, flush=True)
            time.sleep(1)
        folder = Path("data/house_model/link_diagnostics") / now().strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir(parents=True)
        metadata = capture(receiver, folder, phases)
    metadata.update(condition=condition, role="diagnostic", robot="parked")
    manifest = folder / "session.json"
    manifest.write_text(json.dumps(metadata, indent=2))
    metadata["operator_notes"] = input("Describe missed cues or changes in position: ")
    manifest.write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
