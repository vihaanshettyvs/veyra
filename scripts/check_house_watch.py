"""Measure advertisements from the configured watch during one operator-confirmed phase."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from bleak import BleakScanner
from Veyra_BLE.scripts import ble_scanner as watch


async def capture(phase, seconds):
    events = []
    start = None
    cues = []

    def on_advertisement(device, advertisement):
        if start is None:
            return
        previous = watch.last_seen
        watch.detection_callback(device, advertisement)
        if watch.last_seen != previous:
            events.append({"elapsed": round(time.monotonic() - start, 3), "rssi": advertisement.rssi})

    cycle = phase == "power-cycle"
    prompt = "Watch on and beside Mac" if cycle else f"Watch position: {phase}"
    input(f"{prompt}. Press Return when ready: ")
    async with BleakScanner(on_advertisement):
        started = datetime.now(timezone.utc)
        start = time.monotonic()
        if cycle:
            for cue, duration in [("KEEP WATCH ON", 20), ("POWER WATCH OFF", 45), ("POWER WATCH ON", 90)]:
                cues.append({"cue": cue, "elapsed": time.monotonic() - start})
                print(f"\a{cue} — {duration} seconds", flush=True)
                await asyncio.sleep(duration)
        else:
            print(f"START — scanning for {watch.TARGET_NAME} for {seconds} seconds", flush=True)
            await asyncio.sleep(seconds)
        elapsed = time.monotonic() - start
        start = None
    folder = Path("data/house_model/ble_diagnostics")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / started.strftime("%Y%m%dT%H%M%S%fZ.json")
    with path.open("x") as out:
        json.dump(dict(phase=phase, target=watch.TARGET_NAME, started=started.isoformat(),
                       duration=elapsed, cues=cues, advertisements=events), out, indent=2)
    print(f"COMPLETE — {len(events)} matching advertisements. Saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["near", "away", "return", "power-cycle"])
    args = parser.parse_args()
    try:
        asyncio.run(capture(args.phase, 45))
    except KeyboardInterrupt:
        raise SystemExit("Scan interrupted")
    except Exception as exc:
        raise SystemExit(f"Watch check failed: {exc}")
