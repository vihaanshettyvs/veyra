import os
import asyncio
import json
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path

from bleak import BleakScanner

TARGET_NAME = "Titan_90149_D5HG"
PRESENCE_TIMEOUT = 10
DASHBOARD_URL = f"http://127.0.0.1:{os.getenv('VEYRA_PORT', '5000')}/api/ble"
STATUS_FILE = Path(__file__).resolve().parents[1] / "ble_status.json"

last_seen = None
last_seen_wall = None
latest_rssi = None
detected_address = None
last_api_error = None


def write_status(running, present=False):
    data = {
        "scanner_running": running,
        "present": present,
        "device_name": TARGET_NAME,
        "rssi": latest_rssi if present else None,
        "address": detected_address if present else None,
        "last_seen": last_seen_wall if last_seen_wall else None,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    STATUS_FILE.write_text(json.dumps(data, indent=2))


def detection_callback(device, advertisement):
    global last_seen, last_seen_wall, latest_rssi, detected_address

    names = (advertisement.local_name, device.name)

    if TARGET_NAME in names:
        last_seen = time.monotonic()
        last_seen_wall = datetime.now().isoformat(timespec="seconds")
        latest_rssi = advertisement.rssi
        detected_address = device.address


def send_to_dashboard(present):
    global last_api_error

    payload = {
        "detected": present,
        "age_seconds": time.monotonic() - last_seen if present else None,
        "name": TARGET_NAME,
    }

    request = urllib.request.Request(
        DASHBOARD_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            response.read()

        if last_api_error is not None:
            print("[DASHBOARD] Connection restored.")
            last_api_error = None

    except (urllib.error.URLError, TimeoutError, OSError) as error:
        message = str(error)

        if message != last_api_error:
            print(f"[DASHBOARD] Cannot reach Flask: {message}")
            last_api_error = message


async def main():
    global last_seen

    print("\n========== VEYRA LIVE BLE MONITOR ==========")
    print(f"Trusted wearable: {TARGET_NAME}")
    print(f"Status file: {STATUS_FILE}")
    print(f"Dashboard API: {DASHBOARD_URL}")
    print("Press Ctrl+C to stop.\n")

    scanner = BleakScanner(detection_callback)

    try:
        await scanner.start()
        write_status(running=True)

        while True:
            await asyncio.sleep(1)

            present = (
                last_seen is not None
                and time.monotonic() - last_seen <= PRESENCE_TIMEOUT
            )

            write_status(running=True, present=present)
            send_to_dashboard(present)

            timestamp = datetime.now().strftime("%H:%M:%S")

            if present:
                age = time.monotonic() - last_seen
                print(
                    f"[{timestamp}] TRUSTED WATCH DETECTED | "
                    f"RSSI: {latest_rssi} dBm | "
                    f"Last seen: {age:.1f}s ago"
                )
            else:
                print(f"[{timestamp}] TRUSTED WATCH NOT DETECTED")

    finally:
        await scanner.stop()
        write_status(running=False)
        print("\nVEYRA BLE monitor stopped.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as error:
        write_status(running=False)
        raise SystemExit(f"BLE monitor error: {error}")
