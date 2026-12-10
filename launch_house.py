"""Unified launcher for the VEYRA miniature-house prototype."""

import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv/bin/python"
PORT = 5012
SERIAL = "/dev/cu.SLAB_USBtoUART"


def main():
    parser = argparse.ArgumentParser(
        description="Launch the complete VEYRA system"
    )

    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable real calling requests"
    )

    args = parser.parse_args()

    env = {
        **os.environ,
        "VEYRA_HOST": "0.0.0.0",
        "VEYRA_PORT": str(PORT),
        "VEYRA_LIVE_CALLING": "1" if args.live else "0",
        "PYTHONPATH": str(ROOT),
        "PYTHONUNBUFFERED": "1",
        "VEYRA_AUTO_CALIBRATE": "1"
    }

    if not PYTHON.exists():
        raise SystemExit("Python virtual environment missing.")

    if not Path(SERIAL).exists():
        raise SystemExit("ESP32 receiver not connected.")

    token = ROOT / ".veyra_private/call_token"

    if not token.is_file() or not token.read_text().strip():
        raise SystemExit("Private bridge token missing or empty.")

    if subprocess.run(
        ["lsof", "-t", SERIAL],
        capture_output=True
    ).stdout:
        raise SystemExit("Another process owns the ESP32 receiver.")

    with socket.socket() as check:
        check.bind(("0.0.0.0", PORT))

    children = []

    def start(script):
        child = subprocess.Popen(
            [str(PYTHON), script],
            cwd=ROOT,
            env=env,
            start_new_session=False
        )
        children.append(child)
        return child

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)

    print("\n================================")
    print("          VEYRA SYSTEM")
    print("================================")
    print("Mode:", "LIVE CALLING" if args.live else "DRY RUN")
    print("Dashboard: http://127.0.0.1:5012")
    print("Keep Android calling disarmed during startup.")
    print("Keep the robot OFF during CSI calibration.")
    print("Press Ctrl+C to stop all services.")
    print("================================\n")

    input("Switch robot OFF, remain still, then press Return: ")

    try:
        server = start("app.py")

        for _ in range(50):
            if server.poll() is not None:
                raise SystemExit("Backend exited during startup.")

            try:
                with urlopen(
                    f"http://127.0.0.1:{PORT}/api/dashboard",
                    timeout=0.3
                ):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise SystemExit("Backend startup timed out.")

        print("[VEYRA] Backend ready.")

        start("Veyra_BLE/scripts/ble_scanner.py")
        print("[VEYRA] BLE scanner started.")

        start("scripts/live_csi_calibrated.py")
        print("[VEYRA] Calibrated CSI detector started.")

        while all(c.poll() is None for c in children):
            time.sleep(0.5)

        raise SystemExit(
            "A VEYRA service exited. Check the preceding logs."
        )

    except KeyboardInterrupt:
        print("\n[VEYRA] Shutting down...")

    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.send_signal(signal.SIGINT)

            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.terminate()

                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()

        print("[VEYRA] All services stopped.")


if __name__ == "__main__":
    main()
