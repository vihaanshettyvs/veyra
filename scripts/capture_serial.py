import serial
import argparse
import time
from datetime import datetime
from pathlib import Path

parser = argparse.ArgumentParser(description="VEYRA Serial Data Collector")
parser.add_argument("--port", required=True)
parser.add_argument("--baud", type=int, default=115200)
parser.add_argument("--output", required=True)
parser.add_argument("--duration", type=int, default=60)
args = parser.parse_args()

output_file = Path(args.output)
output_file.parent.mkdir(parents=True, exist_ok=True)

print(f"Connecting to {args.port} at {args.baud} baud...")
print(f"Recording for {args.duration} seconds.")

try:
    with serial.Serial(args.port, args.baud, timeout=1) as esp:
        with output_file.open("w", encoding="utf-8") as log:
            print(f"Connected! Saving to: {output_file}")
            start = time.monotonic()
            packets = 0

            while time.monotonic() - start < args.duration:
                raw_line = esp.readline()
                if raw_line:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    timestamp = datetime.now().isoformat(timespec="milliseconds")
                    log.write(f"{timestamp},{line}\n")
                    log.flush()
                    if "CSI_DATA," in line:
                        packets += 1
                    print(line)

            print(f"Recording complete. CSI packets: {packets}")
            print(f"Saved: {output_file}")

except KeyboardInterrupt:
    print(f"Recording interrupted. Saved: {output_file}")
except serial.SerialException as error:
    print(f"Serial connection error: {error}")
