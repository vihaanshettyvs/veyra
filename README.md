# VEYRA

### Privacy-Preserving Indoor Movement Monitoring

VEYRA is an experimental indoor monitoring system that combines
Wi-Fi Channel State Information (CSI), Bluetooth Low Energy (BLE),
and an Android SIM-based calling bridge.

The system detects movement without cameras and checks whether
a configured trusted BLE device is nearby.

## Architecture

ESP32 Transmitter
    -> Wi-Fi CSI
    -> ESP32 Receiver
    -> Python CSI Detector
    -> Flask Backend
    -> Web Dashboard

Trusted BLE Device
    -> BLE Scanner
    -> Flask Backend

Flask Backend
    -> Authenticated Android Call Bridge
    -> Consenting Contact via SIM Call

## Hardware

- Two ESP32 development boards
- USB-UART serial connection
- BLE-enabled smartwatch
- Mac or compatible host computer
- Android smartphone with SIM calling capability
- Miniature house model and moving robot

## Current Detection Configuration

| Parameter | Value |
|---|---|
| Serial baud rate | 921600 |
| Wi-Fi channel | 11 |
| CSI window | 3 seconds |
| Update interval | 0.5 seconds |
| Minimum packets | 75 |
| Maximum packet gap | 0.25 seconds |
| Movement threshold | 0.45 |
| Stationary threshold | 0.30 |
| Minimum calibration duration | 20 seconds |
| Call cooldown | 300 seconds |

The current house detector uses calibrated CSI deviation
rather than the earlier experimental Random Forest models.

## Setup

Create a Python virtual environment and install dependencies:

    python3 -m venv .venv
    .venv/bin/pip install -r requirements-house.txt

Generate a private authentication token:

    mkdir -p .veyra_private
    chmod 700 .veyra_private
    (umask 077; test -s .veyra_private/call_token || openssl rand -hex 32 > .veyra_private/call_token)
    chmod 600 .veyra_private/call_token

Never publish or share the authentication token publicly.

## Recommended Startup

Run each service in a separate terminal from the repository root.

### Terminal 1: Flask Backend

    VEYRA_HOST=0.0.0.0 VEYRA_PORT=5012 VEYRA_LIVE_CALLING=0 PYTHONPATH=. .venv/bin/python -u app.py

### Terminal 2: BLE Scanner

    VEYRA_PORT=5012 PYTHONPATH=. .venv/bin/python -u Veyra_BLE/scripts/ble_scanner.py

### Terminal 3: CSI Detector

    .venv/bin/python -u scripts/live_csi_calibrated.py

Keep the monitored environment stationary during calibration.

Open the dashboard at:

    http://127.0.0.1:5012

Configure the serial port and trusted BLE device name
for your own hardware.

## Android Call Bridge

The AndroidCallBridge directory contains the Android application
source code and Gradle build configuration.

Open it using Android Studio or build using:

    cd AndroidCallBridge
    ./gradlew assembleDebug

Configure the application with the backend's local network
address and private authentication token.

The phone and backend must have network connectivity.

Dry-run mode is enabled by default. Real calling requires
explicit backend enablement, Android calling permission,
a consenting contact, and manual arming of the application.

The current bridge operates in the foreground.

## Experimental Launcher

start_veyra.sh and launch_house.py provide an optional unified
startup mechanism.

Separate terminal startup is currently recommended.

## Repository Structure

- app.py: Flask backend and sensor fusion
- index.html: Web dashboard
- scripts/: CSI capture, analysis, calibration and detection
- Veyra_BLE/: BLE scanner and experimental ML models
- VEYRA_CSI/: ESP32 CSI firmware
- VEYRA_ESP32/: Earlier ESP32 development files
- AndroidCallBridge/: Android calling application
- models/: Experimental occupancy models

## Prototype Status

- Live CSI movement detection demonstrated
- Trusted BLE device detection demonstrated
- Live dashboard integration demonstrated
- Authenticated Android communication demonstrated
- Automatic SIM call physically demonstrated

## Limitations

- CSI detects wireless signal changes, not personal identity.
- Stationary readings do not establish whether a room is occupied.
- BLE proximity does not prove who caused detected movement.
- Nearby activity outside the monitored area can affect CSI.
- Packet interruptions may temporarily produce uncertain states.
- Calibration is required after changing the environment.
- Independent accuracy and cross-environment validation remain pending.
- The current network bridge uses local HTTP and is intended
  for controlled prototype demonstrations.

VEYRA is a research and engineering prototype, not a certified
security, medical monitoring or emergency response system.

## Data and Privacy

Private authentication tokens, runtime device information,
local backups and unreviewed experimental recordings are
excluded from new commits.

Earlier machine learning models are retained for development
reference and are not the current live house detector.
