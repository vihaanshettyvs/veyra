"""VEYRA dashboard backend (real data, no mock data).

Run:   pip install flask
       python app.py
Open:  http://127.0.0.1:5000

HOW DATA GETS IN
Your teammates' scripts SEND their results to this server with a small HTTP POST:
  POST /api/csi  {"state": "empty" | "stationary" | "movement"}    from the CSI model
  POST /api/ble  {"detected": true or false, "name": "Watch-01"}   from the BLE scanner
The web page reads everything from GET /api/dashboard.

Until the first data arrives, the dashboard honestly shows "System disconnected".
"""
import os
import hmac
import uuid
import threading
import time
from collections import Counter, deque

from flask import Flask, jsonify, request, send_from_directory

# ------------------------------------------------------------------ SETTINGS
HOST, PORT = os.getenv("VEYRA_HOST", "127.0.0.1"), int(os.getenv("VEYRA_PORT", "5000"))   # use "0.0.0.0" if the ESP32 / another computer must reach this
CSI_TIMEOUT = 25      # seconds without a CSI result before the ESP32 counts as disconnected
BLE_TIMEOUT = 15      # seconds without a scanner message before the BLE scanner counts as disconnected
TRUSTED_GRACE = 20    # trusted device still counts as "detected" this long after it was last seen
LABEL_MAP = {0: "empty", 1: "stationary", 2: "movement"}   # if your model outputs numbers, edit this
DEFAULT_LEVEL = {"empty": 3, "stationary": 20, "movement": 75, "motion": 55, "uncertain": 10}  # graph height if no "level" is sent
# --------------------------------------------------------------------------

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(BASE, "static"))
lock = threading.Lock()

S = {"csi_state": None, "csi_since": 0.0, "csi_last": 0.0, "level": 0,
     "ble_last": 0.0, "ble_seen": 0.0, "ble_name": "Watch-01",
     "alert_since": None, "last_sample": 0.0}
_prev = {"room": "no_data", "trusted": False, "esp": False, "ble": False}
_events = []
_activity = deque(maxlen=1000)    # one sample every ~2s (about 33 minutes)
_csi_times = deque(maxlen=200)
ROOM_TEXT = {"empty": "No movement detected", "stationary": "No movement detected",
             "movement": "Movement detected", "motion": "Motion detected (occupancy unconfirmed)",
             "uncertain": "Activity uncertain"}


def _log(kind, msg):
    _events.insert(0, {"t": time.time(), "type": kind, "msg": msg})
    del _events[500:]


def _evaluate():
    """Work out the current picture and log anything that changed. Call with the lock held."""
    now = time.time()
    esp = now - S["csi_last"] < CSI_TIMEOUT
    ble = now - S["ble_last"] < BLE_TIMEOUT
    room = S["csi_state"] if esp and S["csi_state"] else "no_data"
    trusted = ble and now - S["ble_seen"] < TRUSTED_GRACE
    name = S["ble_name"]

    if esp != _prev["esp"]:
        _log("system", "ESP32 CSI receiver online" if esp else "ESP32 data interrupted: no results received")
    if ble != _prev["ble"]:
        _log("system", "BLE scanner online" if ble else "BLE scanner stopped responding")
    if room != _prev["room"] and room != "no_data":
        _log("room", ROOM_TEXT[room])
    if trusted != _prev["trusted"]:
        _log("trusted", f"Trusted device detected: {name}" if trusted else f"Trusted device lost: {name}")

    # Unrecognised presence = someone is there, the BLE scanner works, but no trusted device matched.
    # CSI motion classification alone cannot establish human presence.
    # Do not generate unrecognised-presence alerts from this experimental model.
    # Require fresh CSI and an operational BLE scanner.
    eligible = (
        esp
        and ble
        and now - S["ble_last"] <= 3
        and not trusted
        and room == "movement"
        and now - S["csi_last"] <= 3
    )

    if eligible:
        if S.get("unverified_since") is None:
            S["unverified_since"] = now
    else:
        S["unverified_since"] = None

    flag = (
        eligible
        and S["unverified_since"] is not None
        and now - S["unverified_since"] >= 3
    )
    if flag and not S["alert_since"]:
        S["alert_since"] = now
        _log("unrecognised", "Unverified movement: no trusted device nearby")
    if not flag:
        S["alert_since"] = None

    _prev.update(room=room, trusted=trusted, esp=esp, ble=ble)

    if now - S["last_sample"] >= 2:
        S["last_sample"] = now
        _activity.append({"t": now, "v": S["level"] if room != "no_data" else 0, "s": room})
    return now, esp, ble, room, trusted


def _buckets(n=60, span=1800):
    """Squash the last 30 minutes into 60 points (30 seconds each) for the chart."""
    now = time.time()
    step = span / n
    out = []
    for k in range(n):
        lo = now - span + k * step
        pts = [p for p in _activity if lo <= p["t"] < lo + step]
        if pts:
            s = Counter(p["s"] for p in pts).most_common(1)[0][0]
            out.append({"t": lo, "v": round(sum(p["v"] for p in pts) / len(pts)), "s": s})
        else:
            out.append({"t": lo, "v": 0, "s": "no_data"})
    return out


def fusion(room, ble, trusted):
    if room == "no_data":
        return "CSI unavailable"
    if room == "uncertain":
        return "Activity uncertain"
    moving = room in ("motion", "movement")
    if not ble:
        return ("Movement detected" if moving else "No movement detected") + " · BLE unavailable"
    if trusted:
        return ("Movement detected" if moving else "No movement detected") + " · trusted device nearby"
    return "Unverified movement" if moving else "No movement detected · occupancy unknown"


def get_dashboard():
    with lock:
        now, esp, ble, room, trusted = _evaluate()
        recent = len([t for t in _csi_times if now - t < 10])
        return {
            "now": now,
            "fusion": fusion(room, ble, trusted),
            "room": {"score": S.get("score") if esp else None, "state": room, "last_change": S["csi_since"]},
            "trusted": {"detected": trusted, "name": S["ble_name"], "last_seen": S["ble_seen"] or None},
            "alert": {"active": bool(S["alert_since"]), "since": S["alert_since"]},
            "system": {
                "esp32": {"online": esp, "last_packet": S["csi_last"], "rate": round(recent / 10, 1)},
                "ble": {"online": ble, "last_scan": S["ble_last"], "rate": 0},
            },
            "activity": _buckets(),
            "events": _events[:100],
        }


def _norm_state(v):
    """Accepts 'movement', 'Movement', or a number from LABEL_MAP. Returns None if unusable."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)) or (isinstance(v, str) and v.strip().isdigit()):
        return LABEL_MAP.get(int(float(v)))
    if isinstance(v, str):
        v = v.strip().lower()
        return v if v in DEFAULT_LEVEL else None
    return None


def _clock():
    while True:
        with lock:
            now, esp, ble, room, trusted = _evaluate()

            queue_update = globals().get("update_call_queue")

            if queue_update is not None:
                queue_update(now)

        time.sleep(0.5)


threading.Thread(target=_clock, daemon=True).start()


# ---------------------------------------------------------------- ROUTES

# ------------------------------------------------ CALL BRIDGE

TOKEN_PATH = os.path.join(
    BASE, ".veyra_private", "call_token"
)

def bridge_authenticated():
    try:
        with open(TOKEN_PATH) as f:
            expected = f.read().strip()
    except OSError:
        return False

    supplied = request.headers.get(
        "Authorization", ""
    )

    return bool(expected) and hmac.compare_digest(
        supplied.encode(),
        ("Bearer " + expected).encode()
    )


@app.before_request
def protect_local_endpoints():
    # Sensor ingestion and dashboard remain local.
    if request.path not in (
        "/api/test",
        "/api/bridge/status",
        "/api/bridge/ack"
    ):
        if request.remote_addr not in (
            "127.0.0.1", "::1"
        ):
            return jsonify(error="Local access only"), 403


@app.route("/api/test")
def bridge_test():
    if not bridge_authenticated():
        return jsonify(
            authenticated=False
        ), 401

    return jsonify(
        authenticated=True,
        service="VEYRA Call Bridge",
        automatic_calling=LIVE_CALLING
    )



LIVE_CALLING = os.getenv("VEYRA_LIVE_CALLING", "0") == "1"

CALL_COOLDOWN = 300
CALL_EXPIRY = 30

BRIDGE = {
    "pending": None,
    "last_request": 0.0,
    "episode_sent": False,
    "last_ack": None
}



def live_call_eligible(now):
    return (
        bool(S["alert_since"])
        and S["csi_state"] == "movement"
        and now - S["csi_last"] <= 3
        and now - S["ble_last"] <= 3
        and now - S["ble_seen"] >= TRUSTED_GRACE
    )


def update_call_queue(now):
    pending = BRIDGE["pending"]

    if pending and now >= pending["expires_at"]:
        BRIDGE["pending"] = None
        _log("system", "Call request expired")

    pending = BRIDGE["pending"]

    if pending and pending.get("manual_test"):
        return

    if not live_call_eligible(now):
        BRIDGE["episode_sent"] = False

        if pending:
            BRIDGE["pending"] = None
            _log("system", "Call request cancelled: alert no longer eligible")

        return

    if BRIDGE["pending"]:
        return

    if BRIDGE["episode_sent"]:
        return

    if now - BRIDGE["last_request"] < CALL_COOLDOWN:
        return

    BRIDGE["pending"] = {
        "id": uuid.uuid4().hex,
        "reason": "Unverified movement",
        "created_at": now,
        "expires_at": now + CALL_EXPIRY,
        "dry_run": not LIVE_CALLING
    }

    BRIDGE["episode_sent"] = True

    _log(
        "system",
        "Live call request created"
        if LIVE_CALLING
        else "Dry-run call request created"
    )


@app.route("/api/bridge/ack", methods=["POST"])
def bridge_ack():

    if not bridge_authenticated():
        return jsonify(authenticated=False), 401

    d = request.get_json(silent=True) or {}

    if not isinstance(d, dict):
        return jsonify(error="Expected object"), 400

    with lock:

        now, esp, ble, room, trusted = _evaluate()
        update_call_queue(now)

        pending = BRIDGE["pending"]

        if not pending or d.get("id") != pending["id"]:
            _log("system", "Android claim rejected: no matching request")
            return jsonify(error="No matching request"), 409

        expected_status = (
            "dry_run_received"
            if pending["dry_run"]
            else "call_claimed"
        )

        if d.get("status") != expected_status:
            return jsonify(error="Invalid acknowledgement"), 400

        if not pending["dry_run"]:
            if not LIVE_CALLING or not live_call_eligible(now):
                BRIDGE["pending"] = None
                return jsonify(error="Live alert no longer eligible"), 409

        if not pending.get("manual_test"):
            BRIDGE["last_request"] = now

        BRIDGE["last_ack"] = {
            "id": pending["id"],
            "status": expected_status,
            "time": now
        }

        BRIDGE["pending"] = None

        _log("system", "Android request acknowledged: " + expected_status)

        return jsonify(ok=True)


@app.route("/api/bridge/test-request", methods=["POST"])
def bridge_test_request():

    # Local-only development test.
    with lock:

        now = time.time()

        BRIDGE["pending"] = {
            "id": uuid.uuid4().hex,
            "reason": "Manual dry-run test",
            "created_at": now,
            "expires_at": now + CALL_EXPIRY,
            "dry_run": True,
            "manual_test": True
        }

        return jsonify(
            ok=True,
            call_request=BRIDGE["pending"]
        )


@app.route("/api/bridge/status")
def bridge_status():
    if not bridge_authenticated():
        return jsonify(
            authenticated=False
        ), 401

    with lock:
        now, esp, ble, room, trusted = _evaluate()

        update_call_queue(now)

        return jsonify(
            authenticated=True,
            csi_online=esp,
            ble_online=ble,
            room=room,
            trusted=trusted,
            alert=bool(S["alert_since"]),
            automatic_calling=LIVE_CALLING,
            call_request=BRIDGE["pending"],
            last_ack=BRIDGE["last_ack"]
        )


@app.route("/api/csi", methods=["POST"])
def post_csi():
    d = request.get_json(silent=True) or {}
    if not isinstance(d, dict):
        return jsonify(error="Expected an object"), 400
    st = _norm_state(d.get("state"))
    if d.get("state") == "disconnected":
        with lock:
            S["csi_last"] = 0
            S["csi_state"] = None
            _evaluate()
        return jsonify(ok=True)
    if st in ("empty", "motion"):
        st = {"empty": "stationary", "motion": "movement"}[st]
    if st is None:
        return jsonify(error='send {"state": "empty" | "stationary" | "movement"}'), 400
    now = time.time()
    try:
        level = float(d.get("level", DEFAULT_LEVEL[st]))
    except (TypeError, ValueError):
        level = DEFAULT_LEVEL[st]
    with lock:
        if st != S["csi_state"]:
            S["csi_since"] = now
        S["csi_state"], S["csi_last"] = st, now
        score = d.get("score")
        S["score"] = score if type(score) in (int, float) and 0 <= score <= 1 else None
        S["level"] = max(0, min(100, level))
        _csi_times.append(now)
        _evaluate()
    return jsonify(ok=True)


@app.route("/api/ble", methods=["POST"])
def post_ble():
    d = request.get_json(silent=True) or {}
    now = time.time()
    with lock:
        if not isinstance(d, dict) or type(d.get("detected")) is not bool:
            return jsonify(error="Expected boolean detected"), 400
        S["ble_last"] = now                      # any message counts as "scanner is alive"
        if d.get("name"):
            S["ble_name"] = str(d["name"])[:40]
        if d.get("detected") is True:
            age = d.get("age_seconds", 0)
            if type(age) in (int, float) and 0 <= age <= TRUSTED_GRACE:
                S["ble_seen"] = now - age
        _evaluate()
    return jsonify(ok=True)


@app.route("/api/dashboard")
def dashboard():
    return jsonify(get_dashboard())


@app.route("/")
def index():
    for folder in (os.path.join(BASE, "static"), BASE):
        if os.path.exists(os.path.join(folder, "index.html")):
            return send_from_directory(folder, "index.html")
    return "index.html not found. Put it in a folder called 'static' next to app.py.", 404


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False)
