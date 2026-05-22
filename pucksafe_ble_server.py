"""
PUCKSAFE BLE → Local Dashboard Server

What this does:
1. Connects to your BLE accelerometer device.
2. Receives 12-byte packets: ax, ay, az as float32 little-endian.
3. Runs PUCKSAFE second-difference pothole/spike algorithm.
4. Hosts local HTTP API:
      http://localhost:8180/data
      http://localhost:8180/recalibrate
5. Your existing standalone frontend can read this using:
      pucksafe_dashboard_standalone.html#api=http://localhost:8180

Install:
    pip install bleak flask flask-cors

Run:
    python pucksafe_ble_server.py
"""

import asyncio
import math
import struct
import threading
import time
from dataclasses import dataclass, asdict
from typing import Optional

from bleak import BleakScanner, BleakClient
from flask import Flask, jsonify, request
from flask_cors import CORS


# ============================================================
# BLE SETTINGS - EDIT IF NEEDED
# ============================================================

TARGET_ADDR = "F2:4C:13:25:7F:D3"
CHAR_UUID = "12345678-1234-5678-1234-56789abcdef1"


# ============================================================
# PUCKSAFE SETTINGS
# ============================================================

THRESHOLD = 2.0
SMOOTHING_SIZE = 3
EVENT_COOLDOWN_SEC = 2.5

# For first testing:
# True  = use direct az as vertical input
# False = use calibration projection from ax, ay, az
USE_DIRECT_AZ_FIRST = False

CALIBRATION_DURATION_SEC = 3.0
CALIBRATION_MAX_STD = 0.20


# ============================================================
# SHARED STATE
# ============================================================

state_lock = threading.Lock()


@dataclass
class PuckSafeState:
    device_id: str = "PUCKSAFE-BLE-001"
    timestamp: int = 0

    ax: float = 0.0
    ay: float = 0.0
    az_raw: float = 0.0
    az_demo: float = 0.0

    z_vertical: float = 0.0
    z_smooth: float = 0.0
    first_diff: float = 0.0
    second_diff: float = 0.0
    detection_signal: float = 0.0

    threshold: float = THRESHOLD
    severity: str = "Normal"
    pothole_detected: bool = False
    event_count: int = 0
    max_detection_signal: float = 0.0
    packets_served: int = 0
    battery: int = 100

    calibration_status: str = "booting"
    calibration_progress: int = 0
    tilt_angle_deg: float = 0.0
    g_ref_x: float = 0.0
    g_ref_y: float = 0.0
    g_ref_z: float = 1.0

    ble_connected: bool = False
    last_ble_packet_age_ms: int = 999999


latest = PuckSafeState()


# ============================================================
# CALIBRATION
# ============================================================

class Calibration:
    def __init__(self):
        self.reset()

    def reset(self):
        self.status = "calibrating"
        self.start_time = time.time()
        self.samples = []
        self.g_ref = (0.0, 0.0, 1.0)
        self.progress = 0
        self.tilt_angle_deg = 0.0

    def update(self, ax: float, ay: float, az: float):
        if self.status != "calibrating":
            return

        elapsed = time.time() - self.start_time
        self.progress = min(100, int((elapsed / CALIBRATION_DURATION_SEC) * 100))
        self.samples.append((ax, ay, az))

        if elapsed < CALIBRATION_DURATION_SEC:
            return

        if len(self.samples) < 10:
            self.status = "needs_recalibration"
            return

        xs = [s[0] for s in self.samples]
        ys = [s[1] for s in self.samples]
        zs = [s[2] for s in self.samples]

        def avg(v):
            return sum(v) / len(v)

        def std(v):
            m = avg(v)
            return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))

        movement_score = max(std(xs), std(ys), std(zs))

        if movement_score > CALIBRATION_MAX_STD:
            self.status = "needs_recalibration"
            return

        gx = avg(xs)
        gy = avg(ys)
        gz = avg(zs)

        norm = math.sqrt(gx * gx + gy * gy + gz * gz)

        if norm < 0.001:
            self.status = "needs_recalibration"
            return

        gx /= norm
        gy /= norm
        gz /= norm

        self.g_ref = (gx, gy, gz)

        # Tilt angle from ideal Z-axis
        dot_with_z = max(-1.0, min(1.0, gz))
        self.tilt_angle_deg = math.degrees(math.acos(dot_with_z))

        self.status = "ready"
        self.progress = 100

    def project_vertical(self, ax: float, ay: float, az: float) -> float:
        if USE_DIRECT_AZ_FIRST:
            # First real-device test: directly use Z-axis.
            # Later set USE_DIRECT_AZ_FIRST = False for mount-angle correction.
            return az

        gx, gy, gz = self.g_ref
        return (ax * gx + ay * gy + az * gz) - 9.81


calibration = Calibration()


# ============================================================
# SECOND DIFFERENCE ALGORITHM
# ============================================================

class PuckSafeAlgorithm:
    def __init__(self):
        self.reset()

    def reset(self):
        self.z_buffer = []
        self.last_z_smooth: Optional[float] = None
        self.last_first_diff: Optional[float] = None
        self.event_count = 0
        self.max_signal = 0.0
        self.last_event_time = 0.0

    def severity(self, signal: float) -> str:
        if signal < 1.0:
            return "Normal"
        if signal < 2.0:
            return "Mild"
        if signal < 3.5:
            return "Moderate"
        return "Severe"

    def process(self, z_value: float):
        self.z_buffer.append(z_value)
        if len(self.z_buffer) > SMOOTHING_SIZE:
            self.z_buffer.pop(0)

        z_smooth = sum(self.z_buffer) / len(self.z_buffer)

        if self.last_z_smooth is None:
            first_diff = 0.0
        else:
            first_diff = z_smooth - self.last_z_smooth

        self.last_z_smooth = z_smooth

        if self.last_first_diff is None:
            second_diff = 0.0
        else:
            second_diff = first_diff - self.last_first_diff

        self.last_first_diff = first_diff

        signal = abs(second_diff)
        self.max_signal = max(self.max_signal, signal)

        now = time.time()
        detected = False

        if signal >= THRESHOLD and (now - self.last_event_time) > EVENT_COOLDOWN_SEC:
            detected = True
            self.event_count += 1
            self.last_event_time = now

        return {
            "z_smooth": z_smooth,
            "first_diff": first_diff,
            "second_diff": second_diff,
            "detection_signal": signal,
            "severity": self.severity(signal),
            "pothole_detected": detected,
            "event_count": self.event_count,
            "max_detection_signal": self.max_signal,
        }


algorithm = PuckSafeAlgorithm()


# ============================================================
# BLE NOTIFICATION HANDLER
# ============================================================

last_packet_time = 0.0


def on_notify(_, data: bytearray):
    global last_packet_time

    if len(data) != 12:
        print("Bad BLE packet length:", len(data))
        return

    ax, ay, az = struct.unpack("<fff", data)
    last_packet_time = time.time()

    calibration.update(ax, ay, az)
    z_vertical = calibration.project_vertical(ax, ay, az)

    if calibration.status == "ready" or USE_DIRECT_AZ_FIRST:
        result = algorithm.process(z_vertical)
    else:
        result = {
            "z_smooth": 0.0,
            "first_diff": 0.0,
            "second_diff": 0.0,
            "detection_signal": 0.0,
            "severity": "Normal",
            "pothole_detected": False,
            "event_count": algorithm.event_count,
            "max_detection_signal": algorithm.max_signal,
        }

    with state_lock:
        latest.timestamp = int(time.time() * 1000)

        latest.ax = ax
        latest.ay = ay
        latest.az_raw = az
        latest.az_demo = az

        latest.z_vertical = z_vertical
        latest.z_smooth = result["z_smooth"]
        latest.first_diff = result["first_diff"]
        latest.second_diff = result["second_diff"]
        latest.detection_signal = result["detection_signal"]

        latest.threshold = THRESHOLD
        latest.severity = result["severity"]
        latest.pothole_detected = result["pothole_detected"]
        latest.event_count = result["event_count"]
        latest.max_detection_signal = result["max_detection_signal"]
        latest.packets_served += 1
        latest.battery = 100

        latest.calibration_status = calibration.status
        latest.calibration_progress = calibration.progress
        latest.tilt_angle_deg = calibration.tilt_angle_deg
        latest.g_ref_x, latest.g_ref_y, latest.g_ref_z = calibration.g_ref

        latest.ble_connected = True
        latest.last_ble_packet_age_ms = 0

    print(
        f"Ax={ax:+.3f} Ay={ay:+.3f} Az={az:+.3f} "
        f"Zin={z_vertical:+.3f} Spike={result['detection_signal']:.3f} "
        f"Severity={result['severity']} Events={result['event_count']}"
    )


async def ble_loop():
    global last_packet_time

    while True:
        try:
            print("Finding BLE device by address:", TARGET_ADDR)
            dev = await BleakScanner.find_device_by_address(TARGET_ADDR, timeout=10.0)

            if dev is None:
                print("Could not find device. Retrying in 3 seconds...")
                await asyncio.sleep(3)
                continue

            print("Connecting to:", dev.address, dev.name)

            async with BleakClient(dev, timeout=20.0) as client:
                with state_lock:
                    latest.ble_connected = True

                print("Connected:", client.is_connected)
                await client.start_notify(CHAR_UUID, on_notify)

                print("Receiving notifications. Keep this terminal open.")

                while client.is_connected:
                    with state_lock:
                        if last_packet_time > 0:
                            latest.last_ble_packet_age_ms = int((time.time() - last_packet_time) * 1000)
                    await asyncio.sleep(0.5)

        except Exception as e:
            print("BLE error:", repr(e))

        with state_lock:
            latest.ble_connected = False

        print("BLE disconnected. Retrying in 3 seconds...")
        await asyncio.sleep(3)


def start_ble_thread():
    def runner():
        asyncio.run(ble_loop())

    t = threading.Thread(target=runner, daemon=True)
    t.start()


# ============================================================
# FLASK LOCAL API SERVER
# ============================================================

app = Flask(__name__)
CORS(app)


@app.route("/")
def home():
    return """
    <h2>PUCKSAFE BLE Local Server</h2>
    <p>Use <a href="/data">/data</a> for live readings.</p>
    <p>Open your dashboard with: <code>#api=http://localhost:8180</code></p>
    """


@app.route("/data")
def data():
    with state_lock:
        return jsonify(asdict(latest))


@app.route("/recalibrate", methods=["POST", "GET"])
def recalibrate():
    calibration.reset()
    algorithm.reset()

    with state_lock:
        latest.calibration_status = "calibrating"
        latest.calibration_progress = 0

    return jsonify({"ok": True, "message": "Calibration restarted. Keep device still."})


if __name__ == "__main__":
    print("Starting PUCKSAFE BLE receiver + local API server...")
    print("Dashboard API: http://localhost:8180/data")
    print("Install if needed: pip install bleak flask flask-cors")
    start_ble_thread()
    app.run(host="0.0.0.0", port=8180, debug=False)
