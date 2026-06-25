"""
M5Stack Patient Monitoring Dashboard

Flask app for:
- Live webcam capture with optional YOLO overlay
- M5Stack thermal readings over USB serial
- Runtime COM port and camera selection from the web UI
"""

from __future__ import annotations

import csv
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file

try:
    import serial
    from serial.tools import list_ports
except Exception as exc:  # Keep the web app alive even if pyserial is missing.
    serial = None
    list_ports = None
    SERIAL_IMPORT_ERROR = exc
else:
    SERIAL_IMPORT_ERROR = None

try:
    from ultralytics import YOLO
except Exception as exc:  # Camera and serial should still work without YOLO.
    YOLO = None
    YOLO_IMPORT_ERROR = exc
else:
    YOLO_IMPORT_ERROR = None


BASE_DIR = Path(__file__).resolve().parent


class Config:
    SERIAL_PORT = os.environ.get("M5_COM_PORT", "COM9")
    BAUD_RATE = int(os.environ.get("M5_BAUD_RATE", "115200"))
    TEMP_THRESHOLD_HIGH = float(os.environ.get("M5_TEMP_HIGH", "40.0"))
    TEMP_THRESHOLD_CRITICAL = float(os.environ.get("M5_TEMP_CRITICAL", "42.0"))
    CAMERA_INDEX = int(os.environ.get("M5_CAMERA_INDEX", "0"))
    CAMERA_WIDTH = int(os.environ.get("M5_CAMERA_WIDTH", "1280"))
    CAMERA_HEIGHT = int(os.environ.get("M5_CAMERA_HEIGHT", "720"))
    SNAPSHOT_DIR = BASE_DIR
    LOG_FILE = BASE_DIR / "patient_medical_log.csv"
    MODEL_PATH = Path(
        os.environ.get(
            "M5_MODEL_PATH",
            r"C:\Users\PC\Documents\PlatformIO\Projects\M5Stack\src\best.pt",
        )
    )


Config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

try:
    if not Config.LOG_FILE.exists():
        with Config.LOG_FILE.open(mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "Timestamp",
                    "Min_Temp",
                    "Max_Temp",
                    "Avg_Temp",
                    "Center_Temp",
                    "Status",
                    "Alert_Message",
                ]
            )
except Exception as exc:
    print(f"[WARNING] Log file is not writable. CSV logging disabled: {exc}")


class SystemState:
    def __init__(self) -> None:
        self.temperature = {"min": 0.0, "max": 0.0, "avg": 0.0, "center": 0.0}
        self.alert = {
            "danger": False,
            "message": "Waiting for thermal data",
            "motion_detected": False,
        }
        self.serial_status = {
            "port": Config.SERIAL_PORT,
            "baud_rate": Config.BAUD_RATE,
            "connected": False,
            "message": "Serial not connected",
            "last_line": "",
        }
        self.camera_status = {
            "index": Config.CAMERA_INDEX,
            "connected": False,
            "message": "Camera not started",
            "backend": "",
            "width": 0,
            "height": 0,
        }
        self.frame_rgb: Optional[bytes] = None
        self.frame_thermal: Optional[bytes] = None
        self.lock = threading.RLock()

    def update_temperature(self, t_min: float, t_max: float, t_avg: float, t_center: float) -> None:
        with self.lock:
            self.temperature.update(
                {"min": t_min, "max": t_max, "avg": t_avg, "center": t_center}
            )

            if t_max >= Config.TEMP_THRESHOLD_CRITICAL:
                self.alert["danger"] = True
                self.alert["message"] = f"Critical temperature: {t_max:.1f} C"
            elif t_max >= Config.TEMP_THRESHOLD_HIGH:
                self.alert["danger"] = True
                self.alert["message"] = f"High fever detected: {t_max:.1f} C"
            else:
                self.alert["danger"] = False
                self.alert["message"] = "Normal patient status"

    def update_motion(self, detected: bool) -> None:
        with self.lock:
            self.alert["motion_detected"] = detected

    def set_frames(self, rgb: bytes, thermal: bytes) -> None:
        with self.lock:
            self.frame_rgb = rgb
            self.frame_thermal = thermal

    def get_frame(self, camera_type: str) -> Optional[bytes]:
        with self.lock:
            return self.frame_rgb if camera_type == "rgb" else self.frame_thermal

    def get_serial_port(self) -> str:
        with self.lock:
            return self.serial_status["port"]

    def set_serial_port(self, port: str) -> None:
        with self.lock:
            self.serial_status.update(
                {
                    "port": port,
                    "connected": False,
                    "message": f"Switching to {port}",
                    "last_line": "",
                }
            )

    def update_serial_status(
        self, connected: bool, message: str, last_line: Optional[str] = None
    ) -> None:
        with self.lock:
            self.serial_status["connected"] = connected
            self.serial_status["message"] = message
            if last_line is not None:
                self.serial_status["last_line"] = last_line

    def get_camera_index(self) -> int:
        with self.lock:
            return int(self.camera_status["index"])

    def set_camera_index(self, index: int) -> None:
        with self.lock:
            self.camera_status.update(
                {
                    "index": index,
                    "connected": False,
                    "message": f"Switching to camera {index}",
                    "backend": "",
                    "width": 0,
                    "height": 0,
                }
            )

    def update_camera_status(
        self,
        connected: bool,
        message: str,
        backend: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        with self.lock:
            self.camera_status["connected"] = connected
            self.camera_status["message"] = message
            if backend is not None:
                self.camera_status["backend"] = backend
            if width is not None:
                self.camera_status["width"] = width
            if height is not None:
                self.camera_status["height"] = height

    def get_state(self) -> dict:
        with self.lock:
            return {
                "temperature": self.temperature.copy(),
                "alert": self.alert.copy(),
                "serial": self.serial_status.copy(),
                "camera": self.camera_status.copy(),
                "thresholds": {
                    "high": Config.TEMP_THRESHOLD_HIGH,
                    "critical": Config.TEMP_THRESHOLD_CRITICAL,
                },
                "timestamp": time.strftime("%H:%M:%S"),
            }


state = SystemState()
app = Flask(
    __name__,
    template_folder=str(BASE_DIR),
    static_folder=str(BASE_DIR / "static"),
)


print("[SYSTEM] Initializing AI model...")
if YOLO is None:
    print(f"[WARNING] ultralytics is not available. YOLO overlay disabled: {YOLO_IMPORT_ERROR}")
    model = None
elif not Config.MODEL_PATH.exists():
    print(f"[WARNING] Model file not found: {Config.MODEL_PATH}. YOLO overlay disabled.")
    model = None
else:
    try:
        model = YOLO(str(Config.MODEL_PATH))
        print(f"[SYSTEM] YOLO model loaded: {Config.MODEL_PATH}")
    except Exception as exc:
        print(f"[WARNING] Failed to load YOLO model. Overlay disabled: {exc}")
        model = None


def normalize_com_port(value: object) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("COM port is required")

    compact = raw.upper().replace(" ", "")
    if compact.isdigit():
        compact = f"COM{compact}"

    match = re.fullmatch(r"COM(\d{1,3})", compact)
    if match:
        return f"COM{int(match.group(1))}"

    # Allows non-Windows serial paths if the same app is ever moved.
    if raw.startswith("/dev/"):
        return raw

    raise ValueError("Use a COM number such as 9 or COM9")


def normalize_camera_index(value: object) -> int:
    try:
        index = int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError("Camera index must be a number") from None
    if index < 0 or index > 20:
        raise ValueError("Camera index must be between 0 and 20")
    return index


def get_available_serial_ports() -> list[dict]:
    if list_ports is None:
        return []

    ports = []
    for port in list_ports.comports():
        ports.append(
            {
                "device": port.device,
                "description": port.description or "",
                "hwid": port.hwid or "",
            }
        )
    return ports


def parse_temperature_line(line: str) -> Optional[Tuple[float, float, float, float]]:
    keyed_values = {}
    for key in ("min", "max", "avg", "center"):
        match = re.search(rf"{key}\s*:\s*(-?\d+(?:\.\d+)?)", line, flags=re.IGNORECASE)
        if match:
            keyed_values[key] = float(match.group(1))

    if all(key in keyed_values for key in ("min", "max", "avg", "center")):
        return (
            keyed_values["min"],
            keyed_values["max"],
            keyed_values["avg"],
            keyed_values["center"],
        )

    numbers = re.findall(r"-?\d+(?:\.\d+)?", line)
    if len(numbers) >= 4:
        return tuple(float(number) for number in numbers[:4])  # type: ignore[return-value]

    return None


def append_temperature_log(t_min: float, t_max: float, t_avg: float, t_center: float) -> None:
    status = "DANGER" if t_max >= Config.TEMP_THRESHOLD_HIGH else "NORMAL"
    alert_message = (
        f"Max exceeded {Config.TEMP_THRESHOLD_HIGH:.1f} C" if status == "DANGER" else "None"
    )
    try:
        with Config.LOG_FILE.open(mode="a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    t_min,
                    t_max,
                    t_avg,
                    t_center,
                    status,
                    alert_message,
                ]
            )
    except Exception as exc:
        print(f"[WARNING] CSV log write failed: {exc}")


def serial_monitor() -> None:
    last_log_time = 0.0

    while True:
        if serial is None:
            state.update_serial_status(False, f"pyserial is not available: {SERIAL_IMPORT_ERROR}")
            time.sleep(5)
            continue

        port = state.get_serial_port()
        try:
            state.update_serial_status(False, f"Connecting to {port}...")
            with serial.Serial(port, Config.BAUD_RATE, timeout=0.5) as ser:
                state.update_serial_status(True, f"Connected to {port}")
                try:
                    ser.reset_input_buffer()
                except Exception:
                    pass

                while state.get_serial_port() == port:
                    raw_line = ser.readline()
                    if not raw_line:
                        continue

                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue

                    state.update_serial_status(True, f"Receiving from {port}", line)
                    parsed = parse_temperature_line(line)
                    if parsed is None:
                        continue

                    t_min, t_max, t_avg, t_center = parsed
                    state.update_temperature(t_min, t_max, t_avg, t_center)

                    current_time = time.time()
                    if current_time - last_log_time >= 5:
                        append_temperature_log(t_min, t_max, t_avg, t_center)
                        last_log_time = current_time

            state.update_serial_status(False, f"Port changed from {port}")
        except Exception as exc:
            state.update_serial_status(False, f"{port}: {exc}")
            retry_started = time.time()
            while state.get_serial_port() == port and time.time() - retry_started < 2.5:
                time.sleep(0.25)


def camera_backend_candidates() -> list[Tuple[str, int]]:
    candidates: list[Tuple[str, int]] = []
    if os.name == "nt":
        candidates.extend(
            [
                ("DirectShow", getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)),
                ("MSMF", getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)),
            ]
        )
    candidates.append(("Default", cv2.CAP_ANY))
    return candidates


def open_camera(index: int) -> Tuple[Optional[cv2.VideoCapture], Optional[np.ndarray], str]:
    for backend_name, backend in camera_backend_candidates():
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        for _ in range(12):
            success, frame = cap.read()
            if success and frame is not None and frame.size:
                return cap, frame, backend_name
            time.sleep(0.05)

        cap.release()

    return None, None, ""


def encode_jpeg(frame: np.ndarray, quality: int = 85) -> Optional[bytes]:
    success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buffer.tobytes() if success else None


def status_frame(title: str, detail: str, width: int = 1280, height: int = 720) -> bytes:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (20, 28, 38)
    cv2.rectangle(frame, (0, 0), (width, 90), (8, 66, 123), -1)
    cv2.putText(frame, title, (36, 58), cv2.FONT_HERSHEY_DUPLEX, 1.25, (255, 255, 255), 2)
    cv2.putText(frame, detail, (36, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (210, 225, 238), 2)
    cv2.putText(
        frame,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        (36, height - 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (140, 165, 185),
        2,
    )
    encoded = encode_jpeg(frame, 80)
    return encoded or b""


def draw_label(
    frame: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: Tuple[int, int, int],
    scale: float,
    thickness: int,
) -> None:
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    top = max(0, y - text_h - 14)
    cv2.rectangle(frame, (x, top), (min(x + text_w + 12, frame.shape[1] - 1), y), color, -1)
    cv2.putText(
        frame,
        text,
        (x + 6, max(text_h + 4, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
    )


def process_camera_frame(
    frame: np.ndarray, last_snapshot_time: float
) -> Tuple[Optional[bytes], Optional[bytes], float]:
    rgb_frame = frame.copy()
    current_state = state.get_state()
    t_max = float(current_state["temperature"]["max"])
    t_center = float(current_state["temperature"]["center"])
    motion_detected = False
    scale = max(0.55, min(1.05, rgb_frame.shape[1] / 1280.0))
    thickness = max(1, int(round(scale * 2)))

    if model is not None:
        try:
            results = model.track(rgb_frame, persist=True, verbose=False, conf=0.25)
            boxes = results[0].boxes if results and results[0].boxes is not None else None
            if boxes is not None and len(boxes) > 0:
                motion_detected = True
                for box in boxes:
                    x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
                    cls = int(box.cls[0].item()) if box.cls is not None else -1
                    conf = float(box.conf[0].item()) if box.conf is not None else 0.0
                    label = model.names.get(cls, "Target") if hasattr(model.names, "get") else "Target"

                    box_color = (0, 0, 255) if t_center >= Config.TEMP_THRESHOLD_HIGH else (0, 180, 60)
                    if t_center >= Config.TEMP_THRESHOLD_HIGH and time.time() - last_snapshot_time > 10:
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = Config.SNAPSHOT_DIR / f"fever_alert_{stamp}.jpg"
                        cv2.imwrite(str(filename), rgb_frame)
                        print(f"[ALERT] Snapshot saved: {filename}")
                        last_snapshot_time = time.time()

                    cv2.rectangle(rgb_frame, (x1, y1), (x2, y2), box_color, max(2, thickness * 2))
                    draw_label(
                        rgb_frame,
                        x1,
                        y1,
                        f"{label} {conf:.2f} | T:{t_center:.1f} C",
                        box_color,
                        scale,
                        thickness,
                    )
        except Exception as exc:
            state.update_camera_status(True, f"Camera live; YOLO warning: {exc}")

    state.update_motion(motion_detected)

    cv2.putText(
        rgb_frame,
        f"Serial Max: {t_max:.1f} C   Center: {t_center:.1f} C",
        (24, max(36, int(46 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 255) if t_max >= Config.TEMP_THRESHOLD_HIGH else (40, 220, 90),
        thickness,
    )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    thermal_frame = cv2.applyColorMap(cv2.bitwise_not(gray), cv2.COLORMAP_JET)

    overlay_color = (0, 0, 255) if t_max >= Config.TEMP_THRESHOLD_HIGH else (40, 220, 90)
    cv2.putText(
        thermal_frame,
        "THERMAL VIEW",
        (24, max(40, int(48 * scale))),
        cv2.FONT_HERSHEY_DUPLEX,
        scale,
        (255, 255, 255),
        thickness,
    )
    cv2.putText(
        thermal_frame,
        f"Max: {t_max:.1f} C",
        (24, max(86, int(96 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        overlay_color,
        thickness,
    )
    cv2.putText(
        thermal_frame,
        f"Center: {t_center:.1f} C",
        (24, max(126, int(136 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.55, scale * 0.82),
        (255, 255, 255),
        thickness,
    )

    rgb_bytes = encode_jpeg(rgb_frame, 85)
    thermal_bytes = encode_jpeg(thermal_frame, 85)
    return rgb_bytes, thermal_bytes, last_snapshot_time


def vision_processing_engine() -> None:
    cap: Optional[cv2.VideoCapture] = None
    active_index: Optional[int] = None
    last_snapshot_time = 0.0

    while True:
        requested_index = state.get_camera_index()

        if cap is None or active_index != requested_index:
            if cap is not None:
                cap.release()
                cap = None

            state.update_camera_status(False, f"Opening camera {requested_index}...")
            cap, first_frame, backend_name = open_camera(requested_index)
            if cap is None or first_frame is None:
                message = f"Camera {requested_index} is not available"
                state.update_camera_status(False, message, "", 0, 0)
                placeholder = status_frame("Camera Offline", message)
                state.set_frames(placeholder, placeholder)
                state.update_motion(False)
                retry_started = time.time()
                while (
                    state.get_camera_index() == requested_index
                    and time.time() - retry_started < 2.0
                ):
                    time.sleep(0.2)
                continue

            active_index = requested_index
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            state.update_camera_status(
                True,
                f"Camera {requested_index} live",
                backend_name,
                width,
                height,
            )
            frame = first_frame
        else:
            success, frame = cap.read()
            if not success or frame is None:
                state.update_camera_status(False, f"Camera {active_index} read failed")
                cap.release()
                cap = None
                active_index = None
                time.sleep(0.5)
                continue

        rgb_bytes, thermal_bytes, last_snapshot_time = process_camera_frame(
            frame, last_snapshot_time
        )
        if rgb_bytes and thermal_bytes:
            state.set_frames(rgb_bytes, thermal_bytes)

        time.sleep(0.03)


threading.Thread(target=serial_monitor, daemon=True).start()
threading.Thread(target=vision_processing_engine, daemon=True).start()


def stream_generator(camera_type: str):
    while True:
        frame = state.get_frame(camera_type)
        if frame:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        time.sleep(0.03)


@app.route("/")
def index():
    return render_template("index_replacement.html")


@app.route("/video_feed_rgb")
def video_feed_rgb():
    return Response(stream_generator("rgb"), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/video_feed_thermal")
def video_feed_thermal():
    return Response(
        stream_generator("thermal"), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/data")
def api_data():
    return jsonify(state.get_state())


@app.route("/api/config")
def api_config():
    data = state.get_state()
    return jsonify(
        {
            "serial_port": data["serial"]["port"],
            "baud_rate": Config.BAUD_RATE,
            "camera_index": data["camera"]["index"],
            "thresholds": data["thresholds"],
        }
    )


@app.route("/api/serial/ports")
def api_serial_ports():
    return jsonify(
        {
            "ports": get_available_serial_ports(),
            "selected": state.get_serial_port(),
            "baud_rate": Config.BAUD_RATE,
        }
    )


@app.route("/api/serial/port", methods=["POST"])
def api_set_serial_port():
    payload = request.get_json(silent=True) or request.form
    try:
        port = normalize_com_port(payload.get("port") or payload.get("com") or payload.get("number"))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    state.set_serial_port(port)
    return jsonify({"ok": True, "port": port, "message": f"Connecting to {port}"})


@app.route("/api/cameras")
def api_cameras():
    selected = state.get_camera_index()
    max_index = min(max(int(request.args.get("max", 5)), 0), 20)
    cameras = [{"index": index, "label": f"Camera {index}"} for index in range(max_index + 1)]
    return jsonify({"cameras": cameras, "selected": selected})


@app.route("/api/camera", methods=["POST"])
def api_set_camera():
    payload = request.get_json(silent=True) or request.form
    try:
        index = normalize_camera_index(payload.get("index"))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    state.set_camera_index(index)
    return jsonify({"ok": True, "index": index, "message": f"Opening camera {index}"})


@app.route("/api/download_csv")
def download_csv():
    if Config.LOG_FILE.exists():
        return send_file(
            Config.LOG_FILE,
            mimetype="text/csv",
            as_attachment=True,
            download_name=f"medical_log_{datetime.now().strftime('%Y%m%d')}.csv",
        )
    return "No historical data available yet.", 404


if __name__ == "__main__":
    print("\n[SYSTEM] Starting Medical Dashboard on http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True, use_reloader=False)
