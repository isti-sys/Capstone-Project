import sys
import socket
import ipaddress
import os
import sqlite3
import queue
import threading
import json
import logging
from http.server import HTTPServer, BaseHTTPRequestHandler
import cv2
import numpy as np
import struct
import time
import re
import serial
from collections import deque
from pathlib import Path
from serial.tools import list_ports
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, 
                             QLabel, QFrame, QPushButton, QLineEdit, QComboBox,
                             QMessageBox)
from PyQt6.QtCore import Qt, pyqtSignal, QObject
from PyQt6.QtGui import QImage, QPixmap
from layout_behavior import should_use_split_view as should_use_split_view_logic
from frame_quality import (
    calculate_frame_quality,
    create_frame_database,
    store_frame,
)
from video_metrics import append_frame_timestamp, calculate_rolling_fps


MIN_VIDEO_FPS = 24
MAX_VIDEO_FPS = 30
VIDEO_FPS = 25
VIDEO_CHUNK_PAYLOAD_BYTES = 1100
VIDEO_JPEG_QUALITY = 40
TEXT_DATA_UDP_PORT = 5007
TEXT_DATA_INTERVAL_SECONDS = 1.0
FRAME_ID_MODULUS = 1_000_000
FRAME_QUALITY_DATA_DIR = Path(__file__).resolve().parent / "frame_quality_sessions"


def encode_text_telemetry_packet(payload):
    sent_bytes = 0
    seen_sizes = set()
    while sent_bytes not in seen_sizes:
        seen_sizes.add(sent_bytes)
        payload["sent_bytes"] = sent_bytes
        encoded_payload = json.dumps(payload).encode("utf-8")
        measured_sent_bytes = len(encoded_payload)
        if measured_sent_bytes == sent_bytes:
            return encoded_payload
        sent_bytes = measured_sent_bytes

    raise RuntimeError("Ukuran payload telemetri teks tidak dapat dihitung secara konsisten")


class GpsLocalServer:
    PORT = 8765
    _callback = None
    _started = False

    HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>GPS Robot Simulator</title>
  <style>
    body { font-family: Arial, sans-serif; background: #0f111a; color: #eee;
           display: flex; align-items: center; justify-content: center;
           min-height: 100vh; margin: 0; }
    .card { background: #1a1d2e; border-radius: 12px; padding: 32px 40px;
            text-align: center; max-width: 440px; width: 90%; }
    h2 { color: #ff5e62; }
    #status { color: #aaa; }
    #coords { color: #38bdf8; font-family: monospace; }
  </style>
</head>
<body>
<div class="card">
  <h2>GPS Robot Simulator</h2>
  <p>Izinkan akses lokasi browser untuk mengirim GPS live ke Base Station.</p>
  <p id="status">Meminta izin GPS...</p>
  <p id="coords"></p>
</div>
<script>
if (!navigator.geolocation) {
  document.getElementById('status').textContent = 'Browser tidak mendukung Geolocation.';
} else {
  navigator.geolocation.watchPosition(function(pos) {
    var lat = pos.coords.latitude;
    var lon = pos.coords.longitude;
    var accuracy = pos.coords.accuracy;
    document.getElementById('status').textContent = 'GPS live aktif';
    document.getElementById('coords').textContent =
      'Lat: ' + lat.toFixed(6) + ' | Lon: ' + lon.toFixed(6) +
      ' | ±' + Math.round(accuracy) + ' m';
    fetch('/location', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({lat: lat, lon: lon, accuracy: accuracy})
    }).catch(function() {
      document.getElementById('status').textContent = 'Gagal mengirim GPS ke server lokal.';
    });
  }, function(err) {
    var messages = {1: 'Izin lokasi ditolak.', 2: 'Posisi tidak tersedia.', 3: 'GPS timeout.'};
    document.getElementById('status').textContent =
      messages[err.code] || err.message;
  }, {enableHighAccuracy: true, timeout: 500, maximumAge: 0});
}
</script>
</body>
</html>"""

    @classmethod
    def start(cls, callback):
        if cls._started:
            return
        cls._callback = callback
        server = HTTPServer(("127.0.0.1", cls.PORT), cls._Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls._started = True

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path != "/":
                self.send_response(404)
                self.end_headers()
                return
            body = GpsLocalServer.HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/location":
                self.send_response(404)
                self.end_headers()
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                lat = float(data["lat"])
                lon = float(data["lon"])
                accuracy = float(data.get("accuracy", 0))
            except (KeyError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
                self.send_response(400)
                self.end_headers()
                return

            if GpsLocalServer._callback is not None:
                GpsLocalServer._callback(lat, lon, accuracy)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')


def calculate_encoded_frame_quality(reference, decoded):
    return calculate_frame_quality(reference, decoded)


def clamp_video_fps(fps):
    return max(MIN_VIDEO_FPS, min(MAX_VIDEO_FPS, int(fps)))


def next_video_frame_id(frame_id):
    return frame_id % FRAME_ID_MODULUS + 1


def merge_measured_metrics(*sources):
    merged = {}
    for source in sources:
        merged.update({
            key: value
            for key, value in source.items()
            if value is not None
        })
    return merged


def parse_sim7600_metrics(response):
    rssi_match = re.search(r"\+CSQ:\s*(\d+)\s*,", response)
    cesq_match = re.search(
        r"\+CESQ:\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*(\d+)\s*,\s*(\d+)",
        response,
    )
    rssi = None
    rsrq = None
    rsrp = None

    if rssi_match:
        csq = int(rssi_match.group(1))
        if 0 <= csq <= 31:
            rssi = -113 + 2 * csq
    if cesq_match:
        rsrq_value = int(cesq_match.group(1))
        rsrp_value = int(cesq_match.group(2))
        if 0 <= rsrq_value <= 34:
            rsrq = rsrq_value / 2.0 - 20.0
        if 0 <= rsrp_value <= 97:
            rsrp = rsrp_value - 140.0

    return {
        "rssi_dbm": rssi,
        "rsrq_db": rsrq,
        "rsrp_dbm": rsrp,
        "has_measurement": bool(rssi_match or cesq_match),
    }


def find_sim7600_at_port():
    for port in list_ports.comports():
        description = f"{port.description} {port.manufacturer or ''}".lower()
        if "at port" in description or ("simcom" in description and "port" in description):
            return port.device
    return ""

VIDEO_PACKET_HEADER_FORMAT = ">I H H I d Q Q Q"


class RobotWorker(QObject):
    local_frame = pyqtSignal(object)
    video_metrics_updated = pyqtSignal(float, float, int, int)
    session_finalized = pyqtSignal(bool, str)
    gps_updated = pyqtSignal(float, float, float)
    

    def __init__(self):
        super().__init__()
        self.tailscale_ip = os.getenv("TAILSCALE_BASESTATION_IP", "100.105.2.26").strip()
        self.target_ip = self.tailscale_ip
        self.sim7600_port = os.getenv("SIM7600_PORT", "").strip() or find_sim7600_at_port()
        self.sim7600_baudrate = int(os.getenv("SIM7600_BAUDRATE", "115200"))
        if not self.sim7600_port:
            logging.warning(
                "Port AT SIM7600 tidak terdeteksi; set SIM7600_PORT=COMx "
                "agar RSSI/RSRQ/RSRP dapat diukur."
            )
        self._sim7600_rssi_dbm = None
        self._sim7600_rsrq_db = None
        self._sim7600_rsrp_dbm = None
        self._sim7600_sample_time = None
        self._last_sim7600_rssi_time = 0.0
        self._sim7600_metrics_lock = threading.Lock()
        self.streaming_active = False
        self.running = True
        self._rtt_pending = {}
        self._rtt_lock = threading.Lock()
        self._video_session_id = time.time_ns()
        self._text_packet_sequence = 0
        self._video_packet_sequence = 1
        self._video_frame_id = 1
        self._video_send_socket = None
        self._video_send_socket_family = None
        self._video_send_destination = None
        self._video_send_target_ip = None
        self._session_reference_db = None
        self._session_reference_path = None
        self._session_recording_lock = threading.Lock()
        self._reference_frame_queue = None
        self._reference_writer_thread = None
        self._reference_writer_error = None
        self._performance_lock = threading.Lock()
        self._performance_samples = {}
        self.session_recording_pending = False
        self._realtime_measurements_enabled = True
        self.current_gps = {"lat": None, "lon": None, "accuracy": None}
        self._gps_lock = threading.Lock()

    def on_gps_received(self, lat, lon, accuracy):
        with self._gps_lock:
            self.current_gps = {"lat": lat, "lon": lon, "accuracy": accuracy}
        self.gps_updated.emit(lat, lon, accuracy)

    def begin_video_session(self):
        if (
            self.streaming_active
            or self.session_recording_pending
        ):
            raise RuntimeError("Perekaman sesi video sebelumnya belum selesai")

        session_id = time.time_ns()
        FRAME_QUALITY_DATA_DIR.mkdir(exist_ok=True)
        database_path = FRAME_QUALITY_DATA_DIR / f"reference_{session_id}.sqlite3"
        connection = create_frame_database(database_path)
        reference_frame_queue = queue.Queue()
        reference_writer = threading.Thread(
            target=self._write_reference_frames,
            args=(connection, reference_frame_queue, session_id),
            name=f"reference-writer-{session_id}",
            daemon=True,
        )
        with self._session_recording_lock:
            self._video_session_id = session_id
            self._video_packet_sequence = 1
            self._video_frame_id = 1
            self._session_reference_db = connection
            self._session_reference_path = database_path
            self._reference_frame_queue = reference_frame_queue
            self._reference_writer_thread = reference_writer
            self._reference_writer_error = None
            self._performance_samples = {}
            self.session_recording_pending = False
            self.streaming_active = True
        reference_writer.start()
        return session_id

    def _record_performance_sample(self, stage, duration_ms):
        return

    def _log_performance_summary(self):
        return

    def _write_reference_frames(self, connection, frame_queue, session_id):
        while True:
            item = frame_queue.get()
            try:
                if item is None:
                    return
                frame_id, frame = item
                started_at = time.perf_counter()
                store_frame(connection, frame_id, frame)
                self._record_performance_sample(
                    "reference_png_save",
                    (time.perf_counter() - started_at) * 1000.0,
                )
            except (OSError, RuntimeError, sqlite3.Error, ValueError, cv2.error) as error:
                with self._session_recording_lock:
                    self._reference_writer_error = error
                logging.exception(
                    "Gagal menyimpan frame referensi %s pada sesi %s",
                    item[0] if item is not None else "unknown",
                    session_id,
                )
            finally:
                frame_queue.task_done()

    def _queue_reference_frame(self, frame_id, frame):
        with self._session_recording_lock:
            frame_queue = self._reference_frame_queue
            writer_error = self._reference_writer_error
        if frame_queue is None:
            raise RuntimeError("Antrean frame referensi tidak tersedia")
        if writer_error is not None:
            return False
        started_at = time.perf_counter()
        frame_queue.put_nowait((frame_id, frame.copy()))
        self._record_performance_sample(
            "reference_queue_wait",
            (time.perf_counter() - started_at) * 1000.0,
        )
        return True

    def _finish_reference_writer(self, frame_queue, writer_thread):
        if frame_queue is None or writer_thread is None:
            return
        frame_queue.put(None)
        frame_queue.join()
        writer_thread.join()
        with self._session_recording_lock:
            error = self._reference_writer_error
            self._reference_frame_queue = None
            self._reference_writer_thread = None
        if error is not None:
            raise RuntimeError(
                "Perekaman frame sumber tidak lengkap."
            ) from error

    def end_video_session(self):
        with self._session_recording_lock:
            if self.streaming_active:
                self.streaming_active = False
                self.session_recording_pending = True

    def _finalize_video_session(self):
        with self._session_recording_lock:
            if not self.session_recording_pending:
                return
            connection = self._session_reference_db
            database_path = self._session_reference_path
            session_id = self._video_session_id
            frame_queue = self._reference_frame_queue
            writer_thread = self._reference_writer_thread
            self._session_reference_db = None
            self._session_reference_path = None

        try:
            if connection is None or database_path is None:
                raise RuntimeError("Rekaman frame lokal tidak tersedia")
            self._finish_reference_writer(frame_queue, writer_thread)
            connection.commit()
            connection.close()
            connection = None
            self.session_finalized.emit(
                True,
                f"Rekaman sumber sesi {session_id} tersimpan di {database_path}. "
                "Salin file ini secara manual ke komputer Base Station untuk "
                "menghitung PSNR/SSIM secara offline.",
            )
        except (OSError, RuntimeError, sqlite3.Error) as error:
            logging.exception("Gagal menyimpan rekaman frame sesi %s", session_id)
            if connection is not None:
                try:
                    connection.commit()
                except sqlite3.Error:
                    pass
                try:
                    connection.close()
                except sqlite3.Error:
                    pass
            self.session_finalized.emit(False, str(error))
        finally:
            with self._session_recording_lock:
                self.session_recording_pending = False

    def _send_to_target(self, payload, port):
        try:
            family, _, _, _, destination = socket.getaddrinfo(
                self.target_ip, port, socket.AF_UNSPEC, socket.SOCK_DGRAM
            )[0]
            with socket.socket(family, socket.SOCK_DGRAM) as sock:
                sock.sendto(payload, destination)
            return True
        except OSError:
            return False

    def _send_video_datagram(self, payload):
        try:
            if self._video_send_target_ip != self.target_ip:
                family, _, _, _, destination = socket.getaddrinfo(
                    self.target_ip,
                    9999,
                    socket.AF_UNSPEC,
                    socket.SOCK_DGRAM,
                )[0]
                if (
                    self._video_send_socket is None
                    or self._video_send_socket_family != family
                ):
                    if self._video_send_socket is not None:
                        self._video_send_socket.close()
                    self._video_send_socket = socket.socket(
                        family,
                        socket.SOCK_DGRAM,
                    )
                    self._video_send_socket_family = family
                self._video_send_destination = destination
                self._video_send_target_ip = self.target_ip

            return (
                self._video_send_socket.sendto(
                    payload,
                    self._video_send_destination,
                )
                == len(payload)
            )
        except OSError:
            logging.exception("Gagal mengirim datagram video ke %s", self.target_ip)
            return False

    def _close_video_send_socket(self):
        if self._video_send_socket is not None:
            self._video_send_socket.close()
            self._video_send_socket = None
            self._video_send_socket_family = None
            self._video_send_destination = None
            self._video_send_target_ip = None

    def _track_packet(self, stream, packet_number, metrics=None):
        with self._rtt_lock:
            now = time.monotonic()
            stale_keys = [
                key for key, pending in self._rtt_pending.items()
                if now - pending["sent_at"] > 10.0
            ]
            for key in stale_keys:
                del self._rtt_pending[key]
            self._rtt_pending[(stream, packet_number)] = {
                "sent_at": now,
                "sent_wall_time": time.time(),
                "metrics": metrics or {},
            }

    def _get_sim7600_metrics(self):
        now = time.time()
        if now - self._last_sim7600_rssi_time < 2.0:
            return {
                "rssi_dbm": self._sim7600_rssi_dbm,
                "rsrq_db": self._sim7600_rsrq_db,
                "rsrp_dbm": self._sim7600_rsrp_dbm,
                "signal_sample_time_unix": self._sim7600_sample_time,
            }
        self._last_sim7600_rssi_time = now
        if not self.sim7600_port:
            return {
                "rssi_dbm": None,
                "rsrq_db": None,
                "rsrp_dbm": None,
                "signal_sample_time_unix": None,
            }
        try:
            with serial.Serial(self.sim7600_port, self.sim7600_baudrate, timeout=1.0) as modem:
                modem.reset_input_buffer()
                modem.write(b"AT+CSQ\r\n")
                csq_response = modem.read_until(b"OK\r\n").decode(errors="ignore")
                modem.write(b"AT+CESQ\r\n")
                cesq_response = modem.read_until(b"OK\r\n").decode(errors="ignore")
            response = csq_response + cesq_response
            self._sim7600_rssi_dbm = None
            self._sim7600_rsrq_db = None
            self._sim7600_rsrp_dbm = None
            parsed_metrics = parse_sim7600_metrics(response)
            self._sim7600_rssi_dbm = parsed_metrics["rssi_dbm"]
            self._sim7600_rsrq_db = parsed_metrics["rsrq_db"]
            self._sim7600_rsrp_dbm = parsed_metrics["rsrp_dbm"]
            if not parsed_metrics["has_measurement"]:
                logging.warning("SIM7600 tidak mengembalikan metrik sinyal yang valid")
            else:
                self._sim7600_sample_time = now
        except (OSError, ValueError, serial.SerialException):
            self._sim7600_rssi_dbm = None
            self._sim7600_rsrq_db = None
            self._sim7600_rsrp_dbm = None
            self._sim7600_sample_time = None
            logging.exception("Gagal membaca metrik sinyal dari SIM7600")
        return {
            "rssi_dbm": self._sim7600_rssi_dbm,
            "rsrq_db": self._sim7600_rsrq_db,
            "rsrp_dbm": self._sim7600_rsrp_dbm,
            "signal_sample_time_unix": self._sim7600_sample_time,
        }

    def _report_rtt(self, stream, packet_number, metrics):
        with self._rtt_lock:
            pending = self._rtt_pending.pop((stream, packet_number), None)
        if pending is None:
            return
        sent_at = pending["sent_at"]
        frame_ack_round_trip_ms = (time.monotonic() - sent_at) * 1000.0
        payload = {
            "type": "rtt",
            "stream": stream,
            "packet_number": packet_number,
            "frame_ack_round_trip_ms": frame_ack_round_trip_ms,
            "latency_ms": frame_ack_round_trip_ms / 2.0,
            "send_time": pending["sent_wall_time"],
            **merge_measured_metrics(
                self._get_locked_sim7600_metrics(),
                pending["metrics"],
                metrics,
            ),
        }
        self._send_to_target(json.dumps(payload).encode("utf-8"), 5006)

    def _get_locked_sim7600_metrics(self):
        with self._sim7600_metrics_lock:
            return self._get_sim7600_metrics()

    def start_listeners(self):
        threading.Thread(target=self._command_listener, daemon=True).start()
        threading.Thread(target=self._text_data_streamer, daemon=True).start()
        threading.Thread(target=self._video_streamer, daemon=True).start()

    def _text_data_streamer(self):
        active_session_id = None
        next_send_at = 0.0

        while self.running:
            if not self.streaming_active:
                time.sleep(0.1)
                continue

            session_id = self._video_session_id
            if session_id != active_session_id:
                active_session_id = session_id
                self._text_packet_sequence = 0
                next_send_at = time.monotonic()

            now = time.monotonic()
            if now < next_send_at:
                time.sleep(min(next_send_at - now, 0.1))
                continue

            self._text_packet_sequence += 1
            packet_number = self._text_packet_sequence
            phase = (packet_number - 1) % 10
            payload = {
                "type": "telemetry",
                "stream": "text",
                "data_source": "dummy",
                "network_session_id": session_id,
                "packet_number": packet_number,
                "send_time": time.time(),
                "seq": packet_number,
                "rssi": -70 + phase,
                "lat": -6.2 + phase * 0.00001,
                "lon": 106.8 + phase * 0.00001,
                "mx": 0.1 * phase,
                "my": 0.2 * phase,
                "mz": 9.8,
                "heading": (phase * 18) % 360,
                "dist_cm": 100 + phase,
                "bumper": 0,
                "gx": 0.01 * phase,
                "gy": 0.02 * phase,
                "gz": 0.03 * phase,
                "ax": 0.1 * phase,
                "ay": 0.2 * phase,
                "az": 9.8,
                "dt": int(TEXT_DATA_INTERVAL_SECONDS * 1000),
                "packetCount": packet_number,
            }
            with self._gps_lock:
                gps = dict(self.current_gps)
            if gps["lat"] is not None:
                payload["data_source"] = "live_gps"
                payload["gps"] = gps
                payload["lat"] = gps["lat"]
                payload["lon"] = gps["lon"]
            else:
                payload["gps"] = None
            payload.update(self._get_locked_sim7600_metrics())
            encoded_payload = encode_text_telemetry_packet(payload)
            if not self._send_to_target(
                encoded_payload,
                TEXT_DATA_UDP_PORT,
            ):
                logging.warning(
                    "Gagal mengirim data teks ke %s:%s",
                    self.target_ip,
                    TEXT_DATA_UDP_PORT,
                )

            next_send_at += TEXT_DATA_INTERVAL_SECONDS
            if next_send_at <= now:
                next_send_at = now + TEXT_DATA_INTERVAL_SECONDS

    def _command_listener(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("0.0.0.0", 5005))
        while self.running:
            try:
                data, _ = sock.recvfrom(1024)
                try:
                    payload = json.loads(data.decode("utf-8"))
                    if payload.get("cmd") == "ACK":
                        stream = payload.get("stream")
                        packet_number = payload.get("packet_number")
                        if stream and packet_number is not None:
                            ack_metrics = {
                                key: payload.get(key)
                                for key in (
                                    "frame_loss_pct", "frame_loss_count",
                                    "frame_expected_count", "frame_received_count",
                                    "frame_interval_expected_count",
                                    "frame_interval_received_count",
                                    "frame_interval_loss_count",
                                    "frame_interval_loss_pct",
                                    "jitter_ms",
                                    "throughput_kbps",
                                    "network_packet_loss_pct",
                                    "network_packets_sent",
                                    "network_packets_received",
                                    "network_packets_lost",
                                    "network_interval_packets_sent",
                                    "network_interval_packets_received",
                                    "network_interval_packets_lost",
                                    "network_interval_packet_loss_pct",
                                    "frame_duration_ms", "psnr_db", "ssim",
                                    "frame_send_time", "frame_receive_time",
                                    "send_fps", "send_width", "send_height",
                                    "send_bitrate_kbps",
                                    "receive_fps", "receive_width", "receive_height",
                                    "receive_bitrate_kbps", "signal_sample_time_unix"
                                )
                            }
                            self._report_rtt(
                                stream,
                                packet_number,
                                {
                                    key: value
                                    for key, value in ack_metrics.items()
                                    if value is not None
                                },
                            )
                except json.JSONDecodeError:
                    logging.warning("Menerima perintah/ACK dengan JSON tidak valid")
            except OSError:
                logging.exception("Kesalahan pada listener perintah")

    def _video_streamer(self):
        cap = cv2.VideoCapture(0)
        camera_available = cap.isOpened()
        target_fps = clamp_video_fps(VIDEO_FPS)

        if camera_available:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            cap.set(cv2.CAP_PROP_FPS, target_fps)

        chunk_size = VIDEO_CHUNK_PAYLOAD_BYTES
        header_format = VIDEO_PACKET_HEADER_FORMAT
        send_frame_timestamps = deque()
        bitrate_measurement_started = time.monotonic()
        measured_bytes = 0
        send_fps = None
        send_bitrate_kbps = None

        while self.running:
            start_time = time.monotonic()

            if self.streaming_active:
                if camera_available:
                    stage_started_at = time.perf_counter()
                    ret, frame = cap.read()
                    self._record_performance_sample(
                        "camera_read",
                        (time.perf_counter() - stage_started_at) * 1000.0,
                    )
                else:
                    ret = True
                    frame = np.zeros((240, 320, 3), dtype=np.uint8)
                    cv2.putText(
                        frame,
                        "SIMULATED VIDEO",
                        (45, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                if ret:
                    frame_started_at = time.perf_counter()
                    with self._session_recording_lock:
                        fid = self._video_frame_id
                    self.local_frame.emit(frame.copy())
                    try:
                        self._queue_reference_frame(fid, frame)
                    except (OSError, RuntimeError, sqlite3.Error, ValueError):
                        logging.exception(
                            "Gagal mengantrekan frame referensi %s",
                            fid,
                        )
                    stage_started_at = time.perf_counter()
                    encoded, image = cv2.imencode(
                        ".jpg",
                        frame,
                        [cv2.IMWRITE_JPEG_QUALITY, VIDEO_JPEG_QUALITY]
                    )
                    self._record_performance_sample(
                        "jpeg_encode",
                        (time.perf_counter() - stage_started_at) * 1000.0,
                    )

                    if encoded:
                        data = image.tobytes()
                        height, width = frame.shape[:2]
                        self._track_packet(
                            "video",
                            fid,
                            {
                                "send_fps": send_fps,
                                "send_width": width,
                                "send_height": height,
                                "send_bitrate_kbps": send_bitrate_kbps,
                                "network_session_id": self._video_session_id,
                            },
                        )
                        total_chunks = max(
                            1,
                            (len(data) + chunk_size - 1) // chunk_size
                        )
                        frame_bytes_sent = 0
                        frame_fully_sent = True
                        send_started_at = time.perf_counter()

                        for idx in range(total_chunks):
                            begin = idx * chunk_size
                            end = min(begin + chunk_size, len(data))
                            chunk = data[begin:end]
                            packet_sequence = self._video_packet_sequence
                            session_packets_sent_so_far = packet_sequence

                            header = struct.pack(
                                header_format,
                                fid,
                                total_chunks,
                                idx,
                                len(chunk),
                                time.time(),
                                self._video_session_id,
                                packet_sequence,
                                session_packets_sent_so_far,
                            )

                            if self._send_video_datagram(header + chunk):
                                frame_bytes_sent += len(chunk)
                            else:
                                frame_fully_sent = False
                            self._video_packet_sequence += 1
                        self._record_performance_sample(
                            "udp_send",
                            (time.perf_counter() - send_started_at) * 1000.0,
                        )

                        measured_bytes += frame_bytes_sent
                        if frame_fully_sent:
                            measurement_now = time.monotonic()
                            append_frame_timestamp(
                                send_frame_timestamps,
                                measurement_now,
                            )
                            send_fps = calculate_rolling_fps(
                                send_frame_timestamps,
                                measurement_now,
                            )
                        measurement_now = time.monotonic()
                        measurement_duration = (
                            measurement_now - bitrate_measurement_started
                        )
                        if measurement_duration >= 1.0:
                            send_bitrate_kbps = (
                                measured_bytes * 8 / measurement_duration / 1000.0
                            )
                            measured_bytes = 0
                            bitrate_measurement_started = measurement_now
                        if self._realtime_measurements_enabled:
                            self.video_metrics_updated.emit(
                                float(send_fps) if send_fps is not None else 0.0,
                                float(send_bitrate_kbps) if send_bitrate_kbps is not None else 0.0,
                                width,
                                height,
                            )
                        self._log_performance_summary()

                        with self._session_recording_lock:
                            self._video_frame_id = next_video_frame_id(fid)
                        self._record_performance_sample(
                            "frame_pipeline",
                            (time.perf_counter() - frame_started_at) * 1000.0,
                        )
            else:
                bitrate_measurement_started = time.monotonic()
                send_frame_timestamps.clear()
                measured_bytes = 0
                send_fps = None
                send_bitrate_kbps = None
                self._finalize_video_session()

            delay = (1.0 / target_fps) - (time.monotonic() - start_time)

            if delay > 0:
                time.sleep(delay)

        self._finalize_video_session()
        if camera_available:
            cap.release()
        self._close_video_send_socket()

class RobotSimulatorGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("● SIMULATOR ROBOT (Client)")
        screen = QApplication.primaryScreen().availableGeometry()
        half_width = screen.width() // 2
        self.setWindowState(Qt.WindowState.WindowNoState)
        self.setGeometry(screen.x(), screen.y(), half_width, screen.height())
        self.resize(half_width, screen.height())
        self.setMinimumSize(320, 360)
        self._camera_only_threshold = 600
        self._camera_only_mode = False
        self._layout_ready = False
        self._allow_close_after_session = False
        self.setStyleSheet("""
            QWidget { background-color: #121214; color: white; font-family: Arial; }
            QFrame { background-color: #1e1e24; border-radius: 8px; padding: 10px; border: 1px solid #2d2d35; }
            QLabel { font-size: 13px; }
            QPushButton { font-weight: bold; font-size: 13px; border-radius: 6px; }
            QLineEdit { background-color: #2d2d35; border: 1px solid #38bdf8; color: white; padding: 5px; border-radius: 4px;}
            QComboBox { background-color: #2d2d35; border: 1px solid #38bdf8; color: white; padding: 4px; border-radius: 4px; }
        """)

        self.worker = RobotWorker()
        self._build_ui()
        self._restore_full_view()
        self.worker.local_frame.connect(self._on_local_frame)
        self.worker.video_metrics_updated.connect(self._on_video_metrics_updated)
        self.worker.session_finalized.connect(self._on_session_finalized)
        self.worker.gps_updated.connect(self._on_gps_updated)
        try:
            GpsLocalServer.start(callback=self.worker.on_gps_received)
        except OSError:
            logging.exception("Gagal memulai server GPS lokal pada port %s", GpsLocalServer.PORT)
            self.lbl_gps.setText(
                f"<b>📍 GPS:</b> Server lokal gagal dimulai pada port {GpsLocalServer.PORT}"
            )
            self.lbl_gps.setStyleSheet("color: #f97316; font-size: 11px;")
        self.worker.start_listeners()
        self._close_after_session = False

    def should_use_split_view(self, width):
        return should_use_split_view_logic(width, self._camera_only_threshold)

    def _apply_split_layout(self):
        use_split = self.should_use_split_view(self.width())
        if use_split:
            self._enable_camera_only_view()
        else:
            self._restore_full_view()

    def _enable_camera_only_view(self):
        for widget in getattr(self, "_full_ui_widgets", []):
            if widget is not self.lbl_local_video:
                widget.hide()
        self.content_layout.setStretch(0, 0)
        self.content_layout.setStretch(1, 1)
        self.lbl_local_video.setText("Menunggu kamera...")
        self.lbl_local_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_local_video.setStyleSheet(
            "background-color: #0b0c10; color: #aaaaaa; border: none;"
        )
        self.lbl_local_video.setMinimumSize(1, 1)
        self._camera_only_mode = True

    def _restore_full_view(self):
        for widget in getattr(self, "_full_ui_widgets", []):
            widget.show()
        self.content_layout.setStretch(0, 1)
        self.content_layout.setStretch(1, 1)
        self.lbl_local_video.setStyleSheet("background-color: #0b0c10; color: #aaaaaa; border: 1px solid #2d2d35;")
        self._camera_only_mode = False

    def _build_camera_only_ui(self):
        layout = QVBoxLayout(self)
        self.lbl_local_video = QLabel("Menunggu kamera...")
        self.lbl_local_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_local_video.setStyleSheet(
            "background-color: #0b0c10; color: #aaaaaa; border: none;"
        )
        layout.addWidget(self.lbl_local_video, 1)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        self._full_ui_widgets = []

        lbl_header = QLabel(" SIMULATOR ROBOT MOBILE", alignment=Qt.AlignmentFlag.AlignCenter)
        lbl_header.setStyleSheet("font-size: 16px; font-weight: bold; color: #ff5e62; margin-bottom: 5px;")
        layout.addWidget(lbl_header)
        self._full_ui_widgets.append(lbl_header)

        content_layout = QHBoxLayout()
        self.content_layout = content_layout
        control_layout = QVBoxLayout()
        camera_layout = QVBoxLayout()
        layout.addLayout(content_layout, 1)
        content_layout.addLayout(control_layout, 1)
        content_layout.addLayout(camera_layout, 1)

        # ── TARGET BASE STATION ──
        frame_ip = QFrame()
        layout_ip = QVBoxLayout(frame_ip)
        row_mode = QHBoxLayout()
        row_mode.addWidget(QLabel("Mode koneksi:"))
        self.combo_connection = QComboBox()
        self.combo_connection.addItem("Lokal", "127.0.0.1")
        self.combo_connection.addItem("Tailscale", self.worker.tailscale_ip)
        self.combo_connection.setCurrentIndex(1)
        self.combo_connection.currentIndexChanged.connect(self._ubah_mode_koneksi)
        row_mode.addWidget(self.combo_connection)
        layout_ip.addLayout(row_mode)
        self._full_ui_widgets.append(frame_ip)

        row_ip = QHBoxLayout()
        row_ip.addWidget(QLabel("IP Base Station (Tujuan):"))
        self.input_ip = QLineEdit(self.worker.target_ip)
        self.input_ip.setPlaceholderText("127.0.0.1 atau IP Tailscale, mis. 100.x.x.x")
        row_ip.addWidget(self.input_ip)
        layout_ip.addLayout(row_ip)
        control_layout.addWidget(frame_ip)

        self.btn_toggle_stream = QPushButton("▶ MULAI VIDEO + DATA")
        self.btn_toggle_stream.setStyleSheet("background-color: #22c55e; color: white; height: 45px;")
        self.btn_toggle_stream.clicked.connect(self._toggle_robot_streaming)
        self._full_ui_widgets.append(self.btn_toggle_stream)
        control_layout.addWidget(self.btn_toggle_stream)

        self.lbl_gps = QLabel(
            "<b>📍 GPS:</b> Belum ada data — buka http://localhost:8765 di browser"
        )
        self.lbl_gps.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        self._full_ui_widgets.append(self.lbl_gps)
        control_layout.addWidget(self.lbl_gps)

        camera_label = QLabel("<b>📷 Preview Kamera</b>", styleSheet="color: #38bdf8;")
        self._full_ui_widgets.append(camera_label)
        camera_layout.addWidget(camera_label)
        self.lbl_local_video = QLabel("Tekan MULAI VIDEO + DATA untuk memulai")
        self.lbl_local_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_local_video.setFixedSize(480, 360)
        self.lbl_local_video.setStyleSheet("background-color: #0b0c10; color: #aaaaaa; border: 1px solid #2d2d35;")
        self._full_ui_widgets.append(self.lbl_local_video)
        camera_layout.addWidget(self.lbl_local_video, 1)

        metrics_frame = QFrame()
        metrics_layout = QVBoxLayout(metrics_frame)
        metrics_title = QLabel(
            "<b>Informasi Video Terkirim</b>",
            styleSheet="color: #38bdf8;",
        )
        metrics_layout.addWidget(metrics_title)

        metric_values_layout = QHBoxLayout()
        self.lbl_video_fps = QLabel("FPS\n-- frame/s", alignment=Qt.AlignmentFlag.AlignCenter)
        self.lbl_video_bitrate = QLabel(
            "Bitrate\n-- kbit/s",
            alignment=Qt.AlignmentFlag.AlignCenter,
        )
        self.lbl_video_resolution = QLabel(
            "Resolusi\n-- × --",
            alignment=Qt.AlignmentFlag.AlignCenter,
        )
        for label in (
            self.lbl_video_fps,
            self.lbl_video_bitrate,
            self.lbl_video_resolution,
        ):
            label.setStyleSheet(
                "background-color: #0b0c10; border-radius: 6px; "
                "padding: 10px; font-size: 14px;"
            )
            metric_values_layout.addWidget(label, 1)
        metrics_layout.addLayout(metric_values_layout)
        camera_layout.addWidget(metrics_frame)


    def showEvent(self, event):
        super().showEvent(event)
        self._layout_ready = True

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._layout_ready:
            self._apply_split_layout()

    def _toggle_robot_streaming(self):
        if not self.worker.streaming_active:
            if self.worker.session_recording_pending:
                return
            target_ip = self.input_ip.text().strip()

            try:
                ipaddress.ip_address(target_ip)
            except ValueError:
                self.btn_toggle_stream.setText("IP tujuan tidak valid")
                return

            self.worker.target_ip = target_ip
            try:
                self.worker.begin_video_session()
            except (OSError, RuntimeError, sqlite3.Error) as error:
                logging.exception("Gagal memulai rekaman frame referensi")
                QMessageBox.warning(
                    self,
                    "Gagal memulai sesi video",
                    f"Rekaman frame referensi tidak dapat dimulai: {error}",
                )
                return
            self.input_ip.setEnabled(False)
            self._reset_video_metrics()

            self.btn_toggle_stream.setText("⏹ HENTIKAN VIDEO + DATA")
            self.btn_toggle_stream.setStyleSheet(
                "background-color: #ef4444; color: white; height: 45px;"
            )
        else:
            self.worker.end_video_session()
            self.btn_toggle_stream.setEnabled(False)
            self.btn_toggle_stream.setText("Menyimpan frame lokal...")

    def _on_session_finalized(self, success, message):
        self.input_ip.setEnabled(True)
        self.btn_toggle_stream.setEnabled(True)
        self.btn_toggle_stream.setText("▶ MULAI VIDEO + DATA")
        self.btn_toggle_stream.setStyleSheet(
            "background-color: #22c55e; color: white; height: 45px;"
        )
        if not success:
            QMessageBox.warning(
                self,
                "Gagal menyimpan sesi",
                message,
            )
            if self._close_after_session:
                self._close_after_session = False
                return
        if self._close_after_session:
            self._close_after_session = False
            self.worker.running = False
            self._allow_close_after_session = True
            self.close()
            return
        if success:
            QMessageBox.information(self, "Rekaman lokal tersimpan", message)

    def _ubah_mode_koneksi(self, index):
        default_ip = self.combo_connection.itemData(index)
        self.input_ip.setText(default_ip)
        self.worker.target_ip = default_ip

    def _reset_video_metrics(self):
        self.lbl_video_fps.setText("FPS\n-- frame/s")
        self.lbl_video_bitrate.setText("Bitrate\n-- kbit/s")
        self.lbl_video_resolution.setText("Resolusi\n-- × --")

    def _on_video_metrics_updated(self, fps, bitrate_kbps, width, height):
        self.lbl_video_fps.setText(f"FPS terkirim\n{fps:.1f} frame/s")
        self.lbl_video_bitrate.setText(f"Bitrate terkirim\n{bitrate_kbps:.1f} kbit/s")
        self.lbl_video_resolution.setText(f"Resolusi terkirim\n{width} × {height}")

    def _on_gps_updated(self, lat, lon, accuracy):
        self.lbl_gps.setText(
            f"<b>📍 GPS:</b> Lat {lat:.6f}, Lon {lon:.6f} "
            f"(±{accuracy:.0f} m) — dikirim ke Base Station"
        )
        self.lbl_gps.setStyleSheet("color: #22c55e; font-size: 11px;")

    def _on_local_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(image)
        scaled = pixmap.scaled(
            self.lbl_local_video.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_local_video.setPixmap(scaled)
        self.lbl_local_video.setText("")

    def closeEvent(self, event):
        if self._allow_close_after_session:
            event.accept()
            return
        if self.worker.streaming_active:
            self._close_after_session = True
            self.worker.end_video_session()
            event.ignore()
            return
        if self.worker.session_recording_pending:
            self._close_after_session = True
            event.ignore()
            return
        self.worker.running = False
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RobotSimulatorGUI()
    window.show()
    sys.exit(app.exec())