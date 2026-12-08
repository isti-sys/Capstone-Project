#guimain.py

import sys
import csv
import os
import threading
import queue
import socket
import json
import struct
import logging
import hashlib
import sqlite3
import time
import math
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import serial
import serial.tools.list_ports

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False

if CV2_AVAILABLE:
    from frame_quality import create_frame_database, store_frame
    from video_metrics import append_frame_timestamp, calculate_rolling_fps

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QRadioButton, QPushButton, QButtonGroup,
    QComboBox, QScrollArea, QFrame, QSizePolicy, QStackedWidget
)
from PyQt6.QtGui import QPainter, QColor, QPen, QBrush, QPolygon, QImage, QPixmap
from PyQt6.QtCore import (
    QUrl, QPoint, Qt, QTimer,
    QPropertyAnimation, QRect, QEasingCurve
)
from PyQt6.QtWebEngineCore import QWebEngineSettings
from PyQt6.QtWebEngineWidgets import QWebEngineView

# Palet warna
PRIMARY      = "#120078"
BG_APP       = "#E8E8EC"
BG_CARD      = "#FFFFFF"
BORDER       = "#E0E0E8"
WHITE        = "#FFFFFF"
FG_TITLE     = "#FFFFFF"
FG_LABEL     = "#1565C0"
FG_VALUE     = "#111111"
FG_MUTED     = "#888888"
TOPBAR_MUTED = "#C9C3E8"

GREEN_OK  = "#00C853"
RED_ALERT = "#E53935"
BLUE_ACC  = "#1565C0"
COLOR_OK   = "#00C853"
COLOR_BAD  = "#E53935"
COLOR_WARN = "#F57C00"

BTN_BG       = "#3730A3"
BTN_BG_HOVER = "#4C3FC4"

BUMPER_OK_BG  = "#E8F8EE"
BUMPER_BAD_BG = "#FDEAEA"

ALERT_STYLES = {
    "success": ("#E8F8EE", "#00C853"),
    "info":    ("#EAF2FF", "#1565C0"),
    "warn":    ("#FFF6E8", "#F57C00"),
    "danger":  ("#FDEAEA", "#E53935"),
}

# =========================================================
# Konfigurasi serial dashboard 
BAUD_RATE = 115200
FIELDS_EXPECTED = 20

FIELD_NAMES = [
    "seq", "rssi", "snr", "lat", "lon", "mx", "my", "mz", "heading",
    "dist_cm", "bumper", "gx", "gy", "gz", "ax", "ay", "az", "dt",
    "packetCount"
]
TEXT_DATA_FIELD_NAMES = [field for field in FIELD_NAMES if field != "snr"]
TEXT_DATA_CSV_FIELDS = [
    "network_session_id", "packet_number", "send_time", "receive_time",
    "data_source", *TEXT_DATA_FIELD_NAMES,
    "rssi_dbm", "rsrp_dbm", "rsrq_db", "signal_sample_time_unix",
    "sent_bytes", "received_bytes", "latency_ms", "jitter_ms", "throughput_kbps",
    "packet_loss_pct", "network_packets_sent", "network_packets_received",
    "network_packets_lost", "network_interval_packets_sent",
    "network_interval_packets_received", "network_interval_packets_lost",
    "network_interval_packet_loss_pct",
]
TEXT_DATA_CSV_DECIMALS = {
    "latency_ms": 3,
    "jitter_ms": 3,
    "throughput_kbps": 3,
    "packet_loss_pct": 2,
    "network_interval_packet_loss_pct": 2,
}

MAX_DIST_CM = 400

DEFAULT_PORT_CANDIDATES = ['/tmp/ttyGPS_gui', '/dev/ttyACM0', '/dev/ttyUSB0']
DATA_UDP_PORT = 5006
VIDEO_UDP_PORT = 9999
TEXT_DATA_UDP_PORT = 5007
VIDEO_PACKET_HEADER_FORMAT = ">I H H I d Q Q Q"
FRAME_ID_MODULUS = 1_000_000
RECEIVED_FRAME_QUEUE_SIZE = 90
VIDEO_QOS_CSV_FIELDS = [
    "frame_id", "send_time", "receive_time", "latency_ms", "jitter_ms",
    "throughput_kbps", "packet_loss_pct", "network_packets_sent",
    "network_packets_received", "network_packets_lost",
    "network_interval_packets_sent", "network_interval_packets_received",
    "network_interval_packets_lost", "network_interval_packet_loss_pct",
    "frame_loss_pct", "frame_expected_count", "frame_received_count",
    "frame_loss_count", "frame_interval_expected_count",
    "frame_interval_received_count", "frame_interval_loss_count",
    "frame_interval_loss_pct", "send_fps", "receive_fps",
    "send_bitrate_kbps", "receive_bitrate_kbps", "psnr_db", "ssim",
    "rssi_dbm", "rsrp_dbm", "rsrq_db",
]
VIDEO_QOS_CSV_DECIMALS = {
    "latency_ms": 3,
    "jitter_ms": 3,
    "throughput_kbps": 3,
    "packet_loss_pct": 2,
    "network_interval_packet_loss_pct": 2,
    "frame_loss_pct": 2,
    "frame_interval_loss_pct": 2,
    "send_fps": 2,
    "send_bitrate_kbps": 3,
    "receive_fps": 2,
    "receive_bitrate_kbps": 3,
    "psnr_db": 3,
    "ssim": 3,
    "rsrq_db": 1,
}
# Batas jarak buat munculin "Obstacle Warning" di Alerts log (cm)
OBSTACLE_WARN_CM = 40


def calculate_rate_kbps(byte_count, duration_seconds):
    if duration_seconds <= 0:
        return None
    return byte_count * 8 / duration_seconds / 1000.0


def calculate_loss_pct(sent_count, received_count):
    if sent_count <= 0:
        return 0.0
    return max(0, sent_count - received_count) / sent_count * 100.0


def calculate_packet_interval_metrics(previous_sent, previous_received, current_sent, current_received):
    interval_sent = max(0, current_sent - previous_sent)
    interval_received = max(0, current_received - previous_received)
    interval_lost = max(0, interval_sent - interval_received)
    return {
        "network_interval_packets_sent": interval_sent,
        "network_interval_packets_received": interval_received,
        "network_interval_packets_lost": interval_lost,
        "network_interval_packet_loss_pct": calculate_loss_pct(
            interval_sent, interval_received
        ),
    }


def calculate_frame_interval_metrics(previous_expected, previous_lost, current_expected, current_lost):
    interval_expected = max(0, current_expected - previous_expected)
    interval_lost = min(
        interval_expected,
        max(0, current_lost - previous_lost),
    )
    interval_received = interval_expected - interval_lost
    return {
        "frame_interval_expected_count": interval_expected,
        "frame_interval_received_count": interval_received,
        "frame_interval_loss_count": interval_lost,
        "frame_interval_loss_pct": calculate_loss_pct(
            interval_expected, interval_received
        ),
    }


def update_rfc3550_jitter(state, packet_send_time, packet_receive_time):
    previous_send_time = state.get("previous_packet_send_time")
    previous_receive_time = state.get("previous_packet_receive_time")
    if previous_send_time is not None and previous_receive_time is not None:
        send_interval = packet_send_time - previous_send_time
        receive_interval = packet_receive_time - previous_receive_time
        variation_ms = abs(receive_interval - send_interval) * 1000.0
        state["jitter_ms"] += (variation_ms - state["jitter_ms"]) / 16.0
    state["previous_packet_send_time"] = packet_send_time
    state["previous_packet_receive_time"] = packet_receive_time
    return state["jitter_ms"]


def update_video_measurement_window(stats, now, jpeg_frame_bytes):
    stats["measurement_frames"] += 1
    stats["measurement_jpeg_bytes"] += jpeg_frame_bytes
    frame_timestamps = stats.setdefault("frame_timestamps", deque())
    append_frame_timestamp(frame_timestamps, now)
    stats["receive_fps"] = calculate_rolling_fps(frame_timestamps, now)

    duration = now - stats["measurement_started"]
    if duration < 1.0:
        return
    stats["receive_bitrate_kbps"] = calculate_rate_kbps(
        stats["measurement_jpeg_bytes"], duration
    )
    stats["throughput_kbps"] = calculate_rate_kbps(
        stats["measurement_udp_bytes"], duration
    )
    stats["measurement_started"] = now
    stats["measurement_frames"] = 0
    stats["measurement_jpeg_bytes"] = 0
    stats["measurement_udp_bytes"] = 0


def format_csv_timestamp(timestamp):
    if timestamp is None:
        return ""
    try:
        return datetime.fromtimestamp(float(timestamp)).strftime(
            "%Y-%m-%d %H:%M:%S.%f"
        )[:-3]
    except (TypeError, ValueError, OSError, OverflowError):
        return ""


def round_video_qos_csv_row(row):
    rounded_row = dict(row)
    for field, decimals in VIDEO_QOS_CSV_DECIMALS.items():
        value = rounded_row.get(field)
        if isinstance(value, (int, float)):
            rounded_row[field] = round(value, decimals)
    return rounded_row


def haversine_m(lat1, lon1, lat2, lon2):
    """Jarak antara 2 koordinat GPS dalam meter (buat estimasi speed)."""
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


# =========================================================
# CARD generik: header navy (judul + widget tambahan) + body putih
# =========================================================
class Card(QFrame):
    def __init__(self, title, header_widgets=None, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame#cardRoot {{
                background:{BG_CARD};
                border-radius:8px;
            }}
        """)
        self.setObjectName("cardRoot")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QWidget()
        header.setStyleSheet(f"background:{PRIMARY}; border-top-left-radius:8px; border-top-right-radius:8px;")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(12, 6, 12, 6)
        hl.setSpacing(8)

        self.title_lbl = QLabel(title)
        self.title_lbl.setStyleSheet("color:white; font-weight:bold; font-size:15px; background:transparent;")
        hl.addWidget(self.title_lbl)
        hl.addStretch(1)

        if header_widgets:
            for w in header_widgets:
                hl.addWidget(w)

        outer.addWidget(header)

        self.body = QWidget()
        self.body.setStyleSheet(f"background:{BG_CARD}; border-bottom-left-radius:8px; border-bottom-right-radius:8px;")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10, 10, 10, 10)
        self.body_layout.setSpacing(8)
        outer.addWidget(self.body, 1)


# =========================================================
# STAT CARD kecil (dipakai di Robot status + Location bawah peta)
# =========================================================
class StatCard(QFrame):
    def __init__(self, title, initial="-", parent=None):
        super().__init__(parent)
        self.setStyleSheet("""
            QFrame {
                background:transparent;
                border:none;
            }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 6)
        layout.setSpacing(4)

        self.title_lbl = QLabel(title)
        self.title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_lbl.setStyleSheet(f"color:{FG_LABEL}; font-weight:600; font-size:13px; background:transparent;")
        layout.addWidget(self.title_lbl)

        self.value_lbl = QLabel(initial)
        self.value_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_lbl.setStyleSheet(f"color:{FG_VALUE}; font-weight:bold; font-size:16px; background:transparent;")
        layout.addWidget(self.value_lbl)

    def set_value(self, text, color=None):
        self.value_lbl.setText(text)
        self.value_lbl.setStyleSheet(
            f"color:{color or FG_VALUE}; font-weight:bold; font-size:16px; background:transparent;"
        )


# =========================================================
# COMPASS WIDGET — cuma dipakai SATU kali, overlay di atas peta
# =========================================================
class CompassWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.heading = 0.0
        self.setMinimumSize(120, 140)

    def set_heading(self, heading):
        self.heading = heading
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height() - 18
        cx, cy = w // 2, h // 2
        r = min(w, h) // 2 - 8

        painter.setPen(QPen(QColor("#cccccc"), 2))
        painter.setBrush(QBrush(QColor(255, 255, 255, 235)))
        painter.drawEllipse(cx - r, cy - r, r * 2, r * 2)

        for label, angle in [("N", 0), ("E", 90), ("S", 180), ("W", 270)]:
            rad = math.radians(angle)
            lx = cx + int((r - 14) * math.sin(rad))
            ly = cy - int((r - 14) * math.cos(rad))
            color = QColor("#e74c3c") if label == "N" else QColor("#444444")
            painter.setPen(QPen(color))
            painter.drawText(lx - 6, ly + 6, label)

        painter.setPen(QPen(QColor(180, 180, 180, 200), 1))
        for deg in range(0, 360, 30):
            rad = math.radians(deg)
            x1 = cx + int((r - 3) * math.sin(rad))
            y1 = cy - int((r - 3) * math.cos(rad))
            x2 = cx + int((r - 9) * math.sin(rad))
            y2 = cy - int((r - 9) * math.cos(rad))
            painter.drawLine(x1, y1, x2, y2)

        painter.translate(cx, cy)
        painter.rotate(self.heading)

        needle_len = r - 18
        tail_len = r - 45

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#e74c3c")))
        painter.drawPolygon(QPolygon([
            QPoint(0, -needle_len), QPoint(6, 5),
            QPoint(0, 0), QPoint(-6, 5)
        ]))

        painter.setBrush(QBrush(QColor("#aaaaaa")))
        painter.drawPolygon(QPolygon([
            QPoint(0, tail_len), QPoint(5, -3),
            QPoint(0, 0), QPoint(-5, -3)
        ]))

        painter.setBrush(QBrush(QColor("#333333")))
        painter.setPen(QPen(QColor("#ffffff"), 1))
        painter.drawEllipse(-5, -5, 10, 10)
        painter.resetTransform()

        painter.setPen(QPen(QColor("#222222")))
        painter.drawText(cx - 22, h + 14, f"{self.heading:.1f}°")


# =========================================================
# ALERT ROW — satu baris di Alerts log
# =========================================================
class AlertRow(QFrame):
    def __init__(self, timestamp, title, detail="", kind="info", parent=None):
        super().__init__(parent)
        bg, fg = ALERT_STYLES.get(kind, ALERT_STYLES["info"])
        self.setStyleSheet(f"QFrame {{ background:{bg}; border-radius:5px; }}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(1)

        top = QHBoxLayout()
        t_lbl = QLabel(timestamp)
        t_lbl.setStyleSheet(f"color:{fg}; font-weight:bold; font-size:10px; background:transparent;")
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(f"color:{fg}; font-weight:bold; font-size:11px; background:transparent;")
        top.addWidget(t_lbl)
        top.addWidget(title_lbl)
        top.addStretch()
        layout.addLayout(top)

        if detail:
            d_lbl = QLabel(detail)
            d_lbl.setWordWrap(True)
            d_lbl.setStyleSheet(f"color:#555555; font-size:10px; background:transparent;")
            layout.addWidget(d_lbl)


# =========================================================
# SERIAL READER — baca serial di thread terpisah
# =========================================================
class SerialReader(threading.Thread):
    def __init__(self, port, baud, out_queue):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.out_queue = out_queue
        self._stop_flag = threading.Event()
        self.ser = None

    def run(self):
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=1)
        except Exception as e:
            self.out_queue.put(("ERROR", f"Gagal buka port {self.port}: {e}"))
            return

        self.out_queue.put(("STATUS", f"Terhubung ke {self.port} @ {self.baud}"))
        while not self._stop_flag.is_set():
            try:
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            except Exception as e:
                self.out_queue.put(("ERROR", f"Serial error: {e}"))
                break
            if line:
                self.out_queue.put(("LINE", line))
        try:
            if self.ser and self.ser.is_open:
                self.ser.close()
        except Exception:
            pass

    def stop(self):
        self._stop_flag.set()


# =========================================================
# UDP RECEIVERS — mengikuti format penerimaan Basestation.py
# =========================================================
class UDPDataReader(threading.Thread):
    def __init__(self, out_queue):
        super().__init__(daemon=True)
        self.out_queue = out_queue
        self._stop_flag = threading.Event()

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("0.0.0.0", DATA_UDP_PORT))
            sock.settimeout(1.0)
            while not self._stop_flag.is_set():
                try:
                    data, addr = sock.recvfrom(4096)
                except socket.timeout:
                    continue
                try:
                    payload = json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    logging.warning("Menerima JSON QoS yang tidak valid dari %s", addr[0])
                    continue
                if not isinstance(payload, dict):
                    logging.warning("Menerima payload QoS non-object dari %s", addr[0])
                elif payload.get("type") == "rtt":
                    payload["robot_ip"] = addr[0]
                    payload["receive_time"] = time.time()
                    self.out_queue.put(("QOS", payload))
        except OSError as exc:
            if not self._stop_flag.is_set():
                self.out_queue.put(("NETWORK_ERROR", f"UDP {DATA_UDP_PORT}: {exc}"))
        finally:
            sock.close()

    def stop(self):
        self._stop_flag.set()


class UDPTextDataReader(threading.Thread):
    def __init__(self, out_queue):
        super().__init__(daemon=True)
        self.out_queue = out_queue
        self._stop_flag = threading.Event()

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("0.0.0.0", TEXT_DATA_UDP_PORT))
            sock.settimeout(1.0)
            while not self._stop_flag.is_set():
                try:
                    data, addr = sock.recvfrom(65535)
                except socket.timeout:
                    continue
                try:
                    payload = json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    logging.warning("Menerima data teks JSON tidak valid dari %s", addr[0])
                    continue
                if (
                    not isinstance(payload, dict)
                    or payload.get("type") != "telemetry"
                    or payload.get("stream") != "text"
                ):
                    logging.warning("Menerima payload telemetri tidak valid dari %s", addr[0])
                    continue
                try:
                    payload["network_session_id"] = int(payload["network_session_id"])
                    payload["packet_number"] = int(payload["packet_number"])
                    payload["seq"] = int(payload["seq"])
                    payload["send_time"] = float(payload["send_time"])
                except (KeyError, TypeError, ValueError):
                    logging.warning("Menerima telemetri dengan metadata tidak valid dari %s", addr[0])
                    continue
                payload["robot_ip"] = addr[0]
                payload["receive_time"] = time.time()
                payload["received_bytes"] = len(data)
                self.out_queue.put(("TEXT_DATA", payload))
        except OSError as exc:
            if not self._stop_flag.is_set():
                self.out_queue.put((
                    "NETWORK_ERROR",
                    f"UDP {TEXT_DATA_UDP_PORT}: {exc}",
                ))
        finally:
            sock.close()

    def stop(self):
        self._stop_flag.set()


class VideoFrameAssembler:
    def __init__(self):
        self.lock = threading.Lock()
        self.frames = {}

    def add_chunk(self, stream_key, frame_id, total, chunk_id, data, frame_ts):
        if total < 1 or chunk_id >= total:
            return
        with self.lock:
            key = (stream_key, frame_id)
            if key not in self.frames:
                if len(self.frames) >= 30:
                    del self.frames[next(iter(self.frames))]
                self.frames[key] = {
                    "chunks": {},
                    "total": total,
                    "created_at": time.monotonic(),
                    "frame_ts": None,
                }
            frame = self.frames[key]
            if frame["total"] != total:
                del self.frames[key]
                return
            frame["chunks"][chunk_id] = data
            if chunk_id == 0:
                frame["frame_ts"] = frame_ts

    def get_complete(self, stream_key):
        with self.lock:
            keys = sorted(
                key for key in self.frames if key[0] == stream_key
            )
            for key in keys:
                frame = self.frames[key]
                if len(frame["chunks"]) == frame["total"]:
                    raw = b"".join(
                        frame["chunks"][index]
                        for index in range(frame["total"])
                    )
                    frame_ts = frame["frame_ts"]
                    del self.frames[key]
                    return raw, frame_ts, key[1]
        return None, None, None

    def cleanup(self):
        cutoff = time.monotonic() - 2.0
        with self.lock:
            stale = [
                key for key, frame in self.frames.items()
                if frame["created_at"] < cutoff
            ]
            for key in stale:
                del self.frames[key]


class UDPVideoReader(threading.Thread):
    def __init__(self, frame_queue, out_queue, recording_queue):
        super().__init__(daemon=True)
        self.frame_queue = frame_queue
        self.out_queue = out_queue
        self.recording_queue = recording_queue
        self._stop_flag = threading.Event()
        self._recording_warning_streams = set()

    def _publish_frame(self, frame, metadata):
        try:
            self.frame_queue.put_nowait((frame, metadata))
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
            self.frame_queue.put_nowait((frame, metadata))

    def _send_ack(self, sock, robot_ip, frame_id, **metrics):
        payload = {
            "cmd": "ACK",
            "stream": "video",
            "packet_number": frame_id,
            **metrics,
        }
        try:
            sock.sendto(
                json.dumps(payload).encode("utf-8"),
                (robot_ip, 5005),
            )
        except OSError:
            logging.exception("Gagal mengirim ACK video ke %s", robot_ip)

    def run(self):
        if not CV2_AVAILABLE:
            self.out_queue.put(("NETWORK_ERROR", "OpenCV diperlukan untuk menerima video UDP."))
            return

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            sock.bind(("0.0.0.0", VIDEO_UDP_PORT))
            sock.settimeout(1.0)
            assembler = VideoFrameAssembler()
            header_size = struct.calcsize(VIDEO_PACKET_HEADER_FORMAT)
            stream_stats = {}

            while not self._stop_flag.is_set():
                try:
                    packet, addr = sock.recvfrom(65535)
                except socket.timeout:
                    assembler.cleanup()
                    continue
                if len(packet) < header_size:
                    continue
                try:
                    (
                        frame_id, total_chunks, chunk_id, data_length,
                        frame_ts, session_id, packet_sequence,
                        packets_sent_so_far,
                    ) = struct.unpack(
                        VIDEO_PACKET_HEADER_FORMAT, packet[:header_size]
                    )
                except struct.error:
                    continue
                if data_length > len(packet) - header_size:
                    continue

                stream_key = (addr[0], session_id)
                now = time.monotonic()
                stats = stream_stats.setdefault(
                    stream_key,
                    {
                        "measurement_started": now,
                        "measurement_frames": 0,
                        "measurement_jpeg_bytes": 0,
                        "measurement_udp_bytes": 0,
                        "previous_packet_send_time": None,
                        "previous_packet_receive_time": None,
                        "jitter_ms": 0.0,
                        "first_sequence": None,
                        "highest_sequence": -1,
                        "highest_packets_sent": 0,
                        "last_reported_packets_sent": 0,
                        "last_reported_packets_received": 0,
                        "last_reported_frames_expected": 0,
                        "last_reported_frames_lost": 0,
                        "received_sequences": set(),
                        "last_frame_id": None,
                        "lost_frames": 0,
                        "expected_frames": 0,
                        "last_frame_received": None,
                        "receive_fps": None,
                        "receive_bitrate_kbps": None,
                        "throughput_kbps": None,
                        "frame_timestamps": deque(),
                    },
                )
                stats["measurement_udp_bytes"] += len(packet)
                received_sequences = stats["received_sequences"]
                if stats["first_sequence"] is None:
                    stats["first_sequence"] = packet_sequence
                stats["highest_packets_sent"] = max(
                    stats["highest_packets_sent"],
                    packets_sent_so_far,
                )
                if packet_sequence not in received_sequences:
                    received_sequences.add(packet_sequence)
                    update_rfc3550_jitter(stats, frame_ts, now)
                    stats["highest_sequence"] = max(
                        stats["highest_sequence"],
                        packet_sequence,
                    )
                network_packets_sent = max(
                    stats["highest_packets_sent"],
                    stats["highest_sequence"] - stats["first_sequence"] + 1,
                )
                network_packets_received = len(received_sequences)
                network_packets_lost = max(
                    0, network_packets_sent - network_packets_received
                )
                network_packet_loss_pct = calculate_loss_pct(
                    network_packets_sent, network_packets_received
                )
                assembler.add_chunk(
                    stream_key,
                    frame_id,
                    total_chunks,
                    chunk_id,
                    packet[header_size:header_size + data_length],
                    frame_ts,
                )
                assembler.cleanup()
                raw, _frame_send_time, complete_frame_id = assembler.get_complete(stream_key)
                if raw:
                    frame_received_at = time.monotonic()
                    frame_receive_time = time.time()
                    image = cv2.imdecode(
                        np.frombuffer(raw, dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    if image is not None:
                        height, width = image.shape[:2]
                        try:
                            self.recording_queue.put_nowait(
                                (addr[0], session_id, complete_frame_id, image.copy())
                            )
                        except queue.Full:
                            warning_key = (addr[0], str(session_id))
                            if warning_key not in self._recording_warning_streams:
                                self._recording_warning_streams.add(warning_key)
                                self.out_queue.put((
                                    "NETWORK_WARNING",
                                    f"Antrean rekaman frame penuh untuk sesi {session_id} dari {addr[0]}.",
                                ))

                        previous_frame_at = stats["last_frame_received"]
                        frame_duration_ms = (
                            (frame_received_at - previous_frame_at) * 1000.0
                            if previous_frame_at is not None else None
                        )
                        stats["last_frame_received"] = frame_received_at
                        update_video_measurement_window(
                            stats, frame_received_at, len(raw)
                        )
                        previous_frame_id = stats["last_frame_id"]
                        if previous_frame_id is not None:
                            frame_delta = (
                                complete_frame_id - previous_frame_id
                            ) % FRAME_ID_MODULUS
                            if 0 < frame_delta <= 500_000:
                                stats["expected_frames"] += frame_delta
                                stats["lost_frames"] += frame_delta - 1
                        else:
                            stats["expected_frames"] = 1
                        stats["last_frame_id"] = complete_frame_id
                        frame_loss_pct = calculate_loss_pct(
                            stats["expected_frames"],
                            stats["expected_frames"] - stats["lost_frames"],
                        )
                        frame_interval_metrics = calculate_frame_interval_metrics(
                            stats["last_reported_frames_expected"],
                            stats["last_reported_frames_lost"],
                            stats["expected_frames"],
                            stats["lost_frames"],
                        )
                        stats["last_reported_frames_expected"] = stats["expected_frames"]
                        stats["last_reported_frames_lost"] = stats["lost_frames"]
                        packet_interval_metrics = calculate_packet_interval_metrics(
                            stats["last_reported_packets_sent"],
                            stats["last_reported_packets_received"],
                            network_packets_sent,
                            network_packets_received,
                        )
                        stats["last_reported_packets_sent"] = network_packets_sent
                        stats["last_reported_packets_received"] = network_packets_received
                        metadata = {
                            "robot_ip": addr[0],
                            "network_session_id": session_id,
                            "frame_id": complete_frame_id,
                            "frame_send_time": _frame_send_time,
                            "frame_receive_time": frame_receive_time,
                            "frame_duration_ms": frame_duration_ms,
                            "throughput_kbps": stats["throughput_kbps"],
                            "jitter_ms": stats["jitter_ms"],
                            "network_packet_loss_pct": network_packet_loss_pct,
                            "network_packets_sent": network_packets_sent,
                            "network_packets_received": network_packets_received,
                            "network_packets_lost": network_packets_lost,
                            "frame_loss_pct": frame_loss_pct,
                            "frame_expected_count": stats["expected_frames"],
                            "frame_received_count": stats["expected_frames"] - stats["lost_frames"],
                            "frame_loss_count": stats["lost_frames"],
                            "receive_fps": stats["receive_fps"],
                            "receive_width": width,
                            "receive_height": height,
                            "receive_bitrate_kbps": stats["receive_bitrate_kbps"],
                            **packet_interval_metrics,
                            **frame_interval_metrics,
                        }
                        self._publish_frame(image, metadata)
                        self._send_ack(
                            sock,
                            addr[0],
                            complete_frame_id,
                            frame_loss_pct=frame_loss_pct,
                            network_session_id=session_id,
                            network_packet_loss_pct=network_packet_loss_pct,
                            network_packets_sent=network_packets_sent,
                            network_packets_received=network_packets_received,
                            network_packets_lost=network_packets_lost,
                            **packet_interval_metrics,
                            frame_expected_count=stats["expected_frames"],
                            frame_received_count=(
                                stats["expected_frames"] - stats["lost_frames"]
                            ),
                            jitter_ms=stats["jitter_ms"],
                            frame_loss_count=stats["lost_frames"],
                            **frame_interval_metrics,
                            frame_duration_ms=frame_duration_ms,
                            frame_send_time=_frame_send_time,
                            frame_receive_time=frame_receive_time,
                            throughput_kbps=stats["throughput_kbps"],
                            receive_fps=stats["receive_fps"],
                            receive_width=width,
                            receive_height=height,
                            receive_bitrate_kbps=stats["receive_bitrate_kbps"],
                        )
        except OSError as exc:
            if not self._stop_flag.is_set():
                self.out_queue.put(("NETWORK_ERROR", f"UDP {VIDEO_UDP_PORT}: {exc}"))
        except Exception as exc:
            logging.exception("Gagal memproses stream video UDP")
            self.out_queue.put(("NETWORK_ERROR", f"Gagal memproses stream video: {exc}"))
        finally:
            sock.close()

    def stop(self):
        self._stop_flag.set()

# Container kecil buat panel peta, biar bisa reposisi compass
# overlay tiap kali di-resize.
class _MapContainer(QWidget):
    def __init__(self, on_resize, parent=None):
        super().__init__(parent)
        self._on_resize = on_resize

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._on_resize()


# =========================================================
# MAIN WINDOW
# =========================================================
class MainGUIWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Security Patrol Robot Dashboard - RE-054")
        self.resize(1600, 920)
        self._current_mode = 'raw'

        self.msg_queue = queue.Queue()
        self.network_queue = queue.Queue()
        self.video_frame_queue = queue.Queue(maxsize=1)
        self.frame_recording_queue = queue.Queue(maxsize=RECEIVED_FRAME_QUEUE_SIZE)
        self.network_listeners = []
        self.reader_thread = None
        self.got_first_packet = False
        self.auto_reconnect_enabled = True
        self.connect_time = None
        self._last_fix = None  # (lat, lon, monotonic_time) buat estimasi speed

        # Statistik paket dihitung sendiri di GUI (bukan cuma nampilin field
        # mentah dari serial), biar reset tiap konek ulang dan loss-nya
        # ke-detect beneran dari gap nomor seq -- lihat _handle_line().
        self._last_seq = None
        self._loss_total = 0
        self._local_rx_count = 0
        self._prev_bumper = 0
        self._prev_obstacle_zone = None  # None / "ok" / "warn"
        self._qos_csv_dir = Path(__file__).resolve().parent
        self._qos_csv_files = {}
        self._qos_csv_lock = threading.Lock()
        self._text_csv_files = {}
        self._text_csv_lock = threading.Lock()
        self._frame_quality_data_dir = self._qos_csv_dir / "frame_quality_sessions"
        self._frame_quality_data_dir.mkdir(exist_ok=True)
        self._frame_database_lock = threading.Lock()
        self._frame_database_connections = {}
        self._frame_database_paths = {}
        self._frame_recording_errors = set()
        self._frame_recording_thread = None
        self._last_text_fix = None
        self._text_last_seq = None
        self._text_loss_total = 0
        self._text_local_rx_count = 0
        self._text_session_id = None
        self._text_qos_session_id = None
        self._text_qos_state = {}

        self.yolo_model = YOLO("yolov8n.pt") if YOLO_AVAILABLE else None

        central = QWidget()
        central.setStyleSheet(f"background:{BG_APP};")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_topbar())

        self.stack = QStackedWidget()
        self.stack.setStyleSheet("background: transparent; border: none;")

        self.pages = {}
        self.pages["Home"] = self._build_home_page()
        self.pages["Data log"] = self._build_datalog_page()
        self.stack.addWidget(self.pages["Home"])
        self.stack.addWidget(self.pages["Data log"])

        outer.addWidget(self.stack, 1)

        self._setup_menu()
        self.show_page("Data log")
        QTimer.singleShot(0, self._rescale_home_page)

        self._refresh_ports()

        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._poll_queue)
        self.poll_timer.start(50)

        self.clock_timer = QTimer(self)
        self.clock_timer.timeout.connect(self._tick)
        self.clock_timer.start(1000)
        self._tick()

        if CV2_AVAILABLE:
            self.cam_timer = QTimer(self)
            self.cam_timer.timeout.connect(self._update_camera_frame)
            self.cam_timer.start(33)
            self._frame_recording_thread = threading.Thread(
                target=self._write_received_frames,
                name="received-frame-writer",
                daemon=True,
            )
            self._frame_recording_thread.start()
        self._start_network_listeners()
        self._add_alert("System Started", "Menerima data UDP dari robot.", "success")

        # Auto-connect
        self.reconnect_timer = QTimer(self)
        self.reconnect_timer.timeout.connect(self._auto_reconnect_tick)
        self.reconnect_timer.start(2000)
        QTimer.singleShot(300, self._auto_reconnect_tick)

    # ---------------------------------------------------
    # TOP BAR
    def _build_topbar(self):
        top = QWidget()
        top.setFixedHeight(44)
        top.setStyleSheet(f"background:{PRIMARY};")
        layout = QHBoxLayout(top)
        layout.setContentsMargins(16, 6, 16, 6)
        layout.setSpacing(12)

        menu_lbl = QPushButton("\u2630")
        menu_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        menu_lbl.setStyleSheet("color:white; font-size:16px; border:none; background:transparent;")
        menu_lbl.clicked.connect(self.toggle_menu)
        layout.addWidget(menu_lbl)

        title = QLabel("Security Patrol Robot")
        title.setStyleSheet(f"color:{FG_TITLE}; font-weight:700; font-size:20px;")
        layout.addWidget(title)

        layout.addStretch(1)

        # Port/refresh/connect balik ditaruh di topbar (compact) -- dipakai
        # buat troubleshoot manual kalau auto-connect-nya belum nyambung.
        self.port_combo = QComboBox()
        self.port_combo.setFixedWidth(170)
        self.port_combo.setStyleSheet("""
            QComboBox {
                background:white; border-radius:12px; padding:4px 10px;
                font-size:11px; color:#222; border:none;
            }
            QComboBox::drop-down {
                subcontrol-origin: padding; subcontrol-position: center right;
                width:22px; border:none; background:transparent;
            }
            QComboBox::down-arrow {
                width:8px; height:8px;
            }
            QComboBox QAbstractItemView {
                border-radius:8px; background:white; selection-background-color:#EEEEF5;
                outline:none;
            }
        """)
        layout.addWidget(self.port_combo)

        self.connect_btn = QPushButton("Disconnected")
        self.connect_btn.setFixedHeight(28)
        self.connect_btn.setStyleSheet(self._conn_btn_style("disconnected"))
        self.connect_btn.clicked.connect(self._toggle_connect)
        layout.addWidget(self.connect_btn)

        btn_export = QPushButton("Export")
        btn_export.setStyleSheet(self._pill_btn_style(bg=WHITE, fg=PRIMARY))
        btn_export.setToolTip("Export alerts log ke file CSV")
        btn_export.clicked.connect(self._export_data)
        layout.addWidget(btn_export)

        self.clock_lbl = QLabel("--:--:--")
        self.clock_lbl.setStyleSheet("color:white; font-weight:bold; font-size:12px;")
        layout.addWidget(self.clock_lbl)

        return top

    def _pill_btn_style(self, bg=None, fg=None):
        bg = bg or BTN_BG
        fg = fg or WHITE
        hover = BTN_BG_HOVER if bg == BTN_BG else "#F0F0F5"
        return f"""
            QPushButton {{
                background:{bg}; color:{fg}; font-weight:bold;
                border-radius:12px; padding:5px 12px; border:none; font-size:11px;
            }}
            QPushButton:hover {{ background:{hover}; }}
        """

    def _conn_btn_style(self, state):
        # state: "connected" / "disconnected" / "connecting" / "error"
        colors = {
            "connected":    ("#0FA958", "#0C8C48"),
            "disconnected": (COLOR_BAD, "#C62828"),
            "connecting":   (COLOR_WARN, "#D97400"),
            "error":        (COLOR_BAD, "#C62828"),
        }
        bg, hover = colors.get(state, colors["disconnected"])
        return f"""
            QPushButton {{
                background:{bg}; color:white; font-weight:bold;
                border-radius:14px; padding:5px 16px; border:none; font-size:11px;
            }}
            QPushButton:hover {{ background:{hover}; }}
        """

    # ---------------------------------------------------
    # PAGES (Home / Data log) + dropdown menu
    # ---------------------------------------------------
    def _build_datalog_page(self):
        """Halaman dashboard real-time (peta, video, status, dan alerts)."""
        body = QWidget()
        body.setStyleSheet(f"background:{BG_APP};")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(10, 10, 10, 10)
        body_layout.setSpacing(10)

        row1 = QHBoxLayout()
        row1.setSpacing(10)
        row1.addWidget(self._build_location_card(), 1)
        row1.addWidget(self._build_camera_card(), 1)
        body_layout.addLayout(row1, 3)

        row2 = QHBoxLayout()
        row2.setSpacing(10)
        row2.addWidget(self._build_status_card(), 2)
        row2.addWidget(self._build_alerts_card(), 1)
        body_layout.addLayout(row2, 2)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(body)
        return scroll

    def _build_home_page(self):
        page = QWidget()
        page.setStyleSheet(f"background:{BG_APP};")

        outer = QHBoxLayout(page)
        outer.setContentsMargins(60, 40, 60, 40)
        outer.setSpacing(50)

        # -- poster (opsional, fallback ke placeholder kalau file gak ada) --
        poster_container = QWidget()
        poster_container.setStyleSheet("background:transparent;")
        poster_vlay = QVBoxLayout(poster_container)
        poster_vlay.setContentsMargins(0, 0, 0, 0)
        poster_vlay.addStretch(1)

        poster_lbl = QLabel()
        poster_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        poster_lbl.setStyleSheet("background:transparent;")
        self._home_poster_lbl = poster_lbl

        self._home_poster_orig = QPixmap(os.path.expanduser("~/Downloads/pngpatrol.png"))

        poster_vlay.addWidget(poster_lbl, 0, Qt.AlignmentFlag.AlignCenter)
        poster_vlay.addStretch(1)

        # -- info kanan --
        info_wrap = QWidget()
        info_wrap.setStyleSheet("background:transparent;")
        info = QVBoxLayout(info_wrap)
        info.setSpacing(0)
        info.setContentsMargins(0, 0, 0, 0)

        sub = QLabel("PBL RE-054")
        sub.setStyleSheet(f"color:{FG_MUTED}; font-weight:bold; font-size:14px; background:transparent;")
        self._home_sub = sub

        title_lbl = QLabel("Security Patrol Robot")
        title_lbl.setWordWrap(True)
        title_lbl.setStyleSheet(f"color:{PRIMARY}; font-weight:bold; font-size:30px; background:transparent; margin-top:2px;")
        self._home_title = title_lbl

        desc = QLabel(
            "Robot patroli keamanan outdoor yang dirancang buat bantu tugas "
            "keamanan di berbagai area terbuka. Dilengkapi GPS, kompas, sensor "
            "jarak, bumper, dan kamera live untuk memantau lingkungan sekitar "
            "secara real-time selama patroli."
        )
        desc.setWordWrap(True)
        desc.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        desc.setStyleSheet(f"color:{FG_VALUE}; font-size:13px; background:transparent; margin-top:10px;")
        self._home_desc = desc

        fitur_lbl = QLabel("Fitur")
        fitur_lbl.setStyleSheet(f"color:{PRIMARY}; font-weight:bold; font-size:22px; background:transparent; margin-top:22px;")
        self._home_fitur = fitur_lbl

        icons_row = QHBoxLayout()
        icons_row.setSpacing(32)
        icons_row.setContentsMargins(0, 8, 0, 0)
        icons_row.addWidget(self._home_feat_icon("\U0001F4CD", "Location"))
        icons_row.addWidget(self._home_feat_icon("\U0001F4F7", "Live Cam"))
        icons_row.addWidget(self._home_feat_icon("\U0001F4E1", "Autonomous"))
        icons_row.addStretch()

        info.addStretch(1)
        info.addWidget(sub)
        info.addWidget(title_lbl)
        info.addWidget(desc)
        info.addWidget(fitur_lbl)
        info.addLayout(icons_row)
        info.addStretch(1)

        outer.addWidget(poster_container, 4)
        outer.addWidget(info_wrap, 5)

        return page

    def _home_feat_icon(self, emoji, label):
        w = QWidget()
        w.setStyleSheet("background:transparent;")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        e = QLabel(emoji)
        e.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e.setStyleSheet("font-size:28px; background:transparent;")
        l = QLabel(label)
        l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        l.setStyleSheet(f"color:{FG_LABEL}; font-size:12px; background:transparent;")
        lay.addWidget(e)
        lay.addWidget(l)
        if not hasattr(self, "_home_feat_widgets"):
            self._home_feat_widgets = []
        self._home_feat_widgets.append((e, l))
        return w

    def _setup_menu(self):
        self.menu_drop = QFrame(self)
        self.menu_drop.setStyleSheet(f"background:{WHITE}; border-bottom:1px solid {BORDER};")
        l = QVBoxLayout(self.menu_drop)
        l.setContentsMargins(0, 4, 0, 4)
        l.setSpacing(0)
        for name in ["Home", "Data log"]:
            btn = QPushButton(name)
            btn.setFixedHeight(52)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(f"""
                QPushButton {{
                    text-align:left; padding-left:24px; border:none;
                    background:transparent; color:{FG_VALUE};
                    font-weight:bold; font-size:16px;
                }}
                QPushButton:hover {{ background:#EFF3FF; color:{PRIMARY}; }}
            """)
            btn.clicked.connect(lambda _checked, n=name: self.switch_page(n))
            l.addWidget(btn)
        self.menu_drop.setGeometry(0, 44, self.width(), 0)
        self._menu_open = False

    def toggle_menu(self):
        target_h = 112 if not self._menu_open else 0
        self._menu_anim = QPropertyAnimation(self.menu_drop, b"geometry")
        self._menu_anim.setDuration(160)
        self._menu_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._menu_anim.setEndValue(QRect(0, 44, self.width(), target_h))
        self._menu_anim.start()
        self._menu_open = not self._menu_open
        self.menu_drop.raise_()

    def switch_page(self, name):
        self.show_page(name)
        if self._menu_open:
            self.toggle_menu()

    def show_page(self, name):
        if name in self.pages:
            self.stack.setCurrentWidget(self.pages[name])
            if name == "Home":
                QTimer.singleShot(0, self._rescale_home_page)

    def _rescale_home_page(self):
        page = self.pages.get("Home")
        if not page:
            return

        # -- poster: scale mengikuti tinggi/lebar yang tersedia --
        if hasattr(self, "_home_poster_orig") and not self._home_poster_orig.isNull():
            orig = self._home_poster_orig
            avail_h = max(300, page.height() - 140)
            h = min(820, avail_h)
            w = int(h * orig.width() / orig.height())
            container = self._home_poster_lbl.parentWidget()
            avail_w = max(200, container.width() - 10) if container else w
            if w > avail_w:
                w = avail_w
                h = int(w * orig.height() / orig.width())
            self._home_poster_lbl.setPixmap(
                orig.scaled(
                    w,
                    h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

        # -- teks: font ikut membesar sesuai lebar window --
        scale = max(1.0, min(2.3, page.width() / 1100))
        if hasattr(self, "_home_title"):
            self._home_title.setStyleSheet(
                f"color:{PRIMARY}; font-weight:bold; font-size:{int(30*scale)}px; background:transparent; margin-top:2px;"
            )
        if hasattr(self, "_home_desc"):
            self._home_desc.setStyleSheet(
                f"color:{FG_VALUE}; font-size:{int(13*scale)}px; background:transparent; margin-top:10px;"
            )
        if hasattr(self, "_home_sub"):
            self._home_sub.setStyleSheet(
                f"color:{FG_MUTED}; font-weight:bold; font-size:{int(14*scale)}px; background:transparent;"
            )
        if hasattr(self, "_home_fitur"):
            self._home_fitur.setStyleSheet(
                f"color:{PRIMARY}; font-weight:bold; font-size:{int(22*scale)}px; background:transparent; margin-top:22px;"
            )
        if hasattr(self, "_home_feat_widgets"):
            for e, l in self._home_feat_widgets:
                e.setStyleSheet(f"font-size:{int(28*scale)}px; background:transparent;")
                l.setStyleSheet(f"color:{FG_LABEL}; font-size:{int(12*scale)}px; background:transparent;")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "menu_drop"):
            self.menu_drop.setFixedWidth(self.width())
        QTimer.singleShot(0, self._rescale_home_page)

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._rescale_home_page)
        QTimer.singleShot(150, self._rescale_home_page)

    # ---------------------------------------------------
    # LOCATION CARD (peta + mode buttons + reset + lat/lon)
    # ---------------------------------------------------
    def _build_location_card(self):
        self.rb_raw = QRadioButton("Raw GPS")
        self.rb_raw.setChecked(True)
        self.rb_raw.setStyleSheet("color:#FF8A80; font-weight:bold; font-size:12px;")

        self.rb_ekf = QRadioButton("GPS Filtered")
        self.rb_ekf.setStyleSheet("color:#69F0AE; font-weight:bold; font-size:12px;")

        self.rb_none = QRadioButton("No Tracking")
        self.rb_none.setStyleSheet("color:#82B1FF; font-weight:bold; font-size:12px;")

        group = QButtonGroup(self)
        group.addButton(self.rb_raw)
        group.addButton(self.rb_ekf)
        group.addButton(self.rb_none)

        self.btn_reset = QPushButton("Reset Tracking")
        self.btn_reset.setStyleSheet(self._pill_btn_style(bg=WHITE, fg=RED_ALERT))
        self.btn_reset.clicked.connect(self.reset_path)

        card = Card("\U0001F4CD Location", header_widgets=[
            self.rb_raw, self.rb_ekf, self.rb_none, self.btn_reset
        ])

        map_container = _MapContainer(self._reposition_compass)
        map_layout = QVBoxLayout(map_container)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_container.setMinimumHeight(300)

        self.web = QWebEngineView(map_container)
        self.web.settings().setAttribute(
            QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls,
            True,
        )
        map_layout.addWidget(self.web)

        self.map_compass = CompassWidget(map_container)
        self.map_compass.setFixedSize(120, 140)
        self.map_compass.raise_()

        self._map_container = map_container
        card.body_layout.addWidget(map_container, 1)

        # baris kecil lat/lon di bawah peta -- satu baris tipis aja,
        # bukan dua kotak StatCard gede kayak sebelumnya
        latlon_row = QHBoxLayout()
        latlon_row.setContentsMargins(4, 4, 4, 2)
        latlon_row.setSpacing(24)

        self.card_lat = QLabel("Lat: -")
        self.card_lat.setStyleSheet(f"color:{FG_VALUE}; font-size:12px; font-weight:600; background:transparent;")
        self.card_lon = QLabel("Long: -")
        self.card_lon.setStyleSheet(f"color:{FG_VALUE}; font-size:12px; font-weight:600; background:transparent;")

        latlon_row.addWidget(self.card_lat)
        latlon_row.addWidget(self.card_lon)
        latlon_row.addStretch()
        card.body_layout.addLayout(latlon_row)

        self.map_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "guimain_map.html"
        )
        self.init_map_html(1.118489, 104.048447)
        self.web.setUrl(QUrl.fromLocalFile(self.map_file))

        self.rb_raw.toggled.connect(lambda checked: self._on_switch("raw") if checked else None)
        self.rb_ekf.toggled.connect(lambda checked: self._on_switch("ekf") if checked else None)
        self.rb_none.toggled.connect(lambda checked: self._on_switch("none") if checked else None)

        return card

    def _reposition_compass(self):
        if hasattr(self, 'map_compass') and hasattr(self, '_map_container'):
            cw = self.map_compass.width()
            ch = self.map_compass.height()
            mw = self._map_container.width()
            mh = self._map_container.height()
            self.map_compass.move(mw - cw - 12, mh - ch - 12)
            self.map_compass.raise_()

    def _on_switch(self, mode):
        self._current_mode = mode
        self.switch(mode)

    def init_map_html(self, lat, lon):
        html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
html, body {{ margin:0; padding:0; }}
#map {{ width:100%; height:100vh; }}
</style>
</head>
<body>
<div id="map"></div>
<script>
var map = L.map('map').setView([{lat}, {lon}], 18);
L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ maxZoom:19 }}).addTo(map);

var rawPath = L.polyline([], {{
  color:'red', weight:4, opacity:0.9,
  lineJoin:'round', lineCap:'round'
}}).addTo(map);

var ekfPath = L.polyline([], {{
  color:'green', weight:4, opacity:0.9,
  lineJoin:'round', lineCap:'round'
}}).addTo(map);

function makeArrowIcon(color, heading) {{
  var svg = '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">'
    + '<g transform="rotate(' + heading + ', 20, 20)">'
    + '<polygon points="20,8 27,28 20,24 13,28" fill="' + color + '" stroke="white" stroke-width="1.5"/>'
    + '</g></svg>';
  return L.divIcon({{ html:svg, className:'', iconSize:[40,40], iconAnchor:[20,20] }});
}}

var rawMarker = L.marker([{lat},{lon}], {{ icon: makeArrowIcon('red',   0) }}).addTo(map);
var ekfMarker = L.marker([{lat},{lon}], {{ icon: makeArrowIcon('green', 0) }}).addTo(map);

map.removeLayer(ekfPath);
map.removeLayer(ekfMarker);

function updatePosition(mode, lat, lon, heading) {{
  var p = L.latLng(lat, lon);
  if (mode === 'raw') {{
    rawPath.addLatLng(p);
    rawMarker.setLatLng(p);
    rawMarker.setIcon(makeArrowIcon('red', heading));
  }}
  if (mode === 'ekf') {{
    ekfPath.addLatLng(p);
    ekfMarker.setLatLng(p);
    ekfMarker.setIcon(makeArrowIcon('green', heading));
  }}
  map.setView(p);
}}

function updateHeading(mode, heading) {{
  if (mode === 'raw') {{
    rawMarker.setIcon(makeArrowIcon('red',   heading));
  }} else {{
    ekfMarker.setIcon(makeArrowIcon('green', heading));
  }}
}}

function switchLayer(mode) {{
  if (mode === 'raw') {{
    map.addLayer(rawPath);    map.addLayer(rawMarker);
    map.removeLayer(ekfPath); map.removeLayer(ekfMarker);
  }} else if (mode === 'ekf') {{
    map.addLayer(ekfPath);    map.addLayer(ekfMarker);
    map.removeLayer(rawPath); map.removeLayer(rawMarker);
  }} else {{
    map.removeLayer(rawPath);  map.removeLayer(rawMarker);
    map.removeLayer(ekfPath);  map.removeLayer(ekfMarker);
  }}
}}

function clearPath() {{
  rawPath.setLatLngs([]);
  ekfPath.setLatLngs([]);
}}
</script>
</body>
</html>"""
        with open(self.map_file, "w") as f:
            f.write(html)

    def update_map(self, mode, lat, lon, heading):
        self.web.page().runJavaScript(f"updatePosition('{mode}', {lat}, {lon}, {heading});")

    def update_compass(self, mode, heading):
        if mode == self._current_mode or self._current_mode == 'none':
            self.map_compass.set_heading(heading)

    def update_heading_map(self, mode, heading):
        self.web.page().runJavaScript(f"updateHeading('{mode}', {heading});")

    def switch(self, mode):
        self.web.page().runJavaScript(f"switchLayer('{mode}');")

    def reset_path(self):
        self.web.page().runJavaScript("clearPath();")

    # ---------------------------------------------------
    # LIVE CAMERA CARD
    # ---------------------------------------------------
    def _build_camera_card(self):
        self.cam_connect_btn = QPushButton("Disconnect")
        self.cam_connect_btn.setStyleSheet(self._pill_btn_style(bg=WHITE, fg=PRIMARY))
        self.cam_connect_btn.clicked.connect(self._toggle_camera)
        if not CV2_AVAILABLE:
            self.cam_connect_btn.setEnabled(False)

        card = Card("\U0001F4F7 Live video UDP", header_widgets=[self.cam_connect_btn])

        self.video_status_lbl = QLabel(f"Menunggu video UDP port {VIDEO_UDP_PORT}...")
        self.video_status_lbl.setStyleSheet("color:#555555; font-size:11px; background:transparent;")
        card.body_layout.addWidget(self.video_status_lbl)
        self.cam_view = QLabel()
        self.cam_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_view.setMinimumHeight(300)
        self.cam_view.setStyleSheet("background:#111111; border-radius:6px; color:#888888; font-weight:bold;")
        if not CV2_AVAILABLE:
            self.cam_view.setText("OpenCV TIDAK TERPASANG\n(pip install opencv-python)")
        else:
            self.cam_view.setText(f"Menunggu video UDP port {VIDEO_UDP_PORT}...")

        card.body_layout.addWidget(self.cam_view, 1)
        return card

    def _start_network_listeners(self):
        if any(listener.is_alive() for listener in self.network_listeners):
            return
        self.network_listeners = [
            UDPDataReader(self.network_queue),
            UDPTextDataReader(self.network_queue),
            UDPVideoReader(
                self.video_frame_queue,
                self.network_queue,
                self.frame_recording_queue,
            ),
        ]
        for listener in self.network_listeners:
            listener.start()
        if hasattr(self, "cam_connect_btn"):
            self.cam_connect_btn.setText("Disconnect")

    def _stop_network_listeners(self):
        for listener in self.network_listeners:
            listener.stop()
        for listener in self.network_listeners:
            if listener.is_alive():
                listener.join(timeout=1.5)
        self.network_listeners.clear()
        if hasattr(self, "cam_connect_btn"):
            self.cam_connect_btn.setText("Connect")

    def _toggle_camera(self):
        if not CV2_AVAILABLE:
            return
        if any(listener.is_alive() for listener in self.network_listeners):
            self._stop_network_listeners()
            self.video_status_lbl.setText("Penerimaan video dihentikan.")
            self.cam_view.setText("Penerimaan video dihentikan.")
        else:
            self._start_network_listeners()
            self.video_status_lbl.setText(f"Menunggu video UDP port {VIDEO_UDP_PORT}...")
            self.cam_view.setText(f"Menunggu video UDP port {VIDEO_UDP_PORT}...")

    def _update_camera_frame(self):
        if not CV2_AVAILABLE:
            return
        try:
            frame, metadata = self.video_frame_queue.get_nowait()
        except queue.Empty:
            return
        try:
            metadata = dict(metadata)
            self.video_status_lbl.setText(
                f"Menerima video dari {metadata['robot_ip']} "
                f"(sesi {metadata['network_session_id']})"
            )

            # --- YOLO detection ---
            if self.yolo_model is not None:
                results = self.yolo_model(frame, verbose=False)
                frame = results[0].plot()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(
                rgb.data,
                w,
                h,
                ch * w,
                QImage.Format.Format_RGB888,
            )
            target_w = max(1, self.cam_view.width())
            target_h = max(1, self.cam_view.height())
            scaled = QPixmap.fromImage(qimg).scaled(
                target_w, target_h,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            x_off = max(0, (scaled.width() - target_w) // 2)
            y_off = max(0, (scaled.height() - target_h) // 2)
            pix = scaled.copy(x_off, y_off, target_w, target_h)
            self.cam_view.setPixmap(pix)
        except Exception:
            print(traceback.format_exc())

    # ---------------------------------------------------
    # ROBOT STATUS CARD
    # ---------------------------------------------------
    def _block_frame(self):
        """Satu 'blok' kartu kecil dengan border + background, dipakai
        buat misahin tiap kelompok data di Robot status biar rapi.
        Putih tegas + border lebih gelap biar kontras jelas kelihatan
        di atas background abu-abu body Robot status."""
        frame = QFrame()
        frame.setStyleSheet("""
            QFrame {
                background:#FFFFFF; border:1px solid #D5D5E0; border-radius:10px;
            }
        """)
        return frame

    def _build_status_card(self):
        card = Card("\U0001F4CA Robot status")

        # body Robot status dikasih background abu-abu muda biar blok
        # putihnya kontras jelas (bukan putih di atas putih)
        grey_wrap = QWidget()
        grey_wrap.setStyleSheet("background:#EFEFF3; border-radius:8px;")
        grey_lay = QVBoxLayout(grey_wrap)
        grey_lay.setContentsMargins(12, 12, 12, 12)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(3, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setRowStretch(2, 1)

        # -- blok Communication package (kiri, tinggi penuh 3 baris) --
        comm_frame = self._block_frame()
        comm_layout = QVBoxLayout(comm_frame)
        comm_layout.setContentsMargins(10, 10, 10, 10)
        comm_layout.setSpacing(10)
        comm_title = QLabel("Communication package")
        comm_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        comm_title.setStyleSheet(f"color:{FG_LABEL}; font-weight:bold; font-size:15px; background:transparent; border:none;")

        comm_grid = QGridLayout()
        comm_grid.setHorizontalSpacing(16)
        comm_grid.setVerticalSpacing(12)
        self.card_rssi = self._mini_stat("RSSI")
        self.card_snr = self._mini_stat("SNR")
        self.card_seq = self._mini_stat("SEQ")
        self.card_pktcount = self._mini_stat("ACK")
        self.card_loss = self._mini_stat("Paket hilang")
        comm_grid.addWidget(self.card_rssi, 0, 0)
        comm_grid.addWidget(self.card_snr, 0, 1)
        comm_grid.addWidget(self.card_seq, 1, 0)
        comm_grid.addWidget(self.card_pktcount, 1, 1)
        comm_grid.addWidget(self.card_loss, 2, 0, 1, 2)

        comm_layout.addStretch(1)
        comm_layout.addWidget(comm_title)
        comm_layout.addSpacing(14)
        comm_layout.addLayout(comm_grid)
        comm_layout.addStretch(1)

        grid.addWidget(comm_frame, 0, 0, 3, 1)

        # -- blok Speed --
        speed_frame = self._block_frame()
        speed_lay = QVBoxLayout(speed_frame)
        speed_lay.setContentsMargins(8, 8, 8, 8)
        self.card_speed = StatCard("Speed", "0.00 m/s")
        speed_lay.addStretch(1)
        speed_lay.addWidget(self.card_speed)
        speed_lay.addStretch(1)
        grid.addWidget(speed_frame, 0, 1)

        # -- blok Battery --
        battery_frame = self._block_frame()
        battery_lay = QVBoxLayout(battery_frame)
        battery_lay.setContentsMargins(8, 8, 8, 8)
        self.card_battery = StatCard("Battery", "N/A")
        battery_lay.addStretch(1)
        battery_lay.addWidget(self.card_battery)
        battery_lay.addStretch(1)
        grid.addWidget(battery_frame, 1, 1)

        # -- blok Ultrasonic --
        dist_frame = self._block_frame()
        dist_lay = QVBoxLayout(dist_frame)
        dist_lay.setContentsMargins(8, 8, 8, 8)
        self.card_dist = StatCard("Ultrasonic", "-- cm")
        dist_lay.addStretch(1)
        dist_lay.addWidget(self.card_dist)
        dist_lay.addStretch(1)
        grid.addWidget(dist_frame, 0, 2)

        # -- blok Uptime --
        uptime_frame = self._block_frame()
        uptime_lay = QVBoxLayout(uptime_frame)
        uptime_lay.setContentsMargins(8, 8, 8, 8)
        self.card_uptime = StatCard("Uptime", "00:00:00")
        uptime_lay.addStretch(1)
        uptime_lay.addWidget(self.card_uptime)
        uptime_lay.addStretch(1)
        grid.addWidget(uptime_frame, 1, 2)

        # -- blok Bumper (tinggi 2 baris) --
        bumper_frame = self._block_frame()
        bumper_lay = QVBoxLayout(bumper_frame)
        bumper_lay.setContentsMargins(8, 8, 8, 8)
        self.bumper_indicator = StatCard("Bumper", "AMAN")
        self.bumper_indicator.value_lbl.setStyleSheet(
            f"color:{COLOR_OK}; font-weight:bold; font-size:20px; background:transparent;"
        )
        bumper_lay.addStretch(1)
        bumper_lay.addWidget(self.bumper_indicator)
        bumper_lay.addStretch(1)
        grid.addWidget(bumper_frame, 0, 3, 2, 1)

        # -- blok IMU (accel/gyro), lebar penuh baris bawah --
        imu_frame = self._block_frame()
        imu_layout = QVBoxLayout(imu_frame)
        imu_layout.setContentsMargins(10, 10, 10, 10)
        imu_layout.setSpacing(8)
        imu_title = QLabel("IMU")
        imu_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        imu_title.setStyleSheet(f"color:{FG_LABEL}; font-weight:bold; font-size:15px; background:transparent; border:none;")
        self.card_accel = self._mini_stat("Accel X/Y/Z (m/s^2)")
        self.card_gyro = self._mini_stat("Gyro X/Y/Z (deg/s)")

        imu_row = QHBoxLayout()
        imu_row.setSpacing(20)
        imu_row.addWidget(self.card_accel)
        imu_row.addWidget(self.card_gyro)

        imu_layout.addStretch(1)
        imu_layout.addWidget(imu_title)
        imu_layout.addSpacing(14)
        imu_layout.addLayout(imu_row)
        imu_layout.addStretch(1)
        grid.addWidget(imu_frame, 2, 1, 1, 3)

        grey_lay.addLayout(grid)
        card.body_layout.addWidget(grey_wrap, 1)

        return card

    def _mini_stat(self, title):
        return StatCard(title, "-")

    # ---------------------------------------------------
    # ALERTS LOG CARD
    # ---------------------------------------------------
    def _build_alerts_card(self):
        btn_clear = QPushButton("Clear All")
        btn_clear.setStyleSheet(self._pill_btn_style(bg=WHITE, fg=PRIMARY))
        btn_clear.clicked.connect(self._clear_alerts)

        card = Card("\U0001F514 Alerts log", header_widgets=[btn_clear])

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(f"""
            QScrollArea {{ border:none; background:transparent; }}
            QScrollBar:vertical {{
                background:transparent; width:8px; margin:2px;
            }}
            QScrollBar::handle:vertical {{
                background:#C7C7D6; border-radius:4px; min-height:24px;
            }}
            QScrollBar::handle:vertical:hover {{ background:{BTN_BG}; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height:0px; background:transparent;
            }}
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
                background:transparent;
            }}
        """)

        self.alerts_body = QWidget()
        self.alerts_layout = QVBoxLayout(self.alerts_body)
        self.alerts_layout.setSpacing(6)
        self.alerts_layout.addStretch()
        scroll.setWidget(self.alerts_body)

        card.body_layout.addWidget(scroll, 1)
        return card

    def _add_alert(self, title, detail="", kind="info"):
        ts = time.strftime("%H:%M:%S")
        row = AlertRow(ts, title, detail, kind)
        # baru selalu masuk paling atas
        self.alerts_layout.insertWidget(0, row)
        if not hasattr(self, "alerts_history"):
            self.alerts_history = []
        self.alerts_history.append((ts, title, detail, kind))

    def _clear_alerts(self):
        while self.alerts_layout.count() > 1:
            item = self.alerts_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

    def _export_data(self):
        history = getattr(self, "alerts_history", [])
        if not history:
            self._add_alert("Export", "Belum ada data alerts buat di-export.", "warn")
            return
        out_dir = os.path.expanduser("~/gps_pkg_exports")
        try:
            os.makedirs(out_dir, exist_ok=True)
            fname = f"alerts_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            fpath = os.path.join(out_dir, fname)
            with open(fpath, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["time", "title", "detail", "kind"])
                for row in history:
                    writer.writerow(row)
            self._add_alert("Export", f"Tersimpan: {fpath}", "success")
        except Exception as e:
            self._add_alert("Export", f"Gagal export: {e}", "danger")

    # CLOCK / UPTIME TICK
    def _tick(self):
        self.clock_lbl.setText(time.strftime("%H:%M:%S"))
        if self.connect_time is not None:
            elapsed = int(time.time() - self.connect_time)
            hh = elapsed // 3600
            mm = (elapsed % 3600) // 60
            ss = elapsed % 60
            self.card_uptime.set_value(f"{hh:02d}:{mm:02d}:{ss:02d}")

    # SERIAL — connect / disconnect / polling
    def _refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        virtual_port = "/tmp/ttyGPS_gui"
        if os.path.exists(virtual_port) and virtual_port not in ports:
            ports.insert(0, virtual_port)
        current = self.port_combo.currentText()
        self.port_combo.clear()
        self.port_combo.addItems(ports)
        if current in ports:
            self.port_combo.setCurrentText(current)

    def _pick_default_port(self):
        env_port = os.environ.get('GPS_GUI_PORT')
        if env_port:
            return env_port
        # Selalu prioritaskan virtual port dari splitter kalau ada, biar GUI
        # gak pernah rebutan akses langsung ke port fisik /dev/ttyUSB0.
        virtual_port = '/tmp/ttyGPS_gui'
        if os.path.exists(virtual_port):
            return virtual_port
        for candidate in DEFAULT_PORT_CANDIDATES:
            if os.path.exists(candidate):
                return candidate
        ports = [p.device for p in serial.tools.list_ports.comports()]
        return ports[0] if ports else None

    def _connect_port(self, port):
        if not port:
            self._set_conn_status("error", "Pilih port dulu")
            return
        if self.reader_thread and self.reader_thread.is_alive():
            return

        self.reader_thread = SerialReader(port, BAUD_RATE, self.msg_queue)
        self.reader_thread.start()
        self._last_seq = None
        self._loss_total = 0
        self._local_rx_count = 0
        self._set_conn_status("connecting", "Connecting...")
        self._add_alert("Connecting", f"Menerima data serial dari {port}.", "info")

    def _disconnect(self):
        if self.reader_thread and self.reader_thread.is_alive():
            self.reader_thread.stop()
        self.reader_thread = None
        self._set_conn_status("disconnected", "Disconnected")
        self.connect_time = None
        self._add_alert("Disconnected", "", "danger")

    def _toggle_connect(self):
        if self.reader_thread and self.reader_thread.is_alive():
            self.auto_reconnect_enabled = False
            self._disconnect()
            return

        self.auto_reconnect_enabled = True
        port = self.port_combo.currentText() or self._pick_default_port()
        if port and self.port_combo.findText(port) < 0:
            self.port_combo.insertItem(0, port)
        if port:
            self.port_combo.setCurrentText(port)
        self._connect_port(port)

    def _auto_reconnect_tick(self):
        if not self.auto_reconnect_enabled:
            return
        if self.reader_thread and self.reader_thread.is_alive():
            return
        self._refresh_ports()
        port = self._pick_default_port()
        if not port:
            return
        idx = self.port_combo.findText(port)
        if idx >= 0:
            self.port_combo.setCurrentIndex(idx)
        else:
            self.port_combo.insertItem(0, port)
            self.port_combo.setCurrentIndex(0)
        self._connect_port(port)

    def _set_conn_status(self, state, text):
        """state: 'connected' / 'disconnected' / 'connecting' / 'error'.
        Satu tombol ini sekaligus jadi indikator (warna) DAN tombol
        connect/disconnect -- gak perlu label status terpisah lagi."""
        self.connect_btn.setText(text)
        self.connect_btn.setStyleSheet(self._conn_btn_style(state))

    def _poll_queue(self):
        while True:
            try:
                kind, payload = self.msg_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "STATUS":
                self._set_conn_status("connected", "Connected")
                self.connect_time = time.time()
                self._add_alert("Robot Start Running", "Penerimaan serial aktif.", "success")
            elif kind == "ERROR":
                self._set_conn_status("error", "Error")
                self._add_alert("Serial Error", payload, "danger")
            elif kind == "LINE":
                try:
                    self._handle_line(payload)
                except Exception:
                    print(traceback.format_exc())

        while True:
            try:
                kind, payload = self.network_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "QOS":
                self._update_qos_display(payload)
            elif kind == "TEXT_DATA":
                self._calculate_text_qos(payload)
                self._save_text_data_to_csv(payload)
                self._log_text_data_activity(payload)
                self._handle_text_data(payload)
            elif kind == "NETWORK_ERROR":
                self._add_alert("UDP Error", payload, "danger")
            elif kind == "NETWORK_WARNING":
                self._add_alert("Video recording warning", payload, "warn")

    def _update_qos_display(self, payload):
        if payload.get("stream") != "video" or payload.get("latency_ms") is None:
            return
        try:
            qos = dict(payload)
            qos.setdefault("receive_time", time.time())
            qos.setdefault("type", "video")
            qos["frame_id"] = qos.get("packet_number")
            qos["packet_loss_pct"] = qos.get("network_packet_loss_pct")
            qos["latency_ms"] = float(payload["latency_ms"])
            jitter = payload.get("jitter_ms")
            if jitter is not None:
                qos["jitter_ms"] = float(jitter)
            loss = payload.get(
                "network_packet_loss_pct",
                payload.get("frame_loss_pct"),
            )
            if loss is not None:
                qos["network_packet_loss_pct"] = float(loss)
            self._save_qos_to_csv(qos)
        except (TypeError, ValueError):
            logging.warning("Menerima nilai QoS non-numerik dari %s", payload.get("robot_ip", "-"))
            return

    def _handle_text_data(self, payload):
        session_id = payload.get("network_session_id")
        if session_id != self._text_session_id:
            self._text_session_id = session_id
            self._text_last_seq = None
            self._text_loss_total = 0
            self._text_local_rx_count = 0
            self._last_text_fix = None

        display_data = dict(payload)
        if payload.get("rssi_dbm") is not None:
            display_data["rssi"] = payload["rssi_dbm"]
        line = "DATA," + ",".join(
            str(display_data.get(field, ""))
            for field in FIELD_NAMES
        )
        self._handle_line(line, source="text")

    def _calculate_text_qos(self, payload):
        session_id = payload["network_session_id"]
        if session_id != self._text_qos_session_id:
            self._text_qos_session_id = session_id
            self._text_qos_state = {
                "last_packet_number": None,
                "packets_received": 0,
                "packets_lost": 0,
                "previous_packets_sent": 0,
                "previous_packets_received": 0,
                "previous_packet_send_time": None,
                "previous_packet_receive_time": None,
                "jitter_ms": 0.0,
                "first_receive_time": None,
                "received_bytes_total": 0,
            }

        state = self._text_qos_state
        packet_number = int(payload["packet_number"])
        previous_packet_number = state["last_packet_number"]
        if previous_packet_number is not None:
            missing_packets = packet_number - previous_packet_number - 1
            if missing_packets > 0:
                state["packets_lost"] += missing_packets
        state["last_packet_number"] = packet_number
        state["packets_received"] += 1

        send_time = float(payload["send_time"])
        receive_time = float(payload["receive_time"])
        payload["latency_ms"] = (receive_time - send_time) * 1000.0
        payload["jitter_ms"] = update_rfc3550_jitter(
            state, send_time, receive_time
        )

        received_bytes = int(payload.get("received_bytes", 0))
        state["received_bytes_total"] += received_bytes
        if state["first_receive_time"] is None:
            state["first_receive_time"] = receive_time
        payload["throughput_kbps"] = calculate_rate_kbps(
            state["received_bytes_total"],
            receive_time - state["first_receive_time"],
        )

        packets_received = state["packets_received"]
        packets_lost = state["packets_lost"]
        packets_sent = packets_received + packets_lost
        payload.update({
            "network_packets_sent": packets_sent,
            "network_packets_received": packets_received,
            "network_packets_lost": packets_lost,
            "packet_loss_pct": calculate_loss_pct(
                packets_sent, packets_received
            ),
        })
        interval = calculate_packet_interval_metrics(
            state["previous_packets_sent"],
            state["previous_packets_received"],
            packets_sent,
            packets_received,
        )
        payload.update(interval)
        state["previous_packets_sent"] = packets_sent
        state["previous_packets_received"] = packets_received

    def _log_text_data_activity(self, payload):
        data = {
            "data_source": payload.get("data_source"),
        }
        data.update({
            field: payload.get(field)
            for field in TEXT_DATA_FIELD_NAMES
            if field in payload
        })
        data.update({
            field: payload.get(field)
            for field in (
                "rssi_dbm", "rsrp_dbm", "rsrq_db", "signal_sample_time_unix"
            )
            if field in payload
        })
        data.update({
            field: payload.get(field)
            for field in (
                "sent_bytes", "received_bytes", "latency_ms", "jitter_ms",
                "throughput_kbps",
                "packet_loss_pct", "network_packets_sent",
                "network_packets_received", "network_packets_lost",
                "network_interval_packets_sent",
                "network_interval_packets_received",
                "network_interval_packets_lost",
                "network_interval_packet_loss_pct",
            )
        })
        sequence = payload.get("seq", "--")
        self._add_alert(
            f"Data teks diterima #{sequence}",
            json.dumps(data, ensure_ascii=False, separators=(",", ":")),
            "info",
        )

    def _get_qos_csv_writer(self, robot_ip, session_id):
        key = (str(robot_ip), str(session_id))
        existing = self._qos_csv_files.get(key)
        if existing is not None:
            return existing

        robot_hash = hashlib.sha256(key[0].encode("utf-8")).hexdigest()[:12]
        stem = f"hasil_pengujian_video_{robot_hash}_{key[1]}"
        suffix = 0
        while True:
            filename = f"{stem}{'_' + str(suffix) if suffix else ''}.csv"
            try:
                csv_file = (self._qos_csv_dir / filename).open(
                    "x", newline="", encoding="utf-8-sig"
                )
                break
            except FileExistsError:
                suffix += 1
        writer = csv.DictWriter(csv_file, fieldnames=VIDEO_QOS_CSV_FIELDS)
        writer.writeheader()
        csv_file.flush()
        self._qos_csv_files[key] = (csv_file, writer)
        return csv_file, writer

    def _save_qos_to_csv(self, qos):
        if qos.get("stream") != "video":
            return
        robot_ip = qos.get("robot_ip")
        session_id = qos.get("network_session_id")
        if not robot_ip or session_id is None:
            logging.error("Tidak dapat menyimpan CSV QoS: IP robot atau ID sesi tidak tersedia")
            return
        try:
            session_number = int(session_id)
        except (TypeError, ValueError):
            logging.error("ID sesi QoS tidak valid: %r", session_id)
            return
        if not 0 <= session_number <= 0xFFFFFFFFFFFFFFFF:
            logging.error("ID sesi QoS di luar rentang: %r", session_id)
            return

        row = {
            "frame_id": qos.get("packet_number"),
            "send_time": format_csv_timestamp(qos.get("send_time")),
            "receive_time": format_csv_timestamp(qos.get("receive_time")),
            "latency_ms": qos.get("latency_ms"),
            "jitter_ms": qos.get("jitter_ms"),
            "throughput_kbps": qos.get("throughput_kbps"),
            "packet_loss_pct": qos.get("network_packet_loss_pct"),
            "network_packets_sent": qos.get("network_packets_sent"),
            "network_packets_received": qos.get("network_packets_received"),
            "network_packets_lost": qos.get("network_packets_lost"),
            "network_interval_packets_sent": qos.get("network_interval_packets_sent"),
            "network_interval_packets_received": qos.get("network_interval_packets_received"),
            "network_interval_packets_lost": qos.get("network_interval_packets_lost"),
            "network_interval_packet_loss_pct": qos.get("network_interval_packet_loss_pct"),
            "frame_loss_pct": qos.get("frame_loss_pct"),
            "frame_expected_count": qos.get("frame_expected_count"),
            "frame_received_count": qos.get("frame_received_count"),
            "frame_loss_count": qos.get("frame_loss_count"),
            "frame_interval_expected_count": qos.get("frame_interval_expected_count"),
            "frame_interval_received_count": qos.get("frame_interval_received_count"),
            "frame_interval_loss_count": qos.get("frame_interval_loss_count"),
            "frame_interval_loss_pct": qos.get("frame_interval_loss_pct"),
            "send_fps": qos.get("send_fps"),
            "receive_fps": qos.get("receive_fps"),
            "send_bitrate_kbps": qos.get("send_bitrate_kbps"),
            "receive_bitrate_kbps": qos.get("receive_bitrate_kbps"),
            "psnr_db": qos.get("psnr_db"),
            "ssim": qos.get("ssim"),
            "rssi_dbm": qos.get("rssi_dbm"),
            "rsrp_dbm": qos.get("rsrp_dbm"),
            "rsrq_db": qos.get("rsrq_db"),
        }
        try:
            with self._qos_csv_lock:
                csv_file, writer = self._get_qos_csv_writer(
                    robot_ip, str(session_number)
                )
                writer.writerow(round_video_qos_csv_row(row))
                csv_file.flush()
        except (OSError, csv.Error):
            logging.exception("Gagal menyimpan sampel QoS video ke CSV")

    def _get_text_csv_writer(self, robot_ip, session_id):
        key = (str(robot_ip), str(session_id))
        existing = self._text_csv_files.get(key)
        if existing is not None:
            return existing

        robot_hash = hashlib.sha256(key[0].encode("utf-8")).hexdigest()[:12]
        stem = f"hasil_pengujian_teks_{robot_hash}_{key[1]}"
        suffix = 0
        while True:
            filename = f"{stem}{'_' + str(suffix) if suffix else ''}.csv"
            try:
                csv_file = (self._qos_csv_dir / filename).open(
                    "x", newline="", encoding="utf-8-sig"
                )
                break
            except FileExistsError:
                suffix += 1
        writer = csv.DictWriter(csv_file, fieldnames=TEXT_DATA_CSV_FIELDS)
        writer.writeheader()
        csv_file.flush()
        self._text_csv_files[key] = (csv_file, writer)
        return csv_file, writer

    def _save_text_data_to_csv(self, payload):
        if payload.get("type") != "telemetry" or payload.get("stream") != "text":
            return
        robot_ip = payload.get("robot_ip")
        session_id = payload.get("network_session_id")
        if not robot_ip or session_id is None:
            logging.error("Tidak dapat menyimpan CSV teks: IP robot atau ID sesi tidak tersedia")
            return
        try:
            session_number = int(session_id)
        except (TypeError, ValueError):
            logging.error("ID sesi CSV teks tidak valid: %r", session_id)
            return
        if not 0 <= session_number <= 0xFFFFFFFFFFFFFFFF:
            logging.error("ID sesi CSV teks di luar rentang: %r", session_id)
            return

        row = {
            field: payload.get(field)
            for field in TEXT_DATA_CSV_FIELDS
        }
        for field in ("send_time", "receive_time", "signal_sample_time_unix"):
            row[field] = format_csv_timestamp(payload.get(field))
        try:
            with self._text_csv_lock:
                csv_file, writer = self._get_text_csv_writer(
                    robot_ip, str(session_number)
                )
                for field, decimals in TEXT_DATA_CSV_DECIMALS.items():
                    value = row.get(field)
                    if isinstance(value, (int, float)):
                        row[field] = round(value, decimals)
                writer.writerow(row)
                csv_file.flush()
        except (OSError, csv.Error):
            logging.exception("Gagal menyimpan telemetri teks ke CSV")

    def _store_received_frame(self, robot_ip, session_id, frame_id, frame):
        key = (robot_ip, str(session_id))
        with self._frame_database_lock:
            connection = self._frame_database_connections.get(key)
            if connection is None:
                ip_hash = hashlib.sha256(robot_ip.encode("utf-8")).hexdigest()[:12]
                path = self._frame_quality_data_dir / (
                    f"received_{ip_hash}_{session_id}.sqlite3"
                )
                connection = create_frame_database(path)
                self._frame_database_connections[key] = connection
                self._frame_database_paths[key] = path
            store_frame(connection, frame_id, frame)

    def _commit_received_frame_databases(self):
        with self._frame_database_lock:
            for key, connection in self._frame_database_connections.items():
                try:
                    connection.commit()
                except sqlite3.Error:
                    logging.exception(
                        "Gagal menyimpan database frame sesi %s dari %s",
                        key[1],
                        key[0],
                    )

    def _write_received_frames(self):
        while True:
            try:
                item = self.frame_recording_queue.get(timeout=1.0)
            except queue.Empty:
                self._commit_received_frame_databases()
                continue
            try:
                if item is None:
                    return
                robot_ip, session_id, frame_id, frame = item
                self._store_received_frame(
                    robot_ip, session_id, frame_id, frame
                )
            except (OSError, RuntimeError, sqlite3.Error, ValueError, cv2.error):
                key = (robot_ip, str(session_id))
                if key not in self._frame_recording_errors:
                    self._frame_recording_errors.add(key)
                    logging.exception(
                        "Gagal menyimpan frame %s sesi %s dari %s",
                        frame_id,
                        session_id,
                        robot_ip,
                    )
                    self.network_queue.put((
                        "NETWORK_WARNING",
                        f"Rekaman frame sesi {session_id} dari {robot_ip} tidak lengkap.",
                    ))
            finally:
                self.frame_recording_queue.task_done()

    def _close_frame_recording(self):
        writer_thread = self._frame_recording_thread
        if writer_thread is not None and writer_thread.is_alive():
            self.frame_recording_queue.join()
            self.frame_recording_queue.put(None)
            self.frame_recording_queue.join()
            writer_thread.join()
            self._frame_recording_thread = None
        with self._frame_database_lock:
            for connection in self._frame_database_connections.values():
                connection.commit()
                connection.close()
            self._frame_database_connections.clear()

    def _handle_line(self, line, source="serial"):
        if not line.startswith("DATA,"):
            return

        parts = line.split(",")
        if len(parts) < FIELDS_EXPECTED:
            return

        values = parts[1:FIELDS_EXPECTED]
        data = dict(zip(FIELD_NAMES, values))

        try:
            seq = int(data["seq"])
            rssi = float(data["rssi"])
            snr_value = data.get("snr")
            snr = float(snr_value) if snr_value else None
            lat = float(data["lat"])
            lon = float(data["lon"])
            mx, my, mz = float(data["mx"]), float(data["my"]), float(data["mz"])
            heading = float(data["heading"])
            dist_cm = int(data["dist_cm"])
            bumper = int(data["bumper"])
            gx, gy, gz = float(data["gx"]), float(data["gy"]), float(data["gz"])
            ax, ay, az = float(data["ax"]), float(data["ay"]), float(data["az"])
            dt = int(data["dt"])
            pkt_count = int(data["packetCount"])
        except (ValueError, KeyError):
            return

        if not self.got_first_packet:
            self.got_first_packet = True

        self.card_rssi.set_value(f"{rssi:.0f} dBm")
        if snr is not None:
            self.card_snr.set_value(f"{snr:.1f} dB")

        # -- statistik paket dihitung sendiri di GUI --
        # Sebelumnya "ACK" cuma nampilin field packetCount mentah dari
        # serial (gak pernah reset, numpuk terus dari device nyala), dan
        # "Paket hilang" dihitung dari seq - packetCount yang ternyata
        # selalu sinkron (packetCount cuma echo dari seq pengirim), jadi
        # loss selalu 0 walau paketnya kedrop. Sekarang dihitung dari gap
        # nomor seq yang BENERAN kita terima di sini.
        # SEQ ditampilin APA ADANYA (nomor mentah dari transmitter), biar
        # bisa langsung dicocokin sama serial monitor di sisi transmitter --
        # gak di-offset/direset ke 0, karena transmitter-nya juga gak reset.
        if source == "text":
            self._text_local_rx_count += 1
            last_seq = self._text_last_seq
            if last_seq is not None:
                gap = seq - last_seq - 1
                if gap > 0:
                    self._text_loss_total += gap
            self._text_last_seq = seq
            rx_count = self._text_local_rx_count
            loss_total = self._text_loss_total
        else:
            self._local_rx_count += 1
            last_seq = self._last_seq
            if last_seq is not None:
                gap = seq - last_seq - 1
                if gap > 0:
                    self._loss_total += gap
            self._last_seq = seq
            rx_count = self._local_rx_count
            loss_total = self._loss_total

        self.card_seq.set_value(f"{seq}")
        self.card_pktcount.set_value(f"{rx_count}")
        self.card_loss.set_value(f"{loss_total}")

        self.card_lat.setText(f"Lat: {lat:.6f}")
        self.card_lon.setText(f"Long: {lon:.6f}")
        if lat != 0.0:
            self.update_map("raw", lat, lon, heading)
            self.update_compass("raw", heading)
            self.update_heading_map("raw", heading)

        self.card_accel.set_value(f"{ax:.2f} / {ay:.2f} / {az:.2f}")
        self.card_gyro.set_value(f"{gx:.1f} / {gy:.1f} / {gz:.1f}")

        # TODO speed dari sensor asli: kalau ada wheel encoder / speed sensor,
        # ganti bagian ini biar gak cuma estimasi dari selisih GPS.
        now_t = time.monotonic()
        last_fix = self._last_text_fix if source == "text" else self._last_fix
        if last_fix is not None and lat != 0.0 and lon != 0.0:
            plat, plon, pt = last_fix
            dt_s = now_t - pt
            if dt_s > 0:
                dist_m = haversine_m(plat, plon, lat, lon)
                speed = dist_m / dt_s
                self.card_speed.set_value(f"{speed:.2f} m/s")
        if lat != 0.0 and lon != 0.0:
            new_fix = (lat, lon, now_t)
            if source == "text":
                self._last_text_fix = new_fix
            else:
                self._last_fix = new_fix

        if dist_cm < 0:
            self.card_dist.set_value("timeout")
        else:
            color = COLOR_BAD if dist_cm < 15 else (COLOR_WARN if dist_cm < OBSTACLE_WARN_CM else COLOR_OK)
            self.card_dist.set_value(f"{dist_cm} cm", color=color)

            zone = "warn" if dist_cm < OBSTACLE_WARN_CM else "ok"
            if zone == "warn" and self._prev_obstacle_zone != "warn":
                self._add_alert("Obstacle Warning", f"Distance: {dist_cm} cm", "warn")
            self._prev_obstacle_zone = zone

        if bumper == 1:
            self.bumper_indicator.set_value("kena woe!!", color=COLOR_BAD)
            if self._prev_bumper == 0:
                self._add_alert("hati hati dong kalo pake robot!", "kena oi", "bahaya")
        else:
            self.bumper_indicator.set_value("Aman", color=COLOR_OK)
        self._prev_bumper = bumper

    # ---------------------------------------------------
    def closeEvent(self, event):
        if self.reader_thread and self.reader_thread.is_alive():
            self.reader_thread.stop()
        self._stop_network_listeners()
        self._close_frame_recording()
        with self._qos_csv_lock:
            for csv_file, _writer in self._qos_csv_files.values():
                csv_file.close()
            self._qos_csv_files.clear()
        with self._text_csv_lock:
            for csv_file, _writer in self._text_csv_files.values():
                csv_file.close()
            self._text_csv_files.clear()
        super().closeEvent(event)


# =========================================================
# MAIN
# =========================================================
def main():
    app = QApplication(sys.argv)
    window = MainGUIWindow()
    window.show()
    app.exec()


if __name__ == '__main__':
    main()