import sqlite3
from pathlib import Path

import cv2
import numpy as np


def create_frame_database(database_path):
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS frames (
            frame_id INTEGER PRIMARY KEY,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            frame_png BLOB NOT NULL
        )
        """
    )
    connection.commit()
    return connection


def store_frame(connection, frame_id, frame):
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Frame quality recordings require a BGR color frame")

    encoded, png = cv2.imencode(".png", frame)
    if not encoded:
        raise RuntimeError("Failed to encode a lossless frame")

    height, width = frame.shape[:2]
    connection.execute(
        """
        INSERT OR REPLACE INTO frames (frame_id, width, height, frame_png)
        VALUES (?, ?, ?, ?)
        """,
        (int(frame_id), width, height, png.tobytes()),
    )
    if connection.total_changes % 30 == 0:
        connection.commit()


def calculate_frame_quality(reference, received):
    if reference.shape != received.shape:
        raise ValueError("Reference and received frame dimensions must match")

    reference_float = reference.astype(np.float64)
    received_float = received.astype(np.float64)
    mse = float(np.mean((reference_float - received_float) ** 2))
    psnr_db = float("inf") if mse == 0 else 10.0 * np.log10((255.0 ** 2) / mse)

    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32)
    received_gray = cv2.cvtColor(received, cv2.COLOR_BGR2GRAY).astype(np.float32)
    reference_mean = cv2.GaussianBlur(reference_gray, (11, 11), 1.5)
    received_mean = cv2.GaussianBlur(received_gray, (11, 11), 1.5)
    reference_variance = (
        cv2.GaussianBlur(reference_gray * reference_gray, (11, 11), 1.5)
        - reference_mean * reference_mean
    )
    received_variance = (
        cv2.GaussianBlur(received_gray * received_gray, (11, 11), 1.5)
        - received_mean * received_mean
    )
    covariance = (
        cv2.GaussianBlur(reference_gray * received_gray, (11, 11), 1.5)
        - reference_mean * received_mean
    )
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_map = (
        (2 * reference_mean * received_mean + c1)
        * (2 * covariance + c2)
        / (
            (reference_mean ** 2 + received_mean ** 2 + c1)
            * (reference_variance + received_variance + c2)
        )
    )
    return psnr_db, float(np.mean(ssim_map[5:-5, 5:-5]))


def evaluate_session_frame_quality(
    reference_database_path,
    received_database_path,
    frame_step=1,
):
    reference_path = Path(reference_database_path).resolve()
    received_path = Path(received_database_path).resolve()
    if not reference_path.is_file() or not received_path.is_file():
        raise FileNotFoundError(
            "Both reference and received frame recordings are required"
        )

    reference = sqlite3.connect(f"{reference_path.as_uri()}?mode=ro", uri=True)
    try:
        reference.execute(
            "ATTACH DATABASE ? AS received_db",
            (f"{received_path.as_uri()}?mode=ro",),
        )
        query = """
            SELECT source.frame_id, source.width, source.height,
                   source.frame_png, received.width, received.height,
                   received.frame_png
            FROM main.frames AS source
            JOIN received_db.frames AS received USING (frame_id)
            ORDER BY source.frame_id
        """
        frame_scores = {}
        frame_counter = 0
        for (
            frame_id,
            source_width,
            source_height,
            source_png,
            received_width,
            received_height,
            received_png,
        ) in reference.execute(query):
            frame_counter += 1
            if frame_step > 1 and (frame_counter % frame_step) != 0:
                continue
            if (received_width, received_height) != (source_width, source_height):
                raise ValueError(
                    f"Received frame {frame_id} dimensions do not match the reference"
                )
            source_frame = cv2.imdecode(
                np.frombuffer(source_png, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            received_frame = cv2.imdecode(
                np.frombuffer(received_png, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if source_frame is None or received_frame is None:
                raise ValueError(f"Could not decode frame {frame_id} for quality analysis")
            frame_scores[frame_id] = calculate_frame_quality(
                source_frame,
                received_frame,
            )
        if not frame_scores:
            raise ValueError("No matching reference and received frames are available")
        return {
            "psnr_scores": {
                frame_id: scores[0] for frame_id, scores in frame_scores.items()
            },
            "ssim_scores": {
                frame_id: scores[1] for frame_id, scores in frame_scores.items()
            },
            "frames_compared": len(frame_scores),
        }
    finally:
        reference.close()
