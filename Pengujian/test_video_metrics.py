import csv
import hashlib
import math
import queue
import socket
import sqlite3
import struct
import threading
from collections import deque
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import Basestation
import Performance_Evaluation
import RobotSimulator
from Basestation import (
    BaseStationGUI,
    FrameAssembler,
    NetworkWorker,
    RECEIVED_FRAME_QUEUE_SIZE,
    VIDEO_QOS_CSV_FIELDS,
    calculate_rolling_fps,
    calculate_loss_pct,
    calculate_frame_interval_metrics,
    calculate_packet_interval_metrics,
    calculate_rate_kbps,
    update_rfc3550_jitter,
    update_video_measurement_window,
)
from RobotSimulator import (
    RobotSimulatorGUI,
    VIDEO_CHUNK_PAYLOAD_BYTES,
    VIDEO_FPS,
    VIDEO_JPEG_QUALITY,
    VIDEO_PACKET_HEADER_FORMAT,
    clamp_video_fps,
    calculate_encoded_frame_quality,
    merge_measured_metrics,
    next_video_frame_id,
    parse_sim7600_metrics,
)
from frame_quality import (
    calculate_frame_quality,
    create_frame_database,
    evaluate_session_frame_quality,
    store_frame,
)


def test_rate_uses_bits_per_second_in_decimal_kilobits():
    assert calculate_rate_kbps(1000, 1.0) == 8.0
    assert calculate_rate_kbps(1000, 0.0) is None


def test_loss_percentage_uses_missing_over_expected_packets():
    assert calculate_loss_pct(10, 8) == 20.0
    assert calculate_loss_pct(0, 0) == 0.0


def test_packet_loss_interval_uses_counter_deltas_and_keeps_cumulative_values_separate():
    assert calculate_packet_interval_metrics(100, 90, 130, 108) == {
        "network_interval_packets_sent": 30,
        "network_interval_packets_received": 18,
        "network_interval_packets_lost": 12,
        "network_interval_packet_loss_pct": 40.0,
    }


def test_frame_loss_interval_uses_expected_and_lost_counter_deltas():
    assert calculate_frame_interval_metrics(100, 4, 130, 10) == {
        "frame_interval_expected_count": 30,
        "frame_interval_received_count": 24,
        "frame_interval_loss_count": 6,
        "frame_interval_loss_pct": 20.0,
    }

    assert calculate_frame_interval_metrics(100, 4, 100, 4) == {
        "frame_interval_expected_count": 0,
        "frame_interval_received_count": 0,
        "frame_interval_loss_count": 0,
        "frame_interval_loss_pct": 0.0,
    }


def test_video_qos_event_preserves_interval_and_frame_counters():
    emitted = []
    worker = SimpleNamespace(
        qos_updated=SimpleNamespace(emit=emitted.append),
        _get_rssi_dbm=lambda value: value,
    )
    payload = {
        "stream": "video",
        "latency_ms": 10.0,
        "network_interval_packets_sent": 20,
        "network_interval_packets_received": 18,
        "network_interval_packets_lost": 2,
        "network_interval_packet_loss_pct": 10.0,
        "frame_expected_count": 12,
        "frame_received_count": 10,
        "frame_loss_count": 2,
        "frame_interval_expected_count": 5,
        "frame_interval_received_count": 4,
        "frame_interval_loss_count": 1,
        "frame_interval_loss_pct": 20.0,
    }

    NetworkWorker._emit_rtt_qos(worker, payload, recv_ts=123.0)

    assert emitted[0]["network_interval_packet_loss_pct"] == 10.0
    assert emitted[0]["frame_expected_count"] == 12
    assert emitted[0]["frame_received_count"] == 10
    assert emitted[0]["frame_loss_count"] == 2
    assert emitted[0]["frame_interval_expected_count"] == 5
    assert emitted[0]["frame_interval_received_count"] == 4
    assert emitted[0]["frame_interval_loss_count"] == 1
    assert emitted[0]["frame_interval_loss_pct"] == 20.0


def test_video_datagram_payload_fits_ipv6_minimum_mtu():
    application_header_bytes = struct.calcsize(VIDEO_PACKET_HEADER_FORMAT)
    assert VIDEO_CHUNK_PAYLOAD_BYTES == 1100
    assert VIDEO_CHUNK_PAYLOAD_BYTES + application_header_bytes <= 1232


def test_video_fps_is_limited_to_24_through_30():
    assert clamp_video_fps(20) == 24
    assert clamp_video_fps(24) == 24
    assert clamp_video_fps(27) == 27
    assert clamp_video_fps(30) == 30
    assert clamp_video_fps(35) == 30


def test_video_frame_ids_start_at_one_and_wrap_without_zero():
    assert next_video_frame_id(1) == 2
    assert next_video_frame_id(RobotSimulator.FRAME_ID_MODULUS) == 1


def test_begin_video_session_resets_frame_id_to_one(tmp_path):
    worker = RobotSimulator.RobotWorker()
    worker._video_frame_id = 42
    with (
        patch.object(RobotSimulator, "FRAME_QUALITY_DATA_DIR", tmp_path),
    ):
        session_id = worker.begin_video_session()
        assert worker._reference_frame_queue.maxsize == 0
        worker._queue_reference_frame(
            1,
            np.zeros((24, 32, 3), dtype=np.uint8),
        )
        worker.end_video_session()
        worker._finalize_video_session()

    assert worker._video_frame_id == 1
    assert not worker.streaming_active
    assert worker._reference_writer_thread is None
    reference_path = tmp_path / f"reference_{session_id}.sqlite3"
    connection = sqlite3.connect(reference_path)
    try:
        assert connection.execute(
            "SELECT frame_id FROM frames"
        ).fetchall() == [(1,)]
    finally:
        connection.close()


def test_video_datagram_sender_reuses_socket_and_dns_resolution():
    worker = RobotSimulator.RobotWorker()
    fake_socket = SimpleNamespace(
        sendto=lambda *args: len(args[0]),
        close=lambda: None,
    )
    address = (socket.AF_INET, socket.SOCK_DGRAM, 0, "", ("192.0.2.1", 9999))

    with (
        patch.object(
            RobotSimulator.socket,
            "getaddrinfo",
            return_value=[address],
        ) as resolve,
        patch.object(
            RobotSimulator.socket,
            "socket",
            return_value=fake_socket,
        ) as create_socket,
    ):
        assert worker._send_video_datagram(b"first")
        assert worker._send_video_datagram(b"second")
        worker._close_video_send_socket()

    resolve.assert_called_once()
    create_socket.assert_called_once_with(socket.AF_INET, socket.SOCK_DGRAM)


def test_combine_videos_flag_uses_default_project_video_paths():
    with patch(
        "sys.argv",
        ["Performance_Evaluation.py", "--combine-videos"],
    ):
        args = Performance_Evaluation.parse_args()

    simulator_video, basestation_video = Performance_Evaluation._video_inputs(args)
    project_directory = Path(Performance_Evaluation.__file__).resolve().parent
    assert simulator_video == project_directory / "keliling kampus.mp4"
    assert basestation_video == project_directory / "basestation keliling kampus.webm"


def test_per_datagram_jitter_uses_rfc3550_ewma_update():
    state = {"jitter_ms": 0.0}
    assert update_rfc3550_jitter(state, 100.0, 10.0) == 0.0
    jitter = update_rfc3550_jitter(state, 100.03, 10.04)
    assert math.isclose(jitter, 10.0 / 16.0)


def test_receive_video_metrics_use_one_second_average_windows():
    stats = {
        "measurement_started": 10.0,
        "measurement_frames": 0,
        "measurement_jpeg_bytes": 0,
        "measurement_udp_bytes": 0,
        "receive_fps": None,
        "receive_bitrate_kbps": None,
        "throughput_kbps": None,
    }
    stats["measurement_udp_bytes"] += 1200
    assert not update_video_measurement_window(stats, 10.5, 500)
    stats["measurement_udp_bytes"] += 1200
    assert update_video_measurement_window(stats, 11.0, 500)
    assert stats["receive_fps"] == 2.0
    assert stats["receive_bitrate_kbps"] == 8.0
    assert stats["throughput_kbps"] == 19.2
    assert calculate_rolling_fps(stats["frame_timestamps"], 12.1) == 0.0


def test_receive_fps_uses_recent_frames_instead_of_stale_one_second_bucket():
    stats = {
        "measurement_started": 0.0,
        "measurement_frames": 0,
        "measurement_jpeg_bytes": 0,
        "measurement_udp_bytes": 0,
    }
    for timestamp in (1.0, 1.04, 1.08, 1.12):
        update_video_measurement_window(stats, timestamp, 100)

    assert math.isclose(stats["receive_fps"], 25.0)
    assert calculate_rolling_fps(stats["frame_timestamps"], 2.2) == 0.0


def test_robot_and_base_station_share_the_same_fps_calculation():
    assert RobotSimulator.calculate_rolling_fps is calculate_rolling_fps
    frame_timestamps = deque((1.0, 1.04, 1.08, 1.12))

    assert math.isclose(
        RobotSimulator.calculate_rolling_fps(frame_timestamps, 1.12),
        calculate_rolling_fps(frame_timestamps, 1.12),
    )


def test_unbounded_reference_queue_accepts_frames_without_dropping():
    worker = RobotSimulator.RobotWorker()
    worker._session_recording_lock = threading.Lock()
    worker._reference_frame_queue = queue.Queue()
    worker._reference_writer_error = None
    worker._performance_lock = threading.Lock()
    worker._performance_samples = {}

    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    for frame_id in range(1, 92):
        assert worker._queue_reference_frame(frame_id, frame)

    assert worker._reference_frame_queue.maxsize == 0
    assert worker._reference_frame_queue.qsize() == 91


def test_streaming_uses_conservative_fps_jpeg_and_mtu_payload_settings():
    assert VIDEO_FPS == 25
    assert clamp_video_fps(VIDEO_FPS) == 25
    assert VIDEO_JPEG_QUALITY == 40
    assert VIDEO_CHUNK_PAYLOAD_BYTES == 1100
    assert RECEIVED_FRAME_QUEUE_SIZE == 90


def test_base_station_received_frame_writer_stores_from_background_queue(tmp_path):
    worker = NetworkWorker(
        SimpleNamespace(_frame_quality_data_dir=tmp_path),
    )
    worker._frame_recording_thread = threading.Thread(
        target=worker._write_received_frames,
        daemon=True,
    )
    worker._frame_recording_thread.start()
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    assert worker._queue_received_frame("127.0.0.1", 123, 1, frame)
    worker._frame_recording_queue.join()
    threading.Event().wait(1.1)
    database_path = worker._frame_database_paths[("127.0.0.1", "123")]
    connection = sqlite3.connect(database_path)
    try:
        assert connection.execute(
            "SELECT frame_id FROM frames"
        ).fetchall() == [(1,)]
    finally:
        connection.close()
        worker.close_frame_databases()


def test_full_base_station_recording_queue_drops_reference_not_video():
    worker = NetworkWorker(None)
    worker._frame_recording_queue = queue.Queue(maxsize=1)
    worker._frame_recording_queue.put_nowait(("occupied", 0, 0, None))

    assert not worker._queue_received_frame(
        "127.0.0.1",
        123,
        2,
        np.zeros((24, 32, 3), dtype=np.uint8),
    )
    assert ("127.0.0.1", "123") in worker._frame_recording_errors


def test_base_station_video_frame_mailbox_coalesces_to_latest_frame():
    worker = NetworkWorker(None)
    notifications = []
    worker.video_frame_ready.connect(lambda: notifications.append(True))

    worker.publish_video_frame(
        "old-frame",
        "127.0.0.1",
        1,
        1,
        10.0,
        10.1,
    )
    worker.publish_video_frame(
        "new-frame",
        "127.0.0.1",
        1,
        2,
        10.2,
        10.3,
    )

    assert notifications == [True]
    assert worker.take_latest_video_frame() == (
        "new-frame",
        "127.0.0.1",
        1,
        2,
        10.2,
        10.3,
    )


def test_base_station_fps_display_resets_after_frame_timeout():
    class FakeLabel:
        def __init__(self):
            self.text = None

        def setText(self, text):
            self.text = text

    label = FakeLabel()
    gui = SimpleNamespace(
        _last_receive_frame_at=0.0,
        metric_labels={"receive_fps": label},
    )
    with patch("Basestation.time.monotonic", return_value=1.1):
        BaseStationGUI._expire_receive_fps_display(gui)

    assert label.text == "FPS diterima\n0.0 frame/s"
    assert gui._last_receive_frame_at is None


def test_ack_missing_optional_values_do_not_erase_computed_quality():
    merged = merge_measured_metrics(
        {"psnr_db": 32.0, "ssim": 0.95},
        {"psnr_db": None, "ssim": None},
    )
    assert merged == {"psnr_db": 32.0, "ssim": 0.95}


def test_sim7600_signal_units_and_unknown_values():
    parsed = parse_sim7600_metrics(
        "+CSQ: 15,99\r\n+CESQ: 99,99,255,255,20,80"
    )
    assert parsed == {
        "rssi_dbm": -83,
        "rsrq_db": -10.0,
        "rsrp_dbm": -60,
        "has_measurement": True,
    }
    unknown = parse_sim7600_metrics(
        "+CSQ: 99,99\r\n+CESQ: 99,99,255,255,255,255"
    )
    assert unknown["rssi_dbm"] is None
    assert unknown["rsrq_db"] is None
    assert unknown["rsrp_dbm"] is None


def test_frame_assembly_keeps_robot_sessions_separate():
    assembler = FrameAssembler()
    first_stream = ("192.0.2.1", 10)
    second_stream = ("192.0.2.2", 20)
    assembler.add_chunk(first_stream, 3, 2, 0, b"first-")
    assembler.add_chunk(second_stream, 3, 2, 0, b"second-")
    assembler.add_chunk(first_stream, 3, 2, 1, b"robot")

    assert assembler.get_complete(first_stream) == (b"first-robot", None, 3)
    assert assembler.get_complete(second_stream) == (None, None, None)
    assembler.add_chunk(second_stream, 3, 2, 1, b"robot")
    assert assembler.get_complete(second_stream) == (b"second-robot", None, 3)


def test_video_packet_header_sender_and_receiver_formats_match():
    header_values = (12, 3, 1, 1200, 123.5, 987654321, 8, 9)

    assert (
        RobotSimulator.VIDEO_PACKET_HEADER_FORMAT
        == Basestation.VIDEO_PACKET_HEADER_FORMAT
    )
    packet_header = struct.pack(
        RobotSimulator.VIDEO_PACKET_HEADER_FORMAT,
        *header_values,
    )

    assert struct.calcsize(Basestation.VIDEO_PACKET_HEADER_FORMAT) == len(
        packet_header
    )
    assert struct.unpack(
        Basestation.VIDEO_PACKET_HEADER_FORMAT,
        packet_header,
    ) == header_values


def test_base_station_drains_queued_qos_updates_before_closing_csv(tmp_path):
    calls = []
    csv_file = (tmp_path / "metrics.csv").open("w", encoding="utf-8")

    def drain_queued_callbacks(receiver, event_type):
        assert receiver is gui
        assert event_type == Basestation.QEvent.Type.MetaCall
        assert not csv_file.closed
        calls.append("drain")

    worker = SimpleNamespace(
        stop_listeners=lambda: calls.append("stop"),
        close_frame_databases=lambda: calls.append("close_databases"),
    )
    gui = SimpleNamespace(
        worker=worker,
        _qos_csv_files={("192.0.2.10", "987654321"): (csv_file, None)},
        _qos_csv_lock=threading.Lock(),
    )
    event = SimpleNamespace(accept=lambda: calls.append("accept"))

    with patch.object(
        Basestation,
        "QCoreApplication",
        SimpleNamespace(sendPostedEvents=drain_queued_callbacks),
    ):
        BaseStationGUI.closeEvent(gui, event)

    assert calls == ["stop", "drain", "close_databases", "accept"]
    assert csv_file.closed
    assert gui._qos_csv_files == {}


def test_psnr_and_ssim_compare_source_to_decoded_frame():
    source = np.full((32, 32, 3), 100, dtype=np.uint8)
    identical_psnr, identical_ssim = calculate_encoded_frame_quality(
        source,
        source.copy(),
    )
    assert math.isinf(identical_psnr)
    assert identical_ssim == 1.0

    decoded = np.full((32, 32, 3), 125, dtype=np.uint8)
    psnr, ssim = calculate_encoded_frame_quality(source, decoded)
    assert math.isclose(psnr, 10.0 * math.log10((255.0 ** 2) / (25.0 ** 2)))
    assert ssim < 1.0


def test_session_quality_uses_matching_original_and_base_station_frames(tmp_path):
    reference_path = tmp_path / "reference.sqlite3"
    received_path = tmp_path / "received.sqlite3"
    reference = create_frame_database(reference_path)
    received = create_frame_database(received_path)
    original = np.full((32, 32, 3), 100, dtype=np.uint8)
    decoded = np.full((32, 32, 3), 125, dtype=np.uint8)
    store_frame(reference, 10, original)
    store_frame(reference, 11, original)
    store_frame(received, 10, decoded)
    reference.commit()
    received.commit()
    reference.close()
    received.close()

    result = evaluate_session_frame_quality(reference_path, received_path)
    expected_psnr, expected_ssim = calculate_frame_quality(original, decoded)
    assert result == {
        "psnr_scores": {10: expected_psnr},
        "ssim_scores": {10: expected_ssim},
        "frames_compared": 1,
    }


def test_csv_schema_contains_video_and_quality_metrics():
    assert VIDEO_QOS_CSV_FIELDS == [
        "frame_id",
        "send_time",
        "receive_time",
        "latency_ms",
        "jitter_ms",
        "throughput_kbps",
        "packet_loss_pct",
        "network_packets_sent",
        "network_packets_received",
        "network_packets_lost",
        "network_interval_packets_sent",
        "network_interval_packets_received",
        "network_interval_packets_lost",
        "network_interval_packet_loss_pct",
        "frame_loss_pct",
        "frame_expected_count",
        "frame_received_count",
        "frame_loss_count",
        "frame_interval_expected_count",
        "frame_interval_received_count",
        "frame_interval_loss_count",
        "frame_interval_loss_pct",
        "send_fps",
        "receive_fps",
        "send_bitrate_kbps",
        "receive_bitrate_kbps",
        "psnr_db",
        "ssim",
        "rssi_dbm",
        "rsrp_dbm",
        "rsrq_db",
    ]


def test_csv_writer_outputs_only_requested_columns_per_session(tmp_path):
    gui = SimpleNamespace(
        _qos_csv_dir=tmp_path,
        _qos_csv_files={},
        _qos_csv_lock=threading.Lock(),
        _realtime_measurements_enabled=True,
    )
    gui._get_qos_csv_writer = lambda robot_ip, session_id: (
        BaseStationGUI._get_qos_csv_writer(gui, robot_ip, session_id)
    )
    qos = {
        "type": "video",
        "robot_ip": "192.0.2.10",
        "packet_number": 7,
        "network_session_id": 987654321,
        "send_time": 1_728_000_000.1234567,
        "receive_time": 1_728_000_000.2345678,
        "latency_ms": 55.0617283945,
        "jitter_ms": 0.123456789123,
        "throughput_kbps": 120.123456789123,
        "frame_loss_pct": 2.0,
        "network_packet_loss_pct": 1.0,
        "network_packets_sent": 100,
        "network_packets_received": 99,
        "network_packets_lost": 1,
        "network_interval_packets_sent": 30,
        "network_interval_packets_received": 27,
        "network_interval_packets_lost": 3,
        "network_interval_packet_loss_pct": 10.0,
        "frame_expected_count": 200,
        "frame_received_count": 196,
        "frame_loss_count": 4,
        "frame_interval_expected_count": 30,
        "frame_interval_received_count": 28,
        "frame_interval_loss_count": 2,
        "frame_interval_loss_pct": 6.6666667,
        "send_fps": 29.99999999,
        "send_bitrate_kbps": 88.123456789,
        "receive_fps": 30.0,
        "receive_bitrate_kbps": 100.0,
        "rssi_dbm": -80,
        "rsrp_dbm": -100,
        "rsrq_db": -10,
    }

    BaseStationGUI._save_qos_to_csv(gui, qos)
    csv_file, _ = gui._qos_csv_files[("192.0.2.10", "987654321")]
    csv_path = Path(csv_file.name)
    csv_file.close()

    with csv_path.open(newline="", encoding="utf-8-sig") as output:
        reader = csv.DictReader(output)
        row = next(reader)
        assert reader.fieldnames == VIDEO_QOS_CSV_FIELDS
    assert row["throughput_kbps"] == "120.123"
    assert row["packet_loss_pct"] == "1.0"
    assert row["network_packets_sent"] == "100"
    assert row["network_packets_received"] == "99"
    assert row["network_packets_lost"] == "1"
    assert row["network_interval_packets_sent"] == "30"
    assert row["network_interval_packets_received"] == "27"
    assert row["network_interval_packets_lost"] == "3"
    assert row["network_interval_packet_loss_pct"] == "10.0"
    assert row["frame_loss_pct"] == "2.0"
    assert row["frame_expected_count"] == "200"
    assert row["frame_received_count"] == "196"
    assert row["frame_loss_count"] == "4"
    assert row["frame_interval_expected_count"] == "30"
    assert row["frame_interval_received_count"] == "28"
    assert row["frame_interval_loss_count"] == "2"
    assert row["frame_interval_loss_pct"] == "6.67"
    assert row["psnr_db"] == ""
    assert row["ssim"] == ""
    assert row["rssi_dbm"] == "-80"
    assert row["rsrq_db"] == "-10"
    assert row["rsrp_dbm"] == "-100"
    assert set(row) == set(VIDEO_QOS_CSV_FIELDS)
    assert row["send_time"].count(":") == 2
    assert row["receive_time"].count(":") == 2
    assert row["jitter_ms"] == "0.123"
    assert row["latency_ms"] == "55.062"
    assert row["frame_id"] == "7"
    assert row["send_fps"] == "30.0"
    assert row["receive_fps"] == "30.0"
    assert "987654321" in csv_path.stem


def test_offline_evaluator_matches_session_from_minimal_csv_filename(tmp_path):
    session_id = 123456789
    robot_hash = hashlib.sha256(b"192.0.2.10").hexdigest()[:12]
    csv_path = tmp_path / (
        f"hasil_pengujian_video_{robot_hash}_{session_id}.csv"
    )
    frame_quality_dir = tmp_path / "frame_quality_sessions"
    frame_quality_dir.mkdir()
    reference_path = frame_quality_dir / f"reference_{session_id}.sqlite3"
    received_path = frame_quality_dir / f"received_{robot_hash}_{session_id}.sqlite3"

    original = np.full((32, 32, 3), 100, dtype=np.uint8)
    decoded = np.full((32, 32, 3), 125, dtype=np.uint8)
    reference = create_frame_database(reference_path)
    received = create_frame_database(received_path)
    store_frame(reference, 4, original)
    store_frame(received, 4, decoded)
    reference.commit()
    received.commit()
    reference.close()
    received.close()

    with csv_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=VIDEO_QOS_CSV_FIELDS)
        writer.writeheader()
        writer.writerow({"frame_id": 4})

    with (
        patch.object(Performance_Evaluation, "__file__", str(tmp_path / "Performance_Evaluation.py")),
        patch("sys.argv", ["Performance_Evaluation.py", "--input", str(csv_path)]),
    ):
        Performance_Evaluation.main()

    filled = pd.read_csv(
        csv_path.with_name(csv_path.stem + "_filled.csv"),
        encoding="utf-8-sig",
    )
    expected_psnr, expected_ssim = calculate_frame_quality(original, decoded)
    assert math.isclose(filled.loc[0, "psnr_db"], expected_psnr)
    assert math.isclose(filled.loc[0, "ssim"], expected_ssim)
    summary = pd.read_csv(
        tmp_path / "visualisasi_pengujian" / "ringkasan_statistik.csv",
        index_col=0,
    )
    assert summary.index.tolist() == ["psnr_db", "ssim"]
    assert sorted(
        path.name for path in (tmp_path / "visualisasi_pengujian").iterdir()
    ) == ["boxplot_distribusi_metrik.png", "ringkasan_statistik.csv"]


def test_robot_and_base_station_save_frames_locally_for_offline_quality(tmp_path):
    robot_data_dir = tmp_path / "robot"
    base_data_dir = tmp_path / "base_station"
    robot_data_dir.mkdir()
    base_data_dir.mkdir()
    source = np.full((32, 32, 3), 100, dtype=np.uint8)
    received = np.full((32, 32, 3), 125, dtype=np.uint8)
    robot_worker = RobotSimulator.RobotWorker()

    with patch.object(RobotSimulator, "FRAME_QUALITY_DATA_DIR", robot_data_dir):
        session_id = robot_worker.begin_video_session()
        assert robot_worker._queue_reference_frame(1, source)
        robot_worker.end_video_session()
        robot_worker._finalize_video_session()

    reference_path = robot_data_dir / f"reference_{session_id}.sqlite3"
    assert reference_path.is_file()
    assert not robot_worker.streaming_active
    assert not robot_worker.session_recording_pending

    base_worker = NetworkWorker(
        SimpleNamespace(_frame_quality_data_dir=base_data_dir)
    )
    base_worker._store_received_frame("127.0.0.1", session_id, 1, received)
    received_path = base_worker._received_frame_database_path(
        "127.0.0.1",
        session_id,
    )
    assert received_path is not None and received_path.is_file()
    base_worker.close_frame_databases()

    local_reference_path = base_data_dir / reference_path.name
    local_reference_path.write_bytes(reference_path.read_bytes())
    quality = evaluate_session_frame_quality(
        local_reference_path,
        received_path,
    )
    expected_psnr, expected_ssim = calculate_frame_quality(source, received)
    assert quality == {
        "psnr_scores": {1: expected_psnr},
        "ssim_scores": {1: expected_ssim},
        "frames_compared": 1,
    }


def test_close_after_local_recording_finishes_and_closes_window():
    calls = []
    worker = SimpleNamespace(
        streaming_active=False,
        session_recording_pending=True,
        running=True,
    )
    gui = SimpleNamespace(
        _close_after_session=False,
        _allow_close_after_session=False,
        worker=worker,
        close=lambda: calls.append("close"),
    )

    RobotSimulatorGUI.closeEvent(
        gui,
        SimpleNamespace(ignore=lambda: calls.append("ignore")),
    )
    assert gui._close_after_session
    assert calls == ["ignore"]

    gui._close_after_session = False
    gui._allow_close_after_session = True
    RobotSimulatorGUI.closeEvent(
        gui,
        SimpleNamespace(accept=lambda: calls.append("accept")),
    )
    assert calls == ["ignore", "accept"]


def test_latest_qos_columns_are_included_in_visualizations(tmp_path):
    data = pd.DataFrame({
        "source_file": ["4g.csv", "4g.csv", "5g.csv", "5g.csv"],
        "stream_type": ["video"] * 4,
        "sample_number": [1, 2, 1, 2],
        "latency_estimate_ms": [15.0, 20.0, 8.0, 12.0],
        "frame_ack_round_trip_ms": [30.0, 40.0, 16.0, 24.0],
        "network_packet_loss_pct": [0.0, 2.0, 0.0, 1.0],
        "frame_loss_pct": [0.0, 1.0, 0.0, 0.5],
        "psnr_db": [30.0, 28.0, 35.0, 32.0],
    })

    metrics = Performance_Evaluation.available_metrics(data)

    assert "latency_estimate_ms" in metrics
    assert "frame_ack_round_trip_ms" in metrics
    assert "frame_loss_pct" in metrics

    with patch("Performance_Evaluation.save_figure") as save_figure:
        Performance_Evaluation.plot_dashboard(data, metrics, tmp_path, False)
    figure = save_figure.call_args.args[0]
    assert figure.axes[0].get_title() == "Estimated latency (ms)"
    assert figure.axes[0].get_ylabel() == "Estimated latency (ms)"
    assert list(figure.axes[0].lines[0].get_ydata()) == [15.0, 20.0]
    assert figure.axes[0].lines[1].get_label() == "5g.csv"
    plt.close(figure)

    Performance_Evaluation.write_summary(
        data,
        ["latency_estimate_ms"],
        tmp_path,
    )
    summary = pd.read_csv(
        tmp_path / "ringkasan_statistik.csv",
    )
    assert summary["Parameter"].tolist() == ["Estimated latency (ms)"] * 2
    assert summary["Sumber"].tolist() == ["4g.csv", "5g.csv"]
    assert summary["Jumlah data"].tolist() == [2, 2]
    assert summary["Rata-rata"].tolist() == [17.5, 10.0]
    assert summary["Minimum"].tolist() == [15.0, 8.0]
    assert summary["Maksimum"].tolist() == [20.0, 12.0]


def test_parameter_distribution_uses_violin_shapes_and_handles_constants(tmp_path):
    data = pd.DataFrame({
        "source_file": ["4g.csv", "4g.csv", "4g.csv", "5g.csv", "5g.csv"],
        "stream_type": ["video"] * 5,
        "sample_number": [1, 2, 3, 1, 2],
        "latency_ms": [10.0, 20.0, 30.0, 15.0, 25.0],
        "rssi_dbm": [-80.0, -80.0, -80.0, -70.0, -70.0],
    })

    with patch("Performance_Evaluation.save_figure") as save_figure:
        Performance_Evaluation.plot_distributions(
            data,
            ["latency_ms", "rssi_dbm"],
            tmp_path,
            False,
        )

    figure = save_figure.call_args.args[0]
    assert len(figure.axes[0].collections) >= 2
    assert [tick.get_text() for tick in figure.axes[0].get_xticklabels()] == [
        "4g.csv",
        "5g.csv",
    ]
    assert len(figure.axes[1].collections) >= 2
    plt.close(figure)
