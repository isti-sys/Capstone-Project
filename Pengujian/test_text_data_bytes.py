import csv
import json
import threading
from pathlib import Path
from types import SimpleNamespace

from RobotSimulator import encode_text_telemetry_packet
from guimain import MainGUIWindow, TEXT_DATA_CSV_FIELDS


def test_text_telemetry_sent_bytes_matches_encoded_packet_length():
    payload = {
        "type": "telemetry",
        "stream": "text",
        "packet_number": 1,
    }

    encoded_payload = encode_text_telemetry_packet(payload)

    assert json.loads(encoded_payload)["sent_bytes"] == len(encoded_payload)


def test_text_csv_saves_sent_and_received_bytes(tmp_path):
    gui = SimpleNamespace(
        _qos_csv_dir=tmp_path,
        _text_csv_files={},
        _text_csv_lock=threading.Lock(),
    )
    gui._get_text_csv_writer = lambda robot_ip, session_id: (
        MainGUIWindow._get_text_csv_writer(gui, robot_ip, session_id)
    )
    payload = {
        "type": "telemetry",
        "stream": "text",
        "robot_ip": "192.0.2.10",
        "network_session_id": 123,
        "packet_number": 1,
        "seq": 1,
        "send_time": 1_728_000_000.0,
        "receive_time": 1_728_000_001.0,
        "sent_bytes": 512,
        "received_bytes": 510,
    }

    MainGUIWindow._save_text_data_to_csv(gui, payload)

    csv_file, _ = gui._text_csv_files[("192.0.2.10", "123")]
    csv_path = Path(csv_file.name)
    csv_file.close()
    with csv_path.open(newline="", encoding="utf-8-sig") as output:
        reader = csv.DictReader(output)
        row = next(reader)

    assert reader.fieldnames == TEXT_DATA_CSV_FIELDS
    assert row["sent_bytes"] == "512"
    assert row["received_bytes"] == "510"
