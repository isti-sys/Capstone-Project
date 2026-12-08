from pathlib import Path

import pandas as pd

from gabungkan_hasil_pengujian import add_minute_buckets


def make_time_data(elapsed_seconds):
    data = pd.DataFrame(
        {
            "timestamp": pd.Timestamp("2026-01-01")
            + pd.to_timedelta(elapsed_seconds, unit="s")
        }
    )
    return data


def test_minutes_map_to_requested_route_points_for_tests_one_and_two():
    data = make_time_data(
        [
            0,
            299,
            300,
            599,
            600,
            899,
            900,
            1199,
            1200,
            1499,
            1500,
            1799,
            1800,
        ]
    )

    for filename in ("Pengujian_1.csv", "Pengujian_2.csv"):
        mapped = add_minute_buckets(data, Path(filename))
        assert mapped["titik_index"].tolist() == [0] * 2 + [1] * 2 + [2] * 2 + [
            3
        ] * 2 + [4] * 2 + [5] * 2


def test_tests_three_through_seven_start_at_elapsed_minute_two():
    data = make_time_data(
        [
            0,
            120,
            419,
            420,
            719,
            720,
            1019,
            1020,
            1319,
            1320,
            1619,
            1620,
            1919,
            1920,
        ]
    )

    expected_points = [0] * 2 + [1] * 2 + [2] * 2 + [3] * 2 + [4] * 2 + [5] * 2
    for filename in (
        "Pengujian_3.csv",
        "Pengujian_4.csv",
        "Pengujian_5.csv",
        "Pengujian_6.csv",
        "Pengujian_7.csv",
    ):
        mapped = add_minute_buckets(data, Path(filename))
        assert mapped["titik_index"].tolist() == expected_points
        assert len(mapped) == 12


def test_minute_clock_rollover_does_not_restart_the_test_timeline():
    data = pd.DataFrame(
        {
            "receive_time": [
                "42:45.0",
                "47:44.9",
                "47:45.0",
                "52:44.9",
                "52:45.0",
                "57:44.9",
                "57:45.0",
                "59:59.0",
                "00:00.0",
                "02:44.9",
                "02:45.0",
                "07:44.9",
                "07:45.0",
                "12:44.9",
                "12:45.0",
            ]
        }
    )

    mapped = add_minute_buckets(data, Path("Pengujian_2.csv"))

    assert mapped["titik_index"].tolist() == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
        3,
        3,
        4,
        4,
        5,
        5,
    ]
