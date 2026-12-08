from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import Performance_Evaluation as performance_evaluation
from Performance_Evaluation import (
    create_boxplots,
    create_metric_point_lines,
    create_metric_time_series,
    create_point_boxplots,
    mean_metric_value,
    metric_values,
    summarize_frame_loss_by_point,
)
from gabungkan_hasil_pengujian import POINT_NAMES, add_minute_buckets


def test_metric_values_falls_back_to_available_column_alias():
    data = pd.DataFrame(
        {
            "latency_ms": [float("nan"), 42.0],
            "latency_estimate_ms": [37.0, 45.0],
        }
    )

    assert metric_values(data, ("latency_ms", "latency_estimate_ms")).tolist() == [
        37.0,
        42.0,
    ]


def test_mean_metric_value_averages_finite_values_only():
    data = pd.DataFrame(
        {
            "latency_ms": [10.0, float("nan"), float("inf")],
            "latency_estimate_ms": [20.0, 30.0, 40.0],
        }
    )

    assert mean_metric_value(data, ("latency_ms", "latency_estimate_ms")) == 20.0
    assert pd.isna(mean_metric_value(data.iloc[:, :0], ("missing_metric",)))


def test_frame_loss_summary_aggregates_interval_counters_by_point():
    point_data = pd.DataFrame(
        {
            "titik": [point for point in POINT_NAMES for _ in range(2)],
        }
    )
    data = pd.DataFrame(
        {
            "frame_interval_expected_count": [10, 20] * len(POINT_NAMES),
            "frame_interval_loss_count": [1, 4] * len(POINT_NAMES),
        }
    )

    summary = summarize_frame_loss_by_point(data, point_data)

    assert summary["titik"].tolist() == list(POINT_NAMES)
    assert np.allclose(summary["frame_interval_loss_pct"], 5 / 30 * 100)


def test_frame_loss_summary_reconstructs_legacy_frame_id_gaps_per_point():
    elapsed_seconds = [
        0, 60, 120,
        300, 360, 420,
        600, 660, 720,
        900, 960, 1020,
        1200, 1260, 1320,
        1500, 1560, 1620,
    ]
    data = pd.DataFrame(
        {
            "receive_time": pd.Timestamp("2026-01-01")
            + pd.to_timedelta(elapsed_seconds, unit="s"),
            "frame_id": [
                1, 2, 4,
                5, 7, 8,
                9, 10, 12,
                13, 15, 16,
                17, 18, 20,
                21, 22, 24,
            ],
        }
    )
    point_data = add_minute_buckets(data, Path("Pengujian_1.csv"))
    point_data["titik"] = point_data["titik_index"].map(
        dict(enumerate(POINT_NAMES))
    )

    summary = summarize_frame_loss_by_point(data, point_data)

    assert summary["frame_interval_expected_count"].tolist() == [
        3, 4, 4, 4, 4, 4
    ]
    assert summary["frame_interval_loss_count"].tolist() == [1, 1, 1, 1, 1, 1]
    assert np.allclose(
        summary["frame_interval_loss_pct"],
        [100 / 3, 25, 25, 25, 25, 25],
    )


def test_boxplots_are_written_for_each_test_distribution(tmp_path):
    test_data = [
        (
            "Uji 1",
            pd.DataFrame(
                {
                    "psnr_db": [30.0, 32.0, 40.0],
                    "ssim": [0.8, 0.9, 0.95],
                    "latency_estimate_ms": [80.0, 90.0, 500.0],
                    "jitter_ms": [4.0, 5.0, 6.0],
                    "throughput_kbps": [800.0, 900.0, 1000.0],
                    "network_packet_loss_pct": [0.0, 1.0, 2.0],
                    "rsrp_dbm": [-80.0, -85.0, -90.0],
                    "rsrq_db": [-8.0, -10.0, -12.0],
                    "rssi_dbm": [-60.0, -65.0, -70.0],
                }
            ),
        ),
        (
            "Uji 2",
            pd.DataFrame(
                {
                    "psnr_db": [31.0, 35.0],
                    "ssim": [0.85, 0.92],
                    "latency_ms": [70.0, 120.0],
                    "jitter_ms": [3.0, 8.0],
                    "throughput_kbps": [700.0, 1100.0],
                    "packet_loss_pct": [0.5, 1.5],
                    "rsrp_dbm": [-75.0, -88.0],
                    "rsrq_db": [-7.0, -11.0],
                    "rssi_dbm": [-58.0, -69.0],
                }
            ),
        ),
    ]
    frame_loss_data = pd.DataFrame(
        [
            {
                "pengujian": label,
                "titik": point,
                "frame_interval_loss_pct": point_index + 1.0,
            }
            for label, _ in test_data
            for point_index, point in enumerate(POINT_NAMES)
        ]
    )
    output_path = tmp_path / "boxplot.png"

    create_boxplots(test_data, output_path, frame_loss_data)

    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_point_boxplots_are_written_for_all_six_points(tmp_path):
    point_data = pd.DataFrame(
        {
            "titik": POINT_NAMES,
            "psnr_db": [30.0, 31.0, 32.0, 33.0, 34.0, 35.0],
        }
    )
    frame_loss_data = pd.DataFrame(
        {
            "pengujian": ["Uji 1"] * len(POINT_NAMES),
            "titik": POINT_NAMES,
            "frame_interval_loss_pct": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    output_path = tmp_path / "boxplot_per_titik.png"

    create_point_boxplots(
        point_data,
        output_path,
        test_count=4,
        frame_loss_data=frame_loss_data,
    )

    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_metric_point_lines_show_means_for_all_points_and_metrics(
    tmp_path, monkeypatch
):
    captured = {}
    original_subplots = performance_evaluation.plt.subplots

    def capture_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        captured["axes"] = axes
        return figure, axes

    monkeypatch.setattr(performance_evaluation.plt, "subplots", capture_subplots)
    point_data = pd.DataFrame(
        {
            "titik": [point for point in POINT_NAMES for _ in range(2)],
            "latency_ms": np.arange(12, dtype=float),
            "jitter_ms": np.arange(12, dtype=float) + 10,
            "throughput_kbps": np.arange(12, dtype=float) + 20,
            "packet_loss_pct": np.arange(12, dtype=float) + 30,
            "frame_loss_pct": np.arange(12, dtype=float) + 40,
            "psnr_db": np.arange(12, dtype=float) + 50,
            "ssim": np.arange(12, dtype=float) + 60,
            "rssi_dbm": np.arange(12, dtype=float) - 70,
            "rsrp_dbm": np.arange(12, dtype=float) - 80,
            "rsrq_db": np.arange(12, dtype=float) - 90,
        }
    )
    output_path = tmp_path / "grafik_metrik_per_titik.png"
    frame_loss_data = pd.DataFrame(
        {
            "pengujian": ["Uji 1"] * len(POINT_NAMES),
            "titik": POINT_NAMES,
            "frame_interval_expected_count": [100] * len(POINT_NAMES),
            "frame_interval_loss_count": list(range(40, 40 + len(POINT_NAMES))),
        }
    )

    create_metric_point_lines(
        point_data,
        output_path,
        test_count=7,
        frame_loss_data=frame_loss_data,
    )

    axes = captured["axes"]
    assert axes.shape == (5, 2)
    assert [axis.get_title() for axis in axes.flat] == [
        "Latency (ms)",
        "Jitter (ms)",
        "Throughput (kbps)",
        "Packet Loss (%)",
        "Frame loss (interval %)",
        "PSNR (dB)",
        "SSIM",
        "RSSI (dBm)",
        "RSRP (dBm)",
        "RSRQ (dB)",
    ]
    for axis, column in zip(
        list(axes.flat)[:4],
        (
            "latency_ms",
            "jitter_ms",
            "throughput_kbps",
            "packet_loss_pct",
        ),
    ):
        expected = point_data.groupby("titik")[column].mean().reindex(POINT_NAMES)
        assert np.allclose(
            axis.lines[0].get_ydata(),
            expected.to_numpy(),
        )
    assert np.allclose(
        axes.flat[4].lines[0].get_ydata(),
        np.arange(40, 40 + len(POINT_NAMES), dtype=float),
    )
    assert output_path.is_file()
    assert output_path.stat().st_size > 0


@pytest.mark.parametrize(
    ("test_number", "minute_ranges"),
    [
        (1, ("0-5", "5-10", "10-15", "15-20", "20-25", "25-30")),
        (4, ("2-7", "7-12", "12-17", "17-22", "22-27", "27-32")),
    ],
)
def test_per_test_point_plot_shows_averages_and_requested_minute_ranges(
    tmp_path, monkeypatch, test_number, minute_ranges
):
    captured = {}
    original_subplots = performance_evaluation.plt.subplots

    def capture_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        captured["axes"] = axes
        return figure, axes

    monkeypatch.setattr(performance_evaluation.plt, "subplots", capture_subplots)
    point_data = pd.DataFrame(
        {
            "titik": [point for point in POINT_NAMES for _ in range(2)],
            "latency_ms": np.arange(12, dtype=float),
        }
    )
    output_path = (
        tmp_path / f"rata_rata_parameter_per_titik_pengujian_{test_number}.png"
    )

    create_metric_point_lines(
        point_data,
        output_path,
        test_count=1,
        test_number=test_number,
    )

    axes = captured["axes"]
    assert axes.flat[0].lines[0].get_ydata().tolist() == [
        0.5,
        2.5,
        4.5,
        6.5,
        8.5,
        10.5,
    ]
    assert [
        label.get_text() for label in axes.flat[0].get_xticklabels()
    ] == [
        f"{point}\n{minute_range} menit"
        for point, minute_range in zip(
            (*POINT_NAMES[:5], "BASE STATION"), minute_ranges
        )
    ]
    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_metric_time_series_plot_all_metric_averages_per_test(tmp_path, monkeypatch):
    captured = {}
    original_subplots = performance_evaluation.plt.subplots

    def capture_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        captured["axes"] = axes
        return figure, axes

    monkeypatch.setattr(performance_evaluation.plt, "subplots", capture_subplots)
    test_data = [
        (
            f"Uji {index}",
            pd.DataFrame(
                {
                    "latency_estimate_ms": [index * 10.0, index * 10.0 + 20.0],
                    "jitter_ms": [index * 1.0, index * 1.0 + 2.0],
                    "throughput_kbps": [index * 100.0, index * 100.0 + 200.0],
                    "network_packet_loss_pct": [
                        index * 0.1,
                        index * 0.1 + 0.2,
                    ],
                    "frame_loss_pct": [index * 0.2, index * 0.2 + 0.2],
                    "psnr_db": [30.0 + index, 32.0 + index],
                    "ssim": [0.80 + index * 0.01, 0.82 + index * 0.01],
                    "rssi_dbm": [-50.0 - index, -52.0 - index],
                    "rsrp_dbm": [-70.0 - index, -72.0 - index],
                    "rsrq_db": [-10.0 - index, -12.0 - index],
                }
            ),
        )
        for index in range(1, 8)
    ]
    output_path = tmp_path / "grafik_metrik_per_pengujian.png"
    frame_loss_data = pd.DataFrame(
        [
            {
                "pengujian": f"Uji {index}",
                "titik": point,
                "frame_interval_expected_count": 100,
                "frame_interval_loss_count": index - 1,
            }
            for index in range(1, 8)
            for point in POINT_NAMES
        ]
    )

    create_metric_time_series(test_data, output_path, frame_loss_data)

    axes = captured["axes"]
    assert axes.shape == (5, 2)
    assert [axis.get_title() for axis in axes.flat] == [
        "Latency (ms)",
        "Jitter (ms)",
        "Throughput (kbps)",
        "Packet Loss (%)",
        "Frame loss (interval %)",
        "PSNR (dB)",
        "SSIM",
        "RSSI (dBm)",
        "RSRP (dBm)",
        "RSRQ (dB)",
    ]
    assert np.allclose(
        [axis.lines[0].get_ydata()[0] for axis in axes.flat],
        [20.0, 2.0, 200.0, 0.2, 0.0, 32.0, 0.82, -52.0, -72.0, -12.0],
    )
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
