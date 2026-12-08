import argparse
import glob
import hashlib
import re
import sqlite3
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from frame_quality import evaluate_session_frame_quality
from gabungkan_hasil_pengujian import (
    POINT_NAMES,
    add_minute_buckets,
)


FRAME_ID_MODULUS = 1_000_000


METRIC_SPECS = (
    ("PSNR (dB)", ("psnr_db",)),
    ("SSIM", ("ssim",)),
    ("Latency (ms)", ("latency_ms", "latency_estimate_ms")),
    ("Jitter (ms)", ("jitter_ms",)),
    ("Throughput (kbps)", ("throughput_kbps",)),
    ("Packet loss (%)", ("packet_loss_pct", "network_packet_loss_pct")),
    ("RSRP (dBm)", ("rsrp_dbm",)),
    ("RSRQ (dB)", ("rsrq_db",)),
    ("RSSI (dBm)", ("rssi_dbm",)),
    ("Frame loss (interval %)", ("frame_interval_loss_pct",)),
)
AVERAGE_METRIC_SPECS = (
    ("Latency (ms)", ("latency_ms", "latency_estimate_ms")),
    ("Jitter (ms)", ("jitter_ms",)),
    ("Throughput (kbps)", ("throughput_kbps",)),
    ("Packet Loss (%)", ("packet_loss_pct", "network_packet_loss_pct")),
    ("Frame loss (interval %)", ("frame_interval_loss_pct",)),
    ("PSNR (dB)", ("psnr_db",)),
    ("SSIM", ("ssim",)),
    ("RSSI (dBm)", ("rssi_dbm",)),
    ("RSRP (dBm)", ("rsrp_dbm",)),
    ("RSRQ (dB)", ("rsrq_db",)),
)


def load_csv(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df


def metric_values(data, columns):
    values = pd.Series(float("nan"), index=data.index)
    for column in columns:
        if column in data.columns:
            values = values.fillna(pd.to_numeric(data[column], errors="coerce"))
    return values


def mean_metric_value(data, columns):
    values = metric_values(data, columns).to_numpy(dtype=float)
    finite_values = values[np.isfinite(values)]
    return float(finite_values.mean()) if finite_values.size else float("nan")


def summarize_frame_loss_by_point(data, point_data):
    expected = pd.Series(float("nan"), index=data.index)
    lost = pd.Series(float("nan"), index=data.index)
    interval_columns = {
        "frame_interval_expected_count",
        "frame_interval_loss_count",
    }
    cumulative_columns = {"frame_expected_count", "frame_loss_count"}

    if interval_columns.issubset(data.columns):
        expected = pd.to_numeric(
            data["frame_interval_expected_count"], errors="coerce"
        )
        lost = pd.to_numeric(data["frame_interval_loss_count"], errors="coerce")
    elif cumulative_columns.issubset(data.columns):
        session_columns = [
            column
            for column in ("robot_ip", "network_session_id")
            if column in data.columns
        ]
        groups = (
            data.groupby(session_columns, sort=False, dropna=False)
            if session_columns
            else [(None, data)]
        )
        for _, group in groups:
            expected_counts = pd.to_numeric(
                group["frame_expected_count"], errors="coerce"
            )
            lost_counts = pd.to_numeric(group["frame_loss_count"], errors="coerce")
            expected_delta = expected_counts.diff()
            lost_delta = lost_counts.diff()
            if not group.empty:
                expected_delta.iloc[0] = expected_counts.iloc[0]
                lost_delta.iloc[0] = lost_counts.iloc[0]
            expected.loc[group.index] = expected_delta.clip(lower=0)
            lost.loc[group.index] = lost_delta.clip(lower=0)
    elif "frame_id" in data.columns:
        session_columns = [
            column
            for column in ("robot_ip", "network_session_id")
            if column in data.columns
        ]
        groups = (
            data.groupby(session_columns, sort=False, dropna=False)
            if session_columns
            else [(None, data)]
        )
        for _, group in groups:
            frame_ids = pd.to_numeric(group["frame_id"], errors="coerce")
            previous_ids = frame_ids.shift()
            frame_delta = (frame_ids - previous_ids) % FRAME_ID_MODULUS
            valid_delta = (
                previous_ids.notna()
                & frame_ids.notna()
                & frame_delta.gt(0)
                & frame_delta.le(FRAME_ID_MODULUS // 2)
            )
            expected.loc[group.index] = frame_delta.where(valid_delta, 0)
            lost.loc[group.index] = (frame_delta - 1).where(valid_delta, 0)
            expected.loc[group.index[frame_ids.isna()]] = float("nan")
            lost.loc[group.index[frame_ids.isna()]] = float("nan")

    point_frame_counts = pd.DataFrame(
        {
            "titik": point_data["titik"],
            "frame_interval_expected_count": expected.reindex(point_data.index),
            "frame_interval_loss_count": lost.reindex(point_data.index),
        },
        index=point_data.index,
    )
    totals = (
        point_frame_counts.groupby("titik")[
            ["frame_interval_expected_count", "frame_interval_loss_count"]
        ]
        .sum(min_count=1)
        .reindex(POINT_NAMES)
    )
    totals["frame_interval_loss_pct"] = (
        totals["frame_interval_loss_count"]
        .div(totals["frame_interval_expected_count"])
        .mul(100)
        .where(totals["frame_interval_expected_count"] > 0)
    )
    totals.index.name = "titik"
    return totals.reset_index()


def aggregate_frame_loss_percentages(frame_loss_data, group_column):
    required_columns = {
        group_column,
        "frame_interval_expected_count",
        "frame_interval_loss_count",
    }
    if frame_loss_data is None or not required_columns.issubset(frame_loss_data.columns):
        return pd.Series(dtype=float)

    totals = frame_loss_data.groupby(group_column)[
        ["frame_interval_expected_count", "frame_interval_loss_count"]
    ].sum(min_count=1)
    return (
        totals["frame_interval_loss_count"]
        .div(totals["frame_interval_expected_count"])
        .mul(100)
        .where(totals["frame_interval_expected_count"] > 0)
    )


def test_label(path):
    match = re.search(r"pengujian[_\s-]*(\d+)", path.stem, re.IGNORECASE)
    return f"Uji {match.group(1)}" if match else path.stem


def create_boxplots(test_data, output_path, frame_loss_data=None):
    figure, axes = plt.subplots(5, 2, figsize=(17, 16), squeeze=False)
    has_data = False
    labels = [label for label, _ in test_data]

    for axis, (metric_name, columns) in zip(axes.flat, METRIC_SPECS):
        boxes = []
        positions = []
        for index, (label, data) in enumerate(test_data, start=1):
            if metric_name == "Frame loss (interval %)":
                frame_rows = (
                    frame_loss_data.loc[frame_loss_data["pengujian"] == label]
                    if frame_loss_data is not None
                    else pd.DataFrame()
                )
                values = metric_values(frame_rows, columns).to_numpy(dtype=float)
            else:
                values = metric_values(data, columns).to_numpy(dtype=float)
            finite_values = values[np.isfinite(values)]
            if finite_values.size:
                boxes.append(finite_values)
                positions.append(index)

        axis.set_title(metric_name)
        axis.set_ylabel(metric_name)
        axis.set_xlabel("Pengujian")
        axis.grid(axis="y", linestyle="--", alpha=0.35)
        if boxes:
            has_data = True
            axis.boxplot(
                boxes,
                positions=positions,
                widths=0.55,
                patch_artist=True,
                showfliers=True,
                boxprops={"facecolor": "#dceaf7", "color": "#3b6ea8"},
                medianprops={"color": "#c23b22", "linewidth": 1.5},
                whiskerprops={"color": "#3b6ea8"},
                capprops={"color": "#3b6ea8"},
                flierprops={
                    "marker": ".",
                    "markersize": 2,
                    "markerfacecolor": "#555555",
                    "markeredgecolor": "#555555",
                    "alpha": 0.4,
                },
            )
        else:
            axis.text(
                0.5,
                0.5,
                "Data tidak tersedia",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        axis.set_xticks(range(1, len(labels) + 1))
        axis.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)

    if not has_data:
        plt.close(figure)
        raise ValueError("Tidak ada data numerik untuk dibuatkan boxplot.")

    figure.suptitle("Distribusi Metrik per Pengujian (Boxplot)", fontsize=16)
    figure.text(
        0.03,
        0.02,
        "Frame loss diringkas per interval 5 menit di 6 titik "
        "(Uji 1-2 mulai 0; Uji 3-7 mulai 2 menit); metrik lain "
        "menampilkan distribusi sampel. "
        "Titik di luar whisker adalah outlier. "
        "Nilai NaN dan tak hingga tidak ditampilkan.",
        fontsize=9,
    )
    figure.tight_layout(rect=(0.02, 0.05, 0.98, 0.95))
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def create_point_boxplots(point_data, output_path, test_count, frame_loss_data=None):
    point_labels = ("A", "B", "C", "D", "E", "BASESTATION")
    point_names_by_label = dict(zip(point_labels, POINT_NAMES))
    figure, axes = plt.subplots(5, 2, figsize=(17, 16), squeeze=False)
    has_data = False

    for axis, (metric_name, columns) in zip(axes.flat, METRIC_SPECS):
        boxes = []
        positions = []
        for index, label in enumerate(point_labels, start=1):
            point_name = point_names_by_label[label]
            if metric_name == "Frame loss (interval %)":
                point_rows = (
                    frame_loss_data.loc[frame_loss_data["titik"] == point_name]
                    if frame_loss_data is not None
                    else pd.DataFrame()
                )
            else:
                point_rows = point_data.loc[point_data["titik"] == point_name]
            values = metric_values(point_rows, columns).to_numpy(dtype=float)
            finite_values = values[np.isfinite(values)]
            if finite_values.size:
                boxes.append(finite_values)
                positions.append(index)

        axis.set_title(metric_name)
        axis.set_ylabel(metric_name)
        axis.set_xlabel("Titik")
        axis.grid(axis="y", linestyle="--", alpha=0.35)
        if boxes:
            has_data = True
            axis.boxplot(
                boxes,
                positions=positions,
                widths=0.55,
                patch_artist=True,
                showfliers=True,
                boxprops={"facecolor": "#dceaf7", "color": "#3b6ea8"},
                medianprops={"color": "#c23b22", "linewidth": 1.5},
                whiskerprops={"color": "#3b6ea8"},
                capprops={"color": "#3b6ea8"},
                flierprops={
                    "marker": ".",
                    "markersize": 2,
                    "markerfacecolor": "#555555",
                    "markeredgecolor": "#555555",
                    "alpha": 0.4,
                },
            )
        else:
            axis.text(
                0.5,
                0.5,
                "Data tidak tersedia",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        axis.set_xticks(range(1, len(point_labels) + 1))
        axis.set_xticklabels(point_labels, rotation=35, ha="right", fontsize=8)

    if not has_data:
        plt.close(figure)
        raise ValueError("Tidak ada data numerik untuk dibuatkan boxplot per titik.")

    figure.suptitle(
        f"Distribusi Metrik per Titik (Gabungan {test_count} Pengujian)",
        fontsize=16,
    )
    figure.text(
        0.03,
        0.02,
        "Data dari semua pengujian digabung per titik; titik di luar whisker adalah outlier. "
        "Frame loss memakai satu nilai interval 5 menit per pengujian dan titik "
        "(Uji 1-2 mulai 0; Uji 3-7 mulai 2 menit). "
        "Nilai NaN dan tak hingga tidak ditampilkan.",
        fontsize=9,
    )
    figure.tight_layout(rect=(0.02, 0.05, 0.98, 0.95))
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def create_metric_time_series(test_data, output_path, frame_loss_data=None):
    figure, axes = plt.subplots(5, 2, figsize=(16, 20), squeeze=False)
    labels = [label for label, _ in test_data]
    positions = np.arange(len(test_data))
    colors = plt.get_cmap("tab10").colors
    markers = ("o", "s", "^", "v", "D", "P", "X", "*", "<", ">")
    has_data = False

    for index, (axis, (metric_name, columns)) in enumerate(
        zip(axes.flat, AVERAGE_METRIC_SPECS)
    ):
        if metric_name == "Frame loss (interval %)":
            interval_loss_by_test = aggregate_frame_loss_percentages(
                frame_loss_data, "pengujian"
            )
            averages = np.asarray(
                [
                    interval_loss_by_test.get(label, float("nan"))
                    for label, _ in test_data
                ],
                dtype=float,
            )
        else:
            averages = np.asarray(
                [mean_metric_value(data, columns) for _, data in test_data],
                dtype=float,
            )
        valid_averages = averages[np.isfinite(averages)]
        axis.set_title(metric_name)
        axis.set_xlabel("Pengujian")
        axis.set_ylabel(metric_name)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        axis.grid(axis="both", linestyle="--", alpha=0.35)
        if valid_averages.size:
            has_data = True
            average = float(valid_averages.mean())
            axis.plot(
                positions,
                averages,
                label="Aktual",
                color=colors[index],
                marker=markers[index],
                linewidth=1.5,
            )
            axis.axhline(
                average,
                label=f"Rata-rata: {average:.1f}",
                color="red",
                linestyle="--",
                linewidth=1,
            )
            if valid_averages.min() >= 0:
                axis.set_ylim(bottom=0)
            axis.legend(loc="best", fontsize=8)
        else:
            axis.text(
                0.5,
                0.5,
                "Data tidak tersedia",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )

    if not has_data:
        plt.close(figure)
        raise ValueError("Tidak ada data numerik untuk grafik rata-rata metrik.")

    figure.suptitle("Rata-rata Semua Metrik per Pengujian", fontsize=18)
    figure.tight_layout(rect=(0.02, 0.02, 0.98, 0.97))
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def create_metric_point_lines(
    point_data, output_path, test_count, frame_loss_data=None, test_number=None
):
    if "titik" not in point_data.columns:
        raise ValueError("Kolom titik tidak tersedia untuk grafik metrik per titik.")

    figure, axes = plt.subplots(5, 2, figsize=(16, 20), squeeze=False)
    point_labels = [*POINT_NAMES[:5], "BASE STATION"]
    if test_number is not None:
        minute_offset = 2 if 3 <= test_number <= 7 else 0
        point_labels = [
            f"{label}\n{start + minute_offset}-{end + minute_offset} menit"
            for label, (start, end) in zip(
                point_labels,
                ((0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30)),
            )
        ]
    positions = np.arange(len(POINT_NAMES))
    colors = plt.get_cmap("tab10").colors
    markers = ("o", "s", "^", "v", "D", "P", "X", "*", "<", ">")
    has_data = False

    for index, (axis, (metric_name, columns)) in enumerate(
        zip(axes.flat, AVERAGE_METRIC_SPECS)
    ):
        if metric_name == "Frame loss (interval %)":
            interval_loss_by_point = aggregate_frame_loss_percentages(
                frame_loss_data, "titik"
            )
            averages = interval_loss_by_point.reindex(POINT_NAMES).to_numpy(
                dtype=float
            )
        else:
            values = metric_values(point_data, columns).to_numpy(dtype=float)
            finite_values = pd.Series(
                values, index=point_data.index
            ).where(np.isfinite(values))
            averages = (
                finite_values.groupby(point_data["titik"])
                .mean()
                .reindex(POINT_NAMES)
                .to_numpy(dtype=float)
            )
        valid_averages = averages[np.isfinite(averages)]
        axis.set_title(metric_name)
        axis.set_xlabel("Titik")
        axis.set_ylabel(metric_name)
        axis.set_xticks(positions)
        axis.set_xticklabels(point_labels, rotation=20, ha="right", fontsize=8)
        axis.grid(axis="both", linestyle="--", alpha=0.35)
        if valid_averages.size:
            has_data = True
            axis.plot(
                positions,
                averages,
                color=colors[index],
                marker=markers[index],
                linewidth=1.5,
            )
            if valid_averages.min() >= 0:
                axis.set_ylim(bottom=0)
        else:
            axis.text(
                0.5,
                0.5,
                "Data tidak tersedia",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )

    if not has_data:
        plt.close(figure)
        raise ValueError("Tidak ada data numerik untuk grafik metrik per titik.")

    figure.suptitle(
        (
            f"Rata-rata Metrik per Titik - Pengujian {test_number}"
            if test_number is not None
            else f"Rata-rata Metrik per Titik (Gabungan {test_count} Pengujian)"
        ),
        fontsize=18,
    )
    if test_number is None:
        figure.text(
            0.03,
            0.01,
            "Interval 5 menit: Uji 1-2 0-5 hingga 25-30; Uji 3-7 2-7 hingga 27-32.",
            fontsize=9,
        )
    figure.tight_layout(
        rect=(0.02, 0.04, 0.98, 0.97) if test_number is None else (0.02, 0.02, 0.98, 0.97)
    )
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def process_file(csv_path, args, frame_quality_dir):
    df = load_csv(csv_path)
    for column in ("psnr_db", "ssim"):
        if column not in df.columns:
            df[column] = float("nan")

    end = args.offset + args.limit if args.limit is not None else None
    eval_df = df.iloc[args.offset:end]
    session_groups = []
    if {"robot_ip", "network_session_id"}.issubset(eval_df.columns):
        for (robot_ip, session_id), group in eval_df.groupby(
            ["robot_ip", "network_session_id"]
        ):
            ip_hash = hashlib.sha256(str(robot_ip).encode()).hexdigest()[:12]
            sid = str(session_id).strip()
            ref = Path(args.ref) if args.ref else frame_quality_dir / f"reference_{sid}.sqlite3"
            recv = (
                Path(args.recv)
                if args.recv
                else frame_quality_dir / f"received_{ip_hash}_{sid}.sqlite3"
            )
            session_groups.append((sid, group, ref, recv))
    else:
        csv_stem = csv_path.stem
        if csv_stem.endswith("_filled"):
            csv_stem = csv_stem[:-len("_filled")]
        filename_parts = csv_stem.rsplit("_", 2)
        if len(filename_parts) == 3:
            ip_hash, sid = filename_parts[-2:]
            if sid.isdigit():
                ref = Path(args.ref) if args.ref else frame_quality_dir / f"reference_{sid}.sqlite3"
                recv = (
                    Path(args.recv)
                    if args.recv
                    else frame_quality_dir / f"received_{ip_hash}_{sid}.sqlite3"
                )
                session_groups.append((sid, eval_df, ref, recv))
        if not session_groups and df[["psnr_db", "ssim"]].isna().all().all():
            print(
                f"{csv_path.name}: tidak ada identitas sesi untuk menghitung PSNR/SSIM.",
                file=sys.stderr,
            )

    for sid, group, ref, recv in session_groups:
        print(f"{csv_path.name}: sesi {sid}")
        if not ref.is_file() or not recv.is_file():
            print(
                f"{csv_path.name}: database frame sesi tidak lengkap; "
                "nilai PSNR/SSIM yang sudah ada akan dipertahankan.",
                file=sys.stderr,
            )
            continue
        frame_ids = pd.to_numeric(group["frame_id"], errors="coerce")
        try:
            result = evaluate_session_frame_quality(ref, recv, frame_step=1)
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
            print(f"{csv_path.name}: gagal menghitung kualitas frame: {error}", file=sys.stderr)
            continue

        df.loc[group.index, "psnr_db"] = frame_ids.map(
            lambda value: result["psnr_scores"].get(int(value))
            if pd.notna(value)
            else None
        )
        df.loc[group.index, "ssim"] = frame_ids.map(
            lambda value: result["ssim_scores"].get(int(value))
            if pd.notna(value)
            else None
        )

    quality_data = df[["psnr_db", "ssim"]].apply(pd.to_numeric, errors="coerce")
    for column in quality_data.columns:
        df[column] = quality_data[column]

    output_path = csv_path.with_name(csv_path.stem + "_filled.csv")
    df.to_csv(output_path, index=False)
    print(f"PSNR/SSIM disimpan: {output_path.resolve()}")
    return df, quality_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simpan PSNR/SSIM dan buat visualisasi metrik pengujian."
    )
    parser.add_argument("--input", nargs="+", help="File CSV atau pola; dapat lebih dari satu")
    parser.add_argument("--ref", help="Path file reference sqlite3")
    parser.add_argument("--recv", help="Path file received sqlite3")
    parser.add_argument("--offset", type=int, default=0, help="Baris mulai")
    parser.add_argument("--limit", type=int, help="Jumlah baris (default: semua)")
    parser.add_argument(
        "--boxplot-output",
        type=Path,
        help="Lokasi PNG boxplot (default: visualisasi_pengujian/boxplot_distribusi_metrik.png).",
    )
    args = parser.parse_args()

    if args.input:
        files = []
        for pattern in args.input:
            matches = glob.glob(pattern)
            if matches:
                files.extend(Path(m) for m in matches)
            elif Path(pattern).is_file():
                files.append(Path(pattern))
        files = [
            path
            for path in files
            if not path.stem.lower().endswith("_filled")
            and not path.stem.lower().startswith("rata_rata_per_titik")
        ]
    else:
        root = tk.Tk()
        root.withdraw()
        selected = filedialog.askopenfilenames(
            title="Pilih file CSV pengujian (bisa memilih beberapa)",
            initialdir=str(Path(__file__).resolve().parent / "Hasil pengujian"),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        root.destroy()
        files = [
            Path(path)
            for path in selected
            if not Path(path).stem.lower().endswith("_filled")
            and not Path(path).stem.lower().startswith("rata_rata_per_titik")
        ]

    if not files:
        print("Tidak ada file CSV yang dipilih.", file=sys.stderr)
        sys.exit(1)

    unique_files = []
    seen_files = set()
    for path in files:
        resolved = str(path.resolve()).casefold()
        if resolved not in seen_files:
            seen_files.add(resolved)
            unique_files.append(path)
    files = sorted(
        unique_files,
        key=lambda path: (
            0,
            int(match.group(1)),
            path.name.casefold(),
        )
        if (match := re.search(r"pengujian[_\s-]*(\d+)", path.stem, re.IGNORECASE))
        else (1, 0, path.name.casefold()),
    )
    if len(files) > 1 and (args.ref or args.recv):
        parser.error("--ref/--recv hanya dapat digunakan saat memproses satu file CSV.")

    vis_dir = Path(__file__).resolve().parent / "visualisasi_pengujian"
    vis_dir.mkdir(parents=True, exist_ok=True)
    frame_quality_dir = Path(__file__).resolve().parent / "frame_quality_sessions"
    test_data = []
    quality_frames = []
    point_frames = []
    frame_loss_frames = []
    for csv_path in files:
        df, quality_data = process_file(csv_path, args, frame_quality_dir)
        label = test_label(csv_path)
        test_data.append((label, df))
        quality_frames.append(quality_data)
        point_data = add_minute_buckets(df, csv_path)
        point_data["titik"] = point_data["titik_index"].map(
            dict(enumerate(POINT_NAMES))
        )
        point_frames.append(point_data)
        frame_loss_data = summarize_frame_loss_by_point(df, point_data)
        frame_loss_data.insert(0, "pengujian", label)
        frame_loss_frames.append(frame_loss_data)
        test_match = re.search(r"pengujian[_\s-]*(\d+)", csv_path.stem, re.IGNORECASE)
        if test_match:
            test_number = int(test_match.group(1))
            average_plot_path = (
                vis_dir / f"rata_rata_parameter_per_titik_pengujian_{test_number}.png"
            )
            create_metric_point_lines(
                point_data,
                average_plot_path,
                test_count=1,
                frame_loss_data=frame_loss_data,
                test_number=test_number,
            )
            print(f"Grafik rata-rata parameter {label}: {average_plot_path.resolve()}")

    quality_data = pd.concat(quality_frames, ignore_index=True)
    summary = pd.DataFrame({
        "jumlah_data": quality_data.count(),
        "rata_rata": quality_data.mean(),
        "maksimum": quality_data.max(),
        "minimum": quality_data.min(),
        "median": quality_data.median(),
        "simpangan_baku": quality_data.std(),
    })
    summary.to_csv(vis_dir / "ringkasan_statistik.csv", encoding="utf-8-sig")

    boxplot_path = args.boxplot_output or vis_dir / "boxplot_distribusi_metrik.png"
    boxplot_path.parent.mkdir(parents=True, exist_ok=True)
    combined_frame_loss_data = pd.concat(frame_loss_frames, ignore_index=True)
    create_boxplots(test_data, boxplot_path, combined_frame_loss_data)
    combined_point_data = pd.concat(point_frames, ignore_index=True)
    point_boxplot_path = vis_dir / "boxplot_distribusi_per_titik.png"
    create_point_boxplots(
        combined_point_data,
        point_boxplot_path,
        len(files),
        combined_frame_loss_data,
    )
    point_line_path = vis_dir / "grafik_metrik_per_titik.png"
    create_metric_point_lines(
        combined_point_data,
        point_line_path,
        len(files),
        combined_frame_loss_data,
    )
    time_series_path = vis_dir / "grafik_metrik_per_pengujian.png"
    create_metric_time_series(test_data, time_series_path, combined_frame_loss_data)
    print(f"Jumlah pengujian: {len(files)}")
    print(f"Ringkasan PSNR/SSIM: {vis_dir / 'ringkasan_statistik.csv'}")
    print(f"Boxplot tersimpan: {boxplot_path.resolve()}")
    print(f"Boxplot per titik tersimpan: {point_boxplot_path.resolve()}")
    print(f"Grafik garis metrik per titik tersimpan: {point_line_path.resolve()}")
    print(f"Grafik metrik per pengujian tersimpan: {time_series_path.resolve()}")


if __name__ == "__main__":
    main() 