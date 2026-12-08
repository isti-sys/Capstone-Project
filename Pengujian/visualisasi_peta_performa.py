import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from gabungkan_hasil_pengujian import (
    POINT_NAMES,
    add_minute_buckets,
    find_input_files,
)


POINT_MARKER_LOCATIONS = {
    "Titik A": (592, 225),
    "Titik B": (599, 420),
    "Titik C": (331, 420),
    "Titik D": (63, 425),
    "Titik E": (51, 225),
    "Basestation": (325, 68),
}
CATEGORY_COLORS = {
    "Sangat Baik": "#168447",
    "Baik": "#73a942",
    "Sedang": "#e6a700",
    "Buruk": "#c83232",
    "Tidak ada data": "#777777",
}


def classify_rsrp(value):
    if pd.isna(value):
        return "Tidak ada data", CATEGORY_COLORS["Tidak ada data"]
    if value >= -80:
        return "Sangat Baik", CATEGORY_COLORS["Sangat Baik"]
    if value >= -90:
        return "Baik", CATEGORY_COLORS["Baik"]
    if value >= -100:
        return "Sedang", CATEGORY_COLORS["Sedang"]
    return "Buruk", CATEGORY_COLORS["Buruk"]


def classify_latency(value):
    if pd.isna(value):
        return "Tidak ada data", CATEGORY_COLORS["Tidak ada data"]
    if value < 150:
        return "Sangat Baik", CATEGORY_COLORS["Sangat Baik"]
    if value <= 300:
        return "Baik", CATEGORY_COLORS["Baik"]
    if value <= 450:
        return "Sedang", CATEGORY_COLORS["Sedang"]
    return "Buruk", CATEGORY_COLORS["Buruk"]


def classify_psnr(value):
    if pd.isna(value):
        return "Tidak ada data", CATEGORY_COLORS["Tidak ada data"]
    if value > 37:
        return "Sangat Baik", CATEGORY_COLORS["Sangat Baik"]
    if value >= 31:
        return "Baik", CATEGORY_COLORS["Baik"]
    if value >= 25:
        return "Sedang", CATEGORY_COLORS["Sedang"]
    return "Buruk", CATEGORY_COLORS["Buruk"]


def calculate_latency_averages(input_files):
    samples = []
    for path in input_files:
        data = pd.read_csv(path, encoding="utf-8-sig")
        data = add_minute_buckets(data, path)
        latency = pd.Series(float("nan"), index=data.index)
        for column in ("latency_ms", "latency_estimate_ms"):
            if column in data.columns:
                values = pd.to_numeric(data[column], errors="coerce")
                latency = latency.fillna(values)

        data = data.assign(
            titik=data["titik_index"].map(dict(enumerate(POINT_NAMES))),
            latency_overlay=latency,
        )
        samples.append(data[["titik", "latency_overlay"]])

    combined = pd.concat(samples, ignore_index=True)
    if combined["latency_overlay"].notna().sum() == 0:
        raise ValueError("Tidak ditemukan kolom latency_ms atau latency_estimate_ms.")
    return combined.groupby("titik")["latency_overlay"].mean()


def format_metric(value, unit):
    if pd.isna(value):
        return "N/A"
    if math.isinf(float(value)):
        return f"inf {unit}"
    return f"{value:.1f} {unit}"


def make_overlay(map_path, summary_path, input_files, output_path):
    summary = pd.read_csv(summary_path, encoding="utf-8-sig")
    required_columns = {"titik", "rsrp_dbm", "psnr_db"}
    missing_columns = required_columns.difference(summary.columns)
    if missing_columns:
        raise ValueError(
            "Kolom yang diperlukan tidak ditemukan di CSV rata-rata: "
            + ", ".join(sorted(missing_columns))
        )

    latency_averages = calculate_latency_averages(input_files)
    summary = summary.set_index("titik").reindex(POINT_NAMES)
    summary["latency_ms_overlay"] = latency_averages.reindex(POINT_NAMES)

    image = plt.imread(map_path)
    height, width = image.shape[:2]
    figure = plt.figure(figsize=(12, 7.2), facecolor="white")
    grid = figure.add_gridspec(1, 2, width_ratios=(1.65, 1), wspace=0.04)
    map_axis = figure.add_subplot(grid[0, 0])
    panel_axis = figure.add_subplot(grid[0, 1])

    map_axis.imshow(image)
    map_axis.set_xlim(0, width - 1)
    map_axis.set_ylim(height - 1, 0)
    map_axis.axis("off")

    for point in POINT_NAMES:
        metrics = (
            (summary.at[point, "rsrp_dbm"], classify_rsrp),
            (summary.at[point, "latency_ms_overlay"], classify_latency),
            (summary.at[point, "psnr_db"], classify_psnr),
        )
        x, y = POINT_MARKER_LOCATIONS[point]
        for offset, (value, classify) in zip((-14, 0, 14), metrics):
            _, color = classify(value)
            map_axis.scatter(
                [x + offset],
                [y],
                s=85,
                c=[color],
                edgecolors="white",
                linewidths=1.6,
                zorder=3,
            )

    panel_axis.set_xlim(0, 1)
    panel_axis.set_ylim(0, 1)
    panel_axis.axis("off")
    panel_axis.text(
        0.04,
        0.965,
        "RINGKASAN PER TITIK",
        fontsize=15,
        fontweight="bold",
        va="top",
    )
    panel_axis.text(
        0.04,
        0.925,
        "Tiap lokasi memiliki 3 penanda: RSRP, Latensi, PSNR (kiri ke kanan)",
        fontsize=9,
        color="#555555",
        va="top",
    )

    for index, point in enumerate(POINT_NAMES):
        bottom = 0.75 - index * 0.122
        metrics = (
            ("RSRP", summary.at[point, "rsrp_dbm"], "dBm", classify_rsrp),
            (
                "Latensi",
                summary.at[point, "latency_ms_overlay"],
                "ms",
                classify_latency,
            ),
            ("PSNR", summary.at[point, "psnr_db"], "dB", classify_psnr),
        )

        card = FancyBboxPatch(
            (0.025, bottom),
            0.95,
            0.105,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor="#f5f6f7",
            edgecolor="#d8dadd",
            linewidth=0.8,
            transform=panel_axis.transAxes,
        )
        panel_axis.add_patch(card)
        panel_axis.text(
            0.07,
            bottom + 0.087,
            point,
            fontsize=10,
            fontweight="bold",
            va="center",
            transform=panel_axis.transAxes,
        )
        for metric_index, (name, value, unit, classify) in enumerate(metrics):
            category, color = classify(value)
            panel_axis.text(
                0.07,
                bottom + 0.061 - metric_index * 0.024,
                f"{name}: {format_metric(value, unit)} - {category}",
                fontsize=8.2,
                color=color,
                va="center",
                transform=panel_axis.transAxes,
            )

    figure.suptitle(
        "Peta Performa Jaringan per Titik",
        fontsize=17,
        fontweight="bold",
        y=0.97,
    )
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Buat overlay rata-rata RSRP, latency, dan PSNR pada peta lokasi."
    )
    parser.add_argument(
        "--map",
        type=Path,
        default=project_dir / "peta_lokasi.png",
        help="File gambar peta lokasi.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_dir / "Hasil pengujian",
        help="Folder yang berisi CSV pengujian.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="CSV rata-rata; default: rata_rata_per_titik.csv dalam folder input.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "visualisasi_pengujian" / "peta_performa_jaringan.png",
        help="Lokasi file gambar hasil.",
    )
    args = parser.parse_args()

    try:
        if not args.map.is_file():
            raise FileNotFoundError(f"Gambar peta tidak ditemukan: {args.map}")
        input_files = find_input_files(args.input_dir)
        summary_path = args.summary or args.input_dir / "rata_rata_per_titik.csv"
        if not summary_path.is_file():
            raise FileNotFoundError(f"CSV rata-rata tidak ditemukan: {summary_path}")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        make_overlay(args.map, summary_path, input_files, args.output)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"File pengujian: {len(input_files)}")
    print(f"Peta hasil tersimpan: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
