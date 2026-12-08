import argparse
import re
import sys
from pathlib import Path

import pandas as pd


TIME_COLUMNS = ("timestamp", "receive_time", "send_time")
IDENTIFIER_COLUMNS = {"frame_id", "robot_ip"}
POINT_INTERVALS = ((0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30))
POINT_NAMES = ("Titik A", "Titik B", "Titik C", "Titik D", "Titik E", "Basestation")


def parse_time_column(values):
    sample = values.dropna().astype(str).str.strip()
    if sample.empty:
        return pd.to_datetime(values, errors="coerce")

    first_value = sample.iloc[0]
    if re.fullmatch(r"\d+:\d{2}(?:\.\d+)?", first_value):
        return pd.to_timedelta(
            "00:" + values.fillna("").astype(str).str.strip(), errors="coerce"
        )
    if re.fullmatch(r"\d+:\d{2}:\d{2}(?:\.\d+)?", first_value):
        return pd.to_timedelta(values, errors="coerce")

    for time_format in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        parsed = pd.to_datetime(values, format=time_format, errors="coerce")
        if parsed.notna().any():
            return parsed
    return pd.to_datetime(values, errors="coerce")


def elapsed_minutes(parsed_times):
    valid_times = parsed_times.dropna()
    if valid_times.empty:
        return pd.Series(float("nan"), index=parsed_times.index)

    if pd.api.types.is_timedelta64_dtype(parsed_times.dtype):
        elapsed_seconds = parsed_times.dt.total_seconds()
        rollover_count = elapsed_seconds.diff().lt(-1800).cumsum()
        elapsed_seconds = elapsed_seconds + rollover_count * 3600
        start_seconds = elapsed_seconds.dropna().iloc[0]
        return (elapsed_seconds - start_seconds) / 60

    start_time = valid_times.iloc[0]
    return (parsed_times - start_time).dt.total_seconds() / 60


def add_minute_buckets(data, path):
    parsed_times = [
        parse_time_column(data[column])
        for column in TIME_COLUMNS
        if column in data.columns
    ]
    if not parsed_times:
        raise ValueError(f"Tidak ada kolom waktu yang dikenali di {path.name}.")

    times = max(parsed_times, key=lambda parsed: parsed.notna().sum())
    if times.notna().sum() == 0:
        raise ValueError(f"Tidak ada nilai waktu yang bisa dibaca di {path.name}.")

    time_elapsed_minutes = elapsed_minutes(times)
    minute_number = time_elapsed_minutes // 1
    point_index = pd.Series(float("nan"), index=data.index)
    test_match = re.search(r"pengujian[_\s-]*(\d+)", path.stem, re.IGNORECASE)
    test_number = int(test_match.group(1)) if test_match else None
    start_offset = 2 if test_number is not None and 3 <= test_number <= 7 else 0
    for index, (start_minute, end_minute) in enumerate(POINT_INTERVALS):
        in_interval = minute_number.ge(start_minute + start_offset) & minute_number.lt(
            end_minute + start_offset
        )
        point_index.loc[in_interval] = index

    data = data.copy()
    data["titik_index"] = point_index
    data = data.dropna(subset=["titik_index"])
    data["titik_index"] = data["titik_index"].astype("int64")
    return data


def find_input_files(input_dir, explicit_files=None):
    if explicit_files:
        files = [Path(file) for file in explicit_files]
        missing = [file for file in files if not file.is_file()]
        if missing:
            missing_names = ", ".join(str(file) for file in missing)
            raise FileNotFoundError(f"File CSV tidak ditemukan: {missing_names}")
        return files

    return sorted(
        path
        for path in input_dir.glob("Pengujian_*.csv")
        if not path.stem.lower().endswith("_filled")
    )


def combine_and_average(input_files):
    if not input_files:
        raise ValueError("Tidak ditemukan file CSV untuk digabungkan.")

    dataframes = []
    dropped_rows = 0
    for path in input_files:
        data = pd.read_csv(path, encoding="utf-8-sig")
        original_row_count = len(data)
        data = add_minute_buckets(data, path)
        dropped_rows += original_row_count - len(data)

        for column in data.columns:
            if column != "menit" and column not in IDENTIFIER_COLUMNS:
                data[column] = pd.to_numeric(data[column], errors="coerce")
        dataframes.append(data)

    combined = pd.concat(dataframes, ignore_index=True, sort=False)
    excluded = IDENTIFIER_COLUMNS | {"titik_index"}
    numeric_columns = [
        column
        for column in combined.select_dtypes(include="number").columns
        if (
            column not in excluded
            and not column.lower().endswith("_id")
            and combined[column].notna().any()
        )
    ]
    if not numeric_columns:
        raise ValueError("Tidak ditemukan parameter numerik untuk dirata-ratakan.")

    averages = combined.groupby("titik_index")[numeric_columns].mean().reset_index()
    averages.insert(0, "titik", averages["titik_index"].map(dict(enumerate(POINT_NAMES))))
    averages = averages.drop(columns=["titik_index"])
    return averages, dropped_rows


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Gabungkan CSV pengujian dan hitung rata-rata parameter numerik "
            "per titik berdasarkan rentang menit."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "Hasil pengujian",
        help="Folder CSV (default: folder Hasil pengujian di sebelah skrip).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path CSV hasil (default: rata_rata_per_titik.csv di folder input).",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        help="Daftar file CSV tertentu; jika tidak diberikan, cari Pengujian_*.csv.",
    )
    args = parser.parse_args()

    try:
        input_files = find_input_files(args.input_dir, args.files)
        output_path = args.output or args.input_dir / "rata_rata_per_titik.csv"
        averages, dropped_rows = combine_and_average(input_files)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        averages.to_csv(output_path, index=False, encoding="utf-8-sig")
    except (OSError, ValueError, pd.errors.ParserError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"File digabungkan: {len(input_files)}")
    print(f"Baris di luar rentang titik yang dihitung: {dropped_rows}")
    print(f"Jumlah titik: {len(averages)}")
    print("\nRata-rata parameter numerik per titik:")
    print(averages.round(3).to_string(index=False))
    print(f"Hasil tersimpan: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
