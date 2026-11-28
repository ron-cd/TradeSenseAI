
import argparse
import calendar
import csv
import hashlib
import io
import json
import re
import tempfile
import zipfile

from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests


BASE_URL = "https://data.binance.vision/data/spot"
SYMBOL = "BTCUSDT"
INTERVAL = "1m"

BACKEND_DIR = Path(__file__).resolve().parents[2]

ARCHIVE_DIR = (
    BACKEND_DIR
    / "data"
    / "raw"
    / SYMBOL
    / INTERVAL
    / "archives"
    / "monthly"
)

TIMEOUT = (10, 60)
CHUNK_SIZE = 1024 * 1024


def download_file(url, destination):
    """Download a file in small chunks."""

    print(f"Downloading: {destination.name}")

    with requests.get(
        url,
        stream=True,
        timeout=TIMEOUT,
    ) as response:

        response.raise_for_status()

        with destination.open("xb") as file:
            for chunk in response.iter_content(
                chunk_size=CHUNK_SIZE
            ):
                if chunk:
                    file.write(chunk)

    print(
        f"Downloaded: "
        f"{destination.stat().st_size:,} bytes"
    )


def calculate_sha256(file_path):
    """Calculate the SHA-256 fingerprint of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        while chunk := file.read(CHUNK_SIZE):
            sha256.update(chunk)

    return sha256.hexdigest()


def verify_checksum(zip_path, checksum_path):
    """Compare the ZIP file against Binance's checksum."""

    checksum_text = checksum_path.read_text(
        encoding="utf-8"
    ).strip()

    parts = checksum_text.split()

    if not parts:
        raise ValueError("Checksum file is empty.")

    expected_hash = parts[0].lower()

    if not re.fullmatch(
        r"[a-f0-9]{64}",
        expected_hash,
    ):
        raise ValueError("Invalid SHA-256 checksum.")

    actual_hash = calculate_sha256(zip_path)

    print(f"\nExpected SHA-256: {expected_hash}")
    print(f"Actual SHA-256:   {actual_hash}")

    if actual_hash != expected_hash:
        raise ValueError(
            "Checksum mismatch. Archive rejected."
        )

    print("Checksum verification PASSED")

    return actual_hash


def inspect_archive(zip_path, year, month):
    """Inspect candle structure and timestamp continuity."""

    days_in_month = calendar.monthrange(
        year,
        month,
    )[1]

    expected_count = days_in_month * 1440

    month_start = datetime(
        year,
        month,
        1,
        tzinfo=timezone.utc,
    )

    month_end = month_start + timedelta(
        days=days_in_month
    )

    # Binance Spot archive timestamp policy.
    if year >= 2025:
        timestamp_unit = "us"
        units_per_second = 1_000_000
    else:
        timestamp_unit = "ms"
        units_per_second = 1000

    candle_duration = 60 * units_per_second

    start_timestamp = (
        int(month_start.timestamp())
        * units_per_second
    )

    csv_name = zip_path.stem + ".csv"

    candle_count = 0
    first_candle = None
    last_candle = None

    with zipfile.ZipFile(zip_path, "r") as archive:

        if archive.namelist() != [csv_name]:
            raise ValueError(
                "Unexpected contents inside ZIP archive."
            )

        with archive.open(csv_name) as binary_file:

            with io.TextIOWrapper(
                binary_file,
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:

                reader = csv.reader(csv_file)

                for row in reader:

                    if len(row) != 12:
                        raise ValueError(
                            f"Row {candle_count + 1}: "
                            "expected 12 candle fields."
                        )

                    open_time = int(row[0])
                    close_time = int(row[6])

                    expected_open = (
                        start_timestamp
                        + candle_count * candle_duration
                    )

                    expected_close = (
                        expected_open
                        + candle_duration
                        - 1
                    )

                    if open_time != expected_open:
                        raise ValueError(
                            f"Row {candle_count + 1}: "
                            "invalid opening timestamp. "
                            f"Expected {expected_open}, "
                            f"received {open_time}."
                        )

                    if close_time != expected_close:
                        raise ValueError(
                            f"Row {candle_count + 1}: "
                            "invalid closing timestamp."
                        )

                    if first_candle is None:
                        first_candle = row

                    last_candle = row
                    candle_count += 1

    if candle_count != expected_count:
        raise ValueError(
            f"Expected {expected_count} candles, "
            f"received {candle_count}."
        )

    print("\nArchive inspection:")
    print(f"CSV file: {csv_name}")
    print(f"Timestamp unit: {timestamp_unit}")
    print(f"Days in month: {days_in_month}")
    print(f"Expected candles: {expected_count:,}")
    print(f"Actual candles: {candle_count:,}")
    print("Fields per candle: 12")
    print("Timestamp continuity: PASSED")

    print(f"\nFirst raw candle:\n{first_candle}")
    print(f"\nLast raw candle:\n{last_candle}")

    return {
        "timestamp_unit": timestamp_unit,
        "candle_count": candle_count,
        "expected_candle_count": expected_count,
        "fields_per_candle": 12,
        "start_utc": month_start.isoformat(),
        "end_utc_exclusive": month_end.isoformat(),
        "first_open_time_raw": int(first_candle[0]),
        "last_open_time_raw": int(last_candle[0]),
        "last_close_time_raw": int(last_candle[6]),
        "timestamp_continuity_verified": True,
    }


def download_month(year, month):
    """Download and verify one complete monthly archive."""

    if not 1 <= month <= 12:
        raise ValueError("Month must be between 1 and 12.")

    month_start = datetime(
        year,
        month,
        1,
        tzinfo=timezone.utc,
    )

    days = calendar.monthrange(year, month)[1]
    month_end = month_start + timedelta(days=days)

    if month_end > datetime.now(timezone.utc):
        raise ValueError(
            "The requested month has not completed."
        )

    period = f"{year:04d}-{month:02d}"

    filename = f"{SYMBOL}-{INTERVAL}-{period}.zip"

    url = (
        f"{BASE_URL}/monthly/klines/"
        f"{SYMBOL}/{INTERVAL}/{filename}"
    )

    ARCHIVE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_dir = ARCHIVE_DIR / period

    print(f"\nSymbol: {SYMBOL}")
    print(f"Interval: {INTERVAL}")
    print(f"Month: {period}")

    # Reuse previously verified local files.
    if output_dir.exists():
        print("\nLocal archive already exists.")
        print("Verifying existing files...")

        zip_path = output_dir / filename

        checksum_path = (
            output_dir / f"{filename}.CHECKSUM"
        )

        verify_checksum(zip_path, checksum_path)

        inspect_archive(zip_path, year, month)

        return output_dir

    # Stage files before promoting them to raw storage.
    with tempfile.TemporaryDirectory(
        prefix=".download-",
        dir=ARCHIVE_DIR,
    ) as temp_dir:

        staging_dir = Path(temp_dir) / period
        staging_dir.mkdir()

        zip_path = staging_dir / filename

        checksum_path = (
            staging_dir / f"{filename}.CHECKSUM"
        )

        download_file(
            f"{url}.CHECKSUM",
            checksum_path,
        )

        download_file(url, zip_path)

        sha256 = verify_checksum(
            zip_path,
            checksum_path,
        )

        inspection = inspect_archive(
            zip_path,
            year,
            month,
        )

        metadata = {
            "exchange": "Binance",
            "market": "Spot",
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "period": period,
            "source": url,
            "archive_filename": filename,
            "archive_size_bytes": (
                zip_path.stat().st_size
            ),
            "sha256": sha256,
            "checksum_verified": True,
            "downloaded_at": datetime.now(
                timezone.utc
            ).isoformat(),
            **inspection,
        }

        metadata_path = staging_dir / "metadata.json"

        with metadata_path.open(
            "x",
            encoding="utf-8",
        ) as file:
            json.dump(metadata, file, indent=2)

        # Only publish files after all checks succeed.
        if output_dir.exists():
            raise FileExistsError(
                f"Output directory already exists: "
                f"{output_dir}"
            )

        staging_dir.rename(output_dir)

    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description=(
            "TradeSense AI monthly archive downloader"
        )
    )

    parser.add_argument(
        "--year",
        required=True,
        type=int,
    )

    parser.add_argument(
        "--month",
        required=True,
        type=int,
    )

    args = parser.parse_args()

    print("=" * 60)
    print("TradeSense AI - Bulk Historical Archives")
    print("=" * 60)

    try:
        output_dir = download_month(
            args.year,
            args.month,
        )

        print("\n" + "=" * 60)
        print("MONTHLY ARCHIVE VERIFICATION PASSED")
        print("=" * 60)
        print(f"Saved to: {output_dir}")

    except requests.HTTPError as error:
        response = error.response

        if (
            response is not None
            and response.status_code == 404
        ):
            print(
                "\nArchive not found or not yet published."
            )
        else:
            print(f"\nHTTP error: {error}")

        raise SystemExit(1) from error

    except (
        requests.RequestException,
        OSError,
        ValueError,
        csv.Error,
        zipfile.BadZipFile,
    ) as error:
        print(f"\nArchive download failed: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
