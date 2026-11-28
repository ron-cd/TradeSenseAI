
import json
import tempfile
import time

from datetime import datetime, timezone
from pathlib import Path

import requests

from ml.data_collection.download_archives import (
    download_month,
    calculate_sha256,
    BACKEND_DIR,
    ARCHIVE_DIR,
    SYMBOL,
    INTERVAL,
)


START_YEAR = 2024
START_MONTH = 11

END_YEAR = 2026
END_MONTH = 10

MAX_ATTEMPTS = 3
INITIAL_RETRY_DELAY = 2
MONTH_DELAY = 1

TRANSIENT_HTTP_CODES = {
    408, 500, 502, 503, 504
}


def next_month(value):
    """Return the beginning of the next month."""

    if value.month == 12:
        return value.replace(
            year=value.year + 1,
            month=1,
        )

    return value.replace(
        month=value.month + 1
    )


def generate_months(
    start_year,
    start_month,
    end_year,
    end_month,
):
    """Generate consecutive months, inclusively."""

    current = datetime(
        start_year,
        start_month,
        1,
        tzinfo=timezone.utc,
    )

    end = datetime(
        end_year,
        end_month,
        1,
        tzinfo=timezone.utc,
    )

    if current > end:
        raise ValueError(
            "Start month must not follow end month."
        )

    while current <= end:
        yield current
        current = next_month(current)


def expected_candles(month):
    """Calculate the expected candles for a month."""

    end = next_month(month)

    return (end - month).days * 1440


def is_retryable(error):
    """Determine whether a network error is temporary."""

    if isinstance(error, requests.HTTPError):
        response = error.response

        if response is None:
            return False

        # Stop instead of ignoring server retry instructions.
        if response.headers.get("Retry-After"):
            return False

        return (
            response.status_code
            in TRANSIENT_HTTP_CODES
        )

    # Certificate problems should not be retried blindly.
    if isinstance(
        error,
        requests.exceptions.SSLError,
    ):
        return False

    return isinstance(
        error,
        (
            requests.Timeout,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ),
    )


def download_with_retry(year, month):
    """Download an archive with bounded retries."""

    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:
            print(
                f"Attempt {attempt}/{MAX_ATTEMPTS}"
            )

            return download_month(year, month)

        except requests.RequestException as error:

            if isinstance(error, requests.HTTPError):
                response = error.response

                if response is not None:
                    retry_after = response.headers.get(
                        "Retry-After"
                    )

                    if retry_after:
                        print(
                            f"Server Retry-After: "
                            f"{retry_after}"
                        )

            if (
                not is_retryable(error)
                or attempt == MAX_ATTEMPTS
            ):
                raise

            delay = (
                INITIAL_RETRY_DELAY
                * 2 ** (attempt - 1)
            )

            print(f"Temporary error: {error}")
            print(f"Retrying in {delay} seconds...")

            time.sleep(delay)


def read_month_record(output_dir, month):
    """Verify metadata and build a manifest record."""

    metadata_path = output_dir / "metadata.json"

    with metadata_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    period = month.strftime("%Y-%m")

    filename = (
        f"{SYMBOL}-{INTERVAL}-{period}.zip"
    )

    zip_path = output_dir / filename

    checksum_path = (
        output_dir / f"{filename}.CHECKSUM"
    )

    end = next_month(month)
    count = expected_candles(month)

    unit = "us" if month.year >= 2025 else "ms"

    units_per_second = (
        1_000_000 if unit == "us" else 1000
    )

    first_raw = (
        int(month.timestamp())
        * units_per_second
    )

    end_raw = (
        int(end.timestamp())
        * units_per_second
    )

    actual_hash = calculate_sha256(zip_path)

    # Verify metadata agrees with the archive and period.
    expected_metadata = {
        "exchange": "Binance",
        "market": "Spot",
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "period": period,
        "archive_filename": filename,
        "archive_size_bytes": zip_path.stat().st_size,
        "sha256": actual_hash,
        "checksum_verified": True,
        "timestamp_unit": unit,
        "candle_count": count,
        "expected_candle_count": count,
        "fields_per_candle": 12,
        "start_utc": month.isoformat(),
        "end_utc_exclusive": end.isoformat(),
        "first_open_time_raw": first_raw,
        "last_open_time_raw": (
            end_raw - 60 * units_per_second
        ),
        "last_close_time_raw": end_raw - 1,
        "timestamp_continuity_verified": True,
    }

    for key, expected in expected_metadata.items():

        actual = metadata.get(key)

        if actual != expected:
            raise ValueError(
                f"{period}: metadata mismatch "
                f"for '{key}'. "
                f"Expected {expected}, "
                f"received {actual}."
            )

    # Normalize boundaries to microseconds for comparison.
    factor = 1000 if unit == "ms" else 1

    first_open_us = (
        metadata["first_open_time_raw"] * factor
    )

    end_exclusive_us = (
        metadata["last_close_time_raw"] + 1
    ) * factor

    return {
        "period": period,
        "archive_path": (
            zip_path.relative_to(
                BACKEND_DIR
            ).as_posix()
        ),
        "checksum_path": (
            checksum_path.relative_to(
                BACKEND_DIR
            ).as_posix()
        ),
        "metadata_path": (
            metadata_path.relative_to(
                BACKEND_DIR
            ).as_posix()
        ),
        "sha256": actual_hash,
        "size_bytes": zip_path.stat().st_size,
        "candle_count": count,
        "timestamp_unit": unit,
        "start_utc": month.isoformat(),
        "end_utc_exclusive": end.isoformat(),
        "first_open_us": first_open_us,
        "end_exclusive_us": end_exclusive_us,
    }


def verify_dataset(records, months):
    """Verify complete coverage across all archives."""

    if len(records) != len(months):
        raise ValueError(
            "Incomplete monthly archive collection."
        )

    total_candles = sum(
        record["candle_count"]
        for record in records
    )

    expected_total = sum(
        expected_candles(month)
        for month in months
    )

    if total_candles != expected_total:
        raise ValueError(
            "Total dataset candle count is incorrect."
        )

    for index, record in enumerate(records):

        expected_period = months[index].strftime(
            "%Y-%m"
        )

        if record["period"] != expected_period:
            raise ValueError(
                "Incorrect monthly archive ordering."
            )

        if index == 0:
            continue

        previous = records[index - 1]

        if (
            record["first_open_us"]
            != previous["end_exclusive_us"]
        ):
            raise ValueError(
                "Gap or overlap detected between "
                f"{previous['period']} and "
                f"{record['period']}."
            )

    print("\nDataset validation:")
    print(f"Monthly archives: {len(records)}")
    print(f"Expected candles: {expected_total:,}")
    print(f"Actual candles: {total_candles:,}")
    print("Monthly ordering: PASSED")
    print("Cross-month continuity: PASSED")

    return total_candles


def save_manifest(records, months, total_candles):
    """Save a reproducible dataset manifest."""

    start = months[0]
    end = next_month(months[-1])

    start_period = start.strftime("%Y-%m")
    end_period = months[-1].strftime("%Y-%m")

    dataset_id = (
        f"{SYMBOL}-{INTERVAL}-"
        f"{start_period}_to_{end_period}-v1"
    )

    manifest = {
        "manifest_schema_version": 1,
        "dataset_id": dataset_id,
        "exchange": "Binance",
        "market": "Spot",
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "timezone": "UTC",
        "start_utc": start.isoformat(),
        "end_utc_exclusive": end.isoformat(),
        "total_days": (end - start).days,
        "total_months": len(records),
        "total_candles": total_candles,
        "total_size_bytes": sum(
            record["size_bytes"]
            for record in records
        ),
        "timestamp_units": sorted({
            record["timestamp_unit"]
            for record in records
        }),
        "checksums_verified": True,
        "cross_month_continuity_verified": True,
        "numerical_validation_completed": False,
        "archives": records,
    }

    manifest_path = (
        ARCHIVE_DIR.parent
        / f"{dataset_id}.manifest.json"
    )

    # Do not silently replace a different dataset version.
    if manifest_path.exists():

        with manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            existing = json.load(file)

        if existing != manifest:
            raise ValueError(
                "An existing manifest contains "
                "different dataset information. "
                "Investigate before creating a new version."
            )

        print("Existing manifest matches.")
        return manifest_path

    # Write to a temporary file before publishing.
    with tempfile.TemporaryDirectory(
        prefix=".manifest-",
        dir=manifest_path.parent,
    ) as temp_dir:

        temp_path = (
            Path(temp_dir) / manifest_path.name
        )

        with temp_path.open(
            "x",
            encoding="utf-8",
        ) as file:
            json.dump(manifest, file, indent=2)

        temp_path.rename(manifest_path)

    return manifest_path


def main():

    months = list(generate_months(
        START_YEAR,
        START_MONTH,
        END_YEAR,
        END_MONTH,
    ))

    expected_total = sum(
        expected_candles(month)
        for month in months
    )

    records = []
    start_time = time.monotonic()

    print("=" * 60)
    print("TradeSense AI - Historical Dataset Collector")
    print("=" * 60)

    print(f"Symbol: {SYMBOL}")
    print(f"Interval: {INTERVAL}")
    print(f"Start: {months[0]:%Y-%m}")
    print(f"End: {months[-1]:%Y-%m}")
    print(f"Total months: {len(months)}")
    print(f"Expected candles: {expected_total:,}")

    try:

        for index, month in enumerate(months, start=1):

            period = month.strftime("%Y-%m")

            print("\n" + "=" * 60)
            print(
                f"[{index}/{len(months)}] "
                f"Processing {period}"
            )
            print("=" * 60)

            output_dir = download_with_retry(
                month.year,
                month.month,
            )

            record = read_month_record(
                output_dir,
                month,
            )

            records.append(record)

            collected = sum(
                item["candle_count"]
                for item in records
            )

            progress = (
                collected / expected_total * 100
            )

            print(
                f"\nVerified months: "
                f"{len(records)}/{len(months)}"
            )

            print(
                f"Verified candles: "
                f"{collected:,}/{expected_total:,}"
            )

            print(f"Progress: {progress:.2f}%")

            if index < len(months):
                time.sleep(MONTH_DELAY)

        total_candles = verify_dataset(
            records,
            months,
        )

        manifest_path = save_manifest(
            records,
            months,
            total_candles,
        )

        elapsed = (
            time.monotonic() - start_time
        )

        total_size_mb = sum(
            record["size_bytes"]
            for record in records
        ) / (1024 ** 2)

        print("\n" + "=" * 60)
        print("HISTORICAL DATASET COLLECTION COMPLETE")
        print("=" * 60)

        print(f"Verified months: {len(records)}")
        print(f"Total candles: {total_candles:,}")
        print(f"Archive size: {total_size_mb:.2f} MiB")
        print(f"Elapsed time: {elapsed:.2f} seconds")
        print(f"Manifest: {manifest_path}")

    except KeyboardInterrupt:

        print("\nCollection interrupted.")
        print("Verified archives remain saved.")
        print("Run the same command to resume.")

        raise SystemExit(130)

    except (
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:

        print(f"\nCollection failed: {error}")
        print(f"Verified months this run: {len(records)}")
        print("Previously verified archives remain saved.")
        print("No new completed manifest was published.")

        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
