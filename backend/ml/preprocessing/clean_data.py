
import csv
import hashlib
import json
import tempfile
import zipfile

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ml.data_collection.download_archives import (
    ARCHIVE_DIR,
    BACKEND_DIR,
    SYMBOL,
    INTERVAL,
    calculate_sha256,
)

from ml.data_collection.collect_dataset import (
    generate_months,
    next_month,
    expected_candles,
)

from ml.preprocessing.candle_validator import (
    VALIDATION_VERSION,
    CandleValidationError,
    read_archive_rows,
    normalize_candles,
    summarize_candles,
)


DATASET_ID = "BTCUSDT-1m-2024-11_to_2026-10-v1"

MANIFEST_PATH = (
    ARCHIVE_DIR.parent
    / f"{DATASET_ID}.manifest.json"
)

PROCESSED_DIR = (
    BACKEND_DIR
    / "data"
    / "processed"
    / SYMBOL
    / INTERVAL
    / DATASET_ID
)

REPORT_PATH = (
    PROCESSED_DIR / "validation_report.json"
)

EXPECTED_MONTHS = 24
EXPECTED_TOTAL_CANDLES = 1_051_200


def load_manifest():
    """Load and validate the historical dataset manifest."""

    manifest_bytes = MANIFEST_PATH.read_bytes()

    manifest_hash = hashlib.sha256(
        manifest_bytes
    ).hexdigest()

    manifest = json.loads(manifest_bytes)

    expected_fields = {
        "manifest_schema_version": 1,
        "dataset_id": DATASET_ID,
        "exchange": "Binance",
        "market": "Spot",
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "timezone": "UTC",
        "total_months": EXPECTED_MONTHS,
        "total_candles": EXPECTED_TOTAL_CANDLES,
        "start_utc": "2024-11-01T00:00:00+00:00",
        "end_utc_exclusive": "2026-11-01T00:00:00+00:00",
        "checksums_verified": True,
        "cross_month_continuity_verified": True,
    }

    for key, expected in expected_fields.items():

        if manifest.get(key) != expected:
            raise CandleValidationError(
                f"Manifest mismatch for '{key}'."
            )

    months = list(generate_months(
        2024,
        11,
        2026,
        10,
    ))

    records = manifest["archives"]

    if len(records) != len(months):
        raise CandleValidationError(
            "Manifest archive count is incorrect."
        )

    for record, month in zip(records, months):

        period = month.strftime("%Y-%m")

        if record["period"] != period:
            raise CandleValidationError(
                f"Unexpected archive period: {period}"
            )

        if (
            record["candle_count"]
            != expected_candles(month)
        ):
            raise CandleValidationError(
                f"Incorrect candle count for {period}."
            )

        expected_unit = (
            "us" if month.year >= 2025 else "ms"
        )

        if record["timestamp_unit"] != expected_unit:
            raise CandleValidationError(
                f"Incorrect timestamp unit for {period}."
            )

        if record["start_utc"] != month.isoformat():
            raise CandleValidationError(
                f"Incorrect starting boundary for {period}."
            )

        if (
            record["end_utc_exclusive"]
            != next_month(month).isoformat()
        ):
            raise CandleValidationError(
                f"Incorrect ending boundary for {period}."
            )

    return manifest, manifest_hash


def load_validated_month(record):
    """Load and normalize one monthly archive."""

    period = record["period"]

    filename = (
        f"{SYMBOL}-{INTERVAL}-{period}.zip"
    )

    archive_path = (
        ARCHIVE_DIR / period / filename
    )

    expected_path = archive_path.relative_to(
        BACKEND_DIR
    ).as_posix()

    if record["archive_path"] != expected_path:
        raise CandleValidationError(
            f"Unexpected archive path for {period}."
        )

    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Archive missing: {archive_path}"
        )

    # Check file identity against the frozen manifest.
    actual_hash = calculate_sha256(archive_path)

    if actual_hash != record["sha256"]:
        raise CandleValidationError(
            f"Archive checksum mismatch for {period}."
        )

    print("Archive fingerprint: PASSED")

    rows = read_archive_rows(archive_path)

    start = datetime.fromisoformat(
        record["start_utc"]
    )

    df = normalize_candles(
        rows=rows,
        timestamp_unit=record["timestamp_unit"],
        start=start,
        expected_count=record["candle_count"],
    )

    return df


def save_report(report):
    """Publish a completed validation report safely."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".validation-",
        dir=PROCESSED_DIR,
    ) as temp_dir:

        temporary_path = (
            Path(temp_dir) / REPORT_PATH.name
        )

        with temporary_path.open(
            "x",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=2,
                allow_nan=False,
            )

        temporary_path.replace(REPORT_PATH)

    return REPORT_PATH


def main():

    print("=" * 60)
    print("TradeSense AI - Candle Validation Pipeline")
    print("=" * 60)

    current_period = "manifest"

    try:

        manifest, manifest_hash = load_manifest()

        print(f"Dataset: {DATASET_ID}")
        print(
            f"Expected candles: "
            f"{EXPECTED_TOTAL_CANDLES:,}"
        )
        print("Manifest verification: PASSED")

        monthly_reports = []
        total_rows = 0
        previous_open_time = None
        reference_schema = None

        for index, record in enumerate(
            manifest["archives"],
            start=1,
        ):

            current_period = record["period"]

            print("\n" + "=" * 60)
            print(
                f"[{index}/{EXPECTED_MONTHS}] "
                f"Validating {current_period}"
            )
            print("=" * 60)

            df = load_validated_month(record)

            first_open = df["open_time"].iloc[0]
            last_open = df["open_time"].iloc[-1]

            # Verify continuity across normalized months.
            if previous_open_time is not None:

                expected_next = (
                    previous_open_time
                    + pd.Timedelta(minutes=1)
                )

                if first_open != expected_next:
                    raise CandleValidationError(
                        "Cross-month timestamp gap "
                        f"or overlap at {current_period}."
                    )

            previous_open_time = last_open

            summary = summarize_candles(df)

            # All normalized months must share one schema.
            if reference_schema is None:
                reference_schema = summary["data_types"]

            elif summary["data_types"] != reference_schema:

                raise CandleValidationError(
                    f"Schema mismatch at {current_period}."
                )

            summary["period"] = current_period
            summary["archive_sha256"] = record["sha256"]

            monthly_reports.append(summary)

            total_rows += len(df)

            progress = (
                total_rows
                / EXPECTED_TOTAL_CANDLES
                * 100
            )

            print(
                f"Validated candles: {len(df):,}"
            )
            print("Timestamp normalization: PASSED")
            print("OHLC validation: PASSED")
            print("Volume validation: PASSED")
            print("Missing value validation: PASSED")
            print("Duplicate validation: PASSED")

            print(
                f"Zero-volume candles: "
                f"{summary['zero_volume_candles']}"
            )

            print(
                f"Progress: {total_rows:,}/"
                f"{EXPECTED_TOTAL_CANDLES:,} "
                f"({progress:.2f}%)"
            )

            # Display a sample from the first month.
            if index == 1:

                print("\nNormalized candle sample:")

                print(
                    df.head(5)[[
                        "open_time",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                    ]].to_string(index=False)
                )

                print("\nNormalized data types:")
                print(df.dtypes)

            # Release this monthly DataFrame.
            del df

        if total_rows != EXPECTED_TOTAL_CANDLES:

            raise CandleValidationError(
                "Final validated candle count is incorrect."
            )

        report = {
            "report_schema_version": 1,
            "validation_version": VALIDATION_VERSION,
            "dataset_id": DATASET_ID,
            "source_manifest_sha256": manifest_hash,
            "validated_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "status": "passed",
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "total_months": len(monthly_reports),
            "expected_candles": EXPECTED_TOTAL_CANDLES,
            "validated_candles": total_rows,
            "rejected_candles": 0,
            "missing_values": sum(
                item["missing_values"]
                for item in monthly_reports
            ),
            "duplicate_timestamps": sum(
                item["duplicate_timestamps"]
                for item in monthly_reports
            ),
            "zero_volume_candles": sum(
                item["zero_volume_candles"]
                for item in monthly_reports
            ),
            "zero_trade_candles": sum(
                item["zero_trade_candles"]
                for item in monthly_reports
            ),
            "minimum_price": min(
                item["minimum_price"]
                for item in monthly_reports
            ),
            "maximum_price": max(
                item["maximum_price"]
                for item in monthly_reports
            ),
            "first_open_time": (
                monthly_reports[0]["first_open_time"]
            ),
            "last_open_time": (
                monthly_reports[-1]["last_open_time"]
            ),
            "archive_fingerprints_verified": True,
            "cross_month_continuity_verified": True,
            "numerical_validation_completed": True,
            "normalized_columns": 11,
            "data_types": reference_schema,
            "normalization": {
                "timezone": "UTC",
                "close_time_convention": (
                    "last_microsecond_of_minute"
                ),
                "dropped_columns": ["ignore"],
                "taker_volume_relative_tolerance": 1e-10,
                "taker_volume_absolute_tolerance": 1e-8,
            },
            "raw_archives_modified": False,
            "parquet_export_completed": False,
            "monthly_reports": monthly_reports,
        }

        report_path = save_report(report)

        print("\n" + "=" * 60)
        print("CANDLE VALIDATION COMPLETED SUCCESSFULLY")
        print("=" * 60)

        print(f"Months validated: {len(monthly_reports)}")
        print(f"Total candles: {total_rows:,}")
        print("Invalid candles: 0")
        print("Missing values: 0")
        print("Duplicate timestamps: 0")

        print(
            f"Zero-volume candles: "
            f"{report['zero_volume_candles']}"
        )

        print(
            f"Zero-trade candles: "
            f"{report['zero_trade_candles']}"
        )

        print(
            f"Historical minimum: "
            f"{report['minimum_price']:,.2f} USDT"
        )

        print(
            f"Historical maximum: "
            f"{report['maximum_price']:,.2f} USDT"
        )

        print("Cross-month continuity: PASSED")
        print("Numerical validation: PASSED")
        print(f"Validation report: {report_path}")

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        csv.Error,
        zipfile.BadZipFile,
    ) as error:

        print("\n" + "=" * 60)
        print("CANDLE VALIDATION FAILED")
        print("=" * 60)

        print(f"Period: {current_period}")
        print(f"Reason: {error}")
        print("Raw archives remain unchanged.")
        print("No new successful report was published.")

        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
