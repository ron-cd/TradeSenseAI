
import argparse
import hashlib
import json
import tempfile
import zipfile

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ml.data_collection.download_archives import (
    SYMBOL,
    INTERVAL,
    calculate_sha256,
)

from ml.preprocessing.clean_data import (
    DATASET_ID,
    PROCESSED_DIR,
    REPORT_PATH,
    EXPECTED_MONTHS,
    EXPECTED_TOTAL_CANDLES,
    load_manifest,
    load_validated_month,
)

from ml.preprocessing.candle_validator import (
    VALIDATION_VERSION,
    summarize_candles,
)


STORAGE_VERSION = "1.0"

OUTPUT_DIR = PROCESSED_DIR / "candles-v1"

MANIFEST_FILENAME = "processed_manifest.json"
REPORT_FILENAME = "source_validation_report.json"

COMPRESSION = "zstd"
COMPRESSION_LEVEL = 3


# Explicit storage schema.
CANDLE_SCHEMA = pa.schema([
    pa.field(
        "open_time",
        pa.timestamp("us", tz="UTC"),
        nullable=False,
    ),
    pa.field("open", pa.float64(), nullable=False),
    pa.field("high", pa.float64(), nullable=False),
    pa.field("low", pa.float64(), nullable=False),
    pa.field("close", pa.float64(), nullable=False),
    pa.field("volume", pa.float64(), nullable=False),
    pa.field(
        "close_time",
        pa.timestamp("us", tz="UTC"),
        nullable=False,
    ),
    pa.field(
        "quote_asset_volume",
        pa.float64(),
        nullable=False,
    ),
    pa.field(
        "number_of_trades",
        pa.int64(),
        nullable=False,
    ),
    pa.field(
        "taker_buy_base_asset_volume",
        pa.float64(),
        nullable=False,
    ),
    pa.field(
        "taker_buy_quote_asset_volume",
        pa.float64(),
        nullable=False,
    ),
])


def to_arrow_table(df):
    """Convert validated candles to our storage schema."""

    if list(df.columns) != CANDLE_SCHEMA.names:
        raise ValueError(
            "Unexpected DataFrame column names or order."
        )

    if df.isna().any().any():
        raise ValueError(
            "Cannot export candles containing missing values."
        )

    table = pa.Table.from_pandas(
        df,
        schema=CANDLE_SCHEMA,
        preserve_index=False,
        safe=True,
    )

    table = table.replace_schema_metadata(None)

    table.validate(full=True)

    return table


def write_parquet(table, file_path):
    """Write a compressed Parquet file."""

    if file_path.exists():
        raise FileExistsError(
            f"Parquet file already exists: {file_path}"
        )

    pq.write_table(
        table,
        file_path,
        compression=COMPRESSION,
        compression_level=COMPRESSION_LEVEL,
        version="2.6",
        coerce_timestamps="us",
        allow_truncated_timestamps=False,
        write_statistics=True,
    )


def verify_parquet(file_path, expected_table):
    """Read back a Parquet file and verify its contents."""

    restored = pq.read_table(file_path)

    restored.validate(full=True)

    if not restored.schema.equals(
        CANDLE_SCHEMA,
        check_metadata=False,
    ):
        raise ValueError(
            f"Parquet schema mismatch: {file_path.name}"
        )

    if restored.num_rows != expected_table.num_rows:
        raise ValueError(
            f"Parquet row count mismatch: {file_path.name}"
        )

    if not restored.equals(
        expected_table,
        check_metadata=False,
    ):
        raise ValueError(
            f"Parquet content mismatch: {file_path.name}"
        )

    return restored.num_rows


def validate_source_report(report, manifest_hash):
    """Verify that the Phase 1.4 report matches our data."""

    expected_fields = {
        "report_schema_version": 1,
        "validation_version": VALIDATION_VERSION,
        "dataset_id": DATASET_ID,
        "source_manifest_sha256": manifest_hash,
        "status": "passed",
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "total_months": EXPECTED_MONTHS,
        "validated_candles": EXPECTED_TOTAL_CANDLES,
        "rejected_candles": 0,
        "missing_values": 0,
        "duplicate_timestamps": 0,
        "numerical_validation_completed": True,
        "cross_month_continuity_verified": True,
        "normalized_columns": 11,
    }

    for key, expected in expected_fields.items():

        if report.get(key) != expected:
            raise ValueError(
                f"Validation report mismatch for '{key}'."
            )

    if len(report["monthly_reports"]) != EXPECTED_MONTHS:
        raise ValueError(
            "Validation report has an incorrect month count."
        )


def process_dataset(
    directory,
    manifest,
    manifest_hash,
    report_bytes,
    export,
):
    """Export or verify the complete monthly dataset."""

    report = json.loads(report_bytes)

    validate_source_report(
        report,
        manifest_hash,
    )

    report_hash = hashlib.sha256(
        report_bytes
    ).hexdigest()

    file_records = []
    total_rows = 0
    previous_open_time = None

    for index, record in enumerate(
        manifest["archives"],
        start=1,
    ):

        period = record["period"]

        print("\n" + "=" * 60)
        print(
            f"[{index}/{EXPECTED_MONTHS}] "
            f"Processing {period}"
        )
        print("=" * 60)

        # Reuse our existing validation pipeline.
        df = load_validated_month(record)

        summary = summarize_candles(df)

        summary["period"] = period
        summary["archive_sha256"] = record["sha256"]

        # Confirm the newly validated data matches Phase 1.4.
        previous_summary = report["monthly_reports"][
            index - 1
        ]

        if summary != previous_summary:
            raise ValueError(
                f"Validation summary mismatch for {period}."
            )

        first_open = df["open_time"].iloc[0]
        last_open = df["open_time"].iloc[-1]

        if previous_open_time is not None:

            expected_next = (
                previous_open_time
                + pd.Timedelta(minutes=1)
            )

            if first_open != expected_next:
                raise ValueError(
                    f"Cross-month discontinuity at {period}."
                )

        previous_open_time = last_open

        table = to_arrow_table(df)

        filename = f"candles_{period}.parquet"

        file_path = directory / filename

        if export:

            write_parquet(
                table,
                file_path,
            )

            print(f"Exported: {filename}")

        # Read the file back and compare all stored values.
        row_count = verify_parquet(
            file_path,
            table,
        )

        print("Schema verification: PASSED")
        print("Round-trip content verification: PASSED")

        file_size = file_path.stat().st_size

        file_records.append({
            "period": period,
            "filename": filename,
            "candle_count": row_count,
            "column_count": table.num_columns,
            "size_bytes": file_size,
            "sha256": calculate_sha256(file_path),
            "source_archive_sha256": record["sha256"],
            "first_open_time": summary["first_open_time"],
            "last_open_time": summary["last_open_time"],
            "last_close_time": summary["last_close_time"],
        })

        total_rows += row_count

        print(f"Verified candles: {row_count:,}")

        print(
            f"File size: "
            f"{file_size / (1024 ** 2):.2f} MiB"
        )

        print(
            f"Total verified: "
            f"{total_rows:,}/{EXPECTED_TOTAL_CANDLES:,}"
        )

        del df
        del table

    if len(file_records) != EXPECTED_MONTHS:
        raise ValueError(
            "Incorrect number of monthly Parquet files."
        )

    if total_rows != EXPECTED_TOTAL_CANDLES:
        raise ValueError(
            "Final Parquet dataset row count mismatch."
        )

    # Reject unexpected extra Parquet files.
    expected_files = {
        item["filename"]
        for item in file_records
    }

    actual_files = {
        path.name
        for path in directory.glob("*.parquet")
    }

    if expected_files != actual_files:
        raise ValueError(
            "Unexpected or missing monthly Parquet files."
        )

    processed_manifest = {
        "manifest_schema_version": 1,
        "storage_version": STORAGE_VERSION,
        "validation_version": VALIDATION_VERSION,
        "dataset_id": f"{DATASET_ID}-candles-v1",
        "source_dataset_id": DATASET_ID,
        "source_manifest_sha256": manifest_hash,
        "source_validation_report_sha256": report_hash,
        "source_validation_report": REPORT_FILENAME,
        "exchange": "Binance",
        "market": "Spot",
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "timezone": "UTC",
        "timestamp_unit": "us",
        "start_utc": manifest["start_utc"],
        "end_utc_exclusive": manifest["end_utc_exclusive"],
        "format": "parquet",
        "compression": COMPRESSION,
        "compression_level": COMPRESSION_LEVEL,
        "total_months": len(file_records),
        "total_candles": total_rows,
        "total_columns": len(CANDLE_SCHEMA),
        "total_size_bytes": sum(
            item["size_bytes"]
            for item in file_records
        ),
        "schema": [
            {
                "name": field.name,
                "type": str(field.type),
                "nullable": field.nullable,
            }
            for field in CANDLE_SCHEMA
        ],
        "cross_month_continuity_verified": True,
        "numerical_validation_completed": True,
        "round_trip_verified": True,
        "parquet_export_completed": True,
        "features_created": False,
        "labels_created": False,
        "files": file_records,
    }

    return processed_manifest


def export_dataset():
    """Create and publish a complete Parquet dataset."""

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Processed dataset already exists."
        )

    manifest, manifest_hash = load_manifest()

    report_bytes = REPORT_PATH.read_bytes()

    validate_source_report(
        json.loads(report_bytes),
        manifest_hash,
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Stage the complete export before publishing it.
    with tempfile.TemporaryDirectory(
        prefix=".parquet-export-",
        dir=PROCESSED_DIR,
    ) as temporary_dir:

        staging_dir = (
            Path(temporary_dir) / OUTPUT_DIR.name
        )

        staging_dir.mkdir()

        processed_manifest = process_dataset(
            directory=staging_dir,
            manifest=manifest,
            manifest_hash=manifest_hash,
            report_bytes=report_bytes,
            export=True,
        )

        # Preserve the exact validation report used.
        (
            staging_dir / REPORT_FILENAME
        ).write_bytes(report_bytes)

        manifest_path = (
            staging_dir / MANIFEST_FILENAME
        )

        with manifest_path.open(
            "x",
            encoding="utf-8",
        ) as file:

            json.dump(
                processed_manifest,
                file,
                indent=2,
                allow_nan=False,
            )

        if OUTPUT_DIR.exists():
            raise FileExistsError(
                "Output directory appeared during export."
            )

        staging_dir.rename(OUTPUT_DIR)

    return processed_manifest


def verify_existing_dataset():
    """Reverify an existing export without overwriting it."""

    manifest, manifest_hash = load_manifest()

    report_bytes = (
        OUTPUT_DIR / REPORT_FILENAME
    ).read_bytes()

    manifest_path = (
        OUTPUT_DIR / MANIFEST_FILENAME
    )

    existing_manifest = json.loads(
        manifest_path.read_bytes()
    )

    actual_manifest = process_dataset(
        directory=OUTPUT_DIR,
        manifest=manifest,
        manifest_hash=manifest_hash,
        report_bytes=report_bytes,
        export=False,
    )

    if existing_manifest != actual_manifest:
        raise ValueError(
            "Processed manifest mismatch. "
            "Files or dataset metadata may have changed."
        )

    print("\nExisting processed manifest: MATCHED")

    return existing_manifest


def print_summary(manifest):

    total_bytes = manifest["total_size_bytes"]

    print("\n" + "=" * 60)
    print("PARQUET DATASET VERIFICATION PASSED")
    print("=" * 60)

    print(f"Dataset: {manifest['dataset_id']}")
    print(f"Monthly files: {manifest['total_months']}")
    print(f"Total candles: {manifest['total_candles']:,}")
    print(f"Columns: {manifest['total_columns']}")
    print(f"Compression: {manifest['compression']}")

    print(
        f"Total Parquet size: "
        f"{total_bytes / (1024 ** 2):.2f} MiB"
    )

    print("Cross-month continuity: PASSED")
    print("Round-trip verification: PASSED")
    print(f"Output directory: {OUTPUT_DIR}")

    print(
        f"Manifest: "
        f"{OUTPUT_DIR / MANIFEST_FILENAME}"
    )


def main():

    parser = argparse.ArgumentParser(
        description="TradeSense AI Parquet exporter"
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing files without exporting.",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("TradeSense AI - Parquet Dataset Storage")
    print("=" * 60)

    try:

        if args.verify_only or OUTPUT_DIR.exists():

            print("Verification-only mode.")

            manifest = verify_existing_dataset()

        else:

            if not pa.Codec.is_available(COMPRESSION):
                raise ValueError(
                    "ZSTD compression is unavailable."
                )

            print("Export mode.")

            manifest = export_dataset()

        print_summary(manifest)

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        zipfile.BadZipFile,
    ) as error:

        print("\nPARQUET DATASET VERIFICATION FAILED")
        print(f"Reason: {error}")
        print("Original archives remain unchanged.")

        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
