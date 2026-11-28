
import csv
import io
import zipfile

import numpy as np
import pandas as pd

from app.market.binance_client import BinanceClient


KLINE_COLUMNS = BinanceClient.KLINE_COLUMNS
NUMERIC_COLUMNS = BinanceClient.NUMERIC_COLUMNS

PRICE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
]

VOLUME_COLUMNS = [
    "volume",
    "quote_asset_volume",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
]

MINUTE_US = 60_000_000

VALIDATION_VERSION = "1.0"


class CandleValidationError(ValueError):
    """Raised when candle data violates validation rules."""


def reject_invalid(mask, message, df):
    """Raise an error if any row fails a validation rule."""

    invalid_indices = np.flatnonzero(
        np.asarray(mask, dtype=bool)
    )

    if len(invalid_indices) > 0:
        first = int(invalid_indices[0])

        timestamp = df.iloc[first]["open_time"]

        raise CandleValidationError(
            f"{message}. "
            f"Invalid rows: {len(invalid_indices)}. "
            f"First invalid row: {first + 1}. "
            f"Open time: {timestamp}"
        )


def read_archive_rows(zip_path):
    """Read the original CSV rows directly from a ZIP file."""

    csv_name = zip_path.stem + ".csv"

    with zipfile.ZipFile(zip_path, "r") as archive:

        if archive.namelist() != [csv_name]:
            raise CandleValidationError(
                "Unexpected ZIP archive contents."
            )

        with archive.open(csv_name) as binary_file:

            with io.TextIOWrapper(
                binary_file,
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:

                reader = csv.reader(
                    csv_file,
                    strict=True,
                )

                return list(reader)


def convert_integer_column(df, column):
    """Convert a column into non-negative int64 values."""

    valid_format = df[column].str.fullmatch(
        r"[0-9]+",
        na=False,
    )

    reject_invalid(
        ~valid_format,
        f"Invalid integer in '{column}'",
        df,
    )

    try:
        df[column] = df[column].astype("int64")

    except (ValueError, OverflowError) as error:

        raise CandleValidationError(
            f"Integer conversion failed for '{column}'."
        ) from error


def normalize_candles(
    rows,
    timestamp_unit,
    start,
    expected_count,
):
    """Normalize and validate a continuous candle sequence."""

    if timestamp_unit not in {"ms", "us"}:
        raise CandleValidationError(
            f"Unsupported timestamp unit: {timestamp_unit}"
        )

    if start.tzinfo is None:
        raise CandleValidationError(
            "Start timestamp must be timezone-aware."
        )

    if (
        start.second != 0
        or start.microsecond != 0
    ):
        raise CandleValidationError(
            "Start timestamp must be minute-aligned."
        )

    if expected_count <= 0:
        raise CandleValidationError(
            "Expected candle count must be positive."
        )

    if len(rows) != expected_count:
        raise CandleValidationError(
            f"Expected {expected_count} candles, "
            f"received {len(rows)}."
        )

    for index, row in enumerate(rows):

        if len(row) != 12:
            raise CandleValidationError(
                f"Row {index + 1}: "
                "expected exactly 12 fields."
            )

    df = pd.DataFrame(
        rows,
        columns=KLINE_COLUMNS,
    )

    # 1. Validate integer fields.
    for column in [
        "open_time",
        "close_time",
        "number_of_trades",
    ]:
        convert_integer_column(df, column)

    reject_invalid(
        df["number_of_trades"] < 0,
        "Negative number of trades",
        df,
    )

    # 2. Validate the original timestamp sequence.
    units_per_second = (
        1000 if timestamp_unit == "ms"
        else 1_000_000
    )

    duration = 60 * units_per_second

    start_raw = (
        int(start.timestamp())
        * units_per_second
    )

    expected_open = (
        start_raw
        + np.arange(
            expected_count,
            dtype=np.int64,
        ) * duration
    )

    expected_close = (
        expected_open + duration - 1
    )

    reject_invalid(
        df["open_time"].to_numpy() != expected_open,
        "Invalid opening timestamp or candle continuity",
        df,
    )

    reject_invalid(
        df["close_time"].to_numpy() != expected_close,
        "Invalid closing timestamp",
        df,
    )

    # 3. Convert prices and volumes to float64.
    for column in NUMERIC_COLUMNS:

        values = pd.to_numeric(
            df[column],
            errors="coerce",
        ).astype("float64")

        reject_invalid(
            ~np.isfinite(values.to_numpy()),
            f"Missing or invalid number in '{column}'",
            df,
        )

        df[column] = values

    # 4. All prices must be positive.
    for column in PRICE_COLUMNS:

        reject_invalid(
            df[column] <= 0,
            f"Non-positive price in '{column}'",
            df,
        )

    # 5. Check OHLC relationships.
    reject_invalid(
        df["high"] < df["low"],
        "High price is below low price",
        df,
    )

    reject_invalid(
        df["high"] < df[["open", "close"]].max(axis=1),
        "High price is below opening or closing price",
        df,
    )

    reject_invalid(
        df["low"] > df[["open", "close"]].min(axis=1),
        "Low price is above opening or closing price",
        df,
    )

    # 6. Volumes must not be negative.
    for column in VOLUME_COLUMNS:

        reject_invalid(
            df[column] < 0,
            f"Negative volume in '{column}'",
            df,
        )

    # 7. Buyer-initiated volume cannot exceed total volume.
    # Allow a small floating-point/rounding tolerance.
    volume_pairs = [
        (
            "taker_buy_base_asset_volume",
            "volume",
        ),
        (
            "taker_buy_quote_asset_volume",
            "quote_asset_volume",
        ),
    ]

    for taker_column, total_column in volume_pairs:

        taker = df[taker_column].to_numpy()
        total = df[total_column].to_numpy()

        close_enough = np.isclose(
            taker,
            total,
            rtol=1e-10,
            atol=1e-8,
        )

        reject_invalid(
            (taker > total) & ~close_enough,
            f"'{taker_column}' exceeds '{total_column}'",
            df,
        )

    # 8. Normalize timestamps to the same UTC convention.
    factor = 1000 if timestamp_unit == "ms" else 1

    open_us = (
        df["open_time"].to_numpy() * factor
    )

    close_us = (
        (df["close_time"].to_numpy() + 1)
        * factor
        - 1
    )

    df["open_time"] = pd.to_datetime(
        open_us,
        unit="us",
        utc=True,
    )

    df["close_time"] = pd.to_datetime(
        close_us,
        unit="us",
        utc=True,
    )

    # 9. Remove the unused Binance field.
    df = df.drop(columns=["ignore"])

    # 10. Final consistency checks.
    if df.isna().any().any():
        raise CandleValidationError(
            "Missing values remain after normalization."
        )

    if df["open_time"].duplicated().any():
        raise CandleValidationError(
            "Duplicate candle timestamps detected."
        )

    if not df["open_time"].is_monotonic_increasing:
        raise CandleValidationError(
            "Candles are not in chronological order."
        )

    if len(df.columns) != 11:
        raise CandleValidationError(
            "Unexpected normalized candle schema."
        )

    return df


def summarize_candles(df):
    """Generate descriptive data quality statistics."""

    return {
        "candle_count": len(df),
        "column_count": len(df.columns),
        "missing_values": int(
            df.isna().sum().sum()
        ),
        "duplicate_timestamps": int(
            df["open_time"].duplicated().sum()
        ),
        "zero_volume_candles": int(
            (df["volume"] == 0).sum()
        ),
        "zero_trade_candles": int(
            (df["number_of_trades"] == 0).sum()
        ),
        "minimum_price": float(
            df["low"].min()
        ),
        "maximum_price": float(
            df["high"].max()
        ),
        "first_open_time": (
            df["open_time"].iloc[0].isoformat()
        ),
        "last_open_time": (
            df["open_time"].iloc[-1].isoformat()
        ),
        "last_close_time": (
            df["close_time"].iloc[-1].isoformat()
        ),
        "data_types": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },
    }
