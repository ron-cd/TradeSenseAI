
from datetime import datetime, timezone

import pandas as pd
import pytest

from ml.preprocessing.candle_validator import (
    CandleValidationError,
    normalize_candles,
    summarize_candles,
)


START = datetime(
    2025,
    1,
    1,
    tzinfo=timezone.utc,
)


def make_candles(unit="us"):
    """Create two fictional, valid one-minute candles."""

    units_per_second = (
        1000 if unit == "ms"
        else 1_000_000
    )

    start_raw = (
        int(START.timestamp())
        * units_per_second
    )

    duration = 60 * units_per_second

    rows = []

    for index in range(2):

        open_time = (
            start_raw + index * duration
        )

        close_time = (
            open_time + duration - 1
        )

        rows.append([
            str(open_time),
            "95000.00",
            "95100.00",
            "94900.00",
            "95050.00",
            "12.50",
            str(close_time),
            "1187812.50",
            "350",
            "7.20",
            "684180.00",
            "0",
        ])

    return rows


def validate(rows, unit="us"):

    return normalize_candles(
        rows=rows,
        timestamp_unit=unit,
        start=START,
        expected_count=2,
    )


@pytest.mark.parametrize("unit", ["ms", "us"])
def test_valid_candles(unit):

    df = validate(
        make_candles(unit),
        unit,
    )

    assert len(df) == 2
    assert len(df.columns) == 11
    assert "ignore" not in df.columns
    assert not df.isna().any().any()

    assert str(df["open_time"].dt.tz) == "UTC"
    assert str(df["close"].dtype) == "float64"
    assert str(df["number_of_trades"].dtype) == "int64"


def test_timestamp_normalization():

    milliseconds = validate(
        make_candles("ms"),
        "ms",
    )

    microseconds = validate(
        make_candles("us"),
        "us",
    )

    pd.testing.assert_frame_equal(
        milliseconds,
        microseconds,
    )

    expected_close = pd.Timestamp(
        "2025-01-01 00:00:59.999999",
        tz="UTC",
    )

    assert (
        microseconds["close_time"].iloc[0]
        == expected_close
    )


@pytest.mark.parametrize(
    "column_index,bad_value",
    [
        (1, "0"),          # Zero opening price
        (2, "94950"),      # Invalid high
        (3, "95060"),      # Invalid low
        (4, ""),           # Missing closing price
        (4, "invalid"),    # Invalid closing price
        (4, "inf"),        # Infinite closing price
        (5, "-5.7"),       # Negative volume
        (8, "-1"),         # Negative trade count
        (8, "3.5"),        # Fractional trade count
        (9, "20.0"),       # Excess taker buy BTC
        (10, "2000000"),   # Excess taker buy USDT
    ],
)
def test_invalid_numerical_values(
    column_index,
    bad_value,
):

    rows = make_candles()

    rows[0][column_index] = bad_value

    with pytest.raises(CandleValidationError):

        validate(rows)


def test_duplicate_candle():

    rows = make_candles()

    rows[1] = rows[0].copy()

    with pytest.raises(CandleValidationError):

        validate(rows)


def test_missing_candle():

    rows = make_candles()

    rows.pop()

    with pytest.raises(CandleValidationError):

        validate(rows)


def test_timestamp_gap():

    rows = make_candles()

    rows[1][0] = str(
        int(rows[1][0]) + 60_000_000
    )

    rows[1][6] = str(
        int(rows[1][6]) + 60_000_000
    )

    with pytest.raises(CandleValidationError):

        validate(rows)


def test_invalid_close_timestamp():

    rows = make_candles()

    rows[0][6] = str(
        int(rows[0][6]) + 1
    )

    with pytest.raises(CandleValidationError):

        validate(rows)


def test_invalid_row_length():

    rows = make_candles()

    rows[0].pop()

    with pytest.raises(CandleValidationError):

        validate(rows)


def test_zero_volume_is_reported():

    rows = make_candles()

    # Simulate a minute without any trades.
    rows[0][2] = rows[0][1]
    rows[0][3] = rows[0][1]
    rows[0][4] = rows[0][1]

    for column in [5, 7, 8, 9, 10]:
        rows[0][column] = "0"

    df = validate(rows)

    report = summarize_candles(df)

    assert len(df) == 2
    assert report["zero_volume_candles"] == 1
    assert report["zero_trade_candles"] == 1
    assert report["missing_values"] == 0
    assert report["duplicate_timestamps"] == 0
