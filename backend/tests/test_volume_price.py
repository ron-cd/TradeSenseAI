
import numpy as np
import pandas as pd
import pytest

from app.features.indicators import (
    build_volume_price_features,
    select_ready_volume_price_features,
    VOLUME_PRICE_FEATURE_COLUMNS,
)


def make_candles(count=1100):
    """Create fictional continuous one-minute candles."""

    i = np.arange(count, dtype=float)

    close = (
        95000
        + i
        + 100 * np.sin(i / 8)
    )

    return pd.DataFrame({
        "open_time": pd.date_range(
            "2025-01-31 23:00",
            periods=count,
            freq="min",
            tz="UTC",
        ),
        "open": close - 5,
        "high": close + 20,
        "low": close - 15,
        "close": close,
        "volume": 10 + i % 7,
        "taker_buy_base_asset_volume": (
            (10 + i % 7) * 0.6
        ),
    })


def test_volume_manual():

    candles = make_candles(20)

    candles["volume"] = 10.0
    candles["taker_buy_base_asset_volume"] = 6.0

    candles.loc[
        19,
        ["volume", "taker_buy_base_asset_volume"],
    ] = [30.0, 21.0]

    row = build_volume_price_features(
        candles
    ).iloc[-1]

    assert row["relative_volume_20"] == pytest.approx(
        30 / 11
    )

    assert row["taker_buy_volume_ratio"] == pytest.approx(
        0.7
    )


def test_zero_volume():

    candles = make_candles(21)

    candles[[
        "volume",
        "taker_buy_base_asset_volume",
    ]] = 0.0

    result = build_volume_price_features(
        candles
    )

    assert (
        result["relative_volume_20"]
        .iloc[:19]
        .isna()
        .all()
    )

    assert (
        result["relative_volume_20"]
        .iloc[19:]
        .eq(1)
        .all()
    )

    assert (
        result["taker_buy_volume_ratio"]
        .eq(0.5)
        .all()
    )


def test_spike_and_zero_after_activity():

    candles = make_candles(21)

    candles[[
        "volume",
        "taker_buy_base_asset_volume",
    ]] = 0.0

    candles.loc[
        19,
        ["volume", "taker_buy_base_asset_volume"],
    ] = [100.0, 70.0]

    result = build_volume_price_features(
        candles
    )

    assert (
        result["relative_volume_20"].iloc[19]
        == pytest.approx(20)
    )

    assert (
        result["relative_volume_20"].iloc[20]
        == 0
    )


@pytest.mark.parametrize(
    "o,h,l,c,expected",
    [
        (100, 108, 98, 106, [.06, .02, .02, .10]),
        (100, 102, 92, 94, [-.06, .02, .02, .10]),
        (100, 100, 100, 100, [0, 0, 0, 0]),
    ],
)
def test_candle_anatomy(o, h, l, c, expected):

    candles = make_candles(1)

    candles[[
        "open",
        "high",
        "low",
        "close",
    ]] = [o, h, l, c]

    row = build_volume_price_features(
        candles
    ).iloc[0]

    names = [
        "candle_body_relative",
        "upper_wick_relative",
        "lower_wick_relative",
        "candle_range_relative",
    ]

    np.testing.assert_allclose(
        row[names].to_numpy(dtype=float),
        expected,
    )


def test_historical_returns():

    candles = make_candles(61)

    prices = np.arange(100.0, 161.0)

    candles[[
        "open",
        "high",
        "low",
        "close",
    ]] = np.column_stack([prices] * 4)

    result = build_volume_price_features(
        candles
    )

    for n in (1, 5, 15, 60):

        assert (
            result[f"return_{n}"]
            .iloc[:n]
            .isna()
            .all()
        )

        assert (
            result[f"return_{n}"].iloc[-1]
            == pytest.approx(
                160 / (160 - n) - 1
            )
        )


def test_warmup_and_schema():

    candles = make_candles(1001)

    result = build_volume_price_features(
        candles
    )

    assert result.shape == (1001, 11)

    assert (
        result["relative_volume_20"].isna().sum()
        == 19
    )

    assert (
        result["taker_buy_volume_ratio"].isna().sum()
        == 0
    )

    ready = select_ready_volume_price_features(
        result
    )

    assert ready.shape == (2, 11)

    assert list(ready.columns) == [
        "open_time",
        *VOLUME_PRICE_FEATURE_COLUMNS,
    ]

    assert ready["open_time"].iloc[0] == (
        candles["open_time"].iloc[999]
    )

    np.testing.assert_allclose(
        ready["candle_range_relative"],
        (
            ready["candle_body_relative"].abs()
            + ready["upper_wick_relative"]
            + ready["lower_wick_relative"]
        ),
        atol=1e-12,
    )


def test_future_invariance():

    candles = make_candles()

    original = build_volume_price_features(
        candles
    )

    prefix = build_volume_price_features(
        candles.iloc[:1000]
    )

    pd.testing.assert_frame_equal(
        original.iloc[:1000],
        prefix,
        check_exact=True,
    )

    # Change future prices.
    candles.loc[
        1000:,
        ["open", "high", "low", "close"],
    ] *= 1.2

    # Change future trading volumes.
    candles.loc[
        1000:,
        ["volume", "taker_buy_base_asset_volume"],
    ] *= 3

    changed = build_volume_price_features(
        candles
    )

    pd.testing.assert_frame_equal(
        original.iloc[:1000],
        changed.iloc[:1000],
        check_exact=True,
    )


def test_scale_invariance():

    candles = make_candles()

    original = select_ready_volume_price_features(
        build_volume_price_features(candles)
    )

    candles[[
        "open",
        "high",
        "low",
        "close",
    ]] *= 2

    candles[[
        "volume",
        "taker_buy_base_asset_volume",
    ]] *= 2

    scaled = select_ready_volume_price_features(
        build_volume_price_features(candles)
    )

    columns = list(
        VOLUME_PRICE_FEATURE_COLUMNS
    )

    np.testing.assert_allclose(
        original[columns],
        scaled[columns],
        rtol=1e-9,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "problem",
    [
        "gap",
        "duplicate",
        "naive",
        "off_minute",
        "missing_column",
        "zero_price",
        "invalid_ohlc",
        "negative_volume",
        "excess_taker_buy",
        "nonfinite_volume",
    ],
)
def test_invalid_candles(problem):

    candles = make_candles(30)

    if problem == "gap":

        candles.loc[29, "open_time"] += (
            pd.Timedelta(minutes=1)
        )

    elif problem == "duplicate":

        candles.loc[29, "open_time"] = (
            candles.loc[28, "open_time"]
        )

    elif problem == "naive":

        candles["open_time"] = (
            candles["open_time"]
            .dt.tz_localize(None)
        )

    elif problem == "off_minute":

        candles["open_time"] += (
            pd.Timedelta(seconds=1)
        )

    elif problem == "missing_column":

        candles = candles.drop(
            columns="volume"
        )

    elif problem == "zero_price":

        candles.loc[0, "open"] = 0

    elif problem == "invalid_ohlc":

        candles.loc[0, "open"] = (
            candles.loc[0, "high"] + 1
        )

    elif problem == "negative_volume":

        candles.loc[0, "volume"] = -1

    elif problem == "excess_taker_buy":

        candles.loc[
            0,
            "taker_buy_base_asset_volume",
        ] = candles.loc[0, "volume"] + 1

    else:

        candles.loc[0, "volume"] = np.inf

    with pytest.raises(ValueError):

        build_volume_price_features(
            candles
        )


def test_insufficient_history():

    result = build_volume_price_features(
        make_candles(999)
    )

    with pytest.raises(
        ValueError,
        match="Insufficient history",
    ):

        select_ready_volume_price_features(
            result
        )


def test_invalid_ready_feature():

    result = build_volume_price_features(
        make_candles(1000)
    )

    result.loc[
        999,
        "taker_buy_volume_ratio",
    ] = 1.2

    with pytest.raises(
        ValueError,
        match="Invalid volume",
    ):

        select_ready_volume_price_features(
            result
        )
