
import numpy as np
import pandas as pd
import pytest

from app.features.indicators import (
    true_range,
    atr,
    bollinger_bands,
    build_volatility_features,
    select_ready_volatility_features,
    VOLATILITY_FEATURE_COLUMNS,
)


def make_candles(count=1100):
    """Create fictional continuous candles."""

    i = np.arange(count, dtype=float)

    close = (
        95000
        + 0.5 * i
        + 100 * np.sin(i / 8)
    )

    return pd.DataFrame({
        "open_time": pd.date_range(
            "2025-01-31 23:00",
            periods=count,
            freq="min",
            tz="UTC",
        ),
        "high": close + 20,
        "low": close - 15,
        "close": close,
    })


def make_range_example():

    return tuple(
        pd.Series(values, dtype=float)
        for values in (
            [101, 105, 100],
            [99, 103, 97],
            [100, 104, 99],
        )
    )


def test_true_range():

    result = true_range(
        *make_range_example()
    )

    np.testing.assert_allclose(
        result,
        [2, 5, 7],
    )


def test_atr_wilder_seed_and_update():

    result = atr(
        *make_range_example(),
        period=2,
    )

    np.testing.assert_allclose(
        result,
        [np.nan, 3.5, 5.25],
        equal_nan=True,
    )


def test_bollinger_manual():

    prices = pd.Series([
        1.0,
        2.0,
        3.0,
    ])

    result = bollinger_bands(
        prices,
        period=3,
    )

    std = np.sqrt(2 / 3)

    last = result.iloc[-1]

    assert last["bb_middle"] == pytest.approx(2)

    assert last["bb_std"] == pytest.approx(std)

    assert last["bb_upper"] == pytest.approx(
        2 + 2 * std
    )

    assert last["bb_lower"] == pytest.approx(
        2 - 2 * std
    )

    assert last["bb_20_bandwidth"] == pytest.approx(
        2 * std
    )

    assert last["bb_20_percent_b"] == pytest.approx(
        0.5 + 1 / (4 * std)
    )


def test_flat_market():

    candles = make_candles()

    candles[["high", "low", "close"]] = 95000.0

    ready = select_ready_volatility_features(
        build_volatility_features(candles)
    )

    np.testing.assert_allclose(
        ready["atr_14_relative"],
        0,
    )

    np.testing.assert_allclose(
        ready["bb_20_bandwidth"],
        0,
    )

    np.testing.assert_allclose(
        ready["bb_20_percent_b"],
        0.5,
    )


def test_flat_after_variation():

    prices = pd.Series(
        [100.0, 120.0, 90.0]
        + [110.0] * 30
    )

    result = bollinger_bands(prices)

    assert (
        result["bb_20_bandwidth"].iloc[-1]
        == 0
    )

    assert (
        result["bb_20_percent_b"].iloc[-1]
        == 0.5
    )


def test_percent_b_outside_bands():

    upward = bollinger_bands(
        pd.Series([100.0] * 19 + [120.0])
    )

    downward = bollinger_bands(
        pd.Series([100.0] * 19 + [80.0])
    )

    assert upward["bb_20_percent_b"].iloc[-1] > 1

    assert downward["bb_20_percent_b"].iloc[-1] < 0


def test_warmup_and_schema():

    candles = make_candles(1001)

    volatility = build_volatility_features(
        candles
    )

    expected_missing = {
        "true_range": 0,
        "atr_14": 13,
        "atr_14_relative": 13,
        "bb_middle": 19,
        "bb_std": 19,
        "bb_upper": 19,
        "bb_lower": 19,
        "bb_20_bandwidth": 19,
        "bb_20_percent_b": 19,
    }

    for name, expected in expected_missing.items():

        assert (
            volatility[name].isna().sum()
            == expected
        )

    ready = select_ready_volatility_features(
        volatility
    )

    assert ready.shape == (2, 4)

    assert ready["open_time"].iloc[0] == (
        candles["open_time"].iloc[999]
    )

    assert list(ready.columns) == [
        "open_time",
        *VOLATILITY_FEATURE_COLUMNS,
    ]


def test_future_invariance():

    candles = make_candles()

    original = build_volatility_features(
        candles
    )

    prefix = build_volatility_features(
        candles.iloc[:1000]
    )

    pd.testing.assert_frame_equal(
        original.iloc[:1000],
        prefix,
        check_exact=True,
    )

    # Deliberately modify future OHLC values.
    candles.loc[
        1000:,
        ["high", "low", "close"],
    ] *= 1.2

    changed = build_volatility_features(
        candles
    )

    pd.testing.assert_frame_equal(
        original.iloc[:1000],
        changed.iloc[:1000],
        check_exact=True,
    )


def test_price_scale_invariance():

    candles = make_candles()

    original = select_ready_volatility_features(
        build_volatility_features(candles)
    )

    candles[["high", "low", "close"]] *= 2

    scaled = select_ready_volatility_features(
        build_volatility_features(candles)
    )

    columns = list(
        VOLATILITY_FEATURE_COLUMNS
    )

    np.testing.assert_allclose(
        original[columns],
        scaled[columns],
        rtol=1e-9,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "problem",
    [
        "gap",
        "duplicate",
        "naive",
        "off_minute",
        "zero",
        "reversed",
        "outside",
        "nan",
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

    elif problem == "zero":

        candles.loc[0, "low"] = 0

    elif problem == "reversed":

        candles.loc[0, "high"] = (
            candles.loc[0, "low"] - 1
        )

    elif problem == "outside":

        candles.loc[0, "close"] = (
            candles.loc[0, "high"] + 1
        )

    else:

        candles.loc[0, "high"] = np.nan

    with pytest.raises(ValueError):

        build_volatility_features(candles)


def test_insufficient_history():

    candles = make_candles(999)

    volatility = build_volatility_features(
        candles
    )

    with pytest.raises(
        ValueError,
        match="Insufficient history",
    ):

        select_ready_volatility_features(
            volatility
        )


def test_invalid_atr_period():

    with pytest.raises(ValueError):

        atr(
            *make_range_example(),
            period=0,
        )


def test_invalid_band_multiplier():

    with pytest.raises(ValueError):

        bollinger_bands(
            pd.Series([100.0, 101.0]),
            multiplier=0,
        )
