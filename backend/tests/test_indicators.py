
import numpy as np
import pandas as pd
import pytest

from app.features.indicators import (
    sma,
    ema,
    build_trend_features,
    select_ready_trend_features,
    TREND_FEATURE_COLUMNS,
)


def make_candles(count=1100):
    """Create fictional continuous one-minute candles."""

    return pd.DataFrame({
        "open_time": pd.date_range(
            start="2025-01-31 23:00:00",
            periods=count,
            freq="min",
            tz="UTC",
        ),

        "close": np.linspace(
            95000.0,
            96000.0,
            count,
        ),
    })


def test_sma():

    prices = pd.Series([
        100.0,
        102.0,
        104.0,
        106.0,
    ])

    result = sma(prices, 3)

    expected = [
        np.nan,
        np.nan,
        102.0,
        104.0,
    ]

    np.testing.assert_allclose(
        result,
        expected,
        equal_nan=True,
    )


def test_ema():

    prices = pd.Series([
        100.0,
        102.0,
        104.0,
        106.0,
    ])

    result = ema(prices, 3)

    expected = [
        np.nan,
        np.nan,
        102.5,
        104.25,
    ]

    np.testing.assert_allclose(
        result,
        expected,
        equal_nan=True,
    )


def test_constant_prices():

    candles = make_candles()

    candles["close"] = 95000.0

    trend = build_trend_features(
        candles
    )

    ready = select_ready_trend_features(
        trend
    )

    np.testing.assert_allclose(
        ready[list(TREND_FEATURE_COLUMNS)],
        0.0,
        atol=1e-12,
    )


def test_normalized_distance():

    candles = make_candles()

    trend = build_trend_features(
        candles
    )

    expected = (
        candles["close"].iloc[-1]
        / trend["ema_7"].iloc[-1]
        - 1
    )

    assert (
        trend["ema_7_distance"].iloc[-1]
        == pytest.approx(expected)
    )


def test_warmup():

    candles = make_candles(
        count=1001
    )

    trend = build_trend_features(
        candles
    )

    assert trend["sma_200"].iloc[:199].isna().all()

    assert trend["ema_200"].iloc[:199].isna().all()

    ready = select_ready_trend_features(
        trend
    )

    assert len(ready) == 2

    assert ready["open_time"].iloc[0] == (
        candles["open_time"].iloc[999]
    )

    assert list(ready.columns) == [
        "open_time",
        *TREND_FEATURE_COLUMNS,
    ]


def test_future_invariance():
    """Future prices cannot change historical features."""

    candles = make_candles()

    original = build_trend_features(
        candles
    )

    prefix = build_trend_features(
        candles.iloc[:1000]
    )

    # Calculating with more future observations
    # must not change the earlier indicator values.
    pd.testing.assert_frame_equal(
        original.iloc[:1000],
        prefix,
    )

    # Deliberately change future prices.
    candles.loc[1000:, "close"] *= 1.2

    changed = build_trend_features(
        candles
    )

    # Earlier features must remain identical.
    pd.testing.assert_frame_equal(
        original.iloc[:1000],
        changed.iloc[:1000],
    )


@pytest.mark.parametrize(
    "problem",
    [
        "gap",
        "duplicate",
        "unsorted",
        "naive",
    ],
)
def test_invalid_timestamps(problem):

    candles = make_candles(
        count=20
    )

    if problem == "gap":

        candles.loc[19, "open_time"] += (
            pd.Timedelta(minutes=1)
        )

    elif problem == "duplicate":

        candles.loc[19, "open_time"] = (
            candles.loc[18, "open_time"]
        )

    elif problem == "unsorted":

        candles = candles.iloc[::-1]

    else:

        candles["open_time"] = (
            candles["open_time"]
            .dt.tz_localize(None)
        )

    with pytest.raises(ValueError):

        build_trend_features(
            candles
        )


@pytest.mark.parametrize(
    "bad_price",
    [
        0.0,
        np.nan,
        np.inf,
    ],
)
def test_invalid_prices(bad_price):

    candles = make_candles(
        count=20
    )

    candles.loc[0, "close"] = bad_price

    with pytest.raises(ValueError):

        build_trend_features(
            candles
        )


def test_insufficient_history():

    candles = make_candles(
        count=999
    )

    trend = build_trend_features(
        candles
    )

    with pytest.raises(
        ValueError,
        match="Insufficient history",
    ):

        select_ready_trend_features(
            trend
        )
