
import numpy as np
import pandas as pd
import pytest

from app.features.indicators import (
    rsi,
    macd,
    stochastic_rsi,
    build_momentum_features,
    select_ready_momentum_features,
    MOMENTUM_FEATURE_COLUMNS,
)


def make_candles(count=1100):
    """Create fictional continuous one-minute candles."""

    i = np.arange(count, dtype=float)

    return pd.DataFrame({
        "open_time": pd.date_range(
            "2025-01-31 23:00",
            periods=count,
            freq="min",
            tz="UTC",
        ),
        "close": (
            95000
            + i * 0.5
            + 100 * np.sin(i / 8)
        ),
    })


def test_rsi_wilder_seed_and_update():

    prices = pd.Series([
        100.0,
        102.0,
        101.0,
        104.0,
        102.0,
    ])

    result = rsi(prices, period=3)

    expected = [
        np.nan,
        np.nan,
        np.nan,
        100 * 5 / 6,
        100 * 10 / 18,
    ]

    np.testing.assert_allclose(
        result,
        expected,
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "step,expected",
    [
        (0, 50),
        (1, 100),
        (-1, 0),
    ],
)
def test_rsi_edge_cases(step, expected):

    prices = pd.Series(
        100 + step * np.arange(30)
    )

    result = rsi(prices)

    assert result.iloc[:14].isna().all()

    np.testing.assert_allclose(
        result.iloc[14:],
        expected,
    )


def test_rsi_short_history():

    prices = pd.Series([100.0, 101.0])

    assert rsi(prices).isna().all()


def test_macd_manual():

    prices = pd.Series([
        100.0,
        102.0,
        104.0,
        106.0,
    ])

    result = macd(
        prices,
        fast=2,
        slow=3,
        signal=2,
    )

    np.testing.assert_allclose(
        result["macd_line"],
        [
            np.nan,
            np.nan,
            11 / 18,
            85 / 108,
        ],
        equal_nan=True,
    )

    assert (
        result["macd_signal"]
        .iloc[:3]
        .isna()
        .all()
    )

    expected_signal = (
        (11 / 18) / 3
        + (85 / 108) * 2 / 3
    )

    assert (
        result["macd_signal"].iloc[3]
        == pytest.approx(expected_signal)
    )

    np.testing.assert_allclose(
        result["macd_histogram"],
        result["macd_line"]
        - result["macd_signal"],
        equal_nan=True,
    )


def test_constant_macd():

    prices = pd.Series(
        np.full(50, 100.0)
    )

    result = macd(prices)

    np.testing.assert_allclose(
        result.iloc[33:],
        0,
        atol=1e-12,
    )


def test_signed_macd():

    prices = pd.Series(
        1000.0 - np.arange(50)
    )

    result = macd(prices)

    assert result["macd_line"].iloc[-1] < 0
    assert result["macd_signal"].iloc[-1] < 0


def test_stochastic_manual():

    rsi_values = pd.Series([
        20.0,
        40.0,
        60.0,
        40.0,
        20.0,
    ])

    result = stochastic_rsi(
        rsi_values,
        period=3,
        k_period=2,
        d_period=2,
    )

    np.testing.assert_allclose(
        result["stoch_rsi_raw"],
        [np.nan, np.nan, 100, 0, 0],
        equal_nan=True,
    )

    np.testing.assert_allclose(
        result["stoch_rsi_k"],
        [np.nan, np.nan, np.nan, 50, 0],
        equal_nan=True,
    )

    np.testing.assert_allclose(
        result["stoch_rsi_d"],
        [np.nan, np.nan, np.nan, np.nan, 25],
        equal_nan=True,
    )


def test_stochastic_flat_range():

    rsi_values = pd.Series(
        np.full(30, 70.0)
    )

    result = stochastic_rsi(rsi_values)

    np.testing.assert_allclose(
        result.iloc[17:],
        50,
    )


def test_warmup_and_schema():

    candles = make_candles(1001)

    result = build_momentum_features(
        candles
    )

    expected_missing = {
        "rsi_14": 14,
        "macd_line": 25,
        "macd_signal": 33,
        "macd_histogram": 33,
        "stoch_rsi_raw": 27,
        "stoch_rsi_k": 29,
        "stoch_rsi_d": 31,
    }

    for name, count in expected_missing.items():

        assert result[name].isna().sum() == count

        assert (
            result[name].first_valid_index()
            == count
        )

    ready = select_ready_momentum_features(
        result
    )

    assert ready.shape == (2, 7)

    assert list(ready.columns) == [
        "open_time",
        *MOMENTUM_FEATURE_COLUMNS,
    ]

    assert ready["open_time"].iloc[0] == (
        candles["open_time"].iloc[999]
    )


def test_future_invariance():
    """Future prices cannot change historical momentum."""

    candles = make_candles()

    original = build_momentum_features(
        candles
    )

    prefix = build_momentum_features(
        candles.iloc[:1000]
    )

    pd.testing.assert_frame_equal(
        original.iloc[:1000],
        prefix,
        check_exact=True,
    )

    # Deliberately modify future closing prices.
    candles.loc[1000:, "close"] *= 1.2

    changed = build_momentum_features(
        candles
    )

    pd.testing.assert_frame_equal(
        original.iloc[:1000],
        changed.iloc[:1000],
        check_exact=True,
    )


def test_price_scale_invariance():
    """Normalized features should survive price scaling."""

    candles = make_candles()

    original = select_ready_momentum_features(
        build_momentum_features(candles)
    )

    candles["close"] *= 2

    scaled = select_ready_momentum_features(
        build_momentum_features(candles)
    )

    columns = list(MOMENTUM_FEATURE_COLUMNS)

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
        "unsorted",
        "naive",
    ],
)
def test_invalid_timestamps(problem):

    candles = make_candles(50)

    if problem == "gap":

        candles.loc[49, "open_time"] += (
            pd.Timedelta(minutes=1)
        )

    elif problem == "duplicate":

        candles.loc[49, "open_time"] = (
            candles.loc[48, "open_time"]
        )

    elif problem == "unsorted":

        candles = candles.iloc[::-1]

    else:

        candles["open_time"] = (
            candles["open_time"]
            .dt.tz_localize(None)
        )

    with pytest.raises(ValueError):

        build_momentum_features(candles)


@pytest.mark.parametrize(
    "price",
    [
        0.0,
        np.nan,
        np.inf,
    ],
)
def test_invalid_prices(price):

    candles = make_candles(50)

    candles.loc[0, "close"] = price

    with pytest.raises(ValueError):

        build_momentum_features(candles)


def test_insufficient_warmup():

    candles = make_candles(999)

    momentum = build_momentum_features(
        candles
    )

    with pytest.raises(
        ValueError,
        match="Insufficient history",
    ):

        select_ready_momentum_features(
            momentum
        )


@pytest.mark.parametrize(
    "kind",
    [
        "rsi",
        "macd",
        "stoch",
    ],
)
def test_invalid_periods(kind):

    prices = pd.Series([
        100.0,
        101.0,
        102.0,
    ])

    with pytest.raises(ValueError):

        if kind == "rsi":

            rsi(prices, period=0)

        elif kind == "macd":

            macd(
                prices,
                fast=26,
                slow=12,
            )

        else:

            stochastic_rsi(
                pd.Series([50.0]),
                period=0,
            )
