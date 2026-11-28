
import numpy as np
import pandas as pd
import pytest

from app.features.indicators import (
    obv,
    build_obv_features,
    select_ready_obv_features,
    OBV_FEATURE_COLUMNS,
)


def make_candles(count=1100):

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
            + 0.5 * i
            + 100 * np.sin(i / 8)
        ),

        "volume": 10 + i % 17,
    })


def test_obv_manual():

    close = pd.Series(
        [100, 102, 101, 101, 103],
        dtype=float,
    )

    volume = pd.Series(
        [10, 20, 30, 40, 50],
        dtype=float,
    )

    result = obv(
        close,
        volume,
        period=2,
    )

    np.testing.assert_allclose(
        result["signed_volume"],
        [np.nan, 20, -30, 0, 50],
        equal_nan=True,
    )

    np.testing.assert_allclose(
        result["obv"],
        [0, 20, -10, -10, 40],
    )

    np.testing.assert_allclose(
        result["obv_change_relative"],
        [
            np.nan,
            np.nan,
            -10 / 50,
            -30 / 70,
            50 / 90,
        ],
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "step, expected",
    [
        (1, 1),
        (-1, -1),
        (0, 0),
    ],
)
def test_directional_limits(step, expected):

    close = pd.Series(
        100 + step * np.arange(30)
    )

    result = obv(
        close,
        pd.Series(np.ones(30)),
    )

    assert (
        result["obv_change_relative"]
        .iloc[:20]
        .isna()
        .all()
    )

    np.testing.assert_allclose(
        result["obv_change_relative"].iloc[20:],
        expected,
    )


def test_zero_volume_window():

    close = pd.Series(
        100 + np.arange(30)
    )

    result = obv(
        close,
        pd.Series(np.zeros(30)),
    )

    assert (
        result["obv_change_relative"]
        .iloc[:20]
        .isna()
        .all()
    )

    np.testing.assert_allclose(
        result["obv_change_relative"].iloc[20:],
        0,
    )

    np.testing.assert_allclose(
        result["obv"],
        0,
    )


def test_zero_after_activity():

    close = pd.Series(
        100 + np.arange(45)
    )

    volume = pd.Series(
        [10.0] * 10 + [0.0] * 35
    )

    result = obv(close, volume)

    assert (
        result["obv_change_relative"].iloc[28]
        == pytest.approx(1)
    )

    assert (
        result["obv_change_relative"].iloc[29]
        == 0
    )


def test_warmup_and_schema():

    candles = make_candles(1001)

    full = build_obv_features(candles)

    assert full["obv"].isna().sum() == 0

    assert full["signed_volume"].isna().sum() == 1

    assert (
        full["obv_change_20_relative"]
        .isna()
        .sum()
        == 20
    )

    ready = select_ready_obv_features(full)

    assert ready.shape == (2, 2)

    assert list(ready.columns) == [
        "open_time",
        *OBV_FEATURE_COLUMNS,
    ]

    assert ready["open_time"].iloc[0] == (
        candles["open_time"].iloc[999]
    )


def test_future_invariance():

    candles = make_candles()

    original = build_obv_features(candles)

    prefix = build_obv_features(
        candles.iloc[:1000]
    )

    pd.testing.assert_frame_equal(
        original.iloc[:1000],
        prefix,
        check_exact=True,
    )

    candles.loc[
        1000:,
        ["close", "volume"],
    ] *= 2

    changed = build_obv_features(candles)

    pd.testing.assert_frame_equal(
        original.iloc[:1000],
        changed.iloc[:1000],
        check_exact=True,
    )


def test_scaling_invariance():

    candles = make_candles()

    original = select_ready_obv_features(
        build_obv_features(candles)
    )

    candles["close"] *= 2

    candles["volume"] *= 7

    scaled = select_ready_obv_features(
        build_obv_features(candles)
    )

    np.testing.assert_allclose(
        original["obv_change_20_relative"],
        scaled["obv_change_20_relative"],
        atol=1e-12,
        rtol=1e-10,
    )


def test_history_start_invariance():

    candles = make_candles()

    full = build_obv_features(candles)

    tail = build_obv_features(
        candles.iloc[-21:]
    )

    assert (
        tail["obv_change_20_relative"].iloc[-1]
        == pytest.approx(
            full["obv_change_20_relative"].iloc[-1],
            abs=1e-12,
        )
    )


def test_cumulative_identity():

    result = build_obv_features(
        make_candles()
    )

    volume = (
        make_candles()["volume"]
        .rolling(20)
        .sum()
    )

    expected = (
        result["obv"].diff(20) / volume
    )

    np.testing.assert_allclose(
        result["obv_change_20_relative"],
        expected,
        equal_nan=True,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "problem",
    [
        "gap",
        "duplicate",
        "naive",
        "bad_price",
        "negative_volume",
        "nan_volume",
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

    elif problem == "bad_price":

        candles.loc[0, "close"] = 0

    elif problem == "negative_volume":

        candles.loc[0, "volume"] = -1

    else:

        candles.loc[0, "volume"] = np.nan

    with pytest.raises(ValueError):

        build_obv_features(candles)


def test_insufficient_warmup():

    with pytest.raises(
        ValueError,
        match="Insufficient history",
    ):

        select_ready_obv_features(
            build_obv_features(
                make_candles(999)
            )
        )


def test_invalid_period():

    with pytest.raises(ValueError):

        obv(
            pd.Series([100.0]),
            pd.Series([1.0]),
            period=0,
        )


def test_mismatched_indices():

    with pytest.raises(ValueError):

        obv(
            pd.Series([100.0], index=[0]),
            pd.Series([1.0], index=[1]),
        )
