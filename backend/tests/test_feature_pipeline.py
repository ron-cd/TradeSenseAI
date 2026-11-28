
import numpy as np
import pandas as pd
import pytest

from app.features import feature_pipeline as pipeline

from app.features.feature_pipeline import (
    FEATURE_VERSION,
    FEATURE_COLUMNS,
    FEATURE_OUTPUT_COLUMNS,
    FEATURE_WARMUP_CANDLES,
    build_features,
    extract_model_inputs,
    validate_ready_features,
)

from app.features.indicators import (
    build_trend_features,
    select_ready_trend_features,
    build_momentum_features,
    select_ready_momentum_features,
    build_volatility_features,
    select_ready_volatility_features,
    build_volume_price_features,
    select_ready_volume_price_features,
    build_obv_features,
    select_ready_obv_features,
)


# ============================================================
# Synthetic Candle Data
# ============================================================

def make_candles(count=1100):

    i = np.arange(count, dtype=float)

    close = (
        95000
        + 0.5 * i
        + 100 * np.sin(i / 8)
    )

    open_price = (
        close + 15 * np.cos(i / 5)
    )

    high = (
        np.maximum(open_price, close)
        + 20
    )

    low = (
        np.minimum(open_price, close)
        - 15
    )

    volume = 10 + i % 17

    buy_volume = volume * (
        0.5 + 0.2 * np.sin(i / 7)
    )

    return pd.DataFrame({
        "open_time": pd.date_range(
            "2025-01-31 23:00",
            periods=count,
            freq="min",
            tz="UTC",
        ),
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "taker_buy_base_asset_volume": buy_volume,
    })


# ============================================================
# Schema and Warm-up
# ============================================================

def test_feature_schema():

    expected_columns = (
        "sma_20_distance",
        "sma_50_distance",
        "sma_200_distance",
        "ema_7_distance",
        "ema_25_distance",
        "ema_50_distance",
        "ema_99_distance",
        "ema_200_distance",
        "rsi_14",
        "macd_line_relative",
        "macd_signal_relative",
        "macd_histogram_relative",
        "stoch_rsi_k",
        "stoch_rsi_d",
        "atr_14_relative",
        "bb_20_bandwidth",
        "bb_20_percent_b",
        "relative_volume_20",
        "taker_buy_volume_ratio",
        "candle_body_relative",
        "upper_wick_relative",
        "lower_wick_relative",
        "candle_range_relative",
        "return_1",
        "return_5",
        "return_15",
        "return_60",
        "obv_change_20_relative",
    )

    candles = make_candles()

    features = build_features(candles)

    assert FEATURE_VERSION == "feature-v1"

    assert FEATURE_COLUMNS == expected_columns

    assert FEATURE_WARMUP_CANDLES == 1000

    assert features.shape == (101, 29)

    assert tuple(features.columns) == (
        "open_time",
        *expected_columns,
    )

    assert features["open_time"].iloc[0] == (
        candles["open_time"].iloc[999]
    )

    assert features["open_time"].iloc[-1] == (
        candles["open_time"].iloc[-1]
    )

    assert np.isfinite(
        features[list(FEATURE_COLUMNS)].to_numpy()
    ).all()

    assert all(
        dtype == np.dtype("float64")
        for dtype in features.iloc[:, 1:].dtypes
    )


def test_exact_minimum_history():

    candles = make_candles(1000)

    features = build_features(candles)

    assert features.shape == (1, 29)

    assert features["open_time"].iloc[0] == (
        candles["open_time"].iloc[-1]
    )


# ============================================================
# Individual Family Compatibility
# ============================================================

@pytest.mark.parametrize(
    "builder, selector",
    [
        (
            build_trend_features,
            select_ready_trend_features,
        ),
        (
            build_momentum_features,
            select_ready_momentum_features,
        ),
        (
            build_volatility_features,
            select_ready_volatility_features,
        ),
        (
            build_volume_price_features,
            select_ready_volume_price_features,
        ),
        (
            build_obv_features,
            select_ready_obv_features,
        ),
    ],
    ids=[
        "trend",
        "momentum",
        "volatility",
        "volume_price",
        "obv",
    ],
)
def test_matches_individual_family(
    builder,
    selector,
):

    candles = make_candles()

    unified = build_features(candles)

    individual = selector(
        builder(candles)
    )

    pd.testing.assert_frame_equal(
        unified[list(individual.columns)],
        individual,
        check_exact=True,
    )


# ============================================================
# Input Integrity and Determinism
# ============================================================

def test_input_not_modified_and_index_reset():

    candles = make_candles()

    candles.index = (
        candles.index + 500
    )

    original = candles.copy(deep=True)

    features = build_features(candles)

    pd.testing.assert_frame_equal(
        candles,
        original,
        check_exact=True,
    )

    assert features.index.equals(
        pd.RangeIndex(len(features))
    )


def test_extra_columns_excluded():

    candles = make_candles()

    expected = build_features(candles)

    # Deliberately add unrelated and forbidden columns.
    candles["future_close"] = (
        candles["close"].shift(-15)
    )

    candles["future_return"] = 999.0

    candles["label_id"] = 2

    candles["obv"] = 123456.0

    actual = build_features(candles)

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_exact=True,
    )


def test_deterministic_execution():

    candles = make_candles()

    first = build_features(candles)

    second = build_features(candles)

    pd.testing.assert_frame_equal(
        first,
        second,
        check_exact=True,
    )


# ============================================================
# Future-Invariance Verification
# ============================================================

def test_prefix_invariance():

    candles = make_candles()

    full = build_features(candles)

    prefix = build_features(
        candles.iloc[:1050]
    )

    pd.testing.assert_frame_equal(
        full.iloc[:len(prefix)],
        prefix,
        check_exact=True,
    )


def test_future_modification_invariance():

    candles = make_candles()

    original = build_features(candles)

    changed = candles.copy(deep=True)

    # Modify only candles from source row 1050 onward.
    changed.loc[
        1050:,
        ["open", "high", "low", "close"],
    ] *= 1.2

    changed.loc[
        1050:,
        ["volume", "taker_buy_base_asset_volume"],
    ] *= 3

    recalculated = build_features(changed)

    unaffected_rows = (
        1050 - (FEATURE_WARMUP_CANDLES - 1)
    )

    pd.testing.assert_frame_equal(
        original.iloc[:unaffected_rows],
        recalculated.iloc[:unaffected_rows],
        check_exact=True,
    )

    # Ensure the future modification actually affected
    # subsequent feature observations.
    assert not original.iloc[
        unaffected_rows:
    ].equals(
        recalculated.iloc[unaffected_rows:]
    )


# ============================================================
# Cross-Family Mathematical Identities
# ============================================================

def test_feature_identities():

    features = build_features(
        make_candles()
    )

    # MACD histogram identity.
    expected_histogram = (
        features["macd_line_relative"]
        - features["macd_signal_relative"]
    )

    np.testing.assert_allclose(
        features["macd_histogram_relative"],
        expected_histogram,
        atol=1e-12,
        rtol=1e-9,
    )

    # Bollinger Band and SMA distance identity.
    expected_distance = (
        features["bb_20_bandwidth"]
        * (
            features["bb_20_percent_b"]
            - 0.5
        )
    )

    np.testing.assert_allclose(
        features["sma_20_distance"],
        expected_distance,
        atol=1e-12,
        rtol=1e-9,
    )

    # Candle range decomposition.
    expected_range = (
        features["candle_body_relative"].abs()
        + features["upper_wick_relative"]
        + features["lower_wick_relative"]
    )

    np.testing.assert_allclose(
        features["candle_range_relative"],
        expected_range,
        atol=1e-12,
        rtol=1e-9,
    )


def test_model_input_extraction():

    features = build_features(
        make_candles()
    )

    X = extract_model_inputs(features)

    assert X.shape == (101, 28)

    assert tuple(X.columns) == FEATURE_COLUMNS

    assert "open_time" not in X.columns

    assert "obv" not in X.columns

    assert "label_id" not in X.columns

    # Returned matrix must be independent of
    # the original DataFrame.
    original = features.copy(deep=True)

    X.iloc[0, 0] = 999.0

    pd.testing.assert_frame_equal(
        features,
        original,
        check_exact=True,
    )


# ============================================================
# Invalid Input Handling
# ============================================================

def test_insufficient_history():

    with pytest.raises(
        ValueError,
        match="Insufficient history",
    ):

        build_features(
            make_candles(999)
        )


@pytest.mark.parametrize(
    "problem",
    [
        "missing_column",
        "duplicate_column",
        "timestamp_gap",
        "duplicate_timestamp",
        "naive_timestamp",
        "off_minute_timestamp",
        "missing_timestamp",
        "nonfinite_price",
        "zero_price",
        "invalid_ohlc",
        "negative_volume",
        "excess_buy_volume",
        "nonfinite_volume",
    ],
)
def test_invalid_input(problem):

    candles = make_candles()

    if problem == "missing_column":

        candles = candles.drop(
            columns="high"
        )

    elif problem == "duplicate_column":

        candles = pd.concat(
            [candles, candles[["close"]]],
            axis=1,
        )

    elif problem == "timestamp_gap":

        candles.loc[1099, "open_time"] += (
            pd.Timedelta(minutes=1)
        )

    elif problem == "duplicate_timestamp":

        candles.loc[1099, "open_time"] = (
            candles.loc[1098, "open_time"]
        )

    elif problem == "naive_timestamp":

        candles["open_time"] = (
            candles["open_time"]
            .dt.tz_localize(None)
        )

    elif problem == "off_minute_timestamp":

        candles["open_time"] += (
            pd.Timedelta(seconds=1)
        )

    elif problem == "missing_timestamp":

        candles.loc[0, "open_time"] = pd.NaT

    elif problem == "nonfinite_price":

        candles.loc[0, "close"] = np.inf

    elif problem == "zero_price":

        candles.loc[0, "close"] = 0

    elif problem == "invalid_ohlc":

        candles.loc[0, "high"] = (
            candles.loc[0, "low"] - 1
        )

    elif problem == "negative_volume":

        candles.loc[0, "volume"] = -1

    elif problem == "excess_buy_volume":

        candles.loc[
            0,
            "taker_buy_base_asset_volume",
        ] = (
            candles.loc[0, "volume"] + 1
        )

    else:

        candles.loc[0, "volume"] = np.nan

    with pytest.raises(ValueError):

        build_features(candles)


# ============================================================
# Invalid Output Handling
# ============================================================

@pytest.mark.parametrize(
    "problem",
    [
        "column_order",
        "wrong_dtype",
        "nonfinite_feature",
        "out_of_range",
    ],
)
def test_invalid_ready_features(problem):

    features = build_features(
        make_candles()
    )

    if problem == "column_order":

        columns = list(
            FEATURE_OUTPUT_COLUMNS
        )

        columns[1], columns[2] = (
            columns[2],
            columns[1],
        )

        features = features[columns]

    elif problem == "wrong_dtype":

        features["rsi_14"] = (
            features["rsi_14"]
            .astype("float32")
        )

    elif problem == "nonfinite_feature":

        features.loc[0, "return_1"] = np.inf

    else:

        features.loc[
            0,
            "taker_buy_volume_ratio",
        ] = 1.5

    with pytest.raises(ValueError):

        validate_ready_features(features)


def test_family_timestamp_mismatch(monkeypatch):

    def broken_builder(candles):

        result = build_trend_features(
            candles
        )

        # Simulate a broken indicator that attaches
        # a later timestamp to its output.
        result["open_time"] += (
            pd.Timedelta(minutes=1)
        )

        return result

    broken_builders = (
        (
            "trend",
            broken_builder,
            pipeline.TREND_FEATURE_COLUMNS,
        ),
        *pipeline._FEATURE_BUILDERS[1:],
    )

    monkeypatch.setattr(
        pipeline,
        "_FEATURE_BUILDERS",
        broken_builders,
    )

    with pytest.raises(
        ValueError,
        match="Timestamp alignment failed",
    ):

        build_features(
            make_candles()
        )
