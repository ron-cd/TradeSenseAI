
import numpy as np
import pandas as pd

from app.features.indicators import (
    TREND_WARMUP_CANDLES,
    TREND_FEATURE_COLUMNS,
    MOMENTUM_FEATURE_COLUMNS,
    VOLATILITY_FEATURE_COLUMNS,
    VOLUME_PRICE_FEATURE_COLUMNS,
    OBV_FEATURE_COLUMNS,
    build_trend_features,
    build_momentum_features,
    build_volatility_features,
    build_volume_price_features,
    build_obv_features,
)


# ============================================================
# Feature Pipeline Configuration
# ============================================================

FEATURE_VERSION = "feature-v1"

FEATURE_WARMUP_CANDLES = TREND_WARMUP_CANDLES

REQUIRED_CANDLE_COLUMNS = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "taker_buy_base_asset_volume",
)

FEATURE_FAMILY_VERSIONS = {
    "trend": "trend-v1",
    "momentum": "momentum-v1",
    "volatility": "volatility-v1",
    "volume_price": "volume-price-v1",
    "obv": "obv-v1",
}

FEATURE_COLUMNS = (
    *TREND_FEATURE_COLUMNS,
    *MOMENTUM_FEATURE_COLUMNS,
    *VOLATILITY_FEATURE_COLUMNS,
    *VOLUME_PRICE_FEATURE_COLUMNS,
    *OBV_FEATURE_COLUMNS,
)

FEATURE_OUTPUT_COLUMNS = (
    "open_time",
    *FEATURE_COLUMNS,
)

EXPECTED_FEATURE_COUNT = 28

if (
    len(FEATURE_COLUMNS) != EXPECTED_FEATURE_COUNT
    or len(set(FEATURE_COLUMNS)) != EXPECTED_FEATURE_COUNT
    or "open_time" in FEATURE_COLUMNS
):
    raise RuntimeError(
        "Invalid unified feature configuration."
    )


# ============================================================
# Shared Timestamp Validation
# ============================================================

def _validate_timestamps(times):
    """Validate continuous, chronological UTC timestamps."""

    if (
        not isinstance(times.dtype, pd.DatetimeTZDtype)
        or str(times.dt.tz) != "UTC"
    ):
        raise ValueError(
            "Timestamps must use UTC."
        )

    if times.isna().any():

        raise ValueError(
            "Missing candle timestamps."
        )

    if not times.eq(times.dt.floor("min")).all():

        raise ValueError(
            "Timestamps must be minute-aligned."
        )

    if not times.diff().iloc[1:].eq(
        pd.Timedelta(minutes=1)
    ).all():

        raise ValueError(
            "Timestamps must be continuous "
            "and chronological."
        )


# ============================================================
# Unified Candle Input Validation
# ============================================================

def validate_feature_candles(candles):
    """Validate and copy the required feature inputs.

    The caller must supply completed one-minute candles.
    Extra source columns are deliberately excluded.
    """

    if not isinstance(candles, pd.DataFrame):

        raise TypeError(
            "Candles must be a pandas DataFrame."
        )

    if candles.empty:

        raise ValueError(
            "Candle DataFrame is empty."
        )

    if not candles.columns.is_unique:

        raise ValueError(
            "Duplicate input column names."
        )

    missing = set(
        REQUIRED_CANDLE_COLUMNS
    ) - set(candles.columns)

    if missing:

        raise ValueError(
            f"Missing candle columns: {sorted(missing)}"
        )

    clean = (
        candles[list(REQUIRED_CANDLE_COLUMNS)]
        .copy()
        .reset_index(drop=True)
    )

    _validate_timestamps(
        clean["open_time"]
    )

    numeric_columns = (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "taker_buy_base_asset_volume",
    )

    # Explicitly enforce float64 numerical inputs.
    for name in numeric_columns:

        clean[name] = pd.to_numeric(
            clean[name],
            errors="raise",
        ).astype("float64")

    values = clean[
        list(numeric_columns)
    ].to_numpy()

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite candle values."
        )

    price_columns = [
        "open",
        "high",
        "low",
        "close",
    ]

    if (clean[price_columns] <= 0).any().any():

        raise ValueError(
            "Prices must be positive."
        )

    o = clean["open"]
    h = clean["high"]
    l = clean["low"]
    c = clean["close"]

    invalid_ohlc = (
        (h < l)
        | (h < o)
        | (h < c)
        | (l > o)
        | (l > c)
    )

    if invalid_ohlc.any():

        raise ValueError(
            "Invalid OHLC relationship."
        )

    volume = clean["volume"]

    buy = clean[
        "taker_buy_base_asset_volume"
    ]

    if (
        (volume < 0).any()
        or (buy < 0).any()
    ):

        raise ValueError(
            "Volume must be non-negative."
        )

    if (buy > volume).any():

        raise ValueError(
            "Taker buy volume exceeds total volume."
        )

    return clean


# ============================================================
# Feature Family Configuration
# ============================================================

_FEATURE_BUILDERS = (
    (
        "trend",
        build_trend_features,
        TREND_FEATURE_COLUMNS,
    ),
    (
        "momentum",
        build_momentum_features,
        MOMENTUM_FEATURE_COLUMNS,
    ),
    (
        "volatility",
        build_volatility_features,
        VOLATILITY_FEATURE_COLUMNS,
    ),
    (
        "volume_price",
        build_volume_price_features,
        VOLUME_PRICE_FEATURE_COLUMNS,
    ),
    (
        "obv",
        build_obv_features,
        OBV_FEATURE_COLUMNS,
    ),
)


def _select_family_columns(
    result,
    source_times,
    family,
    columns,
):
    """Verify alignment before selecting ML columns."""

    if not isinstance(result, pd.DataFrame):

        raise TypeError(
            f"{family} did not return a DataFrame."
        )

    if not result.columns.is_unique:

        raise ValueError(
            f"Duplicate columns in {family}."
        )

    required = {
        "open_time",
        *columns,
    }

    if not required.issubset(result.columns):

        raise ValueError(
            f"Missing output columns in {family}."
        )

    if len(result) != len(source_times):

        raise ValueError(
            f"Row count mismatch in {family}."
        )

    result_times = (
        result["open_time"]
        .reset_index(drop=True)
    )

    if not result_times.equals(source_times):

        raise ValueError(
            f"Timestamp alignment failed in {family}."
        )

    return (
        result[list(columns)]
        .reset_index(drop=True)
    )


# ============================================================
# Ready Feature Validation
# ============================================================

def validate_ready_features(features):
    """Validate the final ordered feature schema."""

    if not isinstance(features, pd.DataFrame):

        raise TypeError(
            "Features must be a pandas DataFrame."
        )

    if features.empty:

        raise ValueError(
            "Ready feature DataFrame is empty."
        )

    if tuple(features.columns) != FEATURE_OUTPUT_COLUMNS:

        raise ValueError(
            "Unexpected feature schema or column order."
        )

    _validate_timestamps(
        features["open_time"]
    )

    matrix = features[
        list(FEATURE_COLUMNS)
    ]

    if not all(
        dtype == np.dtype("float64")
        for dtype in matrix.dtypes
    ):

        raise ValueError(
            "All ML features must use float64."
        )

    if not np.isfinite(
        matrix.to_numpy()
    ).all():

        raise ValueError(
            "Non-finite ready feature values."
        )

    # Validate known oscillator and ratio boundaries.
    bounded = {
        "rsi_14": (0, 100),
        "stoch_rsi_k": (0, 100),
        "stoch_rsi_d": (0, 100),
        "relative_volume_20": (0, 20),
        "taker_buy_volume_ratio": (0, 1),
        "obv_change_20_relative": (-1, 1),
    }

    tolerance = 1e-9

    for name, (lower, upper) in bounded.items():

        if not features[name].between(
            lower - tolerance,
            upper + tolerance,
        ).all():

            raise ValueError(
                f"Feature outside expected range: {name}"
            )

    nonnegative = [
        "atr_14_relative",
        "bb_20_bandwidth",
        "upper_wick_relative",
        "lower_wick_relative",
        "candle_range_relative",
    ]

    if (
        features[nonnegative] < 0
    ).any().any():

        raise ValueError(
            "Negative feature magnitude."
        )

    # Signed returns, trend distances, MACD and
    # Bollinger %B are intentionally not clipped.


# ============================================================
# Unified Feature Engine
# ============================================================

def build_features(candles):
    """Build all 28 prediction-ready ML features.

    The global warm-up is applied exactly once.

    Returns:
        DataFrame containing open_time followed
        by the 28 ordered float64 features.
    """

    clean = validate_feature_candles(
        candles
    )

    if len(clean) < FEATURE_WARMUP_CANDLES:

        raise ValueError(
            "Insufficient history for global warm-up."
        )

    source_times = clean["open_time"]

    blocks = [
        clean[["open_time"]]
    ]

    # Calculate each family from the same complete
    # chronological candle sequence.
    for family, builder, columns in _FEATURE_BUILDERS:

        result = builder(clean)

        selected = _select_family_columns(
            result=result,
            source_times=source_times,
            family=family,
            columns=columns,
        )

        blocks.append(selected)

    # Combine by row position only after verifying
    # identical timestamps for every family.
    combined = pd.concat(
        blocks,
        axis=1,
    )

    if tuple(combined.columns) != FEATURE_OUTPUT_COLUMNS:

        raise ValueError(
            "Combined feature schema mismatch."
        )

    # Apply the global warm-up once.
    excluded = FEATURE_WARMUP_CANDLES - 1

    ready = (
        combined.iloc[excluded:]
        .copy()
        .reset_index(drop=True)
    )

    expected_count = len(clean) - excluded

    if len(ready) != expected_count:

        raise ValueError(
            "Unexpected ready feature row count."
        )

    expected_times = (
        source_times.iloc[excluded:]
        .reset_index(drop=True)
    )

    if not ready["open_time"].equals(expected_times):

        raise ValueError(
            "Final feature timestamp mismatch."
        )

    validate_ready_features(ready)

    return ready


# ============================================================
# Model Input Extraction
# ============================================================

def extract_model_inputs(features):
    """Return only the ordered numerical ML inputs."""

    validate_ready_features(features)

    return features[
        list(FEATURE_COLUMNS)
    ].copy()
