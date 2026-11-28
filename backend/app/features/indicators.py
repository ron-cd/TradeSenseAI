
import numpy as np
import pandas as pd


TREND_VERSION = "trend-v1"

SMA_PERIODS = (20, 50, 200)
EMA_PERIODS = (7, 25, 50, 99, 200)

TREND_WARMUP_CANDLES = 1000

TREND_INDICATOR_COLUMNS = tuple(
    [f"sma_{n}" for n in SMA_PERIODS]
    + [f"ema_{n}" for n in EMA_PERIODS]
)

TREND_FEATURE_COLUMNS = tuple(
    f"{name}_distance"
    for name in TREND_INDICATOR_COLUMNS
)


def _positive_prices(prices):
    """Convert prices to finite, positive float64 values."""

    values = pd.to_numeric(
        prices,
        errors="raise",
    ).astype("float64")

    if (
        not np.isfinite(values.to_numpy()).all()
        or (values <= 0).any()
    ):
        raise ValueError(
            "Closing prices must be finite and positive."
        )

    return values


def sma(prices, period):
    """Calculate a causal simple moving average."""

    if (
        not isinstance(period, int)
        or isinstance(period, bool)
        or period < 1
    ):
        raise ValueError(
            "Period must be a positive integer."
        )

    prices = _positive_prices(prices)

    return prices.rolling(
        window=period,
        min_periods=period,
    ).mean()


def ema(prices, period):
    """Calculate a recursive exponential moving average."""

    if (
        not isinstance(period, int)
        or isinstance(period, bool)
        or period < 1
    ):
        raise ValueError(
            "Period must be a positive integer."
        )

    prices = _positive_prices(prices)

    return prices.ewm(
        span=period,
        adjust=False,
        min_periods=period,
    ).mean()


def build_trend_features(candles):
    """Calculate raw moving averages and relative distances.

    Input must contain completed, continuous,
    chronological one-minute candles.

    Only open_time and close are used.
    """

    required = {"open_time", "close"}

    if (
        not required.issubset(candles.columns)
        or candles.empty
    ):
        raise ValueError(
            "Nonempty open_time and close columns "
            "are required."
        )

    times = candles["open_time"].reset_index(
        drop=True
    )

    # Validate UTC timestamps.
    if (
        not isinstance(
            times.dtype,
            pd.DatetimeTZDtype,
        )
        or str(times.dt.tz) != "UTC"
    ):
        raise ValueError(
            "Timestamps must use UTC."
        )

    if (
        times.isna().any()
        or not times.eq(
            times.dt.floor("min")
        ).all()
    ):
        raise ValueError(
            "Timestamps must be valid and minute-aligned."
        )

    # Reject missing, duplicated or unordered candles.
    intervals = times.diff().iloc[1:]

    if not intervals.eq(
        pd.Timedelta(minutes=1)
    ).all():
        raise ValueError(
            "Candles must be continuous and chronological."
        )

    close = _positive_prices(
        candles["close"].reset_index(drop=True)
    )

    result = pd.DataFrame({
        "open_time": times,
    })

    # Calculate simple moving averages.
    for period in SMA_PERIODS:

        result[f"sma_{period}"] = sma(
            close,
            period,
        )

    # Calculate exponential moving averages.
    for period in EMA_PERIODS:

        result[f"ema_{period}"] = ema(
            close,
            period,
        )

    # Calculate normalized candidate ML features.
    for name in TREND_INDICATOR_COLUMNS:

        result[f"{name}_distance"] = (
            close / result[name] - 1.0
        )

    return result


def select_ready_trend_features(trend):
    """Select candidate ML inputs after trend warm-up."""

    if len(trend) < TREND_WARMUP_CANDLES:

        raise ValueError(
            "Insufficient history for trend warm-up."
        )

    columns = [
        "open_time",
        *TREND_FEATURE_COLUMNS,
    ]

    ready = (
        trend.iloc[TREND_WARMUP_CANDLES - 1:]
        [columns]
        .copy()
        .reset_index(drop=True)
    )

    values = ready[
        list(TREND_FEATURE_COLUMNS)
    ].to_numpy()

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite trend features after warm-up."
        )

    return ready


# ============================================================
# Momentum Indicators
# ============================================================

MOMENTUM_VERSION = "momentum-v1"

RSI_PERIOD = 14
MACD_PERIODS = (12, 26, 9)

# Stochastic lookback, K smoothing, D smoothing.
# RSI itself uses RSI_PERIOD.
STOCH_RSI_PERIODS = (14, 3, 3)

MOMENTUM_WARMUP_CANDLES = TREND_WARMUP_CANDLES

MOMENTUM_FEATURE_COLUMNS = (
    "rsi_14",
    "macd_line_relative",
    "macd_signal_relative",
    "macd_histogram_relative",
    "stoch_rsi_k",
    "stoch_rsi_d",
)


def _check_period(period):
    """Validate an indicator period."""

    if (
        not isinstance(period, int)
        or isinstance(period, bool)
        or period < 1
    ):
        raise ValueError(
            "Period must be a positive integer."
        )


def _wilder_average(values, period):
    """Calculate Wilder's smoothed average.

    Initialize using the arithmetic mean of
    the first complete window.
    """

    _check_period(period)

    result = pd.Series(
        np.nan,
        index=values.index,
        dtype="float64",
    )

    if len(values) < period:
        return result

    seeded = values.iloc[period - 1:].copy()

    seeded.iloc[0] = (
        values.iloc[:period].mean()
    )

    result.iloc[period - 1:] = (
        seeded.ewm(
            alpha=1 / period,
            adjust=False,
        ).mean().to_numpy()
    )

    return result


def rsi(prices, period=RSI_PERIOD):
    """Calculate RSI using Wilder's smoothing."""

    _check_period(period)

    close = _positive_prices(prices)

    # The first price has no previous price.
    changes = close.diff().iloc[1:]

    gains = changes.clip(lower=0)

    losses = (-changes).clip(lower=0)

    avg_gain = _wilder_average(
        gains,
        period,
    )

    avg_loss = _wilder_average(
        losses,
        period,
    )

    total = avg_gain + avg_loss

    # Avoid division by zero.
    calculated = 100 * (
        avg_gain / total.where(total > 0)
    )

    # Explicit flat-market convention.
    calculated = calculated.mask(
        total.eq(0),
        50.0,
    )

    result = pd.Series(
        np.nan,
        index=close.index,
        dtype="float64",
    )

    result.iloc[1:] = calculated.to_numpy()

    return result


def macd(
    prices,
    fast=12,
    slow=26,
    signal=9,
):
    """Calculate MACD line, signal and histogram."""

    for period in (fast, slow, signal):
        _check_period(period)

    if fast >= slow:
        raise ValueError(
            "MACD fast period must be smaller "
            "than slow period."
        )

    close = _positive_prices(prices)

    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)

    line = fast_ema - slow_ema

    # MACD can be positive, negative or zero.
    # Do not apply the positive-price EMA validator.
    signal_line = line.ewm(
        span=signal,
        adjust=False,
        min_periods=signal,
    ).mean()

    histogram = line - signal_line

    return pd.DataFrame({
        "macd_line": line,
        "macd_signal": signal_line,
        "macd_histogram": histogram,
    })


def stochastic_rsi(
    rsi_values,
    period=14,
    k_period=3,
    d_period=3,
):
    """Calculate Stochastic RSI, K and D on a 0-100 scale."""

    for n in (period, k_period, d_period):
        _check_period(n)

    values = pd.to_numeric(
        rsi_values,
        errors="raise",
    ).astype("float64")

    # Leading NaN values are allowed during RSI warm-up.
    # Missing or invalid values after warm-up are not.
    valid = values.notna().to_numpy()

    if valid.any():

        first = np.flatnonzero(valid)[0]

        suffix = values.iloc[first:].to_numpy()

        if (
            not np.isfinite(suffix).all()
            or (suffix < 0).any()
            or (suffix > 100).any()
        ):
            raise ValueError(
                "RSI must be finite and between "
                "0 and 100 after warm-up."
            )

    lowest_rsi = values.rolling(
        window=period,
        min_periods=period,
    ).min()

    highest_rsi = values.rolling(
        window=period,
        min_periods=period,
    ).max()

    width = highest_rsi - lowest_rsi

    raw = 100 * (
        (values - lowest_rsi)
        / width.where(width > 0)
    )

    # An unchanged RSI range has no defined position.
    # Use our explicit neutral fallback.
    raw = raw.mask(
        width.eq(0),
        50.0,
    )

    k = raw.rolling(
        window=k_period,
        min_periods=k_period,
    ).mean()

    d = k.rolling(
        window=d_period,
        min_periods=d_period,
    ).mean()

    return pd.DataFrame({
        "stoch_rsi_raw": raw,
        "stoch_rsi_k": k,
        "stoch_rsi_d": d,
    })


def build_momentum_features(candles):
    """Build causal momentum indicators and ML features.

    Input must contain completed, continuous,
    chronological one-minute candles.
    """

    required = {"open_time", "close"}

    if (
        candles.empty
        or not required.issubset(candles.columns)
    ):
        raise ValueError(
            "Nonempty open_time and close columns "
            "are required."
        )

    times = candles["open_time"].reset_index(
        drop=True
    )

    if (
        not isinstance(
            times.dtype,
            pd.DatetimeTZDtype,
        )
        or str(times.dt.tz) != "UTC"
    ):
        raise ValueError(
            "Timestamps must use UTC."
        )

    if (
        times.isna().any()
        or not times.eq(
            times.dt.floor("min")
        ).all()
    ):
        raise ValueError(
            "Timestamps must be valid and minute-aligned."
        )

    if not times.diff().iloc[1:].eq(
        pd.Timedelta(minutes=1)
    ).all():
        raise ValueError(
            "Candles must be continuous and chronological."
        )

    close = _positive_prices(
        candles["close"].reset_index(drop=True)
    )

    result = pd.DataFrame({
        "open_time": times,
        "rsi_14": rsi(close),
    })

    macd_values = macd(
        close,
        *MACD_PERIODS,
    )

    stoch_values = stochastic_rsi(
        result["rsi_14"],
        *STOCH_RSI_PERIODS,
    )

    result = pd.concat(
        [
            result,
            macd_values,
            stoch_values,
        ],
        axis=1,
    )

    # Normalize MACD components by current close.
    for name in macd_values.columns:

        result[f"{name}_relative"] = (
            result[name] / close
        )

    return result


def select_ready_momentum_features(momentum):
    """Select candidate ML inputs after global warm-up."""

    if len(momentum) < MOMENTUM_WARMUP_CANDLES:
        raise ValueError(
            "Insufficient history for momentum warm-up."
        )

    columns = [
        "open_time",
        *MOMENTUM_FEATURE_COLUMNS,
    ]

    ready = (
        momentum.iloc[MOMENTUM_WARMUP_CANDLES - 1:]
        [columns]
        .copy()
        .reset_index(drop=True)
    )

    values = ready[
        list(MOMENTUM_FEATURE_COLUMNS)
    ].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite momentum features after warm-up."
        )

    for name in (
        "rsi_14",
        "stoch_rsi_k",
        "stoch_rsi_d",
    ):

        if not ready[name].between(
            -1e-10,
            100 + 1e-10,
        ).all():
            raise ValueError(
                f"Oscillator out of range: {name}"
            )

    return ready


# ============================================================
# Volatility Indicators
# ============================================================

VOLATILITY_VERSION = "volatility-v1"

ATR_PERIOD = 14

BB_PERIOD = 20
BB_MULTIPLIER = 2.0

VOLATILITY_WARMUP_CANDLES = TREND_WARMUP_CANDLES

VOLATILITY_FEATURE_COLUMNS = (
    "atr_14_relative",
    "bb_20_bandwidth",
    "bb_20_percent_b",
)


def true_range(high, low, close):
    """Calculate causal True Range."""

    if (
        not high.index.equals(low.index)
        or not high.index.equals(close.index)
    ):
        raise ValueError(
            "Price indices must match."
        )

    high, low, close = (
        _positive_prices(series)
        for series in (high, low, close)
    )

    # Validate price relationships.
    invalid = (
        (high < low)
        | (close < low)
        | (close > high)
    )

    if invalid.any():
        raise ValueError(
            "Invalid high, low or close relationship."
        )

    previous_close = close.shift(1)

    ranges = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    )

    # The first candle uses high minus low,
    # because its previous close is unavailable.
    return ranges.max(axis=1)


def atr(
    high,
    low,
    close,
    period=ATR_PERIOD,
):
    """Calculate ATR using Wilder's smoothing."""

    _check_period(period)

    ranges = true_range(
        high,
        low,
        close,
    )

    return _wilder_average(
        ranges,
        period,
    )


def bollinger_bands(
    prices,
    period=BB_PERIOD,
    multiplier=BB_MULTIPLIER,
):
    """Calculate Bollinger Bands and relative features."""

    _check_period(period)

    if (
        not np.isfinite(multiplier)
        or multiplier <= 0
    ):
        raise ValueError(
            "Multiplier must be finite and positive."
        )

    close = _positive_prices(prices)

    window = close.rolling(
        window=period,
        min_periods=period,
    )

    middle = window.mean()

    # Identify genuinely flat windows.
    flat = window.max().eq(
        window.min()
    )

    # Population standard deviation.
    # Force exactly zero for genuinely flat windows.
    std = window.std(
        ddof=0
    ).mask(flat, 0.0)

    half_width = multiplier * std

    upper = middle + half_width
    lower = middle - half_width

    width = 2 * half_width

    # Normalized band width.
    bandwidth = width / middle

    # Equivalent to (close - lower) / (upper - lower).
    # This form avoids subtracting nearly equal bands.
    percent_b = (
        0.5
        + (close - middle)
        / width.where(width > 0)
    )

    # Neutral fallback for a genuinely flat window.
    percent_b = percent_b.mask(
        flat,
        0.5,
    )

    return pd.DataFrame({
        "bb_middle": middle,
        "bb_std": std,
        "bb_upper": upper,
        "bb_lower": lower,
        "bb_20_bandwidth": bandwidth,
        "bb_20_percent_b": percent_b,
    })


def build_volatility_features(candles):
    """Build causal volatility indicators and features.

    Input must contain completed, continuous,
    chronological one-minute candles.
    """

    required = {
        "open_time",
        "high",
        "low",
        "close",
    }

    if (
        candles.empty
        or not required.issubset(candles.columns)
    ):
        raise ValueError(
            "Nonempty open_time, high, low and "
            "close columns are required."
        )

    times = candles["open_time"].reset_index(
        drop=True
    )

    # Validate UTC timestamps.
    if (
        not isinstance(
            times.dtype,
            pd.DatetimeTZDtype,
        )
        or str(times.dt.tz) != "UTC"
    ):
        raise ValueError(
            "Timestamps must use UTC."
        )

    if (
        times.isna().any()
        or not times.eq(
            times.dt.floor("min")
        ).all()
    ):
        raise ValueError(
            "Timestamps must be valid and minute-aligned."
        )

    if not times.diff().iloc[1:].eq(
        pd.Timedelta(minutes=1)
    ).all():
        raise ValueError(
            "Candles must be continuous and chronological."
        )

    high, low, close = (
        _positive_prices(
            candles[name].reset_index(drop=True)
        )
        for name in ("high", "low", "close")
    )

    # Calculate True Range and Wilder ATR.
    ranges = true_range(
        high,
        low,
        close,
    )

    atr_values = _wilder_average(
        ranges,
        ATR_PERIOD,
    )

    result = pd.DataFrame({
        "open_time": times,
        "true_range": ranges,
        "atr_14": atr_values,
        "atr_14_relative": atr_values / close,
    })

    # Calculate Bollinger Bands.
    bands = bollinger_bands(close)

    return pd.concat(
        [result, bands],
        axis=1,
    )


def select_ready_volatility_features(volatility):
    """Select candidate ML inputs after global warm-up."""

    if len(volatility) < VOLATILITY_WARMUP_CANDLES:
        raise ValueError(
            "Insufficient history for volatility warm-up."
        )

    columns = [
        "open_time",
        *VOLATILITY_FEATURE_COLUMNS,
    ]

    ready = (
        volatility.iloc[VOLATILITY_WARMUP_CANDLES - 1:]
        [columns]
        .copy()
        .reset_index(drop=True)
    )

    values = ready[
        list(VOLATILITY_FEATURE_COLUMNS)
    ].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite volatility features after warm-up."
        )

    magnitude_columns = [
        "atr_14_relative",
        "bb_20_bandwidth",
    ]

    if (
        ready[magnitude_columns] < 0
    ).any().any():
        raise ValueError(
            "Negative volatility magnitude."
        )

    # Do not restrict Bollinger %B to 0-1.
    # Valid observations can exceed either boundary.

    return ready


# ============================================================
# Volume and Price-Action Features
# ============================================================

VOLUME_PRICE_VERSION = "volume-price-v1"

VOLUME_PERIOD = 20
RETURN_PERIODS = (1, 5, 15, 60)

VOLUME_PRICE_WARMUP_CANDLES = TREND_WARMUP_CANDLES

VOLUME_PRICE_FEATURE_COLUMNS = (
    "relative_volume_20",
    "taker_buy_volume_ratio",
    "candle_body_relative",
    "upper_wick_relative",
    "lower_wick_relative",
    "candle_range_relative",
    *(f"return_{n}" for n in RETURN_PERIODS),
)


def _nonnegative_volume(values):
    """Validate finite, non-negative trading volume."""

    values = pd.to_numeric(
        values,
        errors="raise",
    ).astype("float64")

    if (
        not np.isfinite(values.to_numpy()).all()
        or (values < 0).any()
    ):
        raise ValueError(
            "Volume must be finite and non-negative."
        )

    return values


def build_volume_price_features(candles):
    """Build causal volume and price-action features.

    Input must contain completed, continuous,
    chronological one-minute candles.
    """

    required = {
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "taker_buy_base_asset_volume",
    }

    if (
        candles.empty
        or not required.issubset(candles.columns)
    ):
        raise ValueError(
            "Required candle columns are missing or empty."
        )

    times = candles["open_time"].reset_index(
        drop=True
    )

    # Validate timestamp type and timezone.
    if (
        not isinstance(times.dtype, pd.DatetimeTZDtype)
        or str(times.dt.tz) != "UTC"
    ):
        raise ValueError(
            "Timestamps must use UTC."
        )

    if (
        times.isna().any()
        or not times.eq(times.dt.floor("min")).all()
    ):
        raise ValueError(
            "Timestamps must be valid and minute-aligned."
        )

    if not times.diff().iloc[1:].eq(
        pd.Timedelta(minutes=1)
    ).all():
        raise ValueError(
            "Candles must be continuous and chronological."
        )

    # Validate and extract OHLC prices.
    o, h, l, c = (
        _positive_prices(
            candles[name].reset_index(drop=True)
        )
        for name in ("open", "high", "low", "close")
    )

    top = pd.concat(
        [o, c],
        axis=1,
    ).max(axis=1)

    bottom = pd.concat(
        [o, c],
        axis=1,
    ).min(axis=1)

    if (
        (h < top)
        | (l > bottom)
        | (h < l)
    ).any():
        raise ValueError(
            "Invalid OHLC relationship."
        )

    # Validate total and taker buy base volume.
    volume = _nonnegative_volume(
        candles["volume"].reset_index(drop=True)
    )

    buy = _nonnegative_volume(
        candles["taker_buy_base_asset_volume"]
        .reset_index(drop=True)
    )

    if (buy > volume).any():
        raise ValueError(
            "Taker buy volume exceeds total volume."
        )

    # --------------------------------------------------------
    # Relative volume
    # --------------------------------------------------------

    window = volume.rolling(
        VOLUME_PERIOD,
        min_periods=VOLUME_PERIOD,
    )

    average = window.mean()

    flat_zero = window.max().eq(0)

    relative = (
        volume / average.where(average > 0)
    )

    # Neutral fallback only for complete zero-volume windows.
    relative = relative.mask(
        flat_zero,
        1.0,
    )

    # --------------------------------------------------------
    # Taker buy volume ratio
    # --------------------------------------------------------

    buy_ratio = (
        buy / volume.where(volume > 0)
    ).mask(
        volume.eq(0),
        0.5,
    )

    # --------------------------------------------------------
    # Candlestick anatomy
    # --------------------------------------------------------

    result = pd.DataFrame({
        "open_time": times,

        "relative_volume_20": relative,

        "taker_buy_volume_ratio": buy_ratio,

        "candle_body_relative": (
            (c - o) / o
        ),

        "upper_wick_relative": (
            (h - top) / o
        ),

        "lower_wick_relative": (
            (bottom - l) / o
        ),

        "candle_range_relative": (
            (h - l) / o
        ),
    })

    # --------------------------------------------------------
    # Historical returns (backward-looking only)
    # --------------------------------------------------------

    for n in RETURN_PERIODS:

        result[f"return_{n}"] = (
            c / c.shift(n) - 1.0
        )

    return result


def select_ready_volume_price_features(features):
    """Select candidate ML features after global warm-up."""

    if len(features) < VOLUME_PRICE_WARMUP_CANDLES:

        raise ValueError(
            "Insufficient history for volume-price warm-up."
        )

    ready = (
        features.iloc[VOLUME_PRICE_WARMUP_CANDLES - 1:]
        [["open_time", *VOLUME_PRICE_FEATURE_COLUMNS]]
        .copy()
        .reset_index(drop=True)
    )

    values = ready[
        list(VOLUME_PRICE_FEATURE_COLUMNS)
    ].to_numpy()

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite volume-price features after warm-up."
        )

    if (
        not ready["relative_volume_20"].between(
            0,
            VOLUME_PERIOD + 1e-9,
        ).all()
        or not ready["taker_buy_volume_ratio"].between(
            0,
            1,
        ).all()
    ):
        raise ValueError(
            "Invalid volume feature range."
        )

    magnitude_columns = [
        "upper_wick_relative",
        "lower_wick_relative",
        "candle_range_relative",
    ]

    if (
        ready[magnitude_columns] < 0
    ).any().any():

        raise ValueError(
            "Negative candle magnitude."
        )

    return ready


# ============================================================
# On-Balance Volume
# ============================================================

OBV_VERSION = "obv-v1"

OBV_PERIOD = 20

OBV_WARMUP_CANDLES = TREND_WARMUP_CANDLES

OBV_FEATURE_COLUMNS = (
    "obv_change_20_relative",
)


def obv(prices, volume, period=OBV_PERIOD):
    """Return raw OBV, signed volume and normalized change."""

    _check_period(period)

    if (
        len(prices) == 0
        or not prices.index.equals(volume.index)
    ):
        raise ValueError(
            "Nonempty prices and matching "
            "volume indices are required."
        )

    close = _positive_prices(prices)

    volume = _nonnegative_volume(volume)

    # Determine close-to-close direction.
    # The first candle has no previous close.
    signed = np.sign(close.diff()) * volume

    # Raw OBV begins at zero.
    cumulative = signed.fillna(0.0).cumsum()

    # Calculate rolling signed volume directly.
    numerator = signed.rolling(
        period,
        min_periods=period,
    ).sum()

    window = volume.rolling(
        period,
        min_periods=period,
    )

    denominator = window.sum()

    normalized = (
        numerator
        / denominator.where(denominator > 0)
    )

    # Apply the neutral fallback only to complete
    # zero-volume windows with sufficient price history.
    zero_window = (
        window.max().eq(0)
        & numerator.notna()
    )

    normalized = normalized.mask(
        zero_window,
        0.0,
    )

    return pd.DataFrame({
        "obv": cumulative,
        "signed_volume": signed,
        "obv_change_relative": normalized,
    })


def build_obv_features(candles):
    """Calculate OBV from continuous completed 1m candles."""

    required = {
        "open_time",
        "close",
        "volume",
    }

    if (
        candles.empty
        or not required.issubset(candles.columns)
    ):
        raise ValueError(
            "Nonempty open_time, close "
            "and volume are required."
        )

    times = candles["open_time"].reset_index(
        drop=True
    )

    # Validate UTC timestamps.
    if (
        not isinstance(
            times.dtype,
            pd.DatetimeTZDtype,
        )
        or str(times.dt.tz) != "UTC"
    ):
        raise ValueError(
            "Timestamps must use UTC."
        )

    if (
        times.isna().any()
        or not times.eq(
            times.dt.floor("min")
        ).all()
    ):
        raise ValueError(
            "Timestamps must be valid and minute-aligned."
        )

    if not times.diff().iloc[1:].eq(
        pd.Timedelta(minutes=1)
    ).all():
        raise ValueError(
            "Candles must be continuous and chronological."
        )

    result = obv(
        candles["close"].reset_index(drop=True),
        candles["volume"].reset_index(drop=True),
    )

    result = result.rename(
        columns={
            "obv_change_relative":
                "obv_change_20_relative",
        }
    )

    result.insert(
        0,
        "open_time",
        times,
    )

    return result


def select_ready_obv_features(features):
    """Select normalized OBV after global warm-up."""

    if len(features) < OBV_WARMUP_CANDLES:

        raise ValueError(
            "Insufficient history for OBV warm-up."
        )

    ready = (
        features.iloc[OBV_WARMUP_CANDLES - 1:]
        [["open_time", *OBV_FEATURE_COLUMNS]]
        .copy()
        .reset_index(drop=True)
    )

    values = ready[
        "obv_change_20_relative"
    ].to_numpy()

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite OBV features after warm-up."
        )

    if (np.abs(values) > 1.0 + 1e-10).any():

        raise ValueError(
            "Normalized OBV outside expected range."
        )

    return ready



