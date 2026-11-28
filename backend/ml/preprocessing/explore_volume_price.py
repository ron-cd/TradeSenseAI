
import numpy as np

from app.features.indicators import (
    VOLUME_PRICE_VERSION,
    VOLUME_PERIOD,
    RETURN_PERIODS,
    VOLUME_PRICE_WARMUP_CANDLES,
    VOLUME_PRICE_FEATURE_COLUMNS,
    build_volume_price_features,
    select_ready_volume_price_features,
)

from ml.preprocessing.explore_labels import (
    load_training_candles,
)

from ml.preprocessing.label_config import (
    EXPECTED_TRAIN_CANDLES,
    EXPECTED_TRAIN_LABELS,
)


def main():

    print("=" * 65)
    print("TradeSense AI - Volume and Price-Action Exploration")
    print("=" * 65)

    print(f"Feature version: {VOLUME_PRICE_VERSION}")
    print(f"Relative volume period: {VOLUME_PERIOD}")
    print(f"Historical return periods: {RETURN_PERIODS}")

    print(
        f"Global warm-up requirement: "
        f"{VOLUME_PRICE_WARMUP_CANDLES:,} candles"
    )

    print("\nLoading training-period candles only...")

    candles = load_training_candles(
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "taker_buy_base_asset_volume",
        ]
    )

    if len(candles) != EXPECTED_TRAIN_CANDLES:

        raise ValueError(
            "Unexpected training candle count."
        )

    print(f"\nSource candles: {len(candles):,}")

    print("\nCalculating volume and price-action features...")

    features = build_volume_price_features(
        candles
    )

    print(
        f"Candidate ML features: "
        f"{len(VOLUME_PRICE_FEATURE_COLUMNS)}"
    )

    print(f"Full feature shape: {features.shape}")

    # --------------------------------------------------------
    # Verify indicator initialization
    # --------------------------------------------------------

    expected_missing = {
        "relative_volume_20": 19,
        "taker_buy_volume_ratio": 0,
        "candle_body_relative": 0,
        "upper_wick_relative": 0,
        "lower_wick_relative": 0,
        "candle_range_relative": 0,
        "return_1": 1,
        "return_5": 5,
        "return_15": 15,
        "return_60": 60,
    }

    print("\nFeature warm-up missing values:")

    for name, expected in expected_missing.items():

        actual = int(
            features[name].isna().sum()
        )

        print(f"{name:28s}: {actual}")

        if actual != expected:

            raise ValueError(
                f"Unexpected missing values in {name}. "
                f"Expected {expected}, got {actual}."
            )

        if features[name].first_valid_index() != expected:

            raise ValueError(
                f"Incorrect first valid index: {name}"
            )

    # --------------------------------------------------------
    # Global warm-up
    # --------------------------------------------------------

    ready = select_ready_volume_price_features(
        features
    )

    excluded = (
        VOLUME_PRICE_WARMUP_CANDLES - 1
    )

    expected_ready = (
        EXPECTED_TRAIN_CANDLES - excluded
    )

    if len(ready) != expected_ready:

        raise ValueError(
            "Unexpected ready feature count."
        )

    print("\nWarm-up verification:")

    print(f"Excluded rows: {excluded:,}")
    print(f"Ready feature rows: {len(ready):,}")

    print(
        f"First ready candle: "
        f"{ready['open_time'].iloc[0]}"
    )

    print(
        f"Last ready candle: "
        f"{ready['open_time'].iloc[-1]}"
    )

    print(f"Ready feature shape: {ready.shape}")

    missing = int(
        ready.isna().sum().sum()
    )

    duplicates = int(
        ready["open_time"].duplicated().sum()
    )

    non_finite = int(
        (~np.isfinite(
            ready[list(VOLUME_PRICE_FEATURE_COLUMNS)]
            .to_numpy()
        )).sum()
    )

    print("Missing values:", missing)
    print("Duplicate timestamps:", duplicates)
    print("Non-finite feature values:", non_finite)

    if missing or duplicates or non_finite:

        raise ValueError(
            "Ready feature quality verification failed."
        )

    # Verify timestamp alignment with source candles.
    expected_times = (
        candles["open_time"]
        .iloc[excluded:]
        .reset_index(drop=True)
    )

    if not ready["open_time"].eq(expected_times).all():

        raise ValueError(
            "Feature timestamps do not match source candles."
        )

    print("Source timestamp alignment: PASSED")

    # --------------------------------------------------------
    # Sample observations
    # --------------------------------------------------------

    print("\nFirst five source candle observations:")

    print(
        candles.iloc[excluded:excluded + 5]
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nFirst five candidate ML feature rows:")

    print(
        ready.head(5).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # --------------------------------------------------------
    # Feature statistics
    # --------------------------------------------------------

    percentiles = [
        0.01,
        0.05,
        0.25,
        0.50,
        0.75,
        0.95,
        0.99,
    ]

    volume_columns = [
        "relative_volume_20",
        "taker_buy_volume_ratio",
    ]

    candle_columns = [
        "candle_body_relative",
        "upper_wick_relative",
        "lower_wick_relative",
        "candle_range_relative",
    ]

    return_columns = [
        f"return_{n}"
        for n in RETURN_PERIODS
    ]

    print("\nVolume feature statistics (ratios):")

    print(
        ready[volume_columns]
        .describe(percentiles=percentiles)
        .T.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nCandlestick feature statistics (%):")

    print(
        (ready[candle_columns] * 100)
        .describe(percentiles=percentiles)
        .T.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nHistorical return statistics (%):")

    print(
        (ready[return_columns] * 100)
        .describe(percentiles=percentiles)
        .T.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------------------------
    # Relative volume distribution
    # --------------------------------------------------------

    relative_volume = ready["relative_volume_20"]

    volume_zones = {
        "Below 0.5x": relative_volume < 0.5,

        "0.5x to below 1x": (
            (relative_volume >= 0.5)
            & (relative_volume < 1)
        ),

        "1x to below 2x": (
            (relative_volume >= 1)
            & (relative_volume < 2)
        ),

        "2x to below 5x": (
            (relative_volume >= 2)
            & (relative_volume < 5)
        ),

        "5x or greater": relative_volume >= 5,
    }

    print("\nRelative volume distribution:")

    for name, mask in volume_zones.items():

        count = int(mask.sum())

        percentage = (
            count / len(ready) * 100
        )

        print(
            f"{name:24s}: "
            f"{count:>8,} "
            f"({percentage:.2f}%)"
        )

    # --------------------------------------------------------
    # Taker buy volume distribution
    # --------------------------------------------------------

    buy_ratio = ready["taker_buy_volume_ratio"]

    buy_zones = {
        "Seller-dominant (< 0.4)": buy_ratio < 0.4,

        "Balanced (0.4 - 0.6)": (
            (buy_ratio >= 0.4)
            & (buy_ratio <= 0.6)
        ),

        "Buyer-dominant (> 0.6)": buy_ratio > 0.6,
    }

    print("\nTaker buy volume ratio distribution:")

    for name, mask in buy_zones.items():

        count = int(mask.sum())

        percentage = (
            count / len(ready) * 100
        )

        print(
            f"{name:28s}: "
            f"{count:>8,} "
            f"({percentage:.2f}%)"
        )

    # --------------------------------------------------------
    # Candle direction distribution
    # --------------------------------------------------------

    body = ready["candle_body_relative"]

    candle_zones = {
        "Bearish candles": body < 0,
        "Doji / equal open-close": body == 0,
        "Bullish candles": body > 0,
    }

    print("\nCandle direction distribution:")

    for name, mask in candle_zones.items():

        count = int(mask.sum())

        percentage = (
            count / len(ready) * 100
        )

        print(
            f"{name:28s}: "
            f"{count:>8,} "
            f"({percentage:.2f}%)"
        )

    # --------------------------------------------------------
    # Zero-volume and flat-candle observations
    # --------------------------------------------------------

    source_ready = (
        candles.iloc[excluded:]
        .reset_index(drop=True)
    )

    zero_volume = source_ready["volume"].eq(0)

    zero_windows = (
        candles["volume"]
        .rolling(
            VOLUME_PERIOD,
            min_periods=VOLUME_PERIOD,
        )
        .max()
        .eq(0)
        .iloc[excluded:]
        .reset_index(drop=True)
    )

    print("\nSpecial-case observations:")

    print(
        "Zero-volume candles:",
        int(zero_volume.sum()),
    )

    print(
        "Zero-volume rolling windows:",
        int(zero_windows.sum()),
    )

    print(
        "Zero-range candles:",
        int(
            ready["candle_range_relative"]
            .eq(0)
            .sum()
        ),
    )

    print(
        "Taker buy ratio exactly 0:",
        int(buy_ratio.eq(0).sum()),
    )

    print(
        "Taker buy ratio exactly 1:",
        int(buy_ratio.eq(1).sum()),
    )

    # Verify explicitly defined zero-volume fallbacks.
    if not buy_ratio[zero_volume].eq(0.5).all():

        raise ValueError(
            "Zero-volume taker buy fallback failed."
        )

    if not relative_volume[zero_windows].eq(1).all():

        raise ValueError(
            "Zero-window relative volume fallback failed."
        )

    if not relative_volume[
        zero_volume & ~zero_windows
    ].eq(0).all():

        raise ValueError(
            "Zero-current-volume fallback failed."
        )

    print("Zero-volume fallback verification: PASSED")

    # --------------------------------------------------------
    # Mathematical verification
    # --------------------------------------------------------

    expected_range = (
        ready["candle_body_relative"].abs()
        + ready["upper_wick_relative"]
        + ready["lower_wick_relative"]
    )

    if not np.allclose(
        ready["candle_range_relative"],
        expected_range,
        rtol=1e-10,
        atol=1e-12,
    ):

        raise ValueError(
            "Candle range identity failed."
        )

    print("\nCandle range identity: PASSED")

    # Independently verify historical return alignment.
    close = candles["close"].to_numpy(
        dtype=np.float64
    )

    for n in RETURN_PERIODS:

        expected = (
            close[excluded:]
            / close[excluded - n:len(close) - n]
            - 1
        )

        actual = ready[f"return_{n}"].to_numpy()

        if not np.allclose(
            actual,
            expected,
            rtol=1e-10,
            atol=1e-12,
        ):

            raise ValueError(
                f"Historical return alignment failed: {n}"
            )

        print(f"Historical return {n}: PASSED")

    # --------------------------------------------------------
    # Feature correlation
    # --------------------------------------------------------

    correlation = ready[
        list(VOLUME_PRICE_FEATURE_COLUMNS)
    ].corr()

    print("\nVolume and price-action correlation matrix:")

    print(
        correlation.to_string(
            float_format=lambda x: f"{x:.3f}"
        )
    )

    print(
        "\nHighly correlated feature pairs "
        "(absolute correlation >= 0.95):"
    )

    pairs = []

    for i, first in enumerate(
        VOLUME_PRICE_FEATURE_COLUMNS
    ):

        for second in VOLUME_PRICE_FEATURE_COLUMNS[i + 1:]:

            coefficient = correlation.loc[
                first,
                second,
            ]

            if (
                np.isfinite(coefficient)
                and abs(coefficient) >= 0.95
            ):

                pairs.append((
                    first,
                    second,
                    float(coefficient),
                ))

    if pairs:

        for first, second, coefficient in sorted(
            pairs,
            key=lambda item: abs(item[2]),
            reverse=True,
        ):

            print(
                f"{first} / {second}: "
                f"{coefficient:.4f}"
            )

    else:

        print("No pairs meet this threshold.")

    # --------------------------------------------------------
    # Extreme historical observations
    # --------------------------------------------------------

    print("\nLargest relative volume observation:")

    index = relative_volume.idxmax()

    print(
        f"{relative_volume.loc[index]:.4f}x "
        f"at {ready.loc[index, 'open_time']}"
    )

    print("\nLargest candle range observation:")

    index = ready["candle_range_relative"].idxmax()

    print(
        f"{ready.loc[index, 'candle_range_relative'] * 100:.4f}% "
        f"at {ready.loc[index, 'open_time']}"
    )

    print("\nExtreme historical returns:")

    for name in return_columns:

        minimum = ready[name].idxmin()
        maximum = ready[name].idxmax()

        print(
            f"{name} minimum: "
            f"{ready.loc[minimum, name] * 100:.4f}% "
            f"at {ready.loc[minimum, 'open_time']}"
        )

        print(
            f"{name} maximum: "
            f"{ready.loc[maximum, name] * 100:.4f}% "
            f"at {ready.loc[maximum, 'open_time']}"
        )

    # --------------------------------------------------------
    # Preliminary dataset estimate
    # --------------------------------------------------------

    candidate_training_rows = (
        EXPECTED_TRAIN_LABELS - excluded
    )

    print("\nPreliminary training observation estimate:")

    print(
        f"Existing training labels: "
        f"{EXPECTED_TRAIN_LABELS:,}"
    )

    print(
        f"Global warm-up exclusions: "
        f"{excluded:,}"
    )

    print(
        f"Potential aligned observations: "
        f"{candidate_training_rows:,}"
    )

    print("\n" + "=" * 65)
    print("VOLUME AND PRICE-ACTION EXPLORATION COMPLETE")
    print("=" * 65)

    print("Training-period candles only.")
    print("Validation and test prices were not loaded.")
    print("Original dataset files remain unchanged.")
    print("No permanent features were exported.")
    print("No model was trained.")


if __name__ == "__main__":
    main()
