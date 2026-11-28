
import numpy as np
import pandas as pd

from app.features.indicators import (
    TREND_VERSION,
    SMA_PERIODS,
    EMA_PERIODS,
    TREND_WARMUP_CANDLES,
    TREND_INDICATOR_COLUMNS,
    TREND_FEATURE_COLUMNS,
    build_trend_features,
    select_ready_trend_features,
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
    print("TradeSense AI - Trend Feature Exploration")
    print("=" * 65)

    print(f"Trend version: {TREND_VERSION}")
    print(f"SMA periods: {SMA_PERIODS}")
    print(f"EMA periods: {EMA_PERIODS}")

    print(
        f"Warm-up requirement: "
        f"{TREND_WARMUP_CANDLES:,} candles"
    )

    print("\nLoading training-period candles only...")

    candles = load_training_candles()

    if len(candles) != EXPECTED_TRAIN_CANDLES:

        raise ValueError(
            "Unexpected training candle count."
        )

    print(
        f"\nSource candles: {len(candles):,}"
    )

    print("\nCalculating SMA and EMA...")

    trend = build_trend_features(
        candles
    )

    print(
        f"Raw indicators: "
        f"{len(TREND_INDICATOR_COLUMNS)}"
    )

    print(
        f"Candidate ML features: "
        f"{len(TREND_FEATURE_COLUMNS)}"
    )

    print(f"Full trend shape: {trend.shape}")

    print("\nIndicator warm-up missing values:")

    print(
        trend[list(TREND_INDICATOR_COLUMNS)]
        .isna()
        .sum()
        .to_string()
    )

    ready = select_ready_trend_features(
        trend
    )

    excluded = TREND_WARMUP_CANDLES - 1

    expected_ready = (
        EXPECTED_TRAIN_CANDLES - excluded
    )

    if len(ready) != expected_ready:

        raise ValueError(
            "Unexpected ready feature count."
        )

    print("\nWarm-up verification:")

    print(f"Excluded rows: {excluded:,}")

    print(
        f"Ready trend rows: {len(ready):,}"
    )

    print(
        f"First ready candle: "
        f"{ready['open_time'].iloc[0]}"
    )

    print(
        f"Last ready candle: "
        f"{ready['open_time'].iloc[-1]}"
    )

    print(f"Ready feature shape: {ready.shape}")

    print(
        "Missing values:",
        ready.isna().sum().sum(),
    )

    print(
        "Duplicate timestamps:",
        ready["open_time"].duplicated().sum(),
    )

    # Display a sample of raw indicator values.
    sample = trend.assign(
        close=candles["close"].to_numpy()
    ).iloc[excluded:excluded + 5]

    print("\nFirst five ready indicator observations:")

    print(
        sample[[
            "open_time",
            "close",
            "sma_20",
            "ema_7",
            "ema_25",
            "ema_99",
            "ema_200",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nFirst five candidate feature observations:")

    print(
        ready.head(5).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # Convert decimal distances to percent
    # for easier human interpretation.
    features_pct = (
        ready[list(TREND_FEATURE_COLUMNS)]
        * 100
    )

    print("\nTrend feature statistics (%):")

    print(
        features_pct.describe(
            percentiles=[
                0.01,
                0.25,
                0.50,
                0.75,
                0.99,
            ]
        ).T.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Explore linear relationships between features.
    correlation = ready[
        list(TREND_FEATURE_COLUMNS)
    ].corr()

    print("\nFeature correlation matrix:")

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
        TREND_FEATURE_COLUMNS
    ):

        for second in TREND_FEATURE_COLUMNS[i + 1:]:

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

    # Illustrative count after future label alignment.
    candidate_training_rows = (
        EXPECTED_TRAIN_LABELS - excluded
    )

    print("\nPreliminary training observation estimate:")

    print(
        f"Existing training labels: "
        f"{EXPECTED_TRAIN_LABELS:,}"
    )

    print(
        f"Trend warm-up exclusions: "
        f"{excluded:,}"
    )

    print(
        f"Potential aligned observations: "
        f"{candidate_training_rows:,}"
    )

    print("\n" + "=" * 65)
    print("TREND FEATURE EXPLORATION COMPLETE")
    print("=" * 65)

    print("Training-period candles only.")
    print("Validation and test prices were not loaded.")
    print("Original dataset files remain unchanged.")
    print("No permanent features were exported.")
    print("No model was trained.")


if __name__ == "__main__":
    main()
