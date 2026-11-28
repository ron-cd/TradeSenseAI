
import numpy as np

from app.features.indicators import (
    MOMENTUM_VERSION,
    RSI_PERIOD,
    MACD_PERIODS,
    STOCH_RSI_PERIODS,
    MOMENTUM_WARMUP_CANDLES,
    MOMENTUM_FEATURE_COLUMNS,
    build_momentum_features,
    select_ready_momentum_features,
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
    print("TradeSense AI - Momentum Feature Exploration")
    print("=" * 65)

    print(f"Momentum version: {MOMENTUM_VERSION}")

    print(f"RSI period: {RSI_PERIOD}")

    print(f"MACD periods: {MACD_PERIODS}")

    print(
        f"Stochastic RSI periods: "
        f"({RSI_PERIOD}, "
        f"{', '.join(map(str, STOCH_RSI_PERIODS))})"
    )

    print(
        f"Global warm-up requirement: "
        f"{MOMENTUM_WARMUP_CANDLES:,} candles"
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

    print("\nCalculating momentum indicators...")

    momentum = build_momentum_features(
        candles
    )

    print(
        f"Candidate ML features: "
        f"{len(MOMENTUM_FEATURE_COLUMNS)}"
    )

    print(
        f"Full momentum shape: {momentum.shape}"
    )

    expected_missing = {
        "rsi_14": 14,
        "macd_line": 25,
        "macd_signal": 33,
        "macd_histogram": 33,
        "stoch_rsi_raw": 27,
        "stoch_rsi_k": 29,
        "stoch_rsi_d": 31,
        "macd_line_relative": 25,
        "macd_signal_relative": 33,
        "macd_histogram_relative": 33,
    }

    print("\nIndicator warm-up missing values:")

    for name, expected in expected_missing.items():

        actual = int(
            momentum[name].isna().sum()
        )

        print(
            f"{name:28s}: {actual}"
        )

        if actual != expected:
            raise ValueError(
                f"Unexpected warm-up count for {name}. "
                f"Expected {expected}, got {actual}."
            )

    ready = select_ready_momentum_features(
        momentum
    )

    excluded = MOMENTUM_WARMUP_CANDLES - 1

    expected_ready = (
        EXPECTED_TRAIN_CANDLES - excluded
    )

    if len(ready) != expected_ready:
        raise ValueError(
            "Unexpected ready momentum row count."
        )

    print("\nWarm-up verification:")

    print(f"Excluded rows: {excluded:,}")

    print(
        f"Ready momentum rows: {len(ready):,}"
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

    print(
        "Non-finite feature values:",
        int(
            (~np.isfinite(
                ready[list(MOMENTUM_FEATURE_COLUMNS)]
                .to_numpy()
            )).sum()
        ),
    )

    sample = momentum.assign(
        close=candles["close"].to_numpy()
    ).iloc[excluded:excluded + 5]

    print("\nFirst five raw momentum observations:")

    print(
        sample[[
            "open_time",
            "close",
            "rsi_14",
            "macd_line",
            "macd_signal",
            "macd_histogram",
            "stoch_rsi_k",
            "stoch_rsi_d",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nFirst five candidate ML feature rows:")

    print(
        ready.head(5).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # Oscillator values are already on a 0-100 scale.
    oscillator_columns = [
        "rsi_14",
        "stoch_rsi_k",
        "stoch_rsi_d",
    ]

    print("\nOscillator statistics (0-100 scale):")

    print(
        ready[oscillator_columns].describe(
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

    # Convert MACD ratios to percentages for display.
    macd_columns = [
        "macd_line_relative",
        "macd_signal_relative",
        "macd_histogram_relative",
    ]

    print("\nNormalized MACD statistics (%):")

    print(
        (ready[macd_columns] * 100).describe(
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

    print("\nRSI zone distribution:")

    rsi_values = ready["rsi_14"]

    rsi_zones = {
        "Oversold (<= 30)": rsi_values <= 30,
        "Middle range": (
            (rsi_values > 30)
            & (rsi_values < 70)
        ),
        "Overbought (>= 70)": rsi_values >= 70,
    }

    for name, mask in rsi_zones.items():

        count = int(mask.sum())

        percentage = (
            count / len(ready) * 100
        )

        print(
            f"{name:24s}: "
            f"{count:>8,} "
            f"({percentage:.2f}%)"
        )

    print("\nStochastic RSI K zone distribution:")

    k = ready["stoch_rsi_k"]

    stoch_zones = {
        "Oversold (<= 20)": k <= 20,
        "Middle range": (
            (k > 20)
            & (k < 80)
        ),
        "Overbought (>= 80)": k >= 80,
    }

    for name, mask in stoch_zones.items():

        count = int(mask.sum())

        percentage = (
            count / len(ready) * 100
        )

        print(
            f"{name:24s}: "
            f"{count:>8,} "
            f"({percentage:.2f}%)"
        )

    # Verify the normalized MACD identity.
    expected_histogram = (
        ready["macd_line_relative"]
        - ready["macd_signal_relative"]
    )

    actual_histogram = (
        ready["macd_histogram_relative"]
    )

    if not np.allclose(
        actual_histogram,
        expected_histogram,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError(
            "MACD histogram identity failed."
        )

    print("\nMACD histogram identity: PASSED")

    correlation = ready[
        list(MOMENTUM_FEATURE_COLUMNS)
    ].corr()

    print("\nMomentum feature correlation matrix:")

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
        MOMENTUM_FEATURE_COLUMNS
    ):

        for second in MOMENTUM_FEATURE_COLUMNS[i + 1:]:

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
    print("MOMENTUM FEATURE EXPLORATION COMPLETE")
    print("=" * 65)

    print("Training-period candles only.")
    print("Validation and test prices were not loaded.")
    print("Original dataset files remain unchanged.")
    print("No permanent features were exported.")
    print("No model was trained.")


if __name__ == "__main__":
    main()
