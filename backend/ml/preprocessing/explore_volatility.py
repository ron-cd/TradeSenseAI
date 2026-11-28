
import numpy as np

from app.features.indicators import (
    VOLATILITY_VERSION,
    ATR_PERIOD,
    BB_PERIOD,
    BB_MULTIPLIER,
    VOLATILITY_WARMUP_CANDLES,
    VOLATILITY_FEATURE_COLUMNS,
    build_volatility_features,
    select_ready_volatility_features,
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
    print("TradeSense AI - Volatility Feature Exploration")
    print("=" * 65)

    print(f"Volatility version: {VOLATILITY_VERSION}")
    print(f"ATR period: {ATR_PERIOD}")
    print(f"Bollinger period: {BB_PERIOD}")
    print(f"Bollinger multiplier: {BB_MULTIPLIER}")
    print("Standard deviation: Population (ddof=0)")

    print(
        f"Global warm-up requirement: "
        f"{VOLATILITY_WARMUP_CANDLES:,} candles"
    )

    print("\nLoading training-period candles only...")

    candles = load_training_candles(
        columns=[
            "open_time",
            "high",
            "low",
            "close",
        ]
    )

    if len(candles) != EXPECTED_TRAIN_CANDLES:

        raise ValueError(
            "Unexpected training candle count."
        )

    print(f"\nSource candles: {len(candles):,}")

    print("\nCalculating volatility indicators...")

    volatility = build_volatility_features(
        candles
    )

    print(
        f"Candidate ML features: "
        f"{len(VOLATILITY_FEATURE_COLUMNS)}"
    )

    print(
        f"Full volatility shape: "
        f"{volatility.shape}"
    )

    # Verify indicator initialization.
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

    print("\nIndicator warm-up missing values:")

    for name, expected in expected_missing.items():

        actual = int(
            volatility[name].isna().sum()
        )

        print(f"{name:25s}: {actual}")

        if actual != expected:

            raise ValueError(
                f"Unexpected missing values in {name}. "
                f"Expected {expected}, got {actual}."
            )

    ready = select_ready_volatility_features(
        volatility
    )

    excluded = (
        VOLATILITY_WARMUP_CANDLES - 1
    )

    expected_ready = (
        EXPECTED_TRAIN_CANDLES - excluded
    )

    if len(ready) != expected_ready:

        raise ValueError(
            "Unexpected ready volatility row count."
        )

    print("\nWarm-up verification:")

    print(f"Excluded rows: {excluded:,}")

    print(
        f"Ready volatility rows: {len(ready):,}"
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
                ready[list(VOLATILITY_FEATURE_COLUMNS)]
                .to_numpy()
            )).sum()
        ),
    )

    # Display raw indicators for inspection.
    sample = volatility.assign(
        close=candles["close"].to_numpy()
    ).iloc[excluded:excluded + 5]

    print("\nFirst five raw volatility observations:")

    print(
        sample[[
            "open_time",
            "close",
            "true_range",
            "atr_14",
            "bb_middle",
            "bb_upper",
            "bb_lower",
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

    # Convert volatility ratios to percentages
    # only for human-readable statistics.
    magnitude_columns = [
        "atr_14_relative",
        "bb_20_bandwidth",
    ]

    percentiles = [
        0.01,
        0.05,
        0.25,
        0.50,
        0.75,
        0.95,
        0.99,
    ]

    print("\nNormalized volatility statistics (%):")

    print(
        (ready[magnitude_columns] * 100)
        .describe(percentiles=percentiles)
        .T.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nBollinger Percent B statistics (decimal):")

    print(
        ready[["bb_20_percent_b"]]
        .describe(percentiles=percentiles)
        .T.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Examine the current close's band position.
    percent_b = ready["bb_20_percent_b"]

    zones = {
        "Below lower band": percent_b < 0,

        "Lower half": (
            (percent_b >= 0)
            & (percent_b < 0.5)
        ),

        "Upper half": (
            (percent_b >= 0.5)
            & (percent_b <= 1)
        ),

        "Above upper band": percent_b > 1,
    }

    print("\nBollinger Band position distribution:")

    for name, mask in zones.items():

        count = int(mask.sum())

        percentage = (
            count / len(ready) * 100
        )

        print(
            f"{name:24s}: "
            f"{count:>8,} "
            f"({percentage:.2f}%)"
        )

    print("\nZero-volatility observations:")

    print(
        "Zero ATR:",
        int(
            ready["atr_14_relative"].eq(0).sum()
        ),
    )

    print(
        "Zero Bollinger bandwidth:",
        int(
            ready["bb_20_bandwidth"].eq(0).sum()
        ),
    )

    # Verify Bollinger Band relationships.
    raw_ready = volatility.iloc[excluded:]

    if not (
        (raw_ready["bb_upper"] >= raw_ready["bb_middle"])
        & (raw_ready["bb_middle"] >= raw_ready["bb_lower"])
    ).all():

        raise ValueError(
            "Invalid Bollinger Band ordering."
        )

    expected_bandwidth = (
        (
            raw_ready["bb_upper"]
            - raw_ready["bb_lower"]
        )
        / raw_ready["bb_middle"]
    )

    if not np.allclose(
        raw_ready["bb_20_bandwidth"],
        expected_bandwidth,
        rtol=1e-9,
        atol=1e-12,
    ):

        raise ValueError(
            "Bollinger bandwidth identity failed."
        )

    print("\nBollinger Band ordering: PASSED")
    print("Bollinger bandwidth identity: PASSED")

    correlation = ready[
        list(VOLATILITY_FEATURE_COLUMNS)
    ].corr()

    print("\nVolatility feature correlation matrix:")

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
        VOLATILITY_FEATURE_COLUMNS
    ):

        for second in VOLATILITY_FEATURE_COLUMNS[i + 1:]:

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

    # Record extreme observations for investigation.
    print("\nLargest volatility observations:")

    for name in magnitude_columns:

        index = ready[name].idxmax()

        row = ready.loc[index]

        print(
            f"{name}: "
            f"{row[name] * 100:.4f}% "
            f"at {row['open_time']}"
        )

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
    print("VOLATILITY FEATURE EXPLORATION COMPLETE")
    print("=" * 65)

    print("Training-period candles only.")
    print("Validation and test prices were not loaded.")
    print("Original dataset files remain unchanged.")
    print("No permanent features were exported.")
    print("No model was trained.")


if __name__ == "__main__":
    main()
