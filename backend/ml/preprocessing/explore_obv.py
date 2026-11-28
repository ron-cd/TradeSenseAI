
import numpy as np

from app.features.indicators import (
    OBV_VERSION,
    OBV_PERIOD,
    OBV_WARMUP_CANDLES,
    OBV_FEATURE_COLUMNS,
    build_obv_features,
    select_ready_obv_features,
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
    print("TradeSense AI - On-Balance Volume Exploration")
    print("=" * 65)

    print(f"OBV version: {OBV_VERSION}")
    print(f"OBV normalization period: {OBV_PERIOD}")
    print("Raw OBV initialization: 0")

    print(
        f"Global warm-up requirement: "
        f"{OBV_WARMUP_CANDLES:,} candles"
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

    print("\nCalculating On-Balance Volume...")

    features = build_obv_features(candles)

    print(
        f"Candidate ML features: "
        f"{len(OBV_FEATURE_COLUMNS)}"
    )

    print(f"Full OBV shape: {features.shape}")

    # --------------------------------------------------------
    # Verify initialization
    # --------------------------------------------------------

    expected_missing = {
        "obv": 0,
        "signed_volume": 1,
        "obv_change_20_relative": 20,
    }

    print("\nIndicator warm-up missing values:")

    for name, expected in expected_missing.items():

        actual = int(
            features[name].isna().sum()
        )

        print(f"{name:28s}: {actual}")

        if (
            actual != expected
            or features[name].first_valid_index() != expected
        ):

            raise ValueError(
                f"Unexpected initialization: {name}"
            )

    if features["obv"].iloc[0] != 0:

        raise ValueError(
            "Raw OBV initialization failed."
        )

    print("Raw OBV initialization: PASSED")

    # --------------------------------------------------------
    # Global warm-up
    # --------------------------------------------------------

    ready = select_ready_obv_features(
        features
    )

    excluded = OBV_WARMUP_CANDLES - 1

    expected_ready = (
        EXPECTED_TRAIN_CANDLES - excluded
    )

    if len(ready) != expected_ready:

        raise ValueError(
            "Unexpected ready OBV row count."
        )

    print("\nWarm-up verification:")

    print(f"Excluded rows: {excluded:,}")
    print(f"Ready OBV rows: {len(ready):,}")

    print(
        f"First ready candle: "
        f"{ready['open_time'].iloc[0]}"
    )

    print(
        f"Last ready candle: "
        f"{ready['open_time'].iloc[-1]}"
    )

    print(f"Ready feature shape: {ready.shape}")

    name = "obv_change_20_relative"

    normalized = ready[name]

    missing = int(
        ready.isna().sum().sum()
    )

    duplicates = int(
        ready["open_time"].duplicated().sum()
    )

    non_finite = int(
        (~np.isfinite(
            normalized.to_numpy()
        )).sum()
    )

    print("Missing values:", missing)
    print("Duplicate timestamps:", duplicates)
    print("Non-finite feature values:", non_finite)

    if missing or duplicates or non_finite:

        raise ValueError(
            "OBV feature quality verification failed."
        )

    expected_times = (
        candles["open_time"]
        .iloc[excluded:]
        .reset_index(drop=True)
    )

    if not ready["open_time"].eq(expected_times).all():

        raise ValueError(
            "OBV timestamps do not match source candles."
        )

    print("Source timestamp alignment: PASSED")

    if not normalized.between(
        -1 - 1e-10,
        1 + 1e-10,
    ).all():

        raise ValueError(
            "Normalized OBV outside expected range."
        )

    print("Normalized OBV range: PASSED")

    # --------------------------------------------------------
    # Display sample observations
    # --------------------------------------------------------

    sample = features.assign(
        close=candles["close"].to_numpy(),
        volume=candles["volume"].to_numpy(),
    ).iloc[excluded:excluded + 5]

    print("\nFirst five raw OBV observations:")

    print(
        sample[[
            "open_time",
            "close",
            "volume",
            "signed_volume",
            "obv",
            name,
        ]].to_string(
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
    # Normalized OBV statistics
    # --------------------------------------------------------

    print("\nNormalized OBV statistics (decimal):")

    print(
        ready[[name]]
        .describe(
            percentiles=[
                0.01,
                0.05,
                0.25,
                0.50,
                0.75,
                0.95,
                0.99,
            ]
        )
        .T.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # --------------------------------------------------------
    # Normalized OBV distribution
    # --------------------------------------------------------

    zones = {
        "Strongly negative": normalized <= -0.5,

        "Moderately negative": (
            (normalized > -0.5)
            & (normalized < -0.1)
        ),

        "Near neutral": (
            (normalized >= -0.1)
            & (normalized <= 0.1)
        ),

        "Moderately positive": (
            (normalized > 0.1)
            & (normalized < 0.5)
        ),

        "Strongly positive": normalized >= 0.5,
    }

    print("\nNormalized OBV distribution:")

    for zone, mask in zones.items():

        count = int(mask.sum())

        percentage = (
            count / len(ready) * 100
        )

        print(
            f"{zone:24s}: "
            f"{count:>8,} "
            f"({percentage:.2f}%)"
        )

    # --------------------------------------------------------
    # Special-case observations
    # --------------------------------------------------------

    zero_windows = (
        candles["volume"]
        .rolling(
            OBV_PERIOD,
            min_periods=OBV_PERIOD,
        )
        .max()
        .eq(0)
        .iloc[excluded:]
        .reset_index(drop=True)
    )

    print("\nSpecial-case observations:")

    print(
        "Zero-volume windows:",
        int(zero_windows.sum()),
    )

    print(
        "Normalized OBV near zero:",
        int(
            normalized.abs().le(1e-12).sum()
        ),
    )

    print(
        "Normalized OBV near -1:",
        int(
            np.isclose(
                normalized,
                -1,
                rtol=0,
                atol=1e-12,
            ).sum()
        ),
    )

    print(
        "Normalized OBV near +1:",
        int(
            np.isclose(
                normalized,
                1,
                rtol=0,
                atol=1e-12,
            ).sum()
        ),
    )

    if not normalized[zero_windows].eq(0).all():

        raise ValueError(
            "Zero-volume OBV fallback failed."
        )

    print("Zero-volume fallback verification: PASSED")

    # --------------------------------------------------------
    # Independent rolling calculation
    # --------------------------------------------------------

    close = candles["close"]

    volume = candles["volume"]

    changes = close.diff()

    rising_volume = volume.where(
        changes > 0,
        0.0,
    )

    falling_volume = volume.where(
        changes < 0,
        0.0,
    )

    rising_sum = rising_volume.rolling(
        OBV_PERIOD
    ).sum()

    falling_sum = falling_volume.rolling(
        OBV_PERIOD
    ).sum()

    total_volume = volume.rolling(
        OBV_PERIOD
    ).sum()

    expected = (
        (rising_sum - falling_sum)
        / total_volume.where(total_volume > 0)
    )

    expected = (
        expected.iloc[excluded:]
        .reset_index(drop=True)
        .mask(zero_windows, 0.0)
    )

    if not np.allclose(
        normalized,
        expected,
        rtol=1e-9,
        atol=1e-10,
    ):

        raise ValueError(
            "Normalized OBV identity failed."
        )

    print("\nNormalized OBV identity: PASSED")

    # --------------------------------------------------------
    # Historical initialization invariance
    # --------------------------------------------------------

    tail = build_obv_features(
        candles.iloc[-(OBV_PERIOD + 1):]
    )

    if not np.isclose(
        tail[name].iloc[-1],
        ready[name].iloc[-1],
        rtol=1e-9,
        atol=1e-10,
    ):

        raise ValueError(
            "Historical initialization invariance failed."
        )

    print(
        "Historical initialization invariance: PASSED"
    )

    # --------------------------------------------------------
    # Compare against existing volume and return features
    # --------------------------------------------------------

    print(
        "\nCalculating comparison features..."
    )

    comparison = select_ready_volume_price_features(
        build_volume_price_features(candles)
    )

    if not comparison["open_time"].equals(
        ready["open_time"]
    ):

        raise ValueError(
            "Comparison feature timestamps do not match."
        )

    comparison_columns = [
        "relative_volume_20",
        "taker_buy_volume_ratio",
        "candle_body_relative",
        "candle_range_relative",
        "return_1",
        "return_5",
        "return_15",
        "return_60",
    ]

    combined = comparison[
        comparison_columns
    ].copy()

    combined[name] = normalized.to_numpy()

    correlations = (
        combined.corr()[name]
        .drop(name)
    )

    print(
        "\nOBV correlations with existing features:"
    )

    print(
        correlations.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(
        "\nHighly correlated feature pairs "
        "(absolute correlation >= 0.95):"
    )

    high = correlations[
        correlations.abs() >= 0.95
    ]

    if high.empty:

        print("No pairs meet this threshold.")

    else:

        for other, coefficient in high.items():

            print(
                f"{name} / {other}: "
                f"{coefficient:.4f}"
            )

    # --------------------------------------------------------
    # Extreme observations
    # --------------------------------------------------------

    minimum = normalized.idxmin()

    maximum = normalized.idxmax()

    print("\nExtreme normalized OBV observations:")

    print(
        f"Minimum: "
        f"{normalized.loc[minimum]:.6f} "
        f"at {ready.loc[minimum, 'open_time']}"
    )

    print(
        f"Maximum: "
        f"{normalized.loc[maximum]:.6f} "
        f"at {ready.loc[maximum, 'open_time']}"
    )

    # --------------------------------------------------------
    # Preliminary training dimensions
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
    print("OBV FEATURE EXPLORATION COMPLETE")
    print("=" * 65)

    print("Training-period candles only.")
    print("Validation and test prices were not loaded.")
    print("Raw cumulative OBV excluded from ML inputs.")
    print("Original dataset files remain unchanged.")
    print("No permanent features were exported.")
    print("No model was trained.")


if __name__ == "__main__":
    main()
