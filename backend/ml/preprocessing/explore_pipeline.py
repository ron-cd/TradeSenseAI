
from time import perf_counter

import numpy as np
import pandas as pd

from app.features.feature_pipeline import (
    FEATURE_VERSION,
    FEATURE_WARMUP_CANDLES,
    FEATURE_FAMILY_VERSIONS,
    FEATURE_COLUMNS,
    FEATURE_OUTPUT_COLUMNS,
    REQUIRED_CANDLE_COLUMNS,
    build_features,
    extract_model_inputs,
    validate_ready_features,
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
    print("TradeSense AI - Unified Feature Engine")
    print("=" * 65)

    print(f"Feature version: {FEATURE_VERSION}")

    print(
        f"Global warm-up requirement: "
        f"{FEATURE_WARMUP_CANDLES:,} candles"
    )

    print(
        f"Candidate ML features: "
        f"{len(FEATURE_COLUMNS)}"
    )

    print("\nFeature family versions:")

    for family, version in FEATURE_FAMILY_VERSIONS.items():

        print(
            f"{family:20s}: {version}"
        )

    # --------------------------------------------------------
    # Load training-period candles
    # --------------------------------------------------------

    print("\nLoading training-period candles only...")

    load_start = perf_counter()

    candles = load_training_candles(
        columns=list(REQUIRED_CANDLE_COLUMNS)
    )

    load_seconds = (
        perf_counter() - load_start
    )

    if len(candles) != EXPECTED_TRAIN_CANDLES:

        raise ValueError(
            "Unexpected training candle count."
        )

    print(f"\nSource candles: {len(candles):,}")

    print(f"Source shape: {candles.shape}")

    print(
        f"First source candle: "
        f"{candles['open_time'].iloc[0]}"
    )

    print(
        f"Last source candle: "
        f"{candles['open_time'].iloc[-1]}"
    )

    print(
        f"Data loading time: "
        f"{load_seconds:.2f} seconds"
    )

    # --------------------------------------------------------
    # Execute the unified feature pipeline
    # --------------------------------------------------------

    print("\nBuilding unified feature dataset...")

    build_start = perf_counter()

    features = build_features(candles)

    build_seconds = (
        perf_counter() - build_start
    )

    print(
        f"Feature calculation time: "
        f"{build_seconds:.2f} seconds"
    )

    excluded = FEATURE_WARMUP_CANDLES - 1

    expected_rows = (
        EXPECTED_TRAIN_CANDLES - excluded
    )

    if len(features) != expected_rows:

        raise ValueError(
            "Unexpected unified feature row count."
        )

    print("\nWarm-up verification:")

    print(f"Excluded rows: {excluded:,}")

    print(
        f"Ready feature rows: {len(features):,}"
    )

    print(f"Ready feature shape: {features.shape}")

    print(
        f"First ready candle: "
        f"{features['open_time'].iloc[0]}"
    )

    print(
        f"Last ready candle: "
        f"{features['open_time'].iloc[-1]}"
    )

    # --------------------------------------------------------
    # Verify final schema
    # --------------------------------------------------------

    validate_ready_features(features)

    if tuple(features.columns) != FEATURE_OUTPUT_COLUMNS:

        raise ValueError(
            "Unified feature schema mismatch."
        )

    print("\nFeature schema: PASSED")

    print("\nOrdered ML feature columns:")

    for index, name in enumerate(
        FEATURE_COLUMNS,
        start=1,
    ):

        print(
            f"{index:02d}. {name}"
        )

    print("\nFeature DataFrame data types:")

    print(
        features.dtypes.to_string()
    )

    # --------------------------------------------------------
    # Data quality verification
    # --------------------------------------------------------

    missing = int(
        features.isna().sum().sum()
    )

    duplicates = int(
        features["open_time"]
        .duplicated()
        .sum()
    )

    non_finite = int(
        (~np.isfinite(
            features[list(FEATURE_COLUMNS)]
            .to_numpy()
        )).sum()
    )

    print("\nData quality verification:")

    print("Missing values:", missing)

    print("Duplicate timestamps:", duplicates)

    print("Non-finite feature values:", non_finite)

    if missing or duplicates or non_finite:

        raise ValueError(
            "Unified feature quality verification failed."
        )

    # Verify that every feature row corresponds
    # to its original source candle.
    expected_times = (
        candles["open_time"]
        .iloc[excluded:]
        .reset_index(drop=True)
    )

    if not features["open_time"].equals(
        expected_times
    ):

        raise ValueError(
            "Unified source timestamp alignment failed."
        )

    print("Source timestamp alignment: PASSED")

    # --------------------------------------------------------
    # Display sample observations
    # --------------------------------------------------------

    sample_columns = [
        "open_time",
        "sma_20_distance",
        "rsi_14",
        "atr_14_relative",
        "relative_volume_20",
        "return_15",
        "obv_change_20_relative",
    ]

    print("\nFirst five unified observations:")

    print(
        features[sample_columns]
        .head(5)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nLast five unified observations:")

    print(
        features[sample_columns]
        .tail(5)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # --------------------------------------------------------
    # Mathematical identity verification
    # --------------------------------------------------------

    print("\nMathematical identity verification:")

    expected_histogram = (
        features["macd_line_relative"]
        - features["macd_signal_relative"]
    )

    if not np.allclose(
        features["macd_histogram_relative"],
        expected_histogram,
        atol=1e-12,
        rtol=1e-9,
    ):

        raise ValueError(
            "MACD histogram identity failed."
        )

    print("MACD histogram identity: PASSED")

    expected_distance = (
        features["bb_20_bandwidth"]
        * (
            features["bb_20_percent_b"]
            - 0.5
        )
    )

    if not np.allclose(
        features["sma_20_distance"],
        expected_distance,
        atol=1e-12,
        rtol=1e-9,
    ):

        raise ValueError(
            "Bollinger/SMA distance identity failed."
        )

    print(
        "Bollinger/SMA distance identity: PASSED"
    )

    expected_range = (
        features["candle_body_relative"].abs()
        + features["upper_wick_relative"]
        + features["lower_wick_relative"]
    )

    if not np.allclose(
        features["candle_range_relative"],
        expected_range,
        atol=1e-12,
        rtol=1e-9,
    ):

        raise ValueError(
            "Candle range identity failed."
        )

    print("Candle range identity: PASSED")

    # --------------------------------------------------------
    # Historical prefix verification
    # --------------------------------------------------------

    print("\nHistorical prefix verification:")

    prefix_count = 2000

    prefix_candles = candles.iloc[
        :prefix_count
    ]

    prefix_features = build_features(
        prefix_candles
    )

    original_prefix = (
        features.iloc[:len(prefix_features)]
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        original_prefix,
        prefix_features,
        check_exact=False,
        atol=1e-10,
        rtol=1e-9,
    )

    print(
        f"Source prefix candles: "
        f"{prefix_count:,}"
    )

    print(
        f"Compared ready rows: "
        f"{len(prefix_features):,}"
    )

    print(
        "Historical prefix invariance: PASSED"
    )

    # --------------------------------------------------------
    # Extract the model input matrix
    # --------------------------------------------------------

    X = extract_model_inputs(features)

    if tuple(X.columns) != FEATURE_COLUMNS:

        raise ValueError(
            "Model input schema mismatch."
        )

    if X.shape != (
        expected_rows,
        len(FEATURE_COLUMNS),
    ):

        raise ValueError(
            "Unexpected model input shape."
        )

    print("\nModel input verification:")

    print(f"Model input shape: {X.shape}")

    print(
        f"ML feature count: {X.shape[1]}"
    )

    print(
        "Feature column order: PASSED"
    )

    print(
        "Forbidden columns excluded: PASSED"
    )

    # --------------------------------------------------------
    # Memory usage
    # --------------------------------------------------------

    mib = 1024 ** 2

    source_memory = (
        candles.memory_usage(deep=True).sum()
        / mib
    )

    feature_memory = (
        features.memory_usage(deep=True).sum()
        / mib
    )

    matrix_memory = (
        X.memory_usage(deep=True).sum()
        / mib
    )

    print("\nMemory usage:")

    print(
        f"Source candle DataFrame: "
        f"{source_memory:.2f} MiB"
    )

    print(
        f"Unified feature DataFrame: "
        f"{feature_memory:.2f} MiB"
    )

    print(
        f"Model input matrix: "
        f"{matrix_memory:.2f} MiB"
    )

    # --------------------------------------------------------
    # Preliminary supervised dataset estimate
    # --------------------------------------------------------

    candidate_rows = (
        EXPECTED_TRAIN_LABELS - excluded
    )

    print("\nPreliminary training dataset estimate:")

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
        f"{candidate_rows:,}"
    )

    print(
        f"Potential supervised feature shape: "
        f"({candidate_rows}, {len(FEATURE_COLUMNS)})"
    )

    print("\n" + "=" * 65)
    print("UNIFIED FEATURE ENGINE EXPLORATION COMPLETE")
    print("=" * 65)

    print("Training-period candles only.")
    print("Validation and test prices were not loaded.")
    print("All 28 approved features were retained.")
    print("Original dataset files remain unchanged.")
    print("No permanent features were exported.")
    print("No feature-label join was performed.")
    print("No model was trained.")


if __name__ == "__main__":
    main()
