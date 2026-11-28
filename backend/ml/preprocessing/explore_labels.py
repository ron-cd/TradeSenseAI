
import json

import numpy as np
import pandas as pd

from ml.data_collection.download_archives import (
    calculate_sha256,
)

from ml.preprocessing.export_parquet import (
    OUTPUT_DIR,
    MANIFEST_FILENAME,
)


HORIZON = 15

TRAIN_START = "2024-11-01"
TRAIN_END = "2026-04-01"

EXPECTED_TRAIN_CANDLES = 743_040

# Predetermined research thresholds in percent.
THRESHOLDS = [
    0.10,
    0.20,
    0.30,
    0.50,
    0.75,
    1.00,
]

CLASSES = [
    "DOWN",
    "NEUTRAL",
    "UP",
]

# Small tolerance for floating-point boundary comparisons.
RETURN_TOLERANCE = 1e-12



def load_training_candles(
    columns=("open_time", "close"),
):
    """Load only the training-period candles."""

    columns = list(columns)

    # These columns are required for our validation.
    if not {"open_time", "close"}.issubset(columns):
        raise ValueError(
            "open_time and close are required columns."
        )

    manifest_path = (
        OUTPUT_DIR / MANIFEST_FILENAME
    )

    manifest = json.loads(
        manifest_path.read_bytes()
    )

    if manifest["round_trip_verified"] is not True:
        raise ValueError(
            "The source dataset has not been verified."
        )

    if manifest["numerical_validation_completed"] is not True:
        raise ValueError(
            "Numerical validation is incomplete."
        )

    # Select training-period months only.
    records = [
        record
        for record in manifest["files"]
        if "2024-11" <= record["period"] < "2026-04"
    ]

    expected_periods = [
        str(period)
        for period in pd.period_range(
            start="2024-11",
            end="2026-03",
            freq="M",
        )
    ]

    if [
        record["period"] for record in records
    ] != expected_periods:

        raise ValueError(
            "Unexpected training archive coverage."
        )

    frames = []

    for record in records:

        period = record["period"]

        filename = f"candles_{period}.parquet"

        if record["filename"] != filename:
            raise ValueError(
                f"Unexpected filename for {period}."
            )

        file_path = OUTPUT_DIR / filename

        if (
            calculate_sha256(file_path)
            != record["sha256"]
        ):
            raise ValueError(
                f"File fingerprint mismatch: {filename}"
            )

        # Load the requested candle columns.
        monthly = pd.read_parquet(
            file_path,
            columns=columns,
        )

        if len(monthly) != record["candle_count"]:
            raise ValueError(
                f"Row count mismatch: {filename}"
            )

        frames.append(monthly)

        print(f"Loaded: {filename}")

    df = pd.concat(
        frames,
        ignore_index=True,
    )

    if len(df) != EXPECTED_TRAIN_CANDLES:
        raise ValueError(
            "Unexpected training candle count."
        )

    expected_times = pd.date_range(
        start=TRAIN_START,
        end=TRAIN_END,
        freq="min",
        inclusive="left",
        tz="UTC",
    )

    if not (
        df["open_time"].array == expected_times.array
    ).all():
        raise ValueError(
            "Training timestamps are not continuous."
        )

    prices = df["close"].to_numpy()

    if not np.isfinite(prices).all():
        raise ValueError(
            "Invalid training closing prices."
        )

    if (prices <= 0).any():
        raise ValueError(
            "Non-positive training closing price."
        )

    return df



def calculate_future_returns(df):
    """Calculate historical 15-minute closing returns."""

    result = df.copy()

    result["future_close"] = (
        result["close"].shift(-HORIZON)
    )

    result["future_return"] = (
        result["future_close"]
        / result["close"]
        - 1
    )

    # Remove rows without a complete future horizon.
    result = result.iloc[:-HORIZON].copy()

    if not np.isfinite(
        result["future_return"].to_numpy()
    ).all():

        raise ValueError(
            "Unexpected invalid future returns."
        )

    return result


def assign_labels(returns, threshold_pct):
    """Assign experimental directional labels."""

    threshold = threshold_pct / 100

    values = returns.to_numpy()

    up = (
        (values > threshold)
        | np.isclose(
            values,
            threshold,
            rtol=0,
            atol=RETURN_TOLERANCE,
        )
    )

    down = (
        (values < -threshold)
        | np.isclose(
            values,
            -threshold,
            rtol=0,
            atol=RETURN_TOLERANCE,
        )
    )

    labels = np.select(
        [down, up],
        ["DOWN", "UP"],
        default="NEUTRAL",
    )

    return pd.Series(
        labels,
        index=returns.index,
    )


def explore_thresholds(df):
    """Measure the class distribution for each threshold."""

    results = []

    for threshold in THRESHOLDS:

        labels = assign_labels(
            df["future_return"],
            threshold,
        )

        counts = labels.value_counts().reindex(
            CLASSES,
            fill_value=0,
        )

        percentages = (
            counts / len(labels) * 100
        )

        results.append({
            "Threshold (%)": threshold,
            "DOWN count": int(counts["DOWN"]),
            "NEUTRAL count": int(counts["NEUTRAL"]),
            "UP count": int(counts["UP"]),
            "DOWN (%)": percentages["DOWN"],
            "NEUTRAL (%)": percentages["NEUTRAL"],
            "UP (%)": percentages["UP"],
            "Baseline (%)": percentages.max(),
        })

    return pd.DataFrame(results)


def main():

    print("=" * 65)
    print("TradeSense AI - Historical Label Exploration")
    print("=" * 65)

    print("\nLoading training-period candles only...")

    candles = load_training_candles()

    print("\nTraining data:")
    print(f"First candle: {candles['open_time'].iloc[0]}")
    print(f"Last candle:  {candles['open_time'].iloc[-1]}")
    print(f"Total candles: {len(candles):,}")

    observations = calculate_future_returns(
        candles
    )

    print("\nFuture return calculation:")
    print(f"Prediction horizon: {HORIZON} minutes")
    print(f"Excluded boundary rows: {HORIZON}")
    print(f"Candidate observations: {len(observations):,}")

    returns_pct = (
        observations["future_return"] * 100
    )

    print("\nHistorical 15-minute return statistics (%)")

    print(
        returns_pct.describe(
            percentiles=[
                0.01,
                0.05,
                0.25,
                0.50,
                0.75,
                0.95,
                0.99,
            ]
        ).to_string()
    )

    results = explore_thresholds(
        observations
    )

    print("\nClass distribution by threshold:")

    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    # Show examples using our proposed baseline.
    sample = observations.head(10).copy()

    sample["future_return_pct"] = (
        sample["future_return"] * 100
    )

    sample["label"] = assign_labels(
        sample["future_return"],
        threshold_pct=0.30,
    )

    print("\nExample labels at the 0.30% threshold:")

    print(
        sample[[
            "open_time",
            "close",
            "future_close",
            "future_return_pct",
            "label",
        ]].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 65)
    print("LABEL EXPLORATION COMPLETE")
    print("=" * 65)

    print("Training-period data only.")
    print("No validation or test prices were loaded.")
    print("No dataset files were modified.")
    print("No permanent labels were saved.")
    print("No model was trained.")


if __name__ == "__main__":
    main()
