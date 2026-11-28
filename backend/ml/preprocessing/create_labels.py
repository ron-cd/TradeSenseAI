
import hashlib
import json
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd

from ml.data_collection.download_archives import (
    calculate_sha256,
)

from ml.preprocessing.export_parquet import (
    OUTPUT_DIR as CANDLES_DIR,
    MANIFEST_FILENAME,
)

from ml.preprocessing.explore_labels import (
    load_training_candles,
)

from ml.preprocessing.label_config import (
    LABEL_VERSION,
    HORIZON_CANDLES,
    HORIZON_MINUTES,
    UP_THRESHOLD,
    DOWN_THRESHOLD,
    RETURN_TOLERANCE,
    CLASS_NAMES,
    CLASS_TO_ID,
    LABEL_COLUMNS,
    TRAIN_START,
    TRAIN_END,
    EXPECTED_TRAIN_CANDLES,
    EXPECTED_TRAIN_LABELS,
    EXPECTED_TRAIN_CLASS_COUNTS,
    get_label_definition,
)


SOURCE_MANIFEST = CANDLES_DIR / MANIFEST_FILENAME

LABEL_DIR = (
    CANDLES_DIR.parent
    / "labels"
    / LABEL_VERSION
    / "train"
)

LABEL_FILENAME = "labels_train.parquet"
LABEL_METADATA_FILENAME = "label_manifest.json"


class LabelValidationError(ValueError):
    """Raised when label generation is invalid."""


def classify_returns(returns):
    """Convert decimal returns into numerical class IDs."""

    values = np.asarray(
        returns,
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise LabelValidationError(
            "Returns must be a one-dimensional array."
        )

    if not np.isfinite(values).all():
        raise LabelValidationError(
            "Returns contain non-finite values."
        )

    up = (
        (values > UP_THRESHOLD)
        | np.isclose(
            values,
            UP_THRESHOLD,
            rtol=0,
            atol=RETURN_TOLERANCE,
        )
    )

    down = (
        (values < DOWN_THRESHOLD)
        | np.isclose(
            values,
            DOWN_THRESHOLD,
            rtol=0,
            atol=RETURN_TOLERANCE,
        )
    )

    class_ids = np.select(
        [down, up],
        [
            CLASS_TO_ID["DOWN"],
            CLASS_TO_ID["UP"],
        ],
        default=CLASS_TO_ID["NEUTRAL"],
    ).astype(np.int8)

    return class_ids


def validate_label_input(candles):
    """Validate a contiguous partition of completed candles."""

    required_columns = {
        "open_time",
        "close",
    }

    if not required_columns.issubset(candles.columns):
        raise LabelValidationError(
            "Required candle columns are missing."
        )

    if len(candles) <= HORIZON_CANDLES:
        raise LabelValidationError(
            "Not enough candles for the prediction horizon."
        )

    times = candles["open_time"]

    if not isinstance(times.dtype, pd.DatetimeTZDtype):
        raise LabelValidationError(
            "Candle timestamps must be timezone-aware."
        )

    if str(times.dt.tz) != "UTC":
        raise LabelValidationError(
            "Candle timestamps must use UTC."
        )

    if times.isna().any():
        raise LabelValidationError(
            "Missing candle timestamps."
        )

    if not times.eq(times.dt.floor("min")).all():
        raise LabelValidationError(
            "Candle timestamps must be minute-aligned."
        )

    intervals = times.diff().iloc[1:]

    if not intervals.eq(
        pd.Timedelta(minutes=1)
    ).all():

        raise LabelValidationError(
            "Candle timestamps contain gaps, "
            "duplicates or incorrect ordering."
        )

    prices = pd.to_numeric(
        candles["close"],
        errors="raise",
    ).to_numpy(dtype=np.float64)

    if not np.isfinite(prices).all():
        raise LabelValidationError(
            "Closing prices contain non-finite values."
        )

    if (prices <= 0).any():
        raise LabelValidationError(
            "Closing prices must be positive."
        )


def create_labels(candles):
    """Create labels within one continuous partition.

    Input must contain completed one-minute candles.
    No future observations outside the input partition
    are used.
    """

    validate_label_input(candles)

    times = (
        candles["open_time"]
        .reset_index(drop=True)
        .astype("datetime64[us, UTC]")
    )

    prices = pd.to_numeric(
        candles["close"],
        errors="raise",
    ).to_numpy(dtype=np.float64)

    horizon = HORIZON_CANDLES

    # Reference candles with complete future horizons.
    reference_times = (
        times.iloc[:-horizon]
        .reset_index(drop=True)
    )

    reference_prices = prices[:-horizon]

    # Target candles exactly 15 rows later.
    future_times = (
        times.iloc[horizon:]
        .reset_index(drop=True)
    )

    future_prices = prices[horizon:]

    future_returns = (
        future_prices / reference_prices - 1
    )

    class_ids = classify_returns(
        future_returns
    )

    class_names = np.asarray(
        CLASS_NAMES
    )[class_ids]

    labels = pd.DataFrame({
        "open_time": reference_times,

        "prediction_time": (
            reference_times
            + pd.Timedelta(minutes=1)
        ),

        "target_time": (
            future_times
            + pd.Timedelta(minutes=1)
        ),

        "reference_close": reference_prices,
        "future_close": future_prices,
        "future_return": future_returns,

        "label": pd.Series(
            class_names,
            dtype="string",
        ),

        "label_id": class_ids,
    })

    # Verify every target is exactly 15 minutes ahead.
    actual_horizon = (
        labels["target_time"]
        - labels["prediction_time"]
    )

    if not actual_horizon.eq(
        pd.Timedelta(minutes=HORIZON_MINUTES)
    ).all():

        raise LabelValidationError(
            "Prediction horizon verification failed."
        )

    # Verify no target reaches beyond the input partition.
    partition_end = (
        times.iloc[-1]
        + pd.Timedelta(minutes=1)
    )

    if (
        labels["target_time"] > partition_end
    ).any():

        raise LabelValidationError(
            "A target exceeds the input partition."
        )

    if labels.isna().any().any():
        raise LabelValidationError(
            "Generated labels contain missing values."
        )

    expected_rows = (
        len(candles) - HORIZON_CANDLES
    )

    if len(labels) != expected_rows:
        raise LabelValidationError(
            "Unexpected label count."
        )

    if list(labels.columns) != LABEL_COLUMNS:
        raise LabelValidationError(
            "Unexpected label schema."
        )

    return labels


def summarize_labels(labels):
    """Return class counts and percentages."""

    counts = (
        labels["label"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
    )

    class_counts = {
        name: int(counts[name])
        for name in CLASS_NAMES
    }

    percentages = {
        name: count / len(labels) * 100
        for name, count in class_counts.items()
    }

    return {
        "total_labels": len(labels),

        "class_counts": class_counts,

        "class_percentages": percentages,

        "majority_class": max(
            class_counts,
            key=class_counts.get,
        ),

        "majority_baseline_accuracy_pct": max(
            percentages.values()
        ),
    }


def verify_training_labels(candles, labels):
    """Check label-v1 against the Phase 2.1 baseline."""

    if len(candles) != EXPECTED_TRAIN_CANDLES:
        raise LabelValidationError(
            "Unexpected training candle count."
        )

    if len(labels) != EXPECTED_TRAIN_LABELS:
        raise LabelValidationError(
            "Unexpected training label count."
        )

    start = pd.Timestamp(TRAIN_START)
    end = pd.Timestamp(TRAIN_END)

    if candles["open_time"].iloc[0] != start:
        raise LabelValidationError(
            "Unexpected training start boundary."
        )

    expected_last_candle = (
        end - pd.Timedelta(minutes=1)
    )

    if (
        candles["open_time"].iloc[-1]
        != expected_last_candle
    ):

        raise LabelValidationError(
            "Unexpected training end boundary."
        )

    expected_last_anchor = (
        end
        - pd.Timedelta(
            minutes=HORIZON_MINUTES + 1
        )
    )

    if labels["open_time"].iloc[-1] != expected_last_anchor:
        raise LabelValidationError(
            "Incorrect final training anchor."
        )

    if labels["target_time"].iloc[-1] != end:
        raise LabelValidationError(
            "Incorrect final training target boundary."
        )

    if (labels["target_time"] > end).any():
        raise LabelValidationError(
            "A label crosses into the validation period."
        )

    summary = summarize_labels(labels)

    if (
        summary["class_counts"]
        != EXPECTED_TRAIN_CLASS_COUNTS
    ):

        raise LabelValidationError(
            "Class counts differ from Phase 2.1.\n"
            f"Expected: {EXPECTED_TRAIN_CLASS_COUNTS}\n"
            f"Actual: {summary['class_counts']}"
        )

    print("Training boundaries: PASSED")
    print("Label count verification: PASSED")
    print("Phase 2.1 class distribution: MATCHED")

    return summary


def verify_parquet_labels(file_path, expected):
    """Read stored labels and verify all values."""

    restored = pd.read_parquet(
        file_path,
        engine="pyarrow",
    )

    pd.testing.assert_frame_equal(
        expected,
        restored,
        check_dtype=True,
        check_exact=True,
    )

    return len(restored)


def write_label_file(labels, file_path):
    """Store labels as compressed Parquet."""

    if file_path.exists():
        raise FileExistsError(
            f"Label file already exists: {file_path}"
        )

    labels.to_parquet(
        file_path,
        engine="pyarrow",
        compression="zstd",
        compression_level=3,
        index=False,
    )

    verify_parquet_labels(
        file_path,
        labels,
    )


def build_metadata(
    labels,
    summary,
    source_hash,
    source_dataset_id,
    file_path,
):
    """Describe the exact generated label dataset."""

    return {
        "manifest_schema_version": 1,
        "label_definition": get_label_definition(),
        "source_dataset_id": source_dataset_id,
        "source_manifest_sha256": source_hash,

        "partition": "train",
        "partition_start_utc": TRAIN_START,
        "partition_end_utc_exclusive": TRAIN_END,

        "source_candle_count": EXPECTED_TRAIN_CANDLES,
        "excluded_boundary_rows": HORIZON_CANDLES,

        **summary,

        "first_open_time": (
            labels["open_time"].iloc[0].isoformat()
        ),

        "last_open_time": (
            labels["open_time"].iloc[-1].isoformat()
        ),

        "first_prediction_time": (
            labels["prediction_time"].iloc[0].isoformat()
        ),

        "last_target_time": (
            labels["target_time"].iloc[-1].isoformat()
        ),

        "columns": {
            name: str(dtype)
            for name, dtype in labels.dtypes.items()
        },

        "filename": LABEL_FILENAME,

        "file_sha256": calculate_sha256(file_path),

        "file_size_bytes": file_path.stat().st_size,

        "round_trip_verified": True,
        "partition_boundaries_verified": True,

        "feature_columns_created": False,
        "validation_labels_created": False,
        "test_labels_created": False,
    }


def save_training_labels(
    labels,
    summary,
    source_hash,
    source_dataset_id,
):
    """Publish labels safely or verify existing output."""

    if LABEL_DIR.exists():

        print("\nExisting label dataset found.")
        print("Verifying without overwriting...")

        file_path = LABEL_DIR / LABEL_FILENAME

        metadata_path = (
            LABEL_DIR / LABEL_METADATA_FILENAME
        )

        existing_metadata = json.loads(
            metadata_path.read_bytes()
        )

        metadata = build_metadata(
            labels,
            summary,
            source_hash,
            source_dataset_id,
            file_path,
        )

        if existing_metadata != metadata:
            raise LabelValidationError(
                "Existing label manifest does not match."
            )

        verify_parquet_labels(
            file_path,
            labels,
        )

        print("Existing label manifest: MATCHED")
        print("Existing label content: MATCHED")

        return LABEL_DIR

    LABEL_DIR.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Only publish after the entire output passes.
    with tempfile.TemporaryDirectory(
        prefix=".labels-",
        dir=LABEL_DIR.parent,
    ) as temporary_dir:

        staging = Path(temporary_dir) / "train"
        staging.mkdir()

        file_path = staging / LABEL_FILENAME

        write_label_file(
            labels,
            file_path,
        )

        metadata = build_metadata(
            labels,
            summary,
            source_hash,
            source_dataset_id,
            file_path,
        )

        metadata_path = (
            staging / LABEL_METADATA_FILENAME
        )

        with metadata_path.open(
            "x",
            encoding="utf-8",
        ) as file:

            json.dump(
                metadata,
                file,
                indent=2,
                allow_nan=False,
            )

        if LABEL_DIR.exists():
            raise FileExistsError(
                "Label directory already exists."
            )

        staging.rename(LABEL_DIR)

    return LABEL_DIR


def main():

    print("=" * 65)
    print("TradeSense AI - Prediction Label Creation")
    print("=" * 65)

    print(f"Label version: {LABEL_VERSION}")
    print(f"Horizon: {HORIZON_MINUTES} minutes")
    print(f"UP threshold: {UP_THRESHOLD * 100:.2f}%")
    print(f"DOWN threshold: {DOWN_THRESHOLD * 100:.2f}%")

    try:

        manifest_bytes = SOURCE_MANIFEST.read_bytes()

        source_hash = hashlib.sha256(
            manifest_bytes
        ).hexdigest()

        source_manifest = json.loads(
            manifest_bytes
        )

        source_dataset_id = (
            source_manifest["dataset_id"]
        )

        print("\nLoading training partition only...")

        # Reuse the verified Phase 2.1 loader.
        candles = load_training_candles()

        # Detect changes to the source manifest during loading.
        if SOURCE_MANIFEST.read_bytes() != manifest_bytes:
            raise LabelValidationError(
                "Source manifest changed during loading."
            )

        print(f"\nInput candles: {len(candles):,}")

        labels = create_labels(candles)

        summary = verify_training_labels(
            candles,
            labels,
        )

        print("\nMeasured class distribution:")

        for name in CLASS_NAMES:

            count = summary["class_counts"][name]

            pct = summary["class_percentages"][name]

            print(
                f"{name:8s}: "
                f"{count:>8,} "
                f"({pct:.2f}%)"
            )

        print(
            "\nMajority-class baseline: "
            f"{summary['majority_baseline_accuracy_pct']:.2f}%"
        )

        print("\nFirst five label records:")

        print(
            labels.head(5).to_string(index=False)
        )

        print("\nLast label record:")

        print(
            labels.tail(1).to_string(index=False)
        )

        output_dir = save_training_labels(
            labels,
            summary,
            source_hash,
            source_dataset_id,
        )

        print("\n" + "=" * 65)
        print("LABEL CREATION COMPLETED SUCCESSFULLY")
        print("=" * 65)

        print(f"Total labels: {len(labels):,}")
        print(f"Excluded rows: {HORIZON_CANDLES}")
        print("Timestamp horizon verification: PASSED")
        print("Parquet round-trip verification: PASSED")
        print(f"Output: {output_dir}")

        print("\nTraining labels created.")
        print("Validation and test prices were not loaded.")
        print("Original candle files remain unchanged.")
        print("No model was trained.")

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AssertionError,
    ) as error:

        print("\nLABEL CREATION FAILED")
        print(f"Reason: {error}")

        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
