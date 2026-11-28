
import json

import platform

from pathlib import Path


import numpy as np

import pandas as pd

import pyarrow as pa

import pyarrow.parquet as pq


from app.features.feature_pipeline import (
    extract_model_inputs,
)


from ml.preprocessing.partition_config import (
    TRAIN,
    PARTITIONS,

    CANDLE_INTERVAL,
    PREDICTION_HORIZON,
    FIRST_READY_OPEN,

    expected_counts,
)


from ml.preprocessing.dataset_split import (
    validate_timeline,
    build_partition_plan,
    verify_feature_timestamps,
)


from ml.preprocessing.leakage_audit import (
    LABEL_COLUMNS,
    audit_labels,
    require_same_times,
)


from ml.preprocessing.feature_storage import (
    fingerprint,
)


from ml.preprocessing.supervised_config import (
    SUPERVISED_VERSION,
    FEATURE_VERSION,
    LABEL_VERSION,
    PARTITION_VERSION,
    AUDIT_VERSION,
    MANIFEST_VERSION,

    MODEL_FEATURE_COLUMNS,
    TIMESTAMP_COLUMNS,
    TARGET_COLUMN,
    SUPERVISED_COLUMNS,

    TIMESTAMP_DTYPE,
    FEATURE_DTYPE,
    TARGET_DTYPE,
    PARQUET_COMPRESSION,

    CLASS_NAMES,
    EXPECTED_TRAIN_CLASS_COUNTS,
    MANIFEST_FILENAME,
)


# ============================================================
# Class Distribution
# ============================================================


def class_counts(frame):

    return {

        name: int(
            (frame[TARGET_COLUMN] == class_id).sum()
        )

        for class_id, name in enumerate(
            CLASS_NAMES
        )

    }


# ============================================================
# Complete Supervised Dataset Validation
# ============================================================


def validate_supervised(frame, partition):

    if partition not in PARTITIONS:

        raise ValueError(
            "Unapproved supervised partition."
        )


    validate_timeline(frame)


    if tuple(frame.columns) != SUPERVISED_COLUMNS:

        raise ValueError(
            "Unexpected supervised column schema."
        )


    expected = expected_counts(partition)


    if frame.shape != (
        expected["supervised"],
        len(SUPERVISED_COLUMNS),
    ):

        raise ValueError(
            "Unexpected supervised dataset shape."
        )


    # --------------------------------------------------------
    # Verify exact numerical data types
    # --------------------------------------------------------

    for column in TIMESTAMP_COLUMNS:

        if str(frame[column].dtype) != TIMESTAMP_DTYPE:

            raise ValueError(
                f"Incorrect timestamp dtype: {column}"
            )


    for column in MODEL_FEATURE_COLUMNS:

        if str(frame[column].dtype) != FEATURE_DTYPE:

            raise ValueError(
                f"Incorrect feature dtype: {column}"
            )


    if str(frame[TARGET_COLUMN].dtype) != TARGET_DTYPE:

        raise ValueError(
            "Incorrect target dtype."
        )


    # --------------------------------------------------------
    # Missing and non-finite values
    # --------------------------------------------------------

    if frame.isna().any().any():

        raise ValueError(
            "Missing supervised values."
        )


    values = frame[
        list(MODEL_FEATURE_COLUMNS)
    ].to_numpy()


    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite supervised features."
        )


    if not frame[TARGET_COLUMN].isin(
        [0, 1, 2]
    ).all():

        raise ValueError(
            "Invalid supervised target IDs."
        )


    # --------------------------------------------------------
    # Verify complete expected reference timestamps
    # --------------------------------------------------------

    start = max(

        partition.start,

        FIRST_READY_OPEN,

    )


    end = (

        partition.end

        - PREDICTION_HORIZON

    )


    expected_times = pd.Series(

        pd.date_range(

            start,

            end,

            freq="min",

            inclusive="left",

        ).as_unit("us")

    )


    require_same_times(

        frame["open_time"],

        expected_times,

        "Supervised reference timestamps",

    )


    # --------------------------------------------------------
    # Verify prediction and target timestamps
    # --------------------------------------------------------

    expected_prediction = (

        expected_times

        + CANDLE_INTERVAL

    )


    expected_target = (

        expected_prediction

        + PREDICTION_HORIZON

    )


    require_same_times(

        frame["prediction_time"],

        expected_prediction,

        "Supervised prediction timestamps",

    )


    require_same_times(

        frame["target_time"],

        expected_target,

        "Supervised target timestamps",

    )


    if (
        frame["target_time"] > partition.end
    ).any():

        raise ValueError(
            "Supervised target crosses partition boundary."
        )


    # --------------------------------------------------------
    # Verify the audited training class distribution
    # --------------------------------------------------------

    if partition == TRAIN:

        if (
            class_counts(frame)
            != EXPECTED_TRAIN_CLASS_COUNTS
        ):

            raise ValueError(
                "Training class distribution mismatch."
            )


# ============================================================
# Strict Feature-Label Alignment
# ============================================================


def build_supervised(
    candles,
    features,
    labels,
    partition,
):
    """Construct a supervised dataset for one approved partition."""

    # --------------------------------------------------------
    # Validate source candle coverage
    # --------------------------------------------------------

    plan = build_partition_plan(

        candles,

        partition,

    )


    # Require candles belonging to this partition only.
    # Earlier indicator context must already have been
    # handled during feature generation.

    require_same_times(

        candles["open_time"],

        plan["open_time"],

        "Source candle coverage",

    )


    # --------------------------------------------------------
    # Verify original feature schema and coverage
    # --------------------------------------------------------

    expected_feature_schema = (

        "open_time",

        *MODEL_FEATURE_COLUMNS,

    )


    if tuple(features.columns) != expected_feature_schema:

        raise ValueError(
            "Unexpected source feature schema."
        )


    verify_feature_timestamps(

        features,

        partition,

    )


    # Reuse the existing strict production feature validator.

    extract_model_inputs(features)


    # --------------------------------------------------------
    # Independently verify the supplied labels
    # --------------------------------------------------------

    if (
        not labels.columns.is_unique
        or set(labels.columns) != set(LABEL_COLUMNS)
    ):

        raise ValueError(
            "Unexpected source label schema."
        )


    audit_labels(

        candles,

        labels,

    )


    # --------------------------------------------------------
    # Establish exact expected eligibility
    # --------------------------------------------------------

    feature_times = plan.loc[

        plan["feature_eligible"],

        "open_time",

    ]


    label_times = plan.loc[

        plan["label_eligible"],

        "open_time",

    ]


    supervised_plan = (

        plan.loc[plan["supervised_eligible"]]

        .reset_index(drop=True)

    )


    supervised_times = (

        supervised_plan["open_time"]

    )


    require_same_times(

        features["open_time"],

        feature_times,

        "Complete source feature coverage",

    )


    require_same_times(

        labels["open_time"],

        label_times,

        "Complete source label coverage",

    )


    # --------------------------------------------------------
    # Select the approved supervised observations
    # --------------------------------------------------------

    selected_features = features.loc[

        features["open_time"].isin(
            supervised_times
        )

    ].copy()


    selected_labels = labels.loc[

        labels["open_time"].isin(
            supervised_times
        ),

        [

            *TIMESTAMP_COLUMNS,

            TARGET_COLUMN,

        ],

    ].copy()


    require_same_times(

        selected_features["open_time"],

        supervised_times,

        "Selected supervised features",

    )


    require_same_times(

        selected_labels["open_time"],

        supervised_times,

        "Selected supervised labels",

    )


    # --------------------------------------------------------
    # Perform the one-to-one timestamp join
    # --------------------------------------------------------

    joined = selected_features.merge(

        selected_labels,

        on="open_time",

        how="inner",

        sort=False,

        validate="one_to_one",

    )


    joined = (

        joined.loc[:, list(SUPERVISED_COLUMNS)]

        .reset_index(drop=True)

    )


    require_same_times(

        joined["open_time"],

        supervised_times,

        "Joined supervised timestamps",

    )


    # --------------------------------------------------------
    # Apply the approved storage data types
    # --------------------------------------------------------

    for column in TIMESTAMP_COLUMNS:

        joined[column] = (

            joined[column]

            .dt.as_unit("us")

        )


    # Validate target IDs before narrowing to int8.
    # This prevents invalid values from wrapping around.

    if not joined[TARGET_COLUMN].isin(
        [0, 1, 2]
    ).all():

        raise ValueError(
            "Invalid target IDs before conversion."
        )


    joined[TARGET_COLUMN] = (

        joined[TARGET_COLUMN]

        .astype(TARGET_DTYPE)

    )


    # Do not cast feature values.
    # The original feature-v1 precision must be preserved.

    validate_supervised(

        joined,

        partition,

    )


    return joined


# ============================================================
# Model Input and Target Extraction
# ============================================================


def extract_xy(frame, partition):

    validate_supervised(

        frame,

        partition,

    )


    # The original extractor accepts feature-v1's
    # schema: open_time followed by 28 features.

    feature_frame = frame.loc[:, [

        "open_time",

        *MODEL_FEATURE_COLUMNS,

    ]]


    X = (

        extract_model_inputs(feature_frame)

        .reset_index(drop=True)

        .copy()

    )


    y = (

        frame[TARGET_COLUMN]

        .reset_index(drop=True)

        .copy()

    )


    if tuple(X.columns) != MODEL_FEATURE_COLUMNS:

        raise ValueError(
            "Unexpected model input columns."
        )


    pd.testing.assert_frame_equal(

        X,

        frame.loc[:, list(MODEL_FEATURE_COLUMNS)]
        .reset_index(drop=True),

        check_exact=True,

    )


    if len(X) != len(y):

        raise ValueError(
            "Model input and target length mismatch."
        )


    return X, y


# ============================================================
# Runtime Provenance
# ============================================================


def runtime_versions():

    return {

        "python": platform.python_version(),

        "numpy": np.__version__,

        "pandas": pd.__version__,

        "pyarrow": pa.__version__,

    }


# ============================================================
# Expected Physical Parquet Schema
# ============================================================


def expected_arrow_schema():

    fields = []


    for column in TIMESTAMP_COLUMNS:

        fields.append(

            pa.field(

                column,

                pa.timestamp("us", tz="UTC"),

            )

        )


    for column in MODEL_FEATURE_COLUMNS:

        fields.append(

            pa.field(

                column,

                pa.float64(),

            )

        )


    fields.append(

        pa.field(

            TARGET_COLUMN,

            pa.int8(),

        )

    )


    return pa.schema(fields)


# ============================================================
# Physical Parquet Verification
# ============================================================


def verify_physical_parquet(path):

    parquet = pq.ParquetFile(path)


    try:

        if not parquet.schema_arrow.equals(

            expected_arrow_schema(),

            check_metadata=False,

        ):

            raise ValueError(
                "Unexpected physical Parquet schema."
            )


        if parquet.metadata.num_row_groups == 0:

            raise ValueError(
                "Parquet file has no row groups."
            )


        for row in range(
            parquet.metadata.num_row_groups
        ):

            group = parquet.metadata.row_group(row)


            for column in range(
                group.num_columns
            ):

                compression = (

                    group.column(column)

                    .compression

                    .lower()

                )


                if compression != PARQUET_COMPRESSION:

                    raise ValueError(
                        "Unexpected Parquet compression."
                    )


    finally:

        parquet.close()


# ============================================================
# Supervised Dataset Manifest
# ============================================================


def build_manifest(
    frame,
    partition,
    parquet_path,
    inputs,
):

    validate_supervised(

        frame,

        partition,

    )


    counts = expected_counts(partition)


    manifest = {

        "manifest_version": MANIFEST_VERSION,

        "supervised_version": SUPERVISED_VERSION,

        "feature_version": FEATURE_VERSION,

        "label_version": LABEL_VERSION,

        "partition_version": PARTITION_VERSION,

        "audit_version": AUDIT_VERSION,

        "symbol": "BTCUSDT",

        "market": "spot",

        "interval": "1m",

        "partition": partition.name,

        "partition_start": str(partition.start),

        "partition_end_exclusive": str(partition.end),

        "rows": int(len(frame)),

        "columns": list(SUPERVISED_COLUMNS),

        "feature_columns": list(MODEL_FEATURE_COLUMNS),

        "feature_count": len(MODEL_FEATURE_COLUMNS),

        "target_column": TARGET_COLUMN,

        "dtypes": {

            column: str(dtype)

            for column, dtype in frame.dtypes.items()

        },

        "feature_rows_excluded": (

            counts["features"]

            - counts["supervised"]

        ),

        "label_rows_excluded": (

            counts["labels"]

            - counts["supervised"]

        ),

        "first_open_time": str(
            frame["open_time"].iloc[0]
        ),

        "last_open_time": str(
            frame["open_time"].iloc[-1]
        ),

        "first_prediction_time": str(
            frame["prediction_time"].iloc[0]
        ),

        "last_target_time": str(
            frame["target_time"].iloc[-1]
        ),

        "compression": PARQUET_COMPRESSION,

        "runtime": runtime_versions(),

        "input_fingerprints": inputs,

        "artifact": {

            "filename": Path(parquet_path).name,

            **fingerprint(parquet_path),

        },

    }


    # Do not expose held-out class distributions
    # in the general storage manifest.

    if partition == TRAIN:

        counts = class_counts(frame)


        manifest["class_counts"] = counts


        manifest["majority_class_baseline"] = (

            max(counts.values())

            / len(frame)

        )


    return manifest


# ============================================================
# Write Dataset to a New Staging Directory
# ============================================================


def write_supervised(
    frame,
    partition,
    directory,
    filename,
    inputs,
):

    directory = Path(directory)


    validate_supervised(

        frame,

        partition,

    )


    parquet_path = directory / filename

    manifest_path = directory / MANIFEST_FILENAME


    if parquet_path.exists() or manifest_path.exists():

        raise FileExistsError(
            "Refusing to overwrite existing dataset files."
        )


    frame.to_parquet(

        parquet_path,

        engine="pyarrow",

        compression=PARQUET_COMPRESSION,

        index=False,

    )


    verify_physical_parquet(parquet_path)


    manifest = build_manifest(

        frame,

        partition,

        parquet_path,

        inputs,

    )


    # Exclusive creation prevents accidental replacement.

    with manifest_path.open(

        "x",

        encoding="utf-8",

    ) as handle:

        json.dump(

            manifest,

            handle,

            indent=4,

            allow_nan=False,

        )


# ============================================================
# Verify Permanent Dataset and Manifest
# ============================================================


def verify_supervised(
    partition,
    directory,
    filename,
    inputs,
    *,
    expected_frame=None,
):

    directory = Path(directory)


    parquet_path = directory / filename

    manifest_path = directory / MANIFEST_FILENAME


    if not parquet_path.is_file():

        raise FileNotFoundError(parquet_path)


    if not manifest_path.is_file():

        raise FileNotFoundError(manifest_path)


    with manifest_path.open(
        encoding="utf-8"
    ) as handle:

        recorded = json.load(handle)


    if recorded.get("artifact") != {

        "filename": filename,

        **fingerprint(parquet_path),

    }:

        raise ValueError(
            "Supervised artifact fingerprint mismatch."
        )


    if recorded.get("input_fingerprints") != inputs:

        raise ValueError(
            "Supervised input provenance mismatch."
        )


    verify_physical_parquet(parquet_path)


    frame = pd.read_parquet(

        parquet_path,

        engine="pyarrow",

    )


    validate_supervised(

        frame,

        partition,

    )


    actual_manifest = build_manifest(

        frame,

        partition,

        parquet_path,

        inputs,

    )


    if recorded != actual_manifest:

        raise ValueError(
            "Supervised manifest mismatch."
        )


    if expected_frame is not None:

        pd.testing.assert_frame_equal(

            frame,

            expected_frame.reset_index(drop=True),

            check_exact=True,

        )


    return frame, recorded
