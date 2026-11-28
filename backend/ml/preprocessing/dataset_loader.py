from dataclasses import dataclass


import pandas as pd


from ml.preprocessing.partition_config import (
    TRAIN,
    VALIDATION,
)


from ml.preprocessing.supervised_config import (
    TIMESTAMP_COLUMNS,
)


from ml.preprocessing.explore_supervised import (
    load_supervised_training,
)


from ml.preprocessing.explore_heldout import (
    load_supervised_validation,
)


from ml.preprocessing.supervised_dataset import (
    extract_xy,
)


from ml.preprocessing.dataset_registry import (
    require_development_partition,
    load_registry,
    verify_partition_files,
    verify_links,
)


# ============================================================
# Model-Development Dataset Container
# ============================================================


@dataclass(frozen=True)
class DevelopmentData:

    dataset_id: str

    X_train: pd.DataFrame

    y_train: pd.Series

    X_val: pd.DataFrame

    y_val: pd.Series

    train_timestamps: pd.DataFrame

    validation_timestamps: pd.DataFrame


# ============================================================
# Development-Only Provenance Verification
# ============================================================


def development_snapshot():

    registry = load_registry()


    training_manifest = verify_partition_files(

        TRAIN

    )


    validation_manifest = verify_partition_files(

        VALIDATION

    )


    # Deliberately omit the test manifest.

    verify_links(

        training_manifest,

        validation_manifest,

    )


    return {

        "registry": registry,

        "training_manifest": training_manifest,

        "validation_manifest": validation_manifest,

    }


# ============================================================
# Ensure Development Inputs Remain Unchanged
# ============================================================


def require_unchanged_development(before):

    after = development_snapshot()


    if before != after:

        raise ValueError(
            "Development inputs changed during loading."
        )


# ============================================================
# Internal Development Partition Loading
# ============================================================


def _load_frame(partition):

    require_development_partition(partition)


    if partition == TRAIN:

        return load_supervised_training()


    if partition == VALIDATION:

        return load_supervised_validation()


    raise ValueError(
        "Unsupported development partition."
    )


# ============================================================
# Public Development Partition Loader
# ============================================================


def load_development_partition(partition):

    # Reject unauthorized access before any file I/O.

    require_development_partition(partition)


    before = development_snapshot()


    frame = _load_frame(partition)


    require_unchanged_development(before)


    return frame


# ============================================================
# Public Single-Partition X/y Loader
# ============================================================


def load_development_xy(partition):

    require_development_partition(partition)


    frame = load_development_partition(

        partition

    )


    return extract_xy(

        frame,

        partition,

    )


# ============================================================
# Timestamp Metadata Extraction
# ============================================================


def extract_timestamps(frame):

    return (

        frame.loc[:, list(TIMESTAMP_COLUMNS)]

        .reset_index(drop=True)

        .copy()

    )


# ============================================================
# Unified Development Dataset Loader
# ============================================================


def load_development_data():

    # Only the global registry, training and validation
    # provenance are checked during this operation.

    before = development_snapshot()


    train = _load_frame(TRAIN)

    validation = _load_frame(VALIDATION)


    # --------------------------------------------------------
    # Extract strictly approved numerical model inputs
    # --------------------------------------------------------

    X_train, y_train = extract_xy(

        train,

        TRAIN,

    )


    X_val, y_val = extract_xy(

        validation,

        VALIDATION,

    )


    # --------------------------------------------------------
    # Preserve separate chronological metadata
    # --------------------------------------------------------

    train_timestamps = extract_timestamps(

        train

    )


    validation_timestamps = extract_timestamps(

        validation

    )


    if len(train_timestamps) != len(X_train):

        raise ValueError(
            "Training timestamp alignment mismatch."
        )


    if len(validation_timestamps) != len(X_val):

        raise ValueError(
            "Validation timestamp alignment mismatch."
        )


    # --------------------------------------------------------
    # Reverify inputs before returning model-ready data
    # --------------------------------------------------------

    require_unchanged_development(before)


    return DevelopmentData(

        dataset_id=before["registry"]["dataset_id"],

        X_train=X_train,

        y_train=y_train,

        X_val=X_val,

        y_val=y_val,

        train_timestamps=train_timestamps,

        validation_timestamps=validation_timestamps,

    )