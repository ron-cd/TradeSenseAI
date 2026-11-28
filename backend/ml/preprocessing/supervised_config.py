
from pathlib import Path

from types import MappingProxyType


from app.features.feature_pipeline import (
    FEATURE_COLUMNS,
)


from ml.preprocessing.partition_config import (
    PARTITION_VERSION,
)

from ml.preprocessing.leakage_audit import (
    AUDIT_VERSION,
)


# ============================================================
# Dataset Version
# ============================================================


SUPERVISED_VERSION = "supervised-v1"

FEATURE_VERSION = "feature-v1"

LABEL_VERSION = "label-v1"

MANIFEST_VERSION = 1


# ============================================================
# Approved Column Schema
# ============================================================


MODEL_FEATURE_COLUMNS = tuple(
    FEATURE_COLUMNS
)


TIMESTAMP_COLUMNS = (

    "open_time",

    "prediction_time",

    "target_time",

)


TARGET_COLUMN = "label_id"


SUPERVISED_COLUMNS = (

    *TIMESTAMP_COLUMNS,

    *MODEL_FEATURE_COLUMNS,

    TARGET_COLUMN,

)


# ============================================================
# Approved Data Types
# ============================================================


TIMESTAMP_DTYPE = "datetime64[us, UTC]"

FEATURE_DTYPE = "float64"

TARGET_DTYPE = "int8"

PARQUET_COMPRESSION = "zstd"


# ============================================================
# Verified Training Class Distribution
# ============================================================


EXPECTED_TRAIN_CLASS_COUNTS = MappingProxyType({

    "DOWN": 53413,

    "NEUTRAL": 635368,

    "UP": 53245,

})


CLASS_NAMES = (

    "DOWN",

    "NEUTRAL",

    "UP",

)


# ============================================================
# Project Paths
# ============================================================


BACKEND = Path(__file__).resolve().parents[2]


SUPERVISED_ROOT = (

    BACKEND

    / "data"

    / "processed"

    / "supervised"

    / SUPERVISED_VERSION

)


TRAIN_DESTINATION = (

    SUPERVISED_ROOT

    / "train"

)


TRAIN_FILENAME = "train_supervised.parquet"

MANIFEST_FILENAME = "supervised_manifest.json"


AUDIT_REPORT_PATH = (

    BACKEND

    / "reports"

    / PARTITION_VERSION

    / "leakage_audit.json"

)


# ============================================================
# Configuration Safeguards
# ============================================================


if len(MODEL_FEATURE_COLUMNS) != 28:

    raise RuntimeError(
        "Expected exactly 28 approved model features."
    )


if len(SUPERVISED_COLUMNS) != 32:

    raise RuntimeError(
        "Expected exactly 32 supervised columns."
    )


if len(set(SUPERVISED_COLUMNS)) != len(SUPERVISED_COLUMNS):

    raise RuntimeError(
        "Duplicate supervised column names."
    )
