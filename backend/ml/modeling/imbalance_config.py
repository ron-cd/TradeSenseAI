"""Frozen chronological weighting experiment, preceding calibration."""

import pandas as pd


from ml.modeling.model_config import MODELING_VERSION

from ml.modeling.xgboost_initial_config import MODEL_PARAMETERS

from ml.preprocessing.supervised_config import BACKEND


# ============================================================
# Experiment Identity
# ============================================================


EXPERIMENT_VERSION = "imbalance-v1"

REPORT_VERSION = "imbalance-comparison-v1"


EXPECTED_ANALYSIS_ID = (
    "73231bd0a173b589c6f1255a7e66340"
    "e0b1e370ef767c7fb3ddd4561eaa46a2f"
)


# ============================================================
# Internal Chronological Boundaries
# ============================================================


FIT_END = pd.Timestamp(
    "2025-10-01T00:00:00Z"
)


SELECTION_END = pd.Timestamp(
    "2026-01-01T00:00:00Z"
)


CALIBRATION_END = pd.Timestamp(
    "2026-04-01T00:00:00Z"
)


EXPECTED_COUNTS = {

    "fit": 479946,

    "selection": 132465,

    "calibration_reserved": 129585,

    "purged": 30,

}


# ============================================================
# Approved Candidates
# ============================================================


CANDIDATES = (
    "unweighted",
    "balanced",
)


MODEL_FILENAMES = {

    "unweighted": "unweighted.ubj",

    "balanced": "balanced.ubj",

}


REPORT_FILENAME = "imbalance_report.json"


RUN_DIRECTORY = (

    BACKEND

    / "reports"

    / MODELING_VERSION

    / EXPERIMENT_VERSION

)


# ============================================================
# Keep All Original XGBoost Parameters
# ============================================================


# The sole planned difference between candidates is the
# optional sample_weight argument supplied to model.fit().

FIXED_MODEL_PARAMETERS = dict(
    MODEL_PARAMETERS
)