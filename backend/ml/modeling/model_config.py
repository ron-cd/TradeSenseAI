from types import MappingProxyType


# ============================================================
# Model Development Configuration
# ============================================================


MODELING_VERSION = "modeling-v1"

RANDOM_SEED = 42

NUM_CLASSES = 3

EXPECTED_FEATURE_COUNT = 28


CLASS_IDS = (
    0,
    1,
    2,
)


CLASS_NAMES = (
    "DOWN",
    "NEUTRAL",
    "UP",
)


# ============================================================
# Approved Dataset Identity
# ============================================================


EXPECTED_DATASET_ID = (
    "3918ba0a65d9493fa07d44ff1b2429325"
    "71b92425f6557ec23beb2ded4cfcd5a"
)


EXPECTED_TRAIN_ROWS = 742026

EXPECTED_VALIDATION_ROWS = 131025


# ============================================================
# Protected Preprocessing Environment
# ============================================================


EXPECTED_PYTHON_VERSION = "3.14.4"


PROTECTED_PACKAGES = MappingProxyType({

    "numpy": "2.5.5",

    "pandas": "3.1.1",

    "pyarrow": "26.0.1",

})


# ============================================================
# Approved Phase 3.1 Modeling Dependencies
# ============================================================


MODEL_PACKAGES = MappingProxyType({

    "xgboost": "3.4.1",

    "scikit-learn": "1.9.1",

    "scipy": "1.18.1",

})


# ============================================================
# Multiclass Learning Objective
# ============================================================


MODEL_OBJECTIVE = "multi:softprob"

MODEL_EVAL_METRIC = "mlogloss"


# ============================================================
# Execution Defaults
# ============================================================


MODEL_DEVICE = "cpu"

MODEL_TREE_METHOD = "hist"


# ============================================================
# Synthetic Smoke Test Configuration
# ============================================================


SYNTHETIC_ROWS = 90


SMOKE_TEST_PARAMETERS = MappingProxyType({

    "objective": MODEL_OBJECTIVE,

    "eval_metric": MODEL_EVAL_METRIC,

    "num_class": NUM_CLASSES,

    "n_estimators": 4,

    "max_depth": 2,

    "learning_rate": 0.2,

    "tree_method": MODEL_TREE_METHOD,

    "device": MODEL_DEVICE,

    "random_state": RANDOM_SEED,

    "n_jobs": 1,

})