"""Fixed configuration for the first real-data XGBoost experiment."""

from types import MappingProxyType

from ml.modeling.model_config import MODELING_VERSION, RANDOM_SEED
from ml.preprocessing.supervised_config import BACKEND


EXPERIMENT_VERSION = "xgboost-initial-v1"

REPORT_VERSION = "xgboost-evaluation-v1"


EXPECTED_BASELINE_EVALUATION_ID = (
    "fc0db708274b659417296b86c34690653eb2f64c50c0d662e206ac44f646c543"
)


RUN_DIRECTORY = (
    BACKEND
    / "reports"
    / MODELING_VERSION
    / EXPERIMENT_VERSION
)

MODEL_FILENAME = "model.ubj"

REPORT_FILENAME = "xgboost_evaluation.json"


RAW_PROBABILITY_ATOL = 1e-6


MODEL_PARAMETERS = MappingProxyType(
    {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",

        "booster": "gbtree",
        "tree_method": "hist",
        "device": "cpu",

        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "gamma": 0.0,

        "subsample": 1.0,
        "colsample_bytree": 1.0,

        "reg_alpha": 0.0,
        "reg_lambda": 1.0,

        "max_bin": 256,

        "num_parallel_tree": 1,
        "multi_strategy": "one_output_per_tree",

        "random_state": RANDOM_SEED,
        "n_jobs": 1,

        "validate_parameters": True,
    }
)