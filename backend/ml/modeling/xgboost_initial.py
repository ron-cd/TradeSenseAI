"""Train, evaluate and verify one immutable development experiment."""

import hashlib
import json
import os
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd

from ml.modeling.baseline_classifiers import validate_model_inputs

from ml.modeling.baseline_metrics import (
    evaluate_predictions,
    probabilities_to_predictions,
    validate_labels,
    validate_probabilities,
)

from ml.modeling.explore_baselines import (
    REPORT_PATH as BASELINE_REPORT_PATH,
    run_baseline_evaluation,
)

from ml.modeling.explore_modeling import validate_development_data

from ml.modeling.model_config import (
    CLASS_IDS,
    CLASS_NAMES,
    EXPECTED_DATASET_ID,
)

from ml.modeling.xgboost_initial_config import (
    EXPECTED_BASELINE_EVALUATION_ID,
    EXPERIMENT_VERSION,
    MODEL_FILENAME,
    MODEL_PARAMETERS,
    RAW_PROBABILITY_ATOL,
    REPORT_FILENAME,
    REPORT_VERSION,
    RUN_DIRECTORY,
)

from ml.preprocessing.dataset_loader import load_development_data

from ml.preprocessing.dataset_registry import (
    canonical_sha256,
    publish_or_verify_json,
)

from ml.preprocessing.feature_storage import fingerprint

from ml.preprocessing.supervised_config import (
    BACKEND,
    MODEL_FEATURE_COLUMNS,
)


IMPLEMENTATION_FILES = (
    "ml/modeling/xgboost_initial_config.py",
    "ml/modeling/xgboost_initial.py",
    "ml/modeling/explore_xgboost.py",
)


COMPARISON_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "directional_macro_f1",
    "log_loss",
    "multiclass_brier_score",
)


def prepare_probabilities(raw, expected_rows):
    """Validate native output, then normalize accepted rounding in float64."""

    raw = np.asarray(raw)

    if expected_rows < 1 or raw.shape != (expected_rows, len(CLASS_IDS)):
        raise ValueError("Unexpected probability shape.")

    if not np.issubdtype(raw.dtype, np.floating):
        raise ValueError("XGBoost probabilities must be floating point.")

    if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError("Probabilities must be finite and inside [0, 1].")

    values = raw.astype(np.float64, copy=True)

    row_sums = values.sum(axis=1, keepdims=True)

    maximum_error = float(
        np.max(np.abs(row_sums - 1.0))
    )

    if maximum_error > RAW_PROBABILITY_ATOL:
        raise ValueError("Raw probability row sums exceed tolerance.")

    normalized = values / row_sums

    normalized = validate_probabilities(
        normalized,
        expected_rows,
    )

    diagnostics = {
        "raw_dtype": str(raw.dtype),

        "maximum_raw_row_sum_error": maximum_error,

        "maximum_normalization_adjustment": float(
            np.max(np.abs(normalized - values))
        ),
    }

    return normalized, diagnostics


def make_model():
    # Import lazily so numerical and storage tests can use an estimator double.
    from xgboost import XGBClassifier

    return XGBClassifier(
        **dict(MODEL_PARAMETERS)
    )


def validate_fitted_model(model):
    booster = model.get_booster()

    rounds = int(
        booster.num_boosted_rounds()
    )

    features = int(
        booster.num_features()
    )

    tree_count = len(
        booster.get_dump()
    )

    configuration = json.loads(
        booster.save_config()
    )["learner"]

    objective = configuration["objective"]["name"]

    number_of_classes = int(
        configuration["learner_model_param"]["num_class"]
    )

    if not np.array_equal(
        model.classes_,
        np.asarray(CLASS_IDS),
    ):
        raise ValueError("Unexpected fitted class order.")

    if tuple(booster.feature_names or ()) != tuple(MODEL_FEATURE_COLUMNS):
        raise ValueError("Unexpected fitted feature order.")

    if features != len(MODEL_FEATURE_COLUMNS) or number_of_classes != 3:
        raise ValueError("Unexpected fitted model dimensions.")

    if rounds != MODEL_PARAMETERS["n_estimators"]:
        raise ValueError("Unexpected number of fitted boosting rounds.")

    if objective != "multi:softprob" or tree_count != rounds * 3:
        raise ValueError("Unexpected multiclass model structure.")

    return {
        "objective": objective,
        "classes": list(CLASS_IDS),
        "feature_count": features,
        "boosting_rounds": rounds,
        "tree_count": tree_count,
    }


def fit_training_model(X_train, y_train):
    validate_model_inputs(X_train)

    if not isinstance(y_train, pd.Series) or str(y_train.dtype) != "int8":
        raise ValueError("Training targets must be an int8 Series.")

    labels = validate_labels(
        y_train,
        name="y_train",
    )

    if len(X_train) != len(labels) or not X_train.index.equals(y_train.index):
        raise ValueError("Training features and targets must be aligned.")

    if not np.array_equal(
        np.unique(labels),
        np.asarray(CLASS_IDS),
    ):
        raise ValueError("Training must contain all three classes.")

    model = make_model()

    model.fit(
        X_train,
        y_train,
    )

    validate_fitted_model(model)

    return model


def array_sha256(values):
    return hashlib.sha256(
        np.ascontiguousarray(values).tobytes()
    ).hexdigest()


def evaluate_model(model, data):
    evaluation = {
        "fitted_model": validate_fitted_model(model),
        "results": {},
        "probability_diagnostics": {},
        "prediction_fingerprints": {},
    }

    partitions = (
        (
            "training",
            data.X_train,
            data.y_train,
        ),
        (
            "validation",
            data.X_val,
            data.y_val,
        ),
    )

    for partition, X, y in partitions:
        validate_model_inputs(X)

        if len(X) != len(y) or not X.index.equals(y.index):
            raise ValueError(
                "Evaluation features and targets are misaligned."
            )

        raw = model.predict_proba(
            X,
            validate_features=True,
            iteration_range=(
                0,
                MODEL_PARAMETERS["n_estimators"],
            ),
        )

        probabilities, diagnostics = prepare_probabilities(
            raw,
            len(X),
        )

        predictions = probabilities_to_predictions(
            probabilities
        )

        evaluation["results"][partition] = evaluate_predictions(
            y,
            predictions,
            probabilities=probabilities,
        )

        evaluation["probability_diagnostics"][partition] = diagnostics

        evaluation["prediction_fingerprints"][partition] = {
            "raw_probabilities_sha256": array_sha256(raw),

            "probabilities_sha256": array_sha256(
                probabilities
            ),

            "predictions_sha256": array_sha256(
                predictions.astype(np.int8)
            ),
        }

    return evaluation


def capture_context():
    # This also verifies the existing source/development artifact chain.
    baseline, _ = run_baseline_evaluation(
        verify_only=True
    )

    if baseline["evaluation_id"] != EXPECTED_BASELINE_EVALUATION_ID:
        raise ValueError(
            "The approved baseline evaluation ID changed."
        )

    if baseline["dataset_id"] != EXPECTED_DATASET_ID:
        raise ValueError(
            "The approved dataset ID changed."
        )

    return {
        "dataset_id": baseline["dataset_id"],

        "baseline_evaluation_id": baseline["evaluation_id"],

        "baseline_report_fingerprint": fingerprint(
            BASELINE_REPORT_PATH
        ),

        "environment": baseline["environment"],

        "baseline_implementation_fingerprints": baseline[
            "implementation_fingerprints"
        ],

        "implementation_fingerprints": {
            name: fingerprint(BACKEND / name)
            for name in IMPLEMENTATION_FILES
        },

        "baseline_validation": {
            name: {
                key: metrics[key]
                for key in COMPARISON_METRICS
            }
            for name, metrics in baseline["results"]["validation"].items()
        },
    }


def require_same_context(expected):
    if capture_context() != expected:
        raise ValueError(
            "Source, baseline, implementation or environment changed."
        )


def make_report(context, evaluation, model_fingerprint):
    report = {
        "report_version": REPORT_VERSION,

        "experiment_version": EXPERIMENT_VERSION,

        "status": "PASSED",

        "context": context,

        "feature_columns": list(MODEL_FEATURE_COLUMNS),

        "class_ids": list(CLASS_IDS),

        "class_names": list(CLASS_NAMES),

        "model_parameters": dict(MODEL_PARAMETERS),

        "probability_policy": {
            "raw_row_sum_atol": RAW_PROBABILITY_ATOL,
            "normalization": "float64_row_sum",
            "prediction_rule": "approved_neutral_first_argmax",
            "calibration_applied": False,
        },

        "training_policy": {
            "fit_partition": "train",
            "validation_used_during_fit": False,
            "early_stopping": False,
            "class_weighting": False,
            "resampling": False,
            "feature_scaling": False,
            "hyperparameter_search": False,
            "test_partition_used": False,
            "performance_gate_applied": False,
        },

        "model_artifact": {
            "filename": MODEL_FILENAME,
            "fingerprint": model_fingerprint,
        },

        "evaluation": evaluation,
    }

    report["evaluation_id"] = canonical_sha256(report)

    return report


def check_layout():
    if not RUN_DIRECTORY.is_dir():
        raise ValueError(
            "Experiment path is not a complete run directory."
        )

    expected = {
        MODEL_FILENAME,
        REPORT_FILENAME,
    }

    actual = {
        path.name
        for path in RUN_DIRECTORY.iterdir()
    }

    if actual != expected:
        raise ValueError(
            "Incomplete or unexpected experiment files; refusing reuse."
        )

    if not all(
        (RUN_DIRECTORY / name).is_file()
        for name in expected
    ):
        raise ValueError(
            "Expected experiment files are missing."
        )


def read_report(path):
    def unique_object(pairs):
        result = {}

        for key, value in pairs:
            if key in result:
                raise ValueError(
                    f"Duplicate JSON key: {key}"
                )

            result[key] = value

        return result

    report = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=unique_object,
    )

    if not isinstance(report, dict):
        raise ValueError(
            "The report must be a JSON object."
        )

    # Reject non-finite JSON numbers.
    canonical_sha256(report)

    return report


def run_initial_xgboost(
    *,
    verify_only=False,
    retrain_check=False,
):
    if retrain_check and not verify_only:
        raise ValueError(
            "--retrain-check requires --verify-only."
        )

    existing = RUN_DIRECTORY.exists()

    if verify_only and not existing:
        raise FileNotFoundError(
            "No existing XGBoost experiment to verify."
        )

    if existing:
        check_layout()

    print(
        "Verifying approved baseline and development provenance...",
        flush=True,
    )

    context = capture_context()

    data = load_development_data()

    validate_development_data(data)

    if data.dataset_id != EXPECTED_DATASET_ID:
        raise ValueError(
            "Unexpected development dataset ID."
        )

    model_path = RUN_DIRECTORY / MODEL_FILENAME

    report_path = RUN_DIRECTORY / REPORT_FILENAME

    if existing:
        before = {
            name: fingerprint(RUN_DIRECTORY / name)
            for name in (
                MODEL_FILENAME,
                REPORT_FILENAME,
            )
        }

        report = read_report(report_path)

        payload = {
            key: value
            for key, value in report.items()
            if key != "evaluation_id"
        }

        if canonical_sha256(payload) != report.get("evaluation_id"):
            raise ValueError(
                "Stored report identity mismatch."
            )

        if (
            report.get("report_version") != REPORT_VERSION
            or report.get("experiment_version") != EXPERIMENT_VERSION
        ):
            raise ValueError(
                "Stored experiment version mismatch."
            )

        if report.get("context") != context:
            raise ValueError(
                "Stored experiment provenance mismatch."
            )

        if report.get("model_parameters") != dict(MODEL_PARAMETERS):
            raise ValueError(
                "Stored experiment configuration mismatch."
            )

        expected_artifact = {
            "filename": MODEL_FILENAME,
            "fingerprint": before[MODEL_FILENAME],
        }

        if report.get("model_artifact") != expected_artifact:
            raise ValueError(
                "Stored model checksum mismatch."
            )

        print(
            "Recomputing predictions from the stored model...",
            flush=True,
        )

        model = make_model()

        model.load_model(model_path)

        evaluation = evaluate_model(
            model,
            data,
        )

        expected = make_report(
            context,
            evaluation,
            before[MODEL_FILENAME],
        )

        if expected != report:
            raise ValueError(
                "Stored report does not match recomputed evaluation."
            )

        if retrain_check:
            print(
                "Fitting a fresh model for the explicit retraining check...",
                flush=True,
            )

            fresh = fit_training_model(
                data.X_train,
                data.y_train,
            )

            if evaluate_model(fresh, data) != evaluation:
                raise ValueError(
                    "Same-runtime retraining predictions differ."
                )

        require_same_context(context)

        after = {
            name: fingerprint(RUN_DIRECTORY / name)
            for name in (
                MODEL_FILENAME,
                REPORT_FILENAME,
            )
        }

        if after != before:
            raise ValueError(
                "Stored experiment files changed during verification."
            )

        status = "VERIFIED" if verify_only else "REUSED"

        return report, status

    print(
        "Fitting the fixed XGBoost model on training data only...",
        flush=True,
    )

    model = fit_training_model(
        data.X_train,
        data.y_train,
    )

    evaluation = evaluate_model(
        model,
        data,
    )

    RUN_DIRECTORY.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".xgboost-stage-",
        dir=RUN_DIRECTORY.parent,
    ) as temporary:
        staged_model = Path(temporary) / MODEL_FILENAME

        model.save_model(staged_model)

        model_fingerprint = fingerprint(
            staged_model
        )

        restored = make_model()

        restored.load_model(staged_model)

        if evaluate_model(restored, data) != evaluation:
            raise ValueError(
                "Model save/load prediction verification failed."
            )

        if fingerprint(staged_model) != model_fingerprint:
            raise ValueError(
                "Staged model changed during round-trip verification."
            )

        report = make_report(
            context,
            evaluation,
            model_fingerprint,
        )

        require_same_context(context)

        # Exclusive directory creation prevents replacement of another run.
        # The report is published last.
        # Interrupted partial runs are rejected on subsequent execution.
        RUN_DIRECTORY.mkdir(
            exist_ok=False
        )

        os.link(
            staged_model,
            model_path,
        )

        publish_or_verify_json(
            report_path,
            report,
        )

    return report, "CREATED"