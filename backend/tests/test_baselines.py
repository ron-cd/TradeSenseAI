from types import SimpleNamespace


import numpy as np

import pandas as pd

import pytest


from ml.modeling.model_config import (
    EXPECTED_DATASET_ID,
)


from ml.preprocessing.supervised_config import (
    MODEL_FEATURE_COLUMNS,
)


from ml.modeling.baseline_metrics import (
    validate_labels,
    validate_probabilities,
    probabilities_to_predictions,
    multiclass_brier_score,
    evaluate_predictions,
)


from ml.modeling.baseline_classifiers import (
    BASELINE_NAMES,
    fit_class_prior,
    predict_majority,
    predict_uniform,
    predict_class_prior,
    predict_momentum,
    validate_model_inputs,
    evaluate_partition,
    evaluate_baselines,
)


from ml.modeling import (
    explore_modeling,
    explore_baselines,
)


from ml.preprocessing.dataset_registry import (
    canonical_sha256,
)


# ============================================================
# Synthetic Feature Matrix Helper
# ============================================================


def make_X(returns):

    X = pd.DataFrame(

        np.zeros(
            (len(returns), len(MODEL_FEATURE_COLUMNS)),
            dtype=np.float64,
        ),

        columns=list(MODEL_FEATURE_COLUMNS),

    )


    X["return_15"] = np.asarray(
        returns,
        dtype=np.float64,
    )


    return X


def make_y(values):

    return pd.Series(
        values,
        dtype="int8",
        name="label_id",
    )


# ============================================================
# Known Classification Metric Results
# ============================================================


def test_known_classification_metrics():

    actual = np.array([
        0, 0, 1, 1, 2, 2,
    ])


    predicted = np.array([
        0, 1, 1, 1, 0, 2,
    ])


    result = evaluate_predictions(
        actual,
        predicted,
    )


    assert result["confusion_matrix"] == [

        [1, 1, 0],

        [0, 2, 0],

        [1, 0, 1],

    ]


    assert result["correct_predictions"] == 4


    assert result["accuracy"] == pytest.approx(
        4 / 6
    )


    assert result["balanced_accuracy"] == pytest.approx(
        (0.5 + 1.0 + 0.5) / 3
    )


    assert result["macro_f1"] == pytest.approx(
        (0.5 + 0.8 + 2 / 3) / 3
    )


    assert result["directional_macro_f1"] == pytest.approx(
        (0.5 + 2 / 3) / 2
    )


    assert result["per_class"]["DOWN"]["precision"] == 0.5


    assert result["per_class"]["NEUTRAL"]["recall"] == 1.0


    assert result["log_loss"] is None


    assert result["multiclass_brier_score"] is None


# ============================================================
# Missing Class Behavior
# ============================================================


def test_missing_classes():

    result = evaluate_predictions(
        np.array([0, 0]),
        np.array([0, 0]),
    )


    assert result["accuracy"] == 1.0


    assert result["balanced_accuracy"] == 1.0


    assert result["macro_f1"] == pytest.approx(
        1 / 3
    )


    assert result["per_class"]["UP"]["support"] == 0


    assert result["per_class"]["UP"]["f1"] == 0.0


    assert np.asarray(
        result["confusion_matrix"]
    ).shape == (3, 3)


# ============================================================
# Invalid Classification Labels
# ============================================================


@pytest.mark.parametrize(

    "values",

    [

        np.array([], dtype=np.int64),

        np.array([0.0, 1.5, 2.0]),

        np.array([0, 1, 3]),

        np.array([[0, 1, 2]]),

    ],

)
def test_invalid_labels(values):

    with pytest.raises(ValueError):

        validate_labels(
            values,
            name="Synthetic labels",
        )


# ============================================================
# Reject Mismatched Label Lengths
# ============================================================


def test_mismatched_label_lengths():

    with pytest.raises(
        ValueError,
        match="lengths differ",
    ):

        evaluate_predictions(
            np.array([0, 1, 2]),
            np.array([0, 1]),
        )


# ============================================================
# Invalid Probability Matrices
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "shape",

        "nan",

        "negative",

        "above_one",

        "incorrect_sum",

    ],

)
def test_invalid_probability_matrix(problem):

    probabilities = np.array([

        [0.2, 0.6, 0.2],

        [0.2, 0.3, 0.5],

    ])


    if problem == "shape":

        probabilities = probabilities[:, :2]


    elif problem == "nan":

        probabilities[0, 0] = np.nan


    elif problem == "negative":

        probabilities[0] = [

            -0.1,

            0.6,

            0.5,

        ]


    elif problem == "above_one":

        probabilities[0] = [

            0.0,

            1.1,

            0.0,

        ]


    elif problem == "incorrect_sum":

        probabilities[0] = [

            0.2,

            0.2,

            0.2,

        ]


    with pytest.raises(ValueError):

        validate_probabilities(
            probabilities,
            expected_rows=2,
        )


# ============================================================
# Reject Predictions Inconsistent With Probabilities
# ============================================================


def test_probability_prediction_mismatch():

    with pytest.raises(
        ValueError,
        match="argmax",
    ):

        evaluate_predictions(

            np.array([1]),

            np.array([0]),

            probabilities=np.array([

                [0.1, 0.8, 0.1],

            ]),

        )


# ============================================================
# Known Uniform Probability Metrics
# ============================================================


def test_uniform_probability_metrics():

    actual = np.array([
        0, 1, 2,
    ])


    predicted, probabilities = predict_uniform(
        len(actual)
    )


    np.testing.assert_array_equal(

        predicted,

        np.array([1, 1, 1]),

    )


    result = evaluate_predictions(

        actual,

        predicted,

        probabilities=probabilities,

    )


    assert result["log_loss"] == pytest.approx(
        np.log(3)
    )


    assert result["multiclass_brier_score"] == pytest.approx(
        2 / 3
    )


    assert result["balanced_accuracy"] == pytest.approx(
        1 / 3
    )


# ============================================================
# Perfect Probability Predictions
# ============================================================


def test_perfect_brier_score():

    actual = np.array([
        0, 1, 2,
    ])


    probabilities = np.eye(3)


    score = multiclass_brier_score(

        actual,

        probabilities,

    )


    assert score == 0.0


# ============================================================
# Explicit Probability Tie-Breaking
# ============================================================


def test_probability_tie_breaking():

    probabilities = np.array([

        [1 / 3, 1 / 3, 1 / 3],

        [0.5, 0.0, 0.5],

        [0.1, 0.45, 0.45],

        [0.1, 0.2, 0.7],

    ])


    predictions = probabilities_to_predictions(
        probabilities
    )


    np.testing.assert_array_equal(

        predictions,

        np.array([1, 0, 1, 2]),

    )


# ============================================================
# Training Class Prior Estimation
# ============================================================


def test_training_class_prior():

    y_train = make_y([

        0, 1, 1, 2, 1, 2,

    ])


    state = fit_class_prior(y_train)


    assert state["fitted_on"] == "train"


    assert state["class_counts"] == {

        "DOWN": 1,

        "NEUTRAL": 3,

        "UP": 2,

    }


    assert state["majority_class_id"] == 1


    np.testing.assert_allclose(

        state["class_probabilities"],

        [1 / 6, 3 / 6, 2 / 6],

    )


    np.testing.assert_array_equal(

        predict_majority(4, state),

        [1, 1, 1, 1],

    )


    predicted, probabilities = predict_class_prior(
        4,
        state,
    )


    np.testing.assert_array_equal(

        predicted,

        [1, 1, 1, 1],

    )


    np.testing.assert_allclose(

        probabilities,

        np.tile(
            [1 / 6, 3 / 6, 2 / 6],
            (4, 1),
        ),

    )


# ============================================================
# Reject Incomplete Training Class Coverage
# ============================================================


def test_missing_training_class():

    with pytest.raises(
        ValueError,
        match="All three classes",
    ):

        fit_class_prior(
            make_y([0, 1, 1])
        )


# ============================================================
# Historical Momentum Threshold Boundaries
# ============================================================


def test_momentum_thresholds():

    X = make_X([

        -0.004,

        -0.003,

        -0.002999,

        0.0,

        0.002999,

        0.003,

        0.004,

    ])


    expected = np.array([

        0,

        0,

        1,

        1,

        1,

        2,

        2,

    ], dtype=np.int8)


    np.testing.assert_array_equal(

        predict_momentum(X),

        expected,

    )


# ============================================================
# Reject Invalid Model Inputs
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "schema",

        "dtype",

        "nan",

    ],

)
def test_invalid_feature_inputs(problem):

    X = make_X([0.0, 0.004])


    if problem == "schema":

        X["future_return"] = 0.01


    elif problem == "dtype":

        X["return_15"] = X["return_15"].astype(
            "float32"
        )


    elif problem == "nan":

        X.loc[0, "return_15"] = np.nan


    with pytest.raises(ValueError):

        validate_model_inputs(X)


# ============================================================
# Feature-Target Index Alignment
# ============================================================


def test_partition_alignment():

    X = make_X([
        -0.004, 0.0, 0.004,
    ])


    y = make_y([0, 1, 2])


    state = fit_class_prior(y)


    y.index = pd.RangeIndex(1, 4)


    with pytest.raises(
        ValueError,
        match="alignment",
    ):

        evaluate_partition(
            X,
            y,
            state,
        )


# ============================================================
# Validation Must Not Refit the Training Class Prior
# ============================================================


def test_validation_prior_isolation():

    X_train = make_X([

        -0.004, 0.0, 0.0,

        0.004, 0.0, 0.004,

    ])


    y_train = make_y([

        0, 1, 1, 2, 1, 2,

    ])


    X_val = make_X([

        -0.004, -0.004, -0.004,

        0.0, 0.004,

    ])


    y_val = make_y([

        0, 0, 0, 1, 2,

    ])


    result = evaluate_baselines(

        X_train,

        y_train,

        X_val,

        y_val,

    )


    assert tuple(
        result["training"]
    ) == BASELINE_NAMES


    assert tuple(
        result["validation"]
    ) == BASELINE_NAMES


    assert result["training_class_prior"]["class_counts"] == {

        "DOWN": 1,

        "NEUTRAL": 3,

        "UP": 2,

    }


    validation_prior = result["validation"][
        "training_class_prior"
    ]


    # Validation has a DOWN majority, but the baseline
    # must continue predicting the training majority.

    assert validation_prior["per_class"][
        "NEUTRAL"
    ]["predicted_count"] == 5


    assert validation_prior["accuracy"] == pytest.approx(
        1 / 5
    )


    expected_loss = -(

        3 * np.log(1 / 6)

        + np.log(3 / 6)

        + np.log(2 / 6)

    ) / 5


    assert validation_prior["log_loss"] == pytest.approx(
        expected_loss
    )


# ============================================================
# Synthetic Timestamp Metadata
# ============================================================


def make_timestamps(start, rows):

    opens = pd.date_range(

        start,

        periods=rows,

        freq="min",

        tz="UTC",

    ).as_unit("us")


    return pd.DataFrame({

        "open_time": opens,

        "prediction_time": (

            opens + pd.Timedelta(minutes=1)

        ),

        "target_time": (

            opens + pd.Timedelta(minutes=16)

        ),

    })


# ============================================================
# Synthetic Report Execution Environment
# ============================================================


@pytest.fixture
def report_environment(monkeypatch, tmp_path):

    X_train = make_X([

        -0.004, 0.0, 0.0,

        0.004, 0.0, 0.004,

    ])


    y_train = make_y([

        0, 1, 1, 2, 1, 2,

    ])


    X_val = make_X([

        -0.004, -0.004, -0.004,

        0.0, 0.004,

    ])


    y_val = make_y([

        0, 0, 0, 1, 2,

    ])


    data = SimpleNamespace(

        dataset_id=EXPECTED_DATASET_ID,

        X_train=X_train,

        y_train=y_train,

        X_val=X_val,

        y_val=y_val,

        train_timestamps=make_timestamps(
            "2025-01-01",
            len(X_train),
        ),

        validation_timestamps=make_timestamps(
            "2026-04-01",
            len(X_val),
        ),

    )


    # Use the real development validator, but with
    # the synthetic observation counts.

    monkeypatch.setattr(

        explore_modeling,

        "EXPECTED_TRAIN_ROWS",

        len(X_train),

    )


    monkeypatch.setattr(

        explore_modeling,

        "EXPECTED_VALIDATION_ROWS",

        len(X_val),

    )


    monkeypatch.setattr(

        explore_baselines,

        "EXPECTED_TRAIN_CLASS_COUNTS",

        {

            "DOWN": 1,

            "NEUTRAL": 3,

            "UP": 2,

        },

    )


    path = tmp_path / "baseline_evaluation.json"


    monkeypatch.setattr(

        explore_baselines,

        "REPORT_PATH",

        path,

    )


    monkeypatch.setattr(

        explore_baselines,

        "load_development_data",

        lambda: data,

    )


    monkeypatch.setattr(

        explore_baselines,

        "environment_snapshot",

        lambda: {

            "runtime": {"synthetic": True},

        },

    )


    monkeypatch.setattr(

        explore_baselines,

        "implementation_snapshot",

        lambda: {

            "synthetic.py": {

                "bytes": 100,

                "sha256": "a" * 64,

            },

        },

    )


    monkeypatch.setattr(

        explore_baselines,

        "run_pip",

        lambda *args, **kwargs: None,

    )


    return path, data


# ============================================================
# Deterministic Report Publication and Verification
# ============================================================


def test_report_execution_modes(report_environment):

    path, _ = report_environment


    first, status = (

        explore_baselines.run_baseline_evaluation()

    )


    assert status == "CREATED"


    original_bytes = path.read_bytes()


    original_mtime = path.stat().st_mtime_ns


    repeated, status = (

        explore_baselines.run_baseline_evaluation()

    )


    assert status == "REUSED"


    verified, status = (

        explore_baselines.run_baseline_evaluation(

            verify_only=True,

        )

    )


    assert status == "VERIFIED"


    assert first == repeated == verified


    assert path.read_bytes() == original_bytes


    assert path.stat().st_mtime_ns == original_mtime


    assert first["status"] == "PASSED"


    assert first["evaluation_policy"][
        "test_partition_used"
    ] is False


    assert first["evaluation_policy"][
        "xgboost_classifier_trained"
    ] is False


    payload = first.copy()


    identity = payload.pop("evaluation_id")


    assert identity == canonical_sha256(payload)


# ============================================================
# Verification-Only Must Not Create a Missing Report
# ============================================================


def test_missing_report_verify_only(report_environment):

    path, _ = report_environment


    with pytest.raises(FileNotFoundError):

        explore_baselines.run_baseline_evaluation(

            verify_only=True,

        )


    assert not path.exists()


# ============================================================
# Reject an Unapproved Dataset Identity
# ============================================================


def test_failed_evaluation_does_not_publish(
    report_environment,
):

    path, data = report_environment


    data.dataset_id = "0" * 64


    with pytest.raises(

        ValueError,

        match="dataset identity",

    ):

        explore_baselines.run_baseline_evaluation()


    assert not path.exists()


# ============================================================
# Detect Changed Implementation During Evaluation
# ============================================================


def test_changed_implementation_does_not_publish(
    report_environment,
    monkeypatch,
):

    path, _ = report_environment


    snapshots = iter([

        {"source": "original"},

        {"source": "changed"},

    ])


    monkeypatch.setattr(

        explore_baselines,

        "implementation_snapshot",

        lambda: next(snapshots),

    )


    with pytest.raises(

        ValueError,

        match="implementation changed",

    ):

        explore_baselines.run_baseline_evaluation()


    assert not path.exists()