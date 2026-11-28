import copy

from types import SimpleNamespace


import numpy as np

import pandas as pd

import pytest


from ml.modeling.model_config import (
    CLASS_IDS,
    CLASS_NAMES,

    NUM_CLASSES,
    RANDOM_SEED,

    MODEL_PACKAGES,
    PROTECTED_PACKAGES,

    MODEL_OBJECTIVE,
    MODEL_EVAL_METRIC,

    EXPECTED_DATASET_ID,
    EXPECTED_FEATURE_COUNT,
)


from ml.modeling.environment import (
    extract_install_plan,
    lock_contents,
    verify_inventory,
)


from ml.modeling import explore_modeling as modeling


from ml.preprocessing.supervised_config import (
    MODEL_FEATURE_COLUMNS,
    TIMESTAMP_COLUMNS,
)


# ============================================================
# Approved Modeling Configuration
# ============================================================


def test_model_configuration():

    assert CLASS_IDS == (0, 1, 2)


    assert CLASS_NAMES == (

        "DOWN",

        "NEUTRAL",

        "UP",

    )


    assert NUM_CLASSES == 3

    assert RANDOM_SEED == 42


    assert EXPECTED_FEATURE_COUNT == 28


    assert MODEL_OBJECTIVE == "multi:softprob"

    assert MODEL_EVAL_METRIC == "mlogloss"


    assert len(EXPECTED_DATASET_ID) == 64


# ============================================================
# Synthetic Classification Data
# ============================================================


def test_synthetic_data():

    X, y = modeling.make_synthetic_data()


    assert X.shape == (90, 28)

    assert y.shape == (90,)


    assert tuple(X.columns) == tuple(
        MODEL_FEATURE_COLUMNS
    )


    assert X.dtypes.eq(
        np.dtype("float64")
    ).all()


    assert y.dtype == np.dtype("int8")


    assert y.value_counts().sort_index().to_dict() == {

        0: 30,

        1: 30,

        2: 30,

    }


    assert np.isfinite(
        X.to_numpy()
    ).all()


# ============================================================
# Synthetic Dataset Repeatability
# ============================================================


def test_synthetic_repeatability():

    first_X, first_y = modeling.make_synthetic_data()

    second_X, second_y = modeling.make_synthetic_data()


    pd.testing.assert_frame_equal(

        first_X,

        second_X,

        check_exact=True,

    )


    pd.testing.assert_series_equal(

        first_y,

        second_y,

        check_exact=True,

    )


# ============================================================
# Valid Multiclass Probabilities
# ============================================================


def test_valid_probabilities():

    probabilities = np.array([

        [0.2, 0.3, 0.5],

        [0.8, 0.1, 0.1],

    ])


    modeling.validate_probabilities(

        probabilities,

        expected_rows=2,

    )


# ============================================================
# Reject Invalid Multiclass Probabilities
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "shape",

        "nan",

        "infinity",

        "negative",

        "incorrect_sum",

    ],

)
def test_invalid_probabilities(problem):

    probabilities = np.array([

        [0.2, 0.3, 0.5],

        [0.8, 0.1, 0.1],

    ])


    if problem == "shape":

        probabilities = probabilities[:, :2]


    elif problem == "nan":

        probabilities[0, 0] = np.nan


    elif problem == "infinity":

        probabilities[0, 0] = np.inf


    elif problem == "negative":

        probabilities[0] = [

            -0.1,

            0.5,

            0.6,

        ]


    elif problem == "incorrect_sum":

        probabilities[0] = [

            0.2,

            0.2,

            0.2,

        ]


    with pytest.raises(ValueError):

        modeling.validate_probabilities(

            probabilities,

            expected_rows=2,

        )


# ============================================================
# Actual scikit-learn Compatibility
# ============================================================


def test_decision_tree_smoke():

    X, y = modeling.make_synthetic_data()


    result = modeling.verify_decision_tree(

        X,

        y,

    )


    assert result["probability_shape"] == (90, 3)

    assert result["class_order"] == CLASS_IDS


    assert all(

        np.isfinite(value)

        for value in result["metrics"].values()

    )


# ============================================================
# Actual XGBoost Compatibility
# ============================================================


def test_xgboost_smoke():

    X, y = modeling.make_synthetic_data()


    result = modeling.verify_xgboost(

        X,

        y,

    )


    assert result["probability_shape"] == (90, 3)

    assert result["class_order"] == CLASS_IDS


    assert result["softmax_verified"] is True

    assert result["repeatability_verified"] is True

    assert result["serialization_verified"] is True


    assert all(

        np.isfinite(value)

        for value in result["metrics"].values()

    )


# ============================================================
# Reject Incorrect Class Ordering
# ============================================================


def test_incorrect_class_order():

    model = SimpleNamespace(

        classes_=np.array([

            2,

            1,

            0,

        ]),

    )


    with pytest.raises(

        ValueError,

        match="class ordering",

    ):

        modeling.validate_class_order(model)


# ============================================================
# Known Classification Metric Results
# ============================================================


def test_known_smoke_metrics():

    y = np.array([0, 1, 2])


    predictions = np.array([0, 1, 2])


    probabilities = np.array([

        [0.8, 0.1, 0.1],

        [0.1, 0.8, 0.1],

        [0.1, 0.1, 0.8],

    ])


    result = modeling.calculate_smoke_metrics(

        y,

        predictions,

        probabilities,

    )


    assert result["accuracy"] == 1.0

    assert result["balanced_accuracy"] == 1.0

    assert result["macro_f1"] == 1.0


    assert result["log_loss"] == pytest.approx(

        -np.log(0.8)

    )


# ============================================================
# Synthetic Dependency Resolution Fixture
# ============================================================


@pytest.fixture
def installation_report():

    before = dict(PROTECTED_PACKAGES)


    records = []


    for name, version in MODEL_PACKAGES.items():

        records.append({

            "metadata": {

                "name": name,

                "version": version,

            },

            "is_yanked": False,

            "download_info": {

                "url": (

                    "https://files.pythonhosted.org/"

                    f"packages/{name}-{version}.whl"

                ),

                "archive_info": {

                    "hashes": {

                        "sha256": "a" * 64,

                    },

                },

            },

        })


    return {

        "version": "1",

        "install": records,

    }, before


# ============================================================
# Accept Approved Dependency Additions
# ============================================================


def test_valid_installation_plan(
    installation_report,
):

    report, before = installation_report


    additions = extract_install_plan(

        report,

        before,

    )


    assert {

        name: record["version"]

        for name, record in additions.items()

    } == dict(MODEL_PACKAGES)


# ============================================================
# Reject Unsafe Dependency Plans
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "replacement",

        "unapproved_version",

        "source_distribution",

        "missing_hash",

    ],

)
def test_invalid_installation_plan(

    installation_report,

    problem,

):

    report, before = installation_report


    report = copy.deepcopy(report)


    record = report["install"][0]


    if problem == "replacement":

        name = record["metadata"]["name"]

        before[name] = "0.0.1"


    elif problem == "unapproved_version":

        record["metadata"]["version"] = "0.0.1"


    elif problem == "source_distribution":

        record["download_info"]["url"] = (

            "https://files.pythonhosted.org/"

            "packages/source.tar.gz"

        )


    elif problem == "missing_hash":

        record["download_info"]["archive_info"] = {}


    with pytest.raises(ValueError):

        extract_install_plan(

            report,

            before,

        )


# ============================================================
# Detect Unexpected Existing Package Changes
# ============================================================


def test_changed_inventory():

    expected = dict(PROTECTED_PACKAGES)


    actual = expected.copy()


    actual["numpy"] = "0.0.1"


    with pytest.raises(

        ValueError,

        match="inventory mismatch",

    ):

        verify_inventory(

            actual,

            expected,

        )


# ============================================================
# Deterministic Hash-Pinned Requirements
# ============================================================


def test_lock_contents(installation_report):

    report, before = installation_report


    additions = extract_install_plan(

        report,

        before,

    )


    reversed_additions = dict(

        reversed(list(additions.items()))

    )


    assert lock_contents(additions) == (

        lock_contents(reversed_additions)

    )


    lines = lock_contents(additions).splitlines()


    assert len(lines) == len(MODEL_PACKAGES)


    for name, version in MODEL_PACKAGES.items():

        assert (

            f"{name}=={version} "

            f"--hash=sha256:{'a' * 64}"

        ) in lines


# ============================================================
# Mocked Development Dataset Fixture
# ============================================================


@pytest.fixture
def development_data(monkeypatch):

    monkeypatch.setattr(

        modeling,

        "EXPECTED_TRAIN_ROWS",

        2,

    )


    monkeypatch.setattr(

        modeling,

        "EXPECTED_VALIDATION_ROWS",

        2,

    )


    X = pd.DataFrame(

        np.zeros(

            (2, EXPECTED_FEATURE_COUNT),

            dtype=np.float64,

        ),

        columns=list(MODEL_FEATURE_COLUMNS),

    )


    y = pd.Series(

        [0, 2],

        dtype="int8",

        name="label_id",

    )


    opens = pd.date_range(

        "2025-01-01",

        periods=2,

        freq="min",

        tz="UTC",

    ).as_unit("us")


    timestamps = pd.DataFrame({

        "open_time": opens,

        "prediction_time": (

            opens + pd.Timedelta(minutes=1)

        ),

        "target_time": (

            opens + pd.Timedelta(minutes=16)

        ),

    })


    assert tuple(timestamps.columns) == tuple(

        TIMESTAMP_COLUMNS

    )


    return SimpleNamespace(

        dataset_id=EXPECTED_DATASET_ID,

        X_train=X.copy(),

        y_train=y.copy(),

        X_val=X.copy(),

        y_val=y.copy(),

        train_timestamps=timestamps.copy(),

        validation_timestamps=timestamps.copy(),

    )


# ============================================================
# Accept Valid Development Data
# ============================================================


def test_valid_development_data(
    development_data,
):

    modeling.validate_development_data(

        development_data

    )


# ============================================================
# Reject Invalid Development Data
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "dataset_id",

        "feature_order",

    ],

)
def test_invalid_development_data(

    development_data,

    problem,

):

    if problem == "dataset_id":

        development_data.dataset_id = "0" * 64


    elif problem == "feature_order":

        development_data.X_val = (

            development_data.X_val.iloc[:, ::-1]

        )


    with pytest.raises(ValueError):

        modeling.validate_development_data(

            development_data

        )