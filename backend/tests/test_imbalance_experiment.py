"""Synthetic tests for the chronological weighting experiment."""

import copy

import json

from pathlib import Path

from types import SimpleNamespace


import numpy as np

import pandas as pd

import pytest


from sklearn.utils.class_weight import (
    compute_sample_weight,
)


from ml.modeling import (
    imbalance_config as config,
)

from ml.modeling import (
    imbalance_experiment as exp,
)


from ml.preprocessing.supervised_config import (
    MODEL_FEATURE_COLUMNS,
)


from ml.preprocessing.dataset_registry import (
    canonical_sha256,
)


# ============================================================
# Synthetic Internal Boundary Fixture
# ============================================================


def small_data():

    opens = pd.to_datetime(

        [

            "2024-11-01 16:39",

            "2025-09-30 23:43",

            "2025-09-30 23:44",

            "2025-09-30 23:45",

            "2025-10-01 00:00",

            "2025-12-31 23:43",

            "2025-12-31 23:44",

            "2025-12-31 23:45",

            "2026-01-01 00:00",

            "2026-03-31 23:43",

            "2026-03-31 23:44",

        ],

        utc=True,

    ).as_unit("us")


    timestamps = pd.DataFrame({

        "open_time": opens,

        "prediction_time": (

            opens + pd.Timedelta(minutes=1)

        ),

        "target_time": (

            opens + pd.Timedelta(minutes=16)

        ),

    }).astype("datetime64[us, UTC]")


    X = pd.DataFrame(

        np.zeros(

            (
                len(opens),

                len(MODEL_FEATURE_COLUMNS),

            ),

            dtype=np.float64,

        ),

        columns=list(MODEL_FEATURE_COLUMNS),

    )


    y = pd.Series(

        np.arange(len(opens)) % 3,

        dtype="int8",

    )


    return SimpleNamespace(

        dataset_id="synthetic-dataset",

        X_train=X,

        y_train=y,

        train_timestamps=timestamps,

        X_val=object(),

        y_val=object(),

    )


# ============================================================
# Chronological Boundary Contract
# ============================================================


def test_contract_exact_calendar_boundaries(monkeypatch):

    monkeypatch.setattr(

        exp.initial,

        "validate_development_data",

        lambda data: None,

    )


    monkeypatch.setattr(

        exp,

        "EXPECTED_COUNTS",

        {

            "fit": 3,

            "selection": 3,

            "calibration_reserved": 3,

            "purged": 2,

        },

    )


    splits, metadata = exp.split_training(

        small_data()

    )


    assert metadata["counts"] == exp.EXPECTED_COUNTS


    assert len(splits["X_fit"]) == 3

    assert len(splits["X_selection"]) == 3


    assert set(splits) == {

        "X_fit",

        "y_fit",

        "X_selection",

        "y_selection",

    }


    assert metadata["fit"]["last_target"].startswith(

        "2025-10-01T00:00"

    )


    assert metadata["selection"]["last_target"].startswith(

        "2026-01-01T00:00"

    )


    assert metadata["calibration_reserved"]["first_open"].startswith(

        "2026-01-01T00:00"

    )


# ============================================================
# Reject Invalid Chronological Boundaries
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "reorder",

        "duplicate",

        "target",

        "first_open",

        "last_target",

    ],

)
def test_wrong_timeline_rejected(monkeypatch, problem):

    monkeypatch.setattr(

        exp.initial,

        "validate_development_data",

        lambda data: None,

    )


    monkeypatch.setattr(

        exp,

        "EXPECTED_COUNTS",

        {

            "fit": 3,

            "selection": 3,

            "calibration_reserved": 3,

            "purged": 2,

        },

    )


    data = small_data()

    timestamps = data.train_timestamps


    if problem == "reorder":

        data.train_timestamps = (

            timestamps.iloc[::-1].reset_index(drop=True)

        )


    elif problem == "duplicate":

        timestamps.loc[1, "open_time"] = (

            timestamps.loc[0, "open_time"]

        )


    elif problem == "target":

        timestamps.loc[1, "target_time"] += (

            pd.Timedelta(minutes=1)

        )


    elif problem == "first_open":

        timestamps.loc[0, "open_time"] += (

            pd.Timedelta(minutes=1)

        )

        timestamps.loc[0, "target_time"] += (

            pd.Timedelta(minutes=1)

        )


    elif problem == "last_target":

        timestamps.loc[len(timestamps) - 1, "open_time"] -= (

            pd.Timedelta(minutes=1)

        )

        timestamps.loc[len(timestamps) - 1, "target_time"] -= (

            pd.Timedelta(minutes=1)

        )


    with pytest.raises(ValueError):

        exp.split_training(data)


# ============================================================
# Approved Production Counts and Model Configuration
# ============================================================


def test_real_contract_counts_and_purges_are_frozen():

    assert config.EXPECTED_COUNTS == {

        "fit": 479946,

        "selection": 132465,

        "calibration_reserved": 129585,

        "purged": 30,

    }


    assert sum(config.EXPECTED_COUNTS.values()) == 742026


    assert config.FIXED_MODEL_PARAMETERS["n_estimators"] == 200


    assert config.CANDIDATES == (

        "unweighted",

        "balanced",

    )


# ============================================================
# Compare Balancing Formula to scikit-learn
# ============================================================


def test_balanced_weights_match_sklearn():

    labels = np.array(

        [0, 0, 1, 1, 1, 1, 1, 1, 2, 2],

        dtype=np.int8,

    )


    weights, info = exp.balanced_weights(labels)


    np.testing.assert_allclose(

        weights,

        compute_sample_weight(

            "balanced",

            labels,

        ),

    )


    np.testing.assert_allclose(

        [

            weights[labels == class_id].sum()

            for class_id in (0, 1, 2)

        ],

        [10 / 3] * 3,

    )


    assert info["counts"] == [2, 6, 2]

    assert info["fit_rows"] == 10


# ============================================================
# Invalid Weight Labels
# ============================================================


@pytest.mark.parametrize(

    "values",

    [

        [],

        [0, 1],

        [0, 1, 3],

        [0.0, 1.0, 2.0],

        [[0, 1, 2]],

    ],

)
def test_invalid_weight_labels_rejected(values):

    with pytest.raises(ValueError):

        exp.balanced_weights(

            np.asarray(values)

        )


# ============================================================
# Weight Generation Must Not Modify Labels
# ============================================================


def test_weighting_does_not_mutate_labels():

    original = np.array(

        [0, 1, 1, 2, 0, 1],

        dtype=np.int8,

    )


    saved = original.copy()


    exp.balanced_weights(original)


    np.testing.assert_array_equal(

        original,

        saved,

    )


# ============================================================
# Fixed Candidate Selection Policy
# ============================================================


def test_selection_policy_is_fixed_and_deterministic():

    def record(directional_f1, balanced, macro, loss):

        return {

            "metrics": {

                "directional_macro_f1": directional_f1,

                "balanced_accuracy": balanced,

                "macro_f1": macro,

                "log_loss": loss,

            },

        }


    assert exp.choose_candidate({

        "unweighted": record(0.1, 0.7, 0.5, 0.3),

        "balanced": record(0.2, 0.3, 0.2, 0.8),

    }) == "balanced"


    tied = record(0.1, 0.5, 0.4, 0.5)


    assert exp.choose_candidate({

        "unweighted": tied,

        "balanced": tied,

    }) == "unweighted"


# ============================================================
# Fake Model for Artifact and Workflow Tests
# ============================================================


class FakeModel:

    def __init__(self):

        self.weighted = False

        self.fit_log = []

        self.predict_lengths = []


    def fit(self, X, y, **kwargs):

        self.fit_log.append(

            (X, y, kwargs)

        )


        self.weighted = (

            "sample_weight" in kwargs

        )


        return self


    def predict_proba(self, X, **kwargs):

        self.predict_lengths.append(

            len(X)

        )


        if self.weighted:

            probabilities = [

                0.65,

                0.2,

                0.15,

            ]

        else:

            probabilities = [

                0.1,

                0.8,

                0.1,

            ]


        return np.tile(

            np.array(

                probabilities,

                dtype=np.float32,

            ),

            (len(X), 1),

        )


    def save_model(self, path):

        Path(path).write_bytes(

            b"weighted"

            if self.weighted

            else b"unweighted"

        )


    def load_model(self, path):

        self.weighted = (

            Path(path).read_bytes() == b"weighted"

        )


# ============================================================
# Mocked Experiment Environment
# ============================================================


@pytest.fixture
def environment(monkeypatch, tmp_path):

    data = small_data()


    X = (

        data.X_train.iloc[:6]

        .copy()

        .reset_index(drop=True)

    )


    y = pd.Series(

        [0, 1, 2, 0, 1, 2],

        dtype="int8",

    )


    splits = {

        "X_fit": X.iloc[:3].reset_index(drop=True),

        "y_fit": y.iloc[:3].reset_index(drop=True),

        "X_selection": X.iloc[3:].reset_index(drop=True),

        "y_selection": y.iloc[3:].reset_index(drop=True),

    }


    contract = {

        "counts": {

            "fit": 3,

            "selection": 3,

            "calibration_reserved": 3,

            "purged": 2,

        },

    }


    context = {

        "analysis_id": config.EXPECTED_ANALYSIS_ID,

        "dataset_id": data.dataset_id,

        "analysis_report_fingerprint": {

            "bytes": 1,

            "sha256": "a" * 64,

        },

    }


    models = []


    def factory():

        model = FakeModel()

        models.append(model)

        return model


    directory = tmp_path / "experiment"


    monkeypatch.setattr(

        exp,

        "RUN_DIRECTORY",

        directory,

    )


    monkeypatch.setattr(

        exp,

        "verify_parent",

        lambda: context,

    )


    monkeypatch.setattr(

        exp.initial,

        "load_development_data",

        lambda: data,

    )


    monkeypatch.setattr(

        exp,

        "split_training",

        lambda data: (splits, contract),

    )


    monkeypatch.setattr(

        exp.initial,

        "make_model",

        factory,

    )


    monkeypatch.setattr(

        exp.initial,

        "validate_fitted_model",

        lambda model: None,

    )


    return SimpleNamespace(

        data=data,

        models=models,

        path=directory,

        contract=contract,

        context=context,

    )


# ============================================================
# Artifact Creation, Reuse, and Verification
# ============================================================


def test_creation_reuse_verify_and_no_refit(environment):

    report, status = exp.run_weighting()


    assert status == "CREATED"

    assert report["selected_candidate"] == "balanced"


    original_bytes = {

        path.name: path.read_bytes()

        for path in environment.path.iterdir()

    }


    original_times = {

        path.name: path.stat().st_mtime_ns

        for path in environment.path.iterdir()

    }


    fit_calls = sum(

        len(model.fit_log)

        for model in environment.models

    )


    assert fit_calls == 2


    for model in environment.models:

        assert all(

            rows == 3

            for rows in model.predict_lengths

        )


    repeated, status = exp.run_weighting()


    assert status == "REUSED"

    assert repeated == report


    verified, status = exp.run_weighting(

        verify_only=True

    )


    assert status == "VERIFIED"

    assert verified == report


    assert sum(

        len(model.fit_log)

        for model in environment.models

    ) == 2


    assert {

        path.name: path.read_bytes()

        for path in environment.path.iterdir()

    } == original_bytes


    assert {

        path.name: path.stat().st_mtime_ns

        for path in environment.path.iterdir()

    } == original_times


    assert report["selection_policy"][

        "calibration_labels_used"

    ] is False


    assert report["selection_policy"][

        "validation_labels_used"

    ] is False


    assert report["selection_policy"][

        "test_data_used"

    ] is False


    payload = dict(report)


    assert payload.pop("comparison_id") == (

        canonical_sha256(payload)

    )


# ============================================================
# Verification-Only Must Never Create or Train
# ============================================================


def test_verify_only_missing_does_not_train(environment):

    with pytest.raises(FileNotFoundError):

        exp.run_weighting(

            verify_only=True

        )


    assert not environment.models


# ============================================================
# Reject Partial Artifact Directories
# ============================================================


def test_partial_directory_rejected_before_loading(environment):

    environment.path.mkdir()


    (

        environment.path / "balanced.ubj"

    ).write_bytes(b"bad")


    with pytest.raises(

        ValueError,

        match="Incomplete",

    ):

        exp.run_weighting()


    assert not environment.models


# ============================================================
# Reject Modified Model Files
# ============================================================


def test_model_tampering_rejected(environment):

    exp.run_weighting()


    (

        environment.path / "balanced.ubj"

    ).write_bytes(b"tampered")


    with pytest.raises(

        ValueError,

        match="checksum",

    ):

        exp.run_weighting(

            verify_only=True

        )


# ============================================================
# Reject Modified Comparison Reports
# ============================================================


def test_report_identity_tampering_rejected(environment):

    exp.run_weighting()


    path = (

        environment.path / config.REPORT_FILENAME

    )


    report = json.loads(

        path.read_text()

    )


    report["selected_candidate"] = "unweighted"


    path.write_text(

        json.dumps(report)

    )


    with pytest.raises(

        ValueError,

        match="identity",

    ):

        exp.run_weighting(

            verify_only=True

        )


# ============================================================
# Reject Changed Configuration Even if Rehashed
# ============================================================


def test_changed_configuration_rejected_even_with_new_hash(environment):

    exp.run_weighting()


    path = (

        environment.path / config.REPORT_FILENAME

    )


    report = json.loads(

        path.read_text()

    )


    report["model_parameters"]["n_estimators"] = 199


    payload = {

        key: value

        for key, value in report.items()

        if key != "comparison_id"

    }


    report["comparison_id"] = (

        canonical_sha256(payload)

    )


    path.write_text(

        json.dumps(report)

    )


    with pytest.raises(

        ValueError,

        match="configuration",

    ):

        exp.run_weighting(

            verify_only=True

        )


# ============================================================
# Reject Save/Load Prediction Changes
# ============================================================


def test_roundtrip_candidate_mismatch_stops_publication(

    environment,

    monkeypatch,

):

    def bad_factory():

        model = FakeModel()


        if len(environment.models) == 1:

            model.load_model = lambda path: setattr(

                model,

                "weighted",

                True,

            )


        environment.models.append(model)


        return model


    monkeypatch.setattr(

        exp.initial,

        "make_model",

        bad_factory,

    )


    with pytest.raises(

        ValueError,

        match="save/load",

    ):

        exp.run_weighting()


    assert not environment.path.exists()


# ============================================================
# Reject Changed Source Provenance
# ============================================================


def test_context_change_stops_publication(

    environment,

    monkeypatch,

):

    states = iter([

        environment.context,

        {"changed": True},

    ])


    monkeypatch.setattr(

        exp,

        "verify_parent",

        lambda: next(states),

    )


    with pytest.raises(

        ValueError,

        match="context changed",

    ):

        exp.run_weighting()


    assert not environment.path.exists()


# ============================================================
# Reject Duplicate JSON Keys
# ============================================================


def test_report_rejects_duplicate_json_keys(environment, tmp_path):

    path = tmp_path / "duplicate.json"


    path.write_text(

        '{"a":1,"a":2}'

    )


    with pytest.raises(

        ValueError,

        match="Duplicate",

    ):

        exp._read_report(path)


# ============================================================
# Native XGBoost Synthetic Compatibility
# ============================================================


def test_native_xgboost_synthetic_weighting(monkeypatch):

    pytest.importorskip("xgboost")


    rng = np.random.default_rng(35)


    labels = np.repeat(

        [0, 1, 2],

        24,

    ).astype(np.int8)


    values = rng.normal(

        size=(72, 28)

    )


    values[:, 0] += labels * 1.5


    order = rng.permutation(

        len(labels)

    )


    values = values[order]

    labels = labels[order]


    X = pd.DataFrame(

        values,

        columns=list(MODEL_FEATURE_COLUMNS),

        dtype="float64",

    )


    y = pd.Series(

        labels,

        dtype="int8",

    )


    splits = {

        "X_fit": X.iloc[:60].reset_index(drop=True),

        "y_fit": y.iloc[:60].reset_index(drop=True),

        "X_selection": X.iloc[60:].reset_index(drop=True),

        "y_selection": y.iloc[60:].reset_index(drop=True),

    }


    weights, _ = exp.balanced_weights(

        splits["y_fit"]

    )


    for candidate in config.CANDIDATES:

        model = exp.fit_candidate(

            splits,

            candidate,

            weights,

        )


        result = exp.evaluate_selection(

            model,

            splits,

        )


        assert result["metrics"]["observations"] == 12


        assert np.isfinite(

            result["metrics"]["log_loss"]

        )

# Regression: the CLI must consume the actual report schema.
def test_runner_displays_real_report_schema(environment, capsys):
    from ml.modeling.explore_imbalance import print_report

    report, status = exp.run_weighting()
    print_report(report, status, 0.0)
    output = capsys.readouterr().out
    assert "Artifact status: CREATED" in output
    assert report["comparison_id"] in output
    assert report["source_context"]["dataset_id"] in output
    assert "Fitting-only" in output or "Weights estimated" in output
    assert "unweighted" in output and "balanced" in output
    assert "PHASE 3.5A EXPERIMENT VERIFICATION: PASSED" in output
