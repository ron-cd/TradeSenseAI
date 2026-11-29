"""Synthetic calibration and immutable report lifecycle checks."""

import json

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from xgboost import XGBClassifier

from ml.modeling import probability_calibration as cal
from ml.modeling import explore_calibration as cli

from ml.modeling.baseline_metrics import (
    probabilities_to_predictions,
)

from ml.preprocessing.dataset_registry import (
    canonical_sha256,
)


P = np.array([

    [0.7, 0.2, 0.1],

    [0.1, 0.8, 0.1],

    [0.1, 0.2, 0.7],

    [0.6, 0.3, 0.1],

    [0.3, 0.4, 0.3],

    [0.1, 0.1, 0.8],

])


Y = np.array(
    [0, 1, 2, 2, 0, 1],
    dtype=np.int8,
)


def test_inverse_weight_recovers_known_posterior():

    weights = np.array(
        [5.0, 0.4, 4.9]
    )

    weighted = P * weights

    weighted /= weighted.sum(
        axis=1,
        keepdims=True,
    )

    np.testing.assert_allclose(

        cal.inverse_weight_correction(
            weighted,
            weights,
        ),

        P,

        atol=1e-12,

    )


@pytest.mark.parametrize(

    "weights",

    [

        [1, 0, 1],

        [1, -1, 1],

        [1, np.nan, 1],

        [1, 1],

    ],

)
def test_invalid_weights(weights):

    with pytest.raises(ValueError):

        cal.inverse_weight_correction(
            P,
            weights,
        )


@pytest.mark.parametrize(

    "beta",

    [0, -1, np.inf, np.nan, 21],

)
def test_invalid_temperature(beta):

    with pytest.raises(ValueError):

        cal.apply_temperature(
            P,
            beta,
        )


def test_temperature_identity_and_ties():

    p = np.array([

        [0.4, 0.4, 0.2],

        [0.45, 0.1, 0.45],

    ])

    np.testing.assert_array_equal(
        cal.apply_temperature(p, 1),
        p,
    )

    for beta in (0.05, 0.5, 2, 20):

        q = cal.apply_temperature(
            p,
            beta,
        )

        np.testing.assert_allclose(
            q.sum(axis=1),
            1,
            atol=1e-12,
        )

        np.testing.assert_array_equal(
            probabilities_to_predictions(q),
            [1, 0],
        )


def test_zero_probability_rejected():

    with pytest.raises(
        ValueError,
        match="strictly positive",
    ):

        cal.apply_temperature(
            np.eye(3),
            1,
        )


def test_temperature_optimizes_and_repeats():

    first = cal.fit_temperature(
        P,
        Y,
    )

    assert first == cal.fit_temperature(
        P,
        Y,
    )

    assert first["nll_after"] < first["nll_before"]

    assert (
        abs(first["gradient"]) < 1e-10
        or first["at_bound"]
    )


def test_perfect_ranking_reaches_upper_beta_bound():

    p = np.full(
        (3, 3),
        0.1,
    )

    np.fill_diagonal(
        p,
        0.8,
    )

    fitted = cal.fit_temperature(
        p,
        np.arange(3),
    )

    assert (
        fitted["inverse_temperature"]
        == cal.BETA_BOUNDS[1]
    )

    assert fitted["at_bound"]


def test_flat_probabilities_use_identity():

    fitted = cal.fit_temperature(

        np.full(
            (6, 3),
            1 / 3,
        ),

        Y,

    )

    assert fitted["temperature"] == 1.0


@pytest.mark.parametrize(

    "labels",

    [

        np.array([0, 1]),

        np.zeros(6, dtype=int),

    ],

)
def test_bad_calibration_labels(labels):

    with pytest.raises(ValueError):

        cal.fit_temperature(
            P,
            labels,
        )


def test_reliability_bin_edges_and_empty_bins():

    result = cal.reliability(

        [0.0, 0.1, 1.0],

        [0, 1, 1],

    )

    assert sum(
        b["count"]
        for b in result["bins"]
    ) == 3

    assert result["bins"][0]["count"] == 1

    assert result["bins"][1]["count"] == 1

    assert result["bins"][-1]["count"] == 1

    assert result["bins"][2]["mean_probability"] is None

    assert result["ece"] == pytest.approx(0.3)


def test_directional_auc_and_summaries():

    result = cal.summarize(

        np.array([0, 1, 2]),

        P[:3],

    )

    assert result["directional_sign_auc"] == 1.0

    assert result["metrics"]["accuracy"] == 1.0

    assert result["average_precision"] == {

        "DOWN": 1,

        "NEUTRAL": 1,

        "UP": 1,

    }


@pytest.fixture
def workflow(monkeypatch, tmp_path):

    parent = {

        "comparison_id": cal.PARENT_ID,

        "selected_candidate": "balanced",

        "source_context": {

            "dataset_id": cal.EXPECTED_DATASET_ID,

            "environment": {},

        },

        "split_contract": {

            "calibration_reserved": {},

        },

        "balanced_weighting": {

            "class_weights": [5.0, 0.4, 4.9],

        },

    }

    X = pd.DataFrame(
        np.zeros((6, 28))
    )

    y = pd.Series(Y)

    monkeypatch.setattr(

        cal,

        "REPORT_PATH",

        tmp_path / "report.json",

    )

    monkeypatch.setattr(

        cal,

        "snapshot",

        lambda: {
            "synthetic": {
                "sha256": "a" * 64,
            },
        },

    )

    monkeypatch.setattr(

        cal.imb,

        "run_weighting",

        lambda **kw: (
            parent,
            "VERIFIED",
        ),

    )

    monkeypatch.setattr(

        cal.initial,

        "load_development_data",

        lambda: object(),

    )

    monkeypatch.setattr(

        cal,

        "calibration_slice",

        lambda data, parent: (X, y),

    )

    monkeypatch.setattr(

        cal,

        "load_probabilities",

        lambda parent, X: (
            {
                "balanced": P,
                "unweighted": P,
            },
            {},
        ),

    )

    return parent


def test_report_lifecycle(workflow):

    report, status = cal.run_calibration()

    assert status == "CREATED"

    before = (

        cal.REPORT_PATH.read_bytes(),

        cal.REPORT_PATH.stat().st_mtime_ns,

    )

    assert cal.run_calibration() == (
        report,
        "REUSED",
    )

    assert cal.run_calibration(
        verify_only=True
    ) == (
        report,
        "VERIFIED",
    )

    assert before == (

        cal.REPORT_PATH.read_bytes(),

        cal.REPORT_PATH.stat().st_mtime_ns,

    )

    payload = dict(report)

    assert payload.pop("calibration_id") == (
        canonical_sha256(payload)
    )

    assert not report["policy"]["final_variant_selected"]

    assert report["policy"][
        "scores_are_in_sample_for_calibrator"
    ]


def test_verify_missing(workflow):

    with pytest.raises(FileNotFoundError):

        cal.run_calibration(
            verify_only=True
        )


def test_reject_wrong_parent(workflow):

    workflow["comparison_id"] = "wrong"

    with pytest.raises(
        ValueError,
        match="Unapproved",
    ):

        cal.run_calibration()

    assert not cal.REPORT_PATH.exists()


def test_changed_source_rejected(
    workflow,
    monkeypatch,
):

    monkeypatch.setattr(

        cal,

        "snapshot",

        Mock(
            side_effect=[
                {"old": True},
                {"new": True},
            ]
        ),

    )

    with pytest.raises(
        ValueError,
        match="Source changed",
    ):

        cal.run_calibration()

    assert not cal.REPORT_PATH.exists()


def test_tampered_report_preserved(workflow):

    cal.run_calibration()

    cal.REPORT_PATH.write_text(

        '{"tampered":true}',

        encoding="utf-8",

    )

    with pytest.raises(ValueError):

        cal.run_calibration(
            verify_only=True
        )

    assert cal.REPORT_PATH.read_text(
        encoding="utf-8"
    ) == '{"tampered":true}'


def test_base_fit_guard(
    workflow,
    monkeypatch,
):

    def forbidden(**kwargs):

        XGBClassifier().fit(
            None,
            None,
        )

    monkeypatch.setattr(

        cal.imb,

        "run_weighting",

        forbidden,

    )

    with pytest.raises(
        AssertionError,
        match="Base fitting forbidden",
    ):

        cal.run_calibration()


def test_calibration_slice_only_reserved_rows(
    monkeypatch,
):

    monkeypatch.setattr(
        cal,
        "CAL_ROWS",
        3,
    )

    monkeypatch.setattr(

        cal,

        "CALIBRATION_END",

        cal.SELECTION_END
        + pd.Timedelta(minutes=18),

    )

    opens = pd.date_range(

        cal.SELECTION_END
        - pd.Timedelta(minutes=1),

        periods=4,

        freq="min",

    )

    times = pd.DataFrame({

        "open_time": opens,

        "target_time": (
            opens + pd.Timedelta(minutes=16)
        ),

    })

    data = SimpleNamespace(

        dataset_id=cal.EXPECTED_DATASET_ID,

        train_timestamps=times,

        X_train=pd.DataFrame({
            "f": [99, 1, 2, 3],
        }),

        y_train=pd.Series(
            [1, 0, 1, 2],
            dtype="int8",
        ),

    )

    parent = {

        "split_contract": {

            "synthetic": True,

        },

    }

    monkeypatch.setattr(

        cal.imb,

        "split_training",

        lambda data: (
            {},
            parent["split_contract"],
        ),

    )

    X, y = cal.calibration_slice(
        data,
        parent,
    )

    assert X.f.tolist() == [1, 2, 3]

    assert y.tolist() == [0, 1, 2]

    data.train_timestamps.loc[
        3,
        "target_time",
    ] += pd.Timedelta(minutes=1)

    with pytest.raises(ValueError):

        cal.calibration_slice(
            data,
            parent,
        )


@pytest.mark.parametrize(

    "path",

    [

        "test_supervised.parquet",

        "a/candles_2026-07.parquet",

        "supervised-v1/test/manifest.json",

    ],

)
def test_sealed_guard(path):

    with pytest.raises(
        AssertionError,
        match="Forbidden",
    ):

        cli.guard_path(path)


def test_runner_displays_actual_report_schema(
    workflow,
    capsys,
):

    report, status = cal.run_calibration()

    cli.print_report(
        report,
        status,
    )

    assert "balanced_calibrated" in (
        capsys.readouterr().out
    )


def test_native_xgboost_probability_calibration():

    rng = np.random.default_rng(42)

    X = rng.normal(
        size=(90, 4)
    )

    y = np.arange(90) % 3

    X[:, 0] += y

    model = XGBClassifier(

        n_estimators=4,

        max_depth=2,

        n_jobs=1,

        random_state=42,

    )

    model.fit(
        X[:60],
        y[:60],
    )

    raw = model.predict_proba(
        X[60:]
    ).astype(np.float64)

    raw /= raw.sum(
        axis=1,
        keepdims=True,
    )

    q = cal.inverse_weight_correction(

        raw,

        [2, 0.5, 2],

    )

    state = cal.fit_temperature(
        q,
        y[60:],
    )

    result = cal.apply_temperature(

        q,

        state["inverse_temperature"],

    )

    assert np.isfinite(result).all()

    np.testing.assert_array_equal(

        probabilities_to_predictions(q),

        probabilities_to_predictions(result),

    )