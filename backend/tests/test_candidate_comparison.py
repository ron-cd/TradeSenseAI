"""Synthetic checks of frozen external-validation comparison."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from ml.modeling import candidate_comparison as cc
from ml.modeling import explore_candidate_comparison as cli
from ml.preprocessing.dataset_registry import canonical_sha256

P = np.array([[.65,.25,.10],[.10,.80,.10],[.10,.20,.70],
              [.45,.40,.15],[.20,.55,.25],[.20,.30,.50],
              [.40,.40,.20],[.20,.70,.10],[.30,.25,.45]])
Y = np.tile(np.arange(3, dtype=np.int8), 3)
STATE = {"class_weights": [5., .4, 5.], "inverse_temperature": .95, "temperature": 1/.95}


def test_frozen_transforms():
    variants = cc.probability_variants({"unweighted": P, "balanced": P}, STATE)
    assert tuple(variants) == cc.VARIANTS
    expected = P / STATE["class_weights"]
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(variants["balanced_corrected"], expected)
    scaled = expected ** .95
    scaled /= scaled.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(variants["balanced_calibrated"], scaled)
    np.testing.assert_array_equal(variants["balanced_raw"], P)


def test_temperature_decisions_unchanged():
    variants = cc.probability_variants({"unweighted": P, "balanced": P}, STATE)
    assert cc.summarize(Y, variants["balanced_corrected"])["predictions_sha256"] == cc.summarize(Y, variants["balanced_calibrated"])["predictions_sha256"]


def test_movement_and_sign_diagnostics():
    r = cc.summarize(np.arange(3), np.array([[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]]))
    assert r["movement_detection"]["average_precision"] == 1
    assert r["movement_detection"]["roc_auc"] == 1
    assert r["directional_sign_auc"] == 1
    assert r["directional_outcomes"] == {"correct_direction": 2, "opposite_direction": 0, "actual_neutral": 0, "count": 2}


def test_reference_identity_and_tampering(tmp_path):
    path = tmp_path / "report.json"
    payload = {"value": 42}
    identity = canonical_sha256(payload)
    path.write_text(json.dumps({**payload, "id": identity}), encoding="utf-8")
    assert cc.verified_report(path, "id", identity)["value"] == 42
    path.write_text(json.dumps({"value": 43, "id": identity}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid identity"):
        cc.verified_report(path, "id", identity)


def parent_fixture():
    parent = {"comparison_id": cc.PARENT_ID, "selected_candidate": "balanced",
              "source_context": {"dataset_id": cc.EXPECTED_DATASET_ID, "environment": {}},
              "split_contract": {"calibration_reserved": {"first_open": "synthetic"}},
              "balanced_weighting": {"class_weights": STATE["class_weights"]}}
    frozen = {"comparison_id": cc.PARENT_ID, "dataset_id": cc.EXPECTED_DATASET_ID,
              "source_fingerprints": {}, "environment": {}, "class_names": list(cc.CLASS_NAMES),
              "feature_columns": list(cc.MODEL_FEATURE_COLUMNS), "calibration_rows": 129585,
              "calibration_subset": parent["split_contract"]["calibration_reserved"],
              "transform": dict(STATE), "policy": {"base_model_fitted": False, "test_partition_used": False,
              "external_validation_used_for_new_calibration": False, "threshold_selected": False,
              "final_variant_selected": False, "calibrator_fit_partition": "calibration_reserved", "calibration_sample_weight": None}}
    return frozen, parent


def test_calibration_contract():
    frozen, parent = parent_fixture()
    assert cc.validate_calibration(frozen, parent, {}) == STATE


@pytest.mark.parametrize("change", ["weights", "temperature", "parent", "source", "policy", "features"])
def test_reject_changed_calibration_contract(change):
    frozen, parent = parent_fixture()
    if change == "weights":
        frozen["transform"]["class_weights"] = [1,1,1]
    elif change == "temperature":
        frozen["transform"]["temperature"] = 10
    elif change == "parent":
        parent["comparison_id"] = "wrong"
    elif change == "source":
        frozen["source_fingerprints"] = {"changed": True}
    elif change == "policy":
        frozen["policy"]["threshold_selected"] = True
    else:
        frozen["feature_columns"] = []
    with pytest.raises(ValueError):
        cc.validate_calibration(frozen, parent, {})


@pytest.fixture
def synthetic(monkeypatch):
    months = pd.Series(np.repeat(list(cc.MONTH_COUNTS), 3))
    monkeypatch.setattr(cc, "MONTH_COUNTS", {m: 3 for m in cc.MONTH_COUNTS})
    monkeypatch.setattr(cc, "CLASS_COUNTS", [3,3,3])
    X = pd.DataFrame(np.zeros((9, len(cc.MODEL_FEATURE_COLUMNS))), columns=cc.MODEL_FEATURE_COLUMNS)
    return X, pd.Series(Y.copy()), months


def test_monthly_reconciliation(synthetic):
    X, y, months = synthetic
    variants = cc.probability_variants({"unweighted": P, "balanced": P}, STATE)
    results = cc.compare_partitions(y, months, variants)
    for item in results.values():
        assert item["overall"]["metrics"]["observations"] == 9
        assert sum(r["metrics"]["observations"] for r in item["months"].values()) == 9
        assert sum(r["directional_outcomes"]["count"] for r in item["months"].values()) == item["overall"]["directional_outcomes"]["count"]


def test_wrong_month_counts(synthetic):
    X, y, months = synthetic
    months.iloc[0] = months.iloc[-1]
    with pytest.raises(ValueError, match="Monthly observation count"):
        cc.compare_partitions(y, months, cc.probability_variants({"unweighted": P, "balanced": P}, STATE))


@pytest.fixture
def workflow(monkeypatch, tmp_path, synthetic):
    X, y, months = synthetic
    frozen, parent = parent_fixture()
    monkeypatch.setattr(cc, "REPORT_PATH", tmp_path / "assessment.json")
    monkeypatch.setattr(cc, "snapshot", lambda: {"synthetic": True})
    monkeypatch.setattr(cc.cal, "snapshot", lambda: {})
    monkeypatch.setattr(cc, "verified_report", lambda *args: frozen)
    monkeypatch.setattr(cc.imb, "run_weighting", lambda **kw: (parent, "VERIFIED"))
    monkeypatch.setattr(cc.initial, "load_development_data", lambda: object())
    monkeypatch.setattr(cc, "validation_inputs", lambda data: (X, y, months))
    monkeypatch.setattr(cc.cal, "load_probabilities", lambda parent, X: ({"unweighted": P, "balanced": P}, {}))
    monkeypatch.setattr(cc, "reference_metrics", lambda: {"reference": cc.summarize(y, P)["metrics"]})
    return frozen, parent


def test_lifecycle_and_display(workflow, capsys):
    report, status = cc.run_comparison()
    assert status == "CREATED"
    before = cc.REPORT_PATH.read_bytes(), cc.REPORT_PATH.stat().st_mtime_ns
    assert cc.run_comparison() == (report, "REUSED")
    assert cc.run_comparison(verify_only=True) == (report, "VERIFIED")
    assert before == (cc.REPORT_PATH.read_bytes(), cc.REPORT_PATH.stat().st_mtime_ns)
    payload = dict(report)
    assert payload.pop("assessment_id") == canonical_sha256(payload)
    cli.print_report(report, status)
    assert "balanced_calibrated" in capsys.readouterr().out
    assert report["policy"]["calibrator_fitted"] is False


def test_missing_report(workflow):
    with pytest.raises(FileNotFoundError):
        cc.run_comparison(verify_only=True)


def test_changed_source(workflow, monkeypatch):
    monkeypatch.setattr(cc, "snapshot", Mock(side_effect=[{}, {"changed": True}]))
    with pytest.raises(ValueError, match="Source changed"):
        cc.run_comparison()
    assert not cc.REPORT_PATH.exists()


def test_report_tampering(workflow):
    cc.run_comparison()
    cc.REPORT_PATH.write_text('{"tampered":true}', encoding="utf-8")
    with pytest.raises(ValueError):
        cc.run_comparison(verify_only=True)
    assert cc.REPORT_PATH.read_text(encoding="utf-8") == '{"tampered":true}'


@pytest.mark.parametrize("which", ["base", "calibration"])
def test_fit_guards(workflow, monkeypatch, which):
    def forbidden(**kwargs):
        if which == "base":
            XGBClassifier().fit(None, None)
        else:
            cc.cal.fit_temperature(P, Y)
    monkeypatch.setattr(cc.imb, "run_weighting", forbidden)
    with pytest.raises(AssertionError, match="fit forbidden"):
        cc.run_comparison()
    assert not cc.REPORT_PATH.exists()


@pytest.mark.parametrize("path", ["test_supervised.parquet", "candles_2026-10.parquet", "supervised-v1/test/supervised_manifest.json"])
def test_test_guard(path):
    with pytest.raises(AssertionError, match="Forbidden"):
        cli.guard_path(path)


def test_real_validation_boundary(monkeypatch):
    monkeypatch.setattr(cc.initial, "validate_development_data", lambda data: None)
    n = sum(cc.MONTH_COUNTS.values())
    opens = pd.date_range("2026-04-01", periods=n, freq="min", tz="UTC")
    t = pd.DataFrame({"open_time": opens, "prediction_time": opens + pd.Timedelta(minutes=1),
                      "target_time": opens + pd.Timedelta(minutes=16)}).astype("datetime64[us, UTC]")
    X = pd.DataFrame(np.zeros((n, len(cc.MODEL_FEATURE_COLUMNS))), columns=cc.MODEL_FEATURE_COLUMNS)
    y = pd.Series(np.repeat([0,1,2], cc.CLASS_COUNTS), dtype="int8")
    data = SimpleNamespace(dataset_id=cc.EXPECTED_DATASET_ID, X_val=X, y_val=y, validation_timestamps=t)
    assert len(cc.validation_inputs(data)[0]) == 131025
    t.loc[0, "target_time"] += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="target timeline"):
        cc.validation_inputs(data)


def test_native_frozen_model_loading(monkeypatch, tmp_path):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(90, len(cc.MODEL_FEATURE_COLUMNS))), columns=cc.MODEL_FEATURE_COLUMNS)
    y = np.arange(90, dtype=np.int8) % 3
    X.iloc[:, 0] += y
    parent = {"candidates": {}}
    # Synthetic fitting is deliberately outside the production no-fit workflow.
    for name in cc.imb.CANDIDATES:
        model = cc.initial.make_model()
        kwargs = {} if name == "unweighted" else {"sample_weight": np.where(y[:60] == 1, .5, 2.)}
        model.fit(X.iloc[:60], y[:60], **kwargs)
        path = tmp_path / cc.imb.MODEL_FILENAMES[name]
        model.save_model(path)
        parent["candidates"][name] = {"model_fingerprint": cc.fingerprint(path)}
    monkeypatch.setattr(cc.imb, "RUN_DIRECTORY", tmp_path)
    monkeypatch.setattr(XGBClassifier, "fit", Mock(side_effect=AssertionError("No refit")))
    outputs, _ = cc.cal.load_probabilities(parent, X.iloc[60:])
    variants = cc.probability_variants(outputs, STATE)
    for p in variants.values():
        assert p.shape == (30, 3)
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
    XGBClassifier.fit.assert_not_called()
