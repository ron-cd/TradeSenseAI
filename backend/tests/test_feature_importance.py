"""Synthetic importance, parent reproduction, and publication checks."""
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from ml.modeling import feature_importance as imp
from ml.modeling import explore_feature_importance as cli
from ml.modeling import walk_forward_search as search
from ml.preprocessing.dataset_registry import canonical_sha256


class Booster:
    def __init__(self, values):
        self.values = values

    def get_score(self, importance_type):
        return self.values[importance_type]


def example_booster():
    a, b = imp.FEATURES[:2]
    return Booster({"weight": {a: 2, b: 1}, "gain": {a: 4, b: 10},
                    "total_gain": {a: 8, b: 10}})


def test_groups_partition_features():
    imp.validate_groups()
    assert [len(v) for v in imp.GROUPS.values()] == [8, 6, 4, 3, 3, 4]
    assert len(imp.FEATURES) == 28
    assert search.configurations()["fast"]["n_estimators"] == 100
    assert search.configurations()["fast"]["learning_rate"] == 0.1


def test_native_statistics_normalization():
    rows = imp.importance_rows(example_booster())
    a, b = imp.FEATURES[:2]
    assert len(rows) == 28
    assert rows[a]["split_share"] == pytest.approx(2/3)
    assert rows[b]["total_gain_share"] == pytest.approx(10/18)
    assert rows[a]["mean_gain"] == 4
    assert all(v == 0 for v in rows[imp.FEATURES[2]].values())
    assert sum(v["total_gain_share"] for v in rows.values()) == pytest.approx(1)


def test_zero_split_booster():
    rows = imp.importance_rows(Booster({k: {} for k in ("weight", "gain", "total_gain")}))
    assert all(all(v == 0 for v in row.values()) for row in rows.values())


@pytest.mark.parametrize("bad", ["unknown", "fraction", "negative", "nan", "inconsistent", "unused_gain"])
def test_bad_native_statistics(bad):
    booster = example_booster()
    a = imp.FEATURES[0]
    if bad == "unknown":
        booster.values["weight"]["unknown"] = 1
    elif bad == "fraction":
        booster.values["weight"][a] = 1.5
    elif bad == "negative":
        booster.values["gain"][a] = -4
    elif bad == "nan":
        booster.values["total_gain"][a] = float("nan")
    elif bad == "inconsistent":
        booster.values["total_gain"][a] = 9
    else:
        booster.values["weight"][a] = 0
    with pytest.raises(ValueError):
        imp.importance_rows(booster)


def test_equal_fold_aggregation():
    rows = imp.importance_rows(example_booster())
    folds = {name: {"features": rows} for name, *_ in search.FOLDS}
    result = imp.aggregate(folds)
    assert result["ranking"][0] == imp.FEATURES[1]
    assert result["features"][imp.FEATURES[0]]["folds_used"] == 3
    assert result["groups"]["trend"]["mean_total_gain_share"] == pytest.approx(1)
    assert sum(r["mean_split_share"] for r in result["groups"].values()) == pytest.approx(1)
    # Changing raw totals by 100x in one fold must not change the normalized mean.
    b = example_booster()
    for key in ("gain", "total_gain"):
        b.values[key] = {k: v * 100 for k, v in b.values[key].items()}
    folds["fold_1"] = {"features": imp.importance_rows(b)}
    assert imp.aggregate(folds) == result


@pytest.fixture
def workflow(monkeypatch, tmp_path):
    opens = pd.date_range("2025-03-31 23:20", periods=65, freq="min", tz="UTC").as_unit("us")
    t = pd.DataFrame({"open_time": opens, "prediction_time": opens + pd.Timedelta(minutes=1),
                      "target_time": opens + pd.Timedelta(minutes=16)}).astype("datetime64[us, UTC]")
    rng = np.random.default_rng(42)
    y = pd.Series(np.arange(65) % 3, dtype="int8")
    X = pd.DataFrame(rng.normal(size=(65, 28)), columns=imp.FEATURES)
    X.iloc[:, 0] += y.to_numpy()
    monkeypatch.setattr(search, "TRAIN_ROWS", len(X))
    monkeypatch.setattr(search, "FIRST_OPEN", opens[0])
    monkeypatch.setattr(search, "TRAIN_END", t.target_time.iloc[-1])
    monkeypatch.setattr(search, "FOLDS", (("fold_1", "2025-04-01", "2025-04-01 00:40", 25, 25),))
    monkeypatch.setattr(search, "CHANGES", {"fast": {"n_estimators": 3, "learning_rate": 0.1}})
    context = {"search_id": imp.SEARCH_ID, "synthetic": True}
    parent = search.build_report({"synthetic": True}, X, y, t)
    monkeypatch.setattr(imp, "load_parent", lambda: (parent, context))
    monkeypatch.setattr(search, "load_training", lambda: (X, y, t))
    monkeypatch.setattr(imp, "REPORT_PATH", tmp_path / "importance.json")
    return parent, context


def test_native_parent_reproduction_and_lifecycle(workflow, monkeypatch, capsys):
    report, status = imp.run_importance()
    assert status == "CREATED"
    assert report["results"]["fold_1"]["score"] == workflow[0]["results"]["fast"]["fold_1"]
    assert len(report["summary"]["ranking"]) == 28
    before = imp.REPORT_PATH.read_bytes(), imp.REPORT_PATH.stat().st_mtime_ns
    original = imp.fit_importance
    mock = Mock(side_effect=AssertionError("Unexpected fit"))
    monkeypatch.setattr(imp, "fit_importance", mock)
    assert imp.run_importance() == (report, "REUSED")
    assert imp.run_importance(verify_only=True) == (report, "VERIFIED")
    mock.assert_not_called()
    monkeypatch.setattr(imp, "fit_importance", original)
    assert imp.run_importance(verify_only=True, recompute=True) == (report, "RECOMPUTED")
    assert before == (imp.REPORT_PATH.read_bytes(), imp.REPORT_PATH.stat().st_mtime_ns)
    cli.print_report(report, "VERIFIED")
    assert "predictions not recomputed" in capsys.readouterr().out


def test_missing_verify_only(workflow):
    with pytest.raises(FileNotFoundError):
        imp.run_importance(verify_only=True)


def test_recompute_requires_verify(workflow):
    with pytest.raises(ValueError, match="requires"):
        imp.run_importance(recompute=True)


def test_parent_prediction_mismatch(workflow):
    workflow[0]["results"]["fast"]["fold_1"]["raw_sha256"] = "wrong"
    with pytest.raises(ValueError, match="reproduction failed"):
        imp.run_importance()
    assert not imp.REPORT_PATH.exists()


def test_parent_boundary_mismatch(workflow):
    workflow[0]["folds"]["fold_1"]["fit_rows"] += 1
    with pytest.raises(ValueError, match="metadata changed"):
        imp.run_importance()
    assert not imp.REPORT_PATH.exists()


def test_source_change_rejected(workflow, monkeypatch):
    parent, context = workflow
    monkeypatch.setattr(imp, "load_parent", Mock(side_effect=[(parent, context), (parent, {"changed": True})]))
    with pytest.raises(ValueError, match="Source changed"):
        imp.run_importance()
    assert not imp.REPORT_PATH.exists()


@pytest.mark.parametrize("change", ["identity", "summary", "normalization", "score", "policy"])
def test_tampered_report_rejected(workflow, change):
    report, _ = imp.run_importance()
    if change == "identity":
        report["importance_id"] = "bad"
    else:
        if change == "summary":
            report["summary"]["ranking"].reverse()
        elif change == "normalization":
            report["results"]["fold_1"]["features"][imp.FEATURES[0]]["split_share"] += 1
        elif change == "score":
            report["results"]["fold_1"]["score"]["raw_sha256"] = "bad"
        else:
            report["policy"] = {**report["policy"], "feature_removed": True}
        report.pop("importance_id")
        report["importance_id"] = canonical_sha256(report)
    imp.REPORT_PATH.write_text(json.dumps(report), encoding="utf-8")
    before = imp.REPORT_PATH.read_bytes()
    with pytest.raises(ValueError):
        imp.run_importance(verify_only=True)
    assert imp.REPORT_PATH.read_bytes() == before


@pytest.mark.parametrize("path", ["data/candles_2026-04.parquet", "supervised-v1/validation/supervised_manifest.json", "test_supervised.parquet", "candles_2026-10.parquet"])
def test_heldout_guard(path):
    with pytest.raises(AssertionError, match="Forbidden"):
        cli.guard_path(path)


def test_guard_allows_training():
    cli.guard_path("supervised-v1/train/train_supervised.parquet")
    cli.guard_path("data/candles_2025-04.parquet")


@pytest.mark.parametrize("mode", ["approved", "wrong_id", "changed_contract"])
def test_parent_loader_contract(monkeypatch, tmp_path, mode):
    # Exercise the actual parent loader (not the workflow fixture's stub).
    opens = pd.date_range("2025-03-31 23:20", periods=65, freq="min", tz="UTC").as_unit("us")
    t = pd.DataFrame({"open_time": opens, "prediction_time": opens + pd.Timedelta(minutes=1),
                      "target_time": opens + pd.Timedelta(minutes=16)}).astype("datetime64[us, UTC]")
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(65, 28)), columns=imp.FEATURES)
    y = pd.Series(np.arange(65) % 3, dtype="int8")
    monkeypatch.setattr(search, "TRAIN_ROWS", 65)
    monkeypatch.setattr(search, "FIRST_OPEN", opens[0])
    monkeypatch.setattr(search, "TRAIN_END", t.target_time.iloc[-1])
    monkeypatch.setattr(search, "FOLDS", (("fold_1", "2025-04-01", "2025-04-01 00:40", 25, 25),))
    monkeypatch.setattr(search, "CHANGES", {"fast": {"n_estimators": 3}})
    context = {"synthetic": True}
    parent = search.build_report(context, X, y, t)
    if mode == "changed_contract":
        parent["policy"] = {**parent["policy"], "external_validation_scored": True}
        parent.pop("search_id")
        parent["search_id"] = canonical_sha256(parent)
    monkeypatch.setattr(imp, "SEARCH_ID", "wrong" if mode == "wrong_id" else parent["search_id"])
    monkeypatch.setattr(search, "source_context", lambda: context)
    monkeypatch.setattr(search, "REPORT_PATH", tmp_path / "search.json")
    search.REPORT_PATH.write_text(json.dumps(parent), encoding="utf-8")
    if mode == "approved":
        loaded, lineage = imp.load_parent()
        assert loaded == parent
        assert lineage["search_id"] == parent["search_id"]
        assert lineage["search_source_context"] == context
    else:
        with pytest.raises(ValueError, match="Unapproved search identity" if mode == "wrong_id" else "Frozen search contract"):
            imp.load_parent()
