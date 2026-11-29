"""Synthetic paired ablation, provenance, and publication checks."""
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from ml.modeling import feature_ablation as ab
from ml.modeling import explore_feature_ablation as cli
from ml.modeling import feature_importance as imp
from ml.modeling import walk_forward_search as search
from ml.preprocessing.dataset_registry import canonical_sha256


def test_nine_exact_subsets():
    configs = ab.configurations()
    assert list(configs) == ["all_features", "without_trend", "without_momentum", "without_volatility",
                             "without_volume_order_flow", "without_candlestick", "without_returns", "without_atr", "atr_only"]
    assert [len(v) for v in configs.values()] == [28, 20, 22, 24, 25, 25, 24, 27, 1]
    for group, members in imp.GROUPS.items():
        assert configs[f"without_{group}"] == [f for f in imp.FEATURES if f not in members]
    assert configs["without_atr"] == [f for f in imp.FEATURES if f != ab.ATR]
    assert configs["atr_only"] == [ab.ATR]
    assert configs["all_features"] == list(imp.FEATURES)


@pytest.fixture
def workflow(monkeypatch, tmp_path):
    opens = pd.date_range("2025-03-31 23:20", periods=145, freq="min", tz="UTC").as_unit("us")
    t = pd.DataFrame({"open_time": opens, "prediction_time": opens + pd.Timedelta(minutes=1),
                      "target_time": opens + pd.Timedelta(minutes=16)}).astype("datetime64[us, UTC]")
    rng = np.random.default_rng(42)
    y = pd.Series(np.arange(len(t)) % 3, dtype="int8")
    X = pd.DataFrame(rng.normal(size=(len(t), 28)), columns=imp.FEATURES)
    X.iloc[:, 0] += y.to_numpy()
    monkeypatch.setattr(search, "TRAIN_ROWS", len(t))
    monkeypatch.setattr(search, "FIRST_OPEN", opens[0])
    monkeypatch.setattr(search, "TRAIN_END", t.target_time.iloc[-1])
    monkeypatch.setattr(search, "FOLDS", (("fold_1", "2025-04-01", "2025-04-01 00:40", 25, 25),
                                        ("fold_2", "2025-04-01 00:40", "2025-04-01 01:20", 65, 25),
                                        ("fold_3", "2025-04-01 01:20", "2025-04-01 02:00", 105, 25)))
    monkeypatch.setattr(search, "CHANGES", {"fast": {"n_estimators": 3, "learning_rate": 0.1}})
    context = {"importance_id": ab.IMPORTANCE_ID, "search_id": ab.SEARCH_ID, "synthetic": True}
    # Deterministic real metric pipeline, synthetic probabilities for rapid failure tests.
    real_fit = search.fit_and_score
    def fake_fit(xf, yf, xs, ys, params):
        assert tuple(xf.columns) == tuple(xs.columns)
        assert xf.index.equals(yf.index) and xs.index.equals(ys.index)
        assert params == search.configurations()["fast"]
        # Different subsets produce different scores, independent of scoring labels.
        z = np.column_stack((xs.iloc[:, 0].to_numpy(), np.zeros(len(xs)), -xs.iloc[:, 0].to_numpy()))
        p = np.exp(z - z.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
        return {**search.metrics(ys, p), "raw_sha256": search.initial.array_sha256(p),
                "normalization": {"raw_dtype": "float64", "maximum_raw_row_sum_error": 0.0,
                                  "maximum_normalization_adjustment": 0.0}}
    monkeypatch.setattr(search, "fit_and_score", fake_fit)
    parent_search = search.build_report({"synthetic": True}, X, y, t)
    parent = {"configuration": parent_search["configurations"]["fast"], "folds": parent_search["folds"],
              "groups": {k: list(v) for k, v in imp.GROUPS.items()},
              "results": {f: {"score": r} for f, r in parent_search["results"]["fast"].items()}}
    monkeypatch.setattr(ab, "load_parent", lambda: (parent, context))
    monkeypatch.setattr(search, "load_training", lambda: (X, y, t))
    monkeypatch.setattr(ab, "REPORT_PATH", tmp_path / "ablation.json")
    return parent, context, X, y, t, real_fit


def test_same_rows_and_exactly_27_fits(workflow, monkeypatch):
    parent, _, X, y, t, _ = workflow
    calls = []
    original = search.fit_and_score
    def spy(xf, yf, xs, ys, params):
        calls.append((list(xf.columns), xf.index.tolist(), xs.index.tolist(), yf.tolist(), ys.tolist()))
        return original(xf, yf, xs, ys, params)
    monkeypatch.setattr(search, "fit_and_score", spy)
    report, status = ab.run_ablation()
    assert status == "CREATED" and len(calls) == report["fit_count"] == 27
    for i, (fold, (fi, si, _)) in enumerate(search.split_folds(t).items()):
        for j, cols in enumerate(ab.configurations().values()):
            assert calls[i * 9 + j] == (cols, fi.tolist(), si.tolist(), y.iloc[fi].tolist(), y.iloc[si].tolist())
        assert report["results"][ab.REFERENCE][fold] == parent["results"][fold]["score"]
    assert len(X.columns) == 28
    assert not report["policy"]["feature_subset_selected"]


def test_paired_deltas_and_counts(workflow):
    report, _ = ab.run_ablation()
    for name, row in report["summary"].items():
        scores = report["results"][name]
        for metric in ab.MEASURES:
            expected = [ab.score_values(scores[f])[metric] - ab.score_values(report["results"][ab.REFERENCE][f])[metric] for f in scores]
            assert row["mean_deltas"][metric] == pytest.approx(np.mean(expected), abs=1e-12)
        assert sum(row["directional_outcomes"].values()) == sum(
            sum(m[0] + m[2] for m in r["metrics"]["confusion_matrix"]) for r in scores.values())
    assert all(v == 0 for v in report["summary"][ab.REFERENCE]["mean_deltas"].values())


def test_lifecycle_no_fit_and_no_data_load(workflow, monkeypatch, capsys):
    report, _ = ab.run_ablation()
    before = ab.REPORT_PATH.read_bytes(), ab.REPORT_PATH.stat().st_mtime_ns
    original, loader = search.fit_and_score, search.load_training
    monkeypatch.setattr(search, "fit_and_score", Mock(side_effect=AssertionError("Unexpected fit")))
    monkeypatch.setattr(search, "load_training", Mock(side_effect=AssertionError("Unexpected load")))
    assert ab.run_ablation() == (report, "REUSED")
    assert ab.run_ablation(verify_only=True) == (report, "VERIFIED")
    search.fit_and_score.assert_not_called(); search.load_training.assert_not_called()
    monkeypatch.setattr(search, "fit_and_score", original)
    monkeypatch.setattr(search, "load_training", loader)
    assert ab.run_ablation(verify_only=True, recompute=True) == (report, "RECOMPUTED")
    assert before == (ab.REPORT_PATH.read_bytes(), ab.REPORT_PATH.stat().st_mtime_ns)
    cli.print_report(report, "VERIFIED")
    output = capsys.readouterr().out
    assert "predictions not recomputed" in output and "atr_only" in output


def test_native_all_nine_subsets_and_reproduction(workflow, monkeypatch):
    parent, context, X, y, t, real_fit = workflow
    monkeypatch.setattr(search, "fit_and_score", real_fit)
    actual = search.build_report({"synthetic": True}, X, y, t)
    parent["results"] = {f: {"score": r} for f, r in actual["results"]["fast"].items()}
    report, status = ab.run_ablation()
    assert status == "CREATED" and report["fit_count"] == 27
    assert report["results"][ab.REFERENCE] == actual["results"]["fast"]
    assert ab.run_ablation(verify_only=True, recompute=True) == (report, "RECOMPUTED")


def test_missing_verify(workflow):
    with pytest.raises(FileNotFoundError):
        ab.run_ablation(verify_only=True)


def test_invalid_recompute(workflow):
    with pytest.raises(ValueError, match="requires"):
        ab.run_ablation(recompute=True)


def test_reference_mismatch_stops(workflow, monkeypatch):
    workflow[0]["results"]["fold_1"]["score"]["raw_sha256"] = "0" * 64
    spy = Mock(wraps=search.fit_and_score)
    monkeypatch.setattr(search, "fit_and_score", spy)
    with pytest.raises(ValueError, match="reference reproduction failed"):
        ab.run_ablation()
    assert spy.call_count == 1
    assert not ab.REPORT_PATH.exists()


def test_changed_fold_stops(workflow):
    workflow[0]["folds"]["fold_1"]["score_rows"] += 1
    with pytest.raises(ValueError, match="metadata changed"):
        ab.run_ablation()
    assert not ab.REPORT_PATH.exists()


def test_changed_sources_stop_publication(workflow, monkeypatch):
    parent, context, *_ = workflow
    monkeypatch.setattr(ab, "load_parent", Mock(side_effect=[(parent, context), (parent, {"changed": True})]))
    with pytest.raises(ValueError, match="Source changed"):
        ab.run_ablation()
    assert not ab.REPORT_PATH.exists()


@pytest.mark.parametrize("change", ["identity", "summary", "subset", "policy", "support", "reference", "metric", "hash", "missing_fold"])
def test_tampered_report_rejected(workflow, change):
    report, _ = ab.run_ablation()
    if change == "identity":
        report["ablation_id"] = "wrong"
    else:
        if change == "summary": report["summary"]["atr_only"]["mean_deltas"]["sign_auc"] += 0.1
        elif change == "subset": report["feature_subsets"]["atr_only"] = list(imp.FEATURES)
        elif change == "policy": report["policy"] = {**report["policy"], "test_partition_used": True}
        elif change == "support": report["results"]["atr_only"]["fold_1"]["metrics"]["observations"] += 1
        elif change == "reference": report["results"][ab.REFERENCE]["fold_1"]["raw_sha256"] = "0" * 64
        elif change == "metric": report["results"]["atr_only"]["fold_1"]["metrics"]["macro_f1"] = 1.0
        elif change == "hash": report["results"]["atr_only"]["fold_1"]["raw_sha256"] = "bad"
        elif change == "missing_fold": report["results"]["atr_only"].pop("fold_3")
        report.pop("ablation_id")
        report["ablation_id"] = canonical_sha256(report)
    ab.REPORT_PATH.write_text(json.dumps(report), encoding="utf-8")
    before = ab.REPORT_PATH.read_bytes()
    with pytest.raises(ValueError):
        ab.run_ablation(verify_only=True)
    assert ab.REPORT_PATH.read_bytes() == before


@pytest.mark.parametrize("mode", ["approved", "wrong_id", "changed_contract", "wrong_search"])
def test_parent_loader(workflow, monkeypatch, tmp_path, mode):
    _, _, X, y, t, _ = workflow
    # Build a genuine synthetic search and importance report, then exercise the real loader.
    monkeypatch.setattr(search, "fit_and_score", workflow[-1])
    p = search.build_report({"synthetic": True}, X, y, t)
    lineage = {"synthetic": True}
    approved = imp.build_report(p, lineage, X, y, t)
    if mode == "changed_contract":
        approved["policy"] = {**approved["policy"], "feature_removed": True}
        approved.pop("importance_id")
        approved["importance_id"] = canonical_sha256(approved)
    monkeypatch.setattr(imp, "load_parent", lambda: (p, lineage))
    monkeypatch.setattr(imp, "REPORT_PATH", tmp_path / "importance.json")
    imp.REPORT_PATH.write_text(json.dumps(approved), encoding="utf-8")
    monkeypatch.setattr(ab, "IMPORTANCE_ID", "wrong" if mode == "wrong_id" else approved["importance_id"])
    monkeypatch.setattr(ab, "SEARCH_ID", "wrong" if mode == "wrong_search" else p["search_id"])
    # The real load_parent also fingerprints the new files at their actual paths.
    original_loader = REAL_PARENT_LOADER
    if mode == "approved":
        loaded, context = original_loader()
        assert loaded == approved and context["importance_id"] == approved["importance_id"]
    else:
        with pytest.raises(ValueError):
            original_loader()


REAL_PARENT_LOADER = ab.load_parent


@pytest.mark.parametrize("path", ["data/candles_2026-04.parquet", "supervised-v1/validation/supervised_manifest.json",
                                  "test_supervised.parquet", "candles_2026-10.parquet"])
def test_heldout_guard(path):
    with pytest.raises(AssertionError, match="Forbidden"):
        cli.guard_path(path)


def test_guard_allows_training():
    cli.guard_path("supervised-v1/train/train_supervised.parquet")
    cli.guard_path("data/candles_2025-04.parquet")
