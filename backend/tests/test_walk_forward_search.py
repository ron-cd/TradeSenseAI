"""Synthetic checks for fixed-budget training-only walk-forward search."""
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from ml.modeling import walk_forward_search as search
from ml.modeling import explore_walk_forward as cli
from ml.preprocessing.dataset_registry import canonical_sha256


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    opens = pd.date_range("2025-03-31 23:20", periods=65, freq="min", tz="UTC").as_unit("us")
    t = pd.DataFrame({"open_time": opens, "prediction_time": opens + pd.Timedelta(minutes=1),
                      "target_time": opens + pd.Timedelta(minutes=16)}).astype("datetime64[us, UTC]")
    rng = np.random.default_rng(42)
    y = pd.Series(np.arange(65) % 3, dtype="int8")
    X = pd.DataFrame(rng.normal(size=(65, 28)), columns=search.MODEL_FEATURE_COLUMNS)
    X.iloc[:, 0] += y.to_numpy()
    monkeypatch.setattr(search, "TRAIN_ROWS", 65)
    monkeypatch.setattr(search, "FIRST_OPEN", opens[0])
    monkeypatch.setattr(search, "TRAIN_END", t.target_time.iloc[-1])
    monkeypatch.setattr(search, "FOLDS", (("fold_1", "2025-04-01", "2025-04-01 00:40", 25, 25),))
    monkeypatch.setattr(search, "CHANGES", {"reference": {"n_estimators": 3}, "shallow": {"n_estimators": 3, "max_depth": 2}})
    monkeypatch.setattr(search, "REPORT_PATH", tmp_path / "search.json")
    monkeypatch.setattr(search, "source_context", lambda: {"synthetic": True})
    monkeypatch.setattr(search, "load_training", lambda: (X, y, t))
    return X, y, t


def test_frozen_production_contract():
    assert len(search.CHANGES) == 6
    assert [f[3] for f in search.FOLDS] == [216426, 347466, 479946]
    assert [f[4] for f in search.FOLDS] == [131025, 132465, 132465]
    assert all(p["objective"] == "multi:softprob" and p["n_jobs"] == 1 for p in search.configurations().values())
    assert search.configurations()["reference"] == dict(search.MODEL_PARAMETERS)


def test_purge_and_boundaries(synthetic):
    _, _, t = synthetic
    fit, score, meta = search.split_folds(t)["fold_1"]
    assert fit.tolist() == list(range(25))
    assert score.tolist() == list(range(40, 65))
    assert len(set(fit) & set(score)) == 0
    assert score[0] - fit[-1] - 1 == 15
    assert meta["fit_last_target"] == meta["score_first_open"]


@pytest.mark.parametrize("problem", ["feature", "dtype", "label", "index", "gap", "target"])
def test_training_contract(synthetic, problem):
    X, y, t = [a.copy() for a in synthetic]
    if problem == "feature":
        X = X.iloc[:, ::-1]
    elif problem == "dtype":
        X = X.astype("float32")
    elif problem == "label":
        y.iloc[0] = 3
    elif problem == "index":
        y.index += 1
    elif problem == "gap":
        t.loc[1, "open_time"] = t.loc[0, "open_time"]
    elif problem == "target":
        t.loc[1, "target_time"] += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError):
        search.validate_training(X, y, t)


def test_wrong_fold_count(synthetic):
    with pytest.raises(ValueError, match="Fold count"):
        search.split_folds(synthetic[2], (("bad", "2025-04-01", "2025-04-01 00:40", 26, 25),))


def test_perfect_ranking():
    y = np.array([0, 1, 2], dtype=np.int8)
    result = search.metrics(y, np.eye(3))
    assert result["sign_auc"] == result["movement_auc"] == result["movement_ap"] == 1.0


def test_constant_ranking():
    y = np.array([0, 1, 2], dtype=np.int8)
    result = search.metrics(y, np.tile([0.1, 0.8, 0.1], (3, 1)))
    assert result["sign_auc"] == result["movement_auc"] == 0.5
    assert result["movement_ap"] == pytest.approx(2/3)


def test_missing_class_rejected():
    with pytest.raises(ValueError, match="All three"):
        search.class_counts(np.array([0, 1], dtype=np.int8))


def test_selection_order(synthetic):
    a = {"mean_sign_auc": 0.51, "mean_log_loss": 0.2, "mean_movement_ap": 0.9}
    b = {"mean_sign_auc": 0.52, "mean_log_loss": 0.9, "mean_movement_ap": 0.1}
    assert search.choose({"reference": a, "shallow": b}) == "shallow"
    b["mean_sign_auc"] = a["mean_sign_auc"]
    assert search.choose({"reference": a, "shallow": b}) == "reference"
    assert search.choose({"reference": a, "shallow": a}) == "reference"


@pytest.fixture
def fake_score(monkeypatch, synthetic):
    def score(X_fit, y_fit, X_score, y_score, params):
        assert len(X_fit) == len(y_fit) == 25
        assert len(X_score) == len(y_score) == 25
        assert X_fit.index.max() < X_score.index.min()
        return {**search.metrics(y_score, np.tile([0.1, 0.8, 0.1], (len(y_score), 1))),
                "raw_sha256": "a" * 64, "normalization": {}}
    mock = Mock(side_effect=score)
    monkeypatch.setattr(search, "fit_and_score", mock)
    return mock


def test_lifecycle_and_display(fake_score, capsys):
    r, status = search.run_search()
    assert status == "CREATED"
    assert fake_score.call_count == 2
    before = search.REPORT_PATH.read_bytes(), search.REPORT_PATH.stat().st_mtime_ns
    assert search.run_search() == (r, "REUSED")
    assert search.run_search(verify_only=True) == (r, "VERIFIED")
    assert fake_score.call_count == 2
    assert search.run_search(verify_only=True, recompute=True) == (r, "RECOMPUTED")
    assert fake_score.call_count == 4
    assert before == (search.REPORT_PATH.read_bytes(), search.REPORT_PATH.stat().st_mtime_ns)
    cli.print_report(r, "VERIFIED")
    assert "predictions not recomputed" in capsys.readouterr().out


def test_missing_verify_only(fake_score):
    with pytest.raises(FileNotFoundError):
        search.run_search(verify_only=True)
    fake_score.assert_not_called()


def test_recompute_requires_verify(fake_score):
    with pytest.raises(ValueError, match="requires"):
        search.run_search(recompute=True)
    fake_score.assert_not_called()


def test_source_changed(fake_score, monkeypatch):
    monkeypatch.setattr(search, "source_context", Mock(side_effect=[{"old": True}, {"new": True}]))
    with pytest.raises(ValueError, match="Source changed"):
        search.run_search()
    assert not search.REPORT_PATH.exists()


def test_report_tampering(fake_score):
    r, _ = search.run_search()
    r["selected_configuration"] = "shallow"
    search.REPORT_PATH.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="identity"):
        search.run_search(verify_only=True)


def test_rehashed_selection_rejected(fake_score):
    r, _ = search.run_search()
    r["selected_configuration"] = "shallow"
    r.pop("search_id")
    r["search_id"] = canonical_sha256(r)
    with pytest.raises(ValueError, match="selection"):
        search.verify_report(r, search.source_context())


def test_rehashed_support_rejected(fake_score):
    r, _ = search.run_search()
    r["results"]["reference"]["fold_1"]["metrics"]["confusion_matrix"][0][0] += 1
    r.pop("search_id")
    r["search_id"] = canonical_sha256(r)
    with pytest.raises(ValueError, match="support"):
        search.verify_report(r, search.source_context())


@pytest.mark.parametrize("path", ["data/candles_2026-04.parquet", "supervised-v1/validation/supervised_manifest.json", "test_supervised.parquet", "candles_2026-10.parquet"])
def test_heldout_guards(path):
    with pytest.raises(AssertionError, match="Forbidden"):
        cli.guard_path(path)


def test_guard_allows_training():
    cli.guard_path("data/candles_2025-04.parquet")
    cli.guard_path("supervised-v1/train/train_supervised.parquet")


def test_native_synthetic_search(synthetic):
    r, status = search.run_search()
    assert status == "CREATED"
    assert r["fit_count"] == 2
    assert all(0 <= v["mean_sign_auc"] <= 1 for v in r["summary"].values())
    assert search.run_search(verify_only=True, recompute=True) == (r, "RECOMPUTED")


def test_production_calendar_counts_without_market_data():
    opens = pd.date_range(search.FIRST_OPEN, periods=search.TRAIN_ROWS, freq="min").as_unit("us")
    times = pd.DataFrame({"open_time": opens, "target_time": opens + pd.Timedelta(minutes=16)})
    folds = search.split_folds(times)
    for name, start, end, nfit, nscore in search.FOLDS:
        fi, si, meta = folds[name]
        assert len(fi) == nfit and len(si) == nscore
        assert si[0] - fi[-1] - 1 == 15
        assert times.target_time.iloc[si[-1]] == pd.Timestamp(end, tz="UTC")
    assert times.open_time.iloc[folds["fold_3"][1][-1]] < pd.Timestamp("2026-01-01", tz="UTC")


def test_recomputation_mismatch_preserves_report(fake_score):
    search.run_search()
    before = search.REPORT_PATH.read_bytes()
    old = fake_score.side_effect
    def changed(*args):
        result = old(*args)
        result["raw_sha256"] = "b" * 64
        return result
    fake_score.side_effect = changed
    with pytest.raises(ValueError, match="Recomputed search differs"):
        search.run_search(verify_only=True, recompute=True)
    assert search.REPORT_PATH.read_bytes() == before
