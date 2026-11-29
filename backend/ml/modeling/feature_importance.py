"""Native tree importance for the approved fast walk-forward configuration."""
import math
import json
from statistics import mean

import numpy as np
from xgboost import XGBClassifier

from ml.modeling import walk_forward_search as search
from ml.modeling import xgboost_initial as initial
from ml.preprocessing.dataset_registry import canonical_sha256, publish_or_verify_json
from ml.preprocessing.feature_storage import fingerprint
from ml.preprocessing.supervised_config import BACKEND, MODEL_FEATURE_COLUMNS

VERSION = "feature-importance-v1"
SEARCH_ID = "a1ef522a362b11d70622bb97e1f8189dd1cc7808af6cd5eaacf43ab6c9ff684c"
REPORT_PATH = BACKEND / "reports/modeling-v1" / VERSION / "feature_importance.json"
FEATURES = tuple(MODEL_FEATURE_COLUMNS)
GROUPS = {
    "trend": ("sma_20_distance", "sma_50_distance", "sma_200_distance",
              "ema_7_distance", "ema_25_distance", "ema_50_distance", "ema_99_distance", "ema_200_distance"),
    "momentum": ("rsi_14", "macd_line_relative", "macd_signal_relative", "macd_histogram_relative", "stoch_rsi_k", "stoch_rsi_d"),
    "volatility": ("atr_14_relative", "bb_20_bandwidth", "bb_20_percent_b", "candle_range_relative"),
    "volume_order_flow": ("relative_volume_20", "taker_buy_volume_ratio", "obv_change_20_relative"),
    "candlestick": ("candle_body_relative", "upper_wick_relative", "lower_wick_relative"),
    "returns": ("return_1", "return_5", "return_15", "return_60"),
}
IMPLEMENTATIONS = ("ml/modeling/feature_importance.py", "ml/modeling/explore_feature_importance.py")
POLICY = {
    "fit_partition": "training_only", "configuration": "fast", "sample_weight": None,
    "early_stopping": False, "external_validation_scored": False, "test_partition_used": False,
    "calibration_fitted": False, "final_model_fitted": False, "threshold_selected": False,
    "feature_removed": False, "feature_subset_selected": False,
    "aggregation": "equal_fold_mean_of_normalized_total_gain_and_split_shares",
    "unused_features": "zero", "zero_split_fold": "all_shares_zero",
    "ranking": "descending_mean_total_gain_share_then_feature_order",
}

require = search.require


def validate_groups():
    flat = [f for group in GROUPS.values() for f in group]
    require(len(flat) == len(set(flat)) == len(FEATURES) and set(flat) == set(FEATURES),
            "Feature groups must partition the approved features exactly.")


def load_parent():
    context = search.source_context()
    before = fingerprint(search.REPORT_PATH)
    parent = initial.read_report(search.REPORT_PATH)
    require(parent["search_id"] == SEARCH_ID, "Unapproved search identity.")
    search.verify_report(parent, context)
    require(parent["selected_configuration"] == "fast", "Unexpected selected configuration.")
    require(parent["configurations"]["fast"] == search.configurations()["fast"], "Fast parameters changed.")
    require(fingerprint(search.REPORT_PATH) == before, "Search report changed while reading.")
    return parent, {
        "search_id": SEARCH_ID,
        "search_report_fingerprint": before,
        "search_source_context": context,
        "implementation_fingerprints": {name: fingerprint(BACKEND / name) for name in IMPLEMENTATIONS},
    }


def importance_rows(booster):
    """Native statistics across all trees; missing (unused) features get zeros."""
    scores = {key: booster.get_score(importance_type=key) for key in ("weight", "gain", "total_gain")}
    for values in scores.values():
        require(set(values) <= set(FEATURES), "Unexpected feature in booster importance.")
    rows = {}
    for name in FEATURES:
        count = float(scores["weight"].get(name, 0))
        gain = float(scores["gain"].get(name, 0))
        total = float(scores["total_gain"].get(name, 0))
        require(math.isfinite(count) and count >= 0 and count.is_integer(), "Invalid split count.")
        rows[name] = {"split_count": int(count), "mean_gain": gain, "total_gain": total}
    return normalize(rows)


def normalize(rows):
    require(set(rows) == set(FEATURES), "Importance feature set changed.")
    for row in rows.values():
        n, g, total = row["split_count"], row["mean_gain"], row["total_gain"]
        require(type(n) is int and n >= 0, "Invalid split count.")
        require(all(math.isfinite(v) and v >= 0 for v in (g, total)), "Invalid gain.")
        require((n != 0 or (g == total == 0)) and math.isclose(n * g, total, rel_tol=2e-6, abs_tol=1e-9),
                "Mean/total gain inconsistency.")
    splits = sum(r["split_count"] for r in rows.values())
    gain = math.fsum(rows[f]["total_gain"] for f in FEATURES)
    return {f: {"split_count": rows[f]["split_count"], "mean_gain": rows[f]["mean_gain"],
                "total_gain": rows[f]["total_gain"],
                "split_share": rows[f]["split_count"] / splits if splits else 0.0,
                "total_gain_share": rows[f]["total_gain"] / gain if gain else 0.0} for f in FEATURES}


def aggregate(folds):
    validate_groups()
    require(set(folds) == {f[0] for f in search.FOLDS}, "Importance folds changed.")
    order = [f[0] for f in search.FOLDS]
    features = {}
    for f in FEATURES:
        rows = [folds[k]["features"][f] for k in order]
        features[f] = {
            "mean_split_share": mean(r["split_share"] for r in rows),
            "mean_total_gain_share": mean(r["total_gain_share"] for r in rows),
            "min_total_gain_share": min(r["total_gain_share"] for r in rows),
            "max_total_gain_share": max(r["total_gain_share"] for r in rows),
            "folds_used": sum(r["split_count"] > 0 for r in rows),
        }
    ranking = sorted(FEATURES, key=lambda f: (-features[f]["mean_total_gain_share"], FEATURES.index(f)))
    groups = {name: {"feature_count": len(members),
                     "mean_total_gain_share": math.fsum(features[f]["mean_total_gain_share"] for f in members),
                     "mean_split_share": math.fsum(features[f]["mean_split_share"] for f in members),
                     "fold_total_gain_shares": {k: math.fsum(folds[k]["features"][f]["total_gain_share"] for f in members) for k in order}}
              for name, members in GROUPS.items()}
    return {"features": features, "ranking": ranking, "groups": groups}


def fit_importance(X_fit, y_fit, X_score, y_score, params):
    # Match Phase 3.6's fit, structural checks, and probability pipeline exactly.
    search.class_counts(y_fit)
    search.class_counts(y_score)
    model = XGBClassifier(**params)
    model.fit(X_fit, y_fit)
    booster = model.get_booster()
    learner = json.loads(booster.save_config())["learner"]
    require(learner["objective"]["name"] == "multi:softprob"
            and int(learner["learner_model_param"]["num_class"]) == 3
            and np.array_equal(model.classes_, [0, 1, 2])
            and tuple(booster.feature_names or ()) == tuple(X_fit.columns)
            and booster.num_features() == X_fit.shape[1]
            and booster.num_boosted_rounds() == params["n_estimators"]
            and len(booster.get_dump()) == 3 * params["n_estimators"], "Unexpected fitted model structure.")
    raw = model.predict_proba(X_score, validate_features=True, iteration_range=(0, params["n_estimators"]))
    p, diagnostics = initial.prepare_probabilities(raw, len(X_score))
    score = {**search.metrics(y_score, p), "raw_sha256": initial.array_sha256(raw), "normalization": diagnostics}
    return score, importance_rows(booster)


def build_report(parent, context, X, y, t):
    validate_groups()
    search.validate_training(X, y, t)
    params = parent["configurations"]["fast"]
    results = {}
    for fold, (fi, si, meta) in search.split_folds(t).items():
        X_fit, y_fit, X_score, y_score = X.iloc[fi], y.iloc[fi], X.iloc[si], y.iloc[si]
        actual = {**meta, "fit_class_counts": search.class_counts(y_fit),
                  "score_class_counts": search.class_counts(y_score),
                  "score_labels_sha256": initial.array_sha256(np.asarray(y_score, dtype=np.int8))}
        require(actual == parent["folds"][fold], f"Parent fold metadata changed: {fold}")
        print(f"Recreating {fold}: fast (importance only)", flush=True)
        score, rows = fit_importance(X_fit, y_fit, X_score, y_score, params)
        require(canonical_sha256(score) == canonical_sha256(parent["results"]["fast"][fold]),
                f"Parent prediction/metric reproduction failed: {fold}")
        results[fold] = {"score": score, "features": rows}
    report = {"version": VERSION, "status": "PASSED", "source_context": context,
              "configuration": params, "feature_columns": list(FEATURES),
              "groups": {k: list(v) for k, v in GROUPS.items()}, "policy": POLICY,
              "folds": parent["folds"], "results": results, "summary": aggregate(results),
              "fit_count": len(results)}
    report["importance_id"] = canonical_sha256(report)
    return report


def verify_report(report, parent, context):
    payload = dict(report)
    require(payload.pop("importance_id", None) == canonical_sha256(payload), "Importance identity mismatch.")
    require(report["version"] == VERSION and report["status"] == "PASSED"
            and report["source_context"] == context and report["policy"] == POLICY
            and report["configuration"] == parent["configurations"]["fast"]
            and report["feature_columns"] == list(FEATURES)
            and report["groups"] == {k: list(v) for k, v in GROUPS.items()}
            and report["folds"] == parent["folds"], "Frozen importance contract changed.")
    results = report["results"]
    require(set(results) == set(parent["folds"]) and report["fit_count"] == len(search.FOLDS), "Importance layout changed.")
    for fold, record in results.items():
        require(canonical_sha256(record["score"]) == canonical_sha256(parent["results"]["fast"][fold]), "Parent score mismatch.")
        require(record["features"] == normalize(record["features"]), "Importance normalization mismatch.")
        # A full binary tree of depth d has at most 2**d - 1 split nodes.
        p = report["configuration"]
        require(sum(r["split_count"] for r in record["features"].values()) <= 3 * p["n_estimators"] * (2**p["max_depth"] - 1),
                "Split count exceeds model structure.")
    require(report["summary"] == aggregate(results), "Importance summary mismatch.")


def run_importance(*, verify_only=False, recompute=False):
    require(not recompute or verify_only, "Recompute requires verify-only.")
    exists = REPORT_PATH.is_file()
    if verify_only and not exists:
        raise FileNotFoundError(REPORT_PATH)
    parent, context = load_parent()
    if exists:
        before = fingerprint(REPORT_PATH)
        report = initial.read_report(REPORT_PATH)
        verify_report(report, parent, context)
        if recompute:
            actual = build_report(parent, context, *search.load_training())
            require(canonical_sha256(actual) == canonical_sha256(report), "Recomputed importance differs.")
        require(load_parent() == (parent, context) and fingerprint(REPORT_PATH) == before, "Source or report changed.")
        return report, ("RECOMPUTED" if recompute else "VERIFIED" if verify_only else "REUSED")
    report = build_report(parent, context, *search.load_training())
    verify_report(report, parent, context)
    require(load_parent() == (parent, context), "Source changed during importance analysis.")
    return report, publish_or_verify_json(REPORT_PATH, report)
