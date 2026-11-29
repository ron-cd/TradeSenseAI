"""Controlled training-only feature ablations of the frozen fast configuration."""
import math
import re
from statistics import mean

import numpy as np

from ml.modeling import feature_importance as importance
from ml.modeling import walk_forward_search as search
from ml.modeling import xgboost_initial as initial
from ml.preprocessing.dataset_registry import canonical_sha256, publish_or_verify_json
from ml.preprocessing.feature_storage import fingerprint
from ml.preprocessing.supervised_config import BACKEND

VERSION = "feature-ablation-v1"
IMPORTANCE_ID = "98b2f3648ffb78189567b1b51691908fae416fed0462c58a9d3ce1f20ff88143"
SEARCH_ID = "a1ef522a362b11d70622bb97e1f8189dd1cc7808af6cd5eaacf43ab6c9ff684c"
REPORT_PATH = BACKEND / "reports/modeling-v1" / VERSION / "feature_ablation.json"
IMPLEMENTATIONS = ("ml/modeling/feature_ablation.py", "ml/modeling/explore_feature_ablation.py")
REFERENCE = "all_features"
ATR = "atr_14_relative"
POLICY = {
    "fit_partition": "training_only", "configuration": "fast",
    "sample_weight": None, "early_stopping": False,
    "external_validation_scored": False, "test_partition_used": False,
    "calibration_fitted": False, "final_model_fitted": False,
    "threshold_selected": False, "feature_subset_selected": False,
    "temporary_feature_ablation": True, "aggregation": "equal_fold_mean",
    "delta_convention": "candidate_minus_matched_all_features_fold",
}
# (report metric, direction of improvement); deltas are always candidate - reference.
MEASURES = {
    "sign_auc": "higher", "movement_auc": "higher", "movement_ap": "higher",
    "log_loss": "lower", "multiclass_brier_score": "lower",
    "directional_macro_f1": "higher", "balanced_accuracy": "higher",
    "macro_f1": "higher", "accuracy": "higher", "directional_prediction_rate": "descriptive",
}
require = search.require


def configurations():
    importance.validate_groups()
    features = tuple(importance.FEATURES)
    require(ATR in features, "Missing ATR feature.")
    result = {REFERENCE: list(features)}
    for group, members in importance.GROUPS.items():
        result[f"without_{group}"] = [f for f in features if f not in members]
    result["without_atr"] = [f for f in features if f != ATR]
    result["atr_only"] = [ATR]
    require(len(result) == 9 and len({tuple(v) for v in result.values()}) == 9,
            "Unexpected ablation configurations.")
    return result


def load_parent():
    # Reuse the approved search/importance provenance checks without fitting.
    parent, lineage = importance.load_parent()
    require(parent["search_id"] == SEARCH_ID and parent["selected_configuration"] == "fast",
            "Unapproved search parent.")
    before = fingerprint(importance.REPORT_PATH)
    approved = initial.read_report(importance.REPORT_PATH)
    require(approved["importance_id"] == IMPORTANCE_ID, "Unapproved importance identity.")
    importance.verify_report(approved, parent, lineage)
    require(fingerprint(importance.REPORT_PATH) == before, "Importance report changed while reading.")
    context = {
        "importance_id": IMPORTANCE_ID, "search_id": SEARCH_ID,
        "importance_report_fingerprint": before, "importance_source_context": lineage,
        "implementation_fingerprints": {name: fingerprint(BACKEND / name) for name in IMPLEMENTATIONS},
    }
    return approved, context


def score_values(record):
    return {name: record[name] if name in record else record["metrics"][name] for name in MEASURES}


def validate_score(record, meta):
    """Validate stored supports and score schema; live recomputation verifies predictions."""
    m = record["metrics"]
    matrix = np.asarray(m["confusion_matrix"])
    require(matrix.shape == (3, 3) and np.issubdtype(matrix.dtype, np.integer)
            and (matrix >= 0).all(), "Invalid confusion matrix.")
    n = meta["score_rows"]
    require(m["observations"] == n and matrix.sum() == n
            and matrix.sum(axis=1).tolist() == meta["score_class_counts"], "Fold support changed.")
    require(m["probabilities_available"] is True, "Missing probability metrics.")
    for name, value in score_values(record).items():
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                f"Invalid metric: {name}")
        if name not in ("log_loss", "multiclass_brier_score"):
            require(value <= 1, f"Metric outside [0, 1]: {name}")
    require(m["multiclass_brier_score"] <= 2 + 1e-12, "Invalid Brier score.")
    def close(a, b):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
    require(close(record["movement_prevalence"], (matrix[0].sum() + matrix[2].sum()) / n),
            "Movement prevalence changed.")
    require(m["correct_predictions"] == int(matrix.trace()) and close(m["accuracy"], matrix.trace() / n)
            and close(m["directional_prediction_rate"], (matrix[:, 0].sum() + matrix[:, 2].sum()) / n),
            "Classification counts disagree.")
    precisions, recalls, f1s = [], [], []
    for i, name in enumerate(("DOWN", "NEUTRAL", "UP")):
        tp, support, predicted = int(matrix[i, i]), int(matrix[i].sum()), int(matrix[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * tp / (support + predicted) if support + predicted else 0.0
        p = m["per_class"][name]
        require(p["class_id"] == i and p["support"] == support and p["predicted_count"] == predicted
                and close(p["precision"], precision) and close(p["recall"], recall) and close(p["f1"], f1),
                "Per-class metrics disagree.")
        precisions.append(precision); recalls.append(recall); f1s.append(f1)
    for key, expected in {"balanced_accuracy": mean(recalls), "macro_recall": mean(recalls),
                          "macro_precision": mean(precisions), "macro_f1": mean(f1s),
                          "directional_macro_f1": mean((f1s[0], f1s[2])),
                          "weighted_f1": sum(f1s[i] * int(matrix[i].sum()) for i in range(3)) / n}.items():
        require(close(m[key], expected), f"Classification metric disagrees: {key}")
    for name in ("raw_sha256", "probabilities_sha256", "predictions_sha256"):
        require(isinstance(record[name], str) and re.fullmatch(r"[0-9a-f]{64}", record[name]) is not None,
                "Invalid prediction fingerprint.")
    diagnostics = record["normalization"]
    require(diagnostics["raw_dtype"] in ("float32", "float64"), "Unexpected probability dtype.")
    for name in ("maximum_raw_row_sum_error", "maximum_normalization_adjustment"):
        value = diagnostics[name]
        require(math.isfinite(value) and 0 <= value <= 1e-6, "Invalid normalization diagnostic.")


def directional_outcomes(record):
    m = record["metrics"]["confusion_matrix"]
    return {"correct_direction": m[0][0] + m[2][2],
            "opposite_direction": m[0][2] + m[2][0],
            "actual_neutral": m[1][0] + m[1][2]}


def summarize(results):
    names = [fold[0] for fold in search.FOLDS]
    reference = results[REFERENCE]
    summary = {}
    for candidate, folds in results.items():
        values = {f: score_values(folds[f]) for f in names}
        deltas = {f: {k: values[f][k] - score_values(reference[f])[k] for k in MEASURES} for f in names}
        summary[candidate] = {
            "mean_metrics": {k: mean(values[f][k] for f in names) for k in MEASURES},
            "minimum_sign_auc": min(values[f]["sign_auc"] for f in names),
            "fold_deltas": deltas,
            "mean_deltas": {k: mean(deltas[f][k] for f in names) for k in MEASURES},
            "sign_auc_improved_folds": sum(deltas[f]["sign_auc"] > 0 for f in names),
            "sign_auc_worst_delta": min(deltas[f]["sign_auc"] for f in names),
            "directional_outcomes": {k: sum(directional_outcomes(folds[f])[k] for f in names)
                                     for k in ("correct_direction", "opposite_direction", "actual_neutral")},
        }
    return summary


def build_report(parent, context, X, y, t):
    search.validate_training(X, y, t)
    configs = configurations()
    params = parent["configuration"]
    require(params == search.configurations()["fast"], "Frozen parameters changed.")
    results = {name: {} for name in configs}
    for fold, (fi, si, meta) in search.split_folds(t).items():
        X_fit, y_fit, X_score, y_score = X.iloc[fi], y.iloc[fi], X.iloc[si], y.iloc[si]
        actual = {**meta, "fit_class_counts": search.class_counts(y_fit),
                  "score_class_counts": search.class_counts(y_score),
                  "score_labels_sha256": initial.array_sha256(np.asarray(y_score, dtype=np.int8))}
        require(actual == parent["folds"][fold], f"Parent fold metadata changed: {fold}")
        for name, columns in configs.items():
            print(f"Fitting {fold}: {name} ({len(columns)} features)", flush=True)
            # The full reference uses the exact original input path. Other candidates
            # differ ONLY in their ordered columns, with no feature re-engineering.
            xf, xs = (X_fit, X_score) if name == REFERENCE else (X_fit.loc[:, columns], X_score.loc[:, columns])
            score = search.fit_and_score(xf, y_fit, xs, y_score, params)
            validate_score(score, actual)
            if name == REFERENCE:
                require(canonical_sha256(score) == canonical_sha256(parent["results"][fold]["score"]),
                        f"Parent reference reproduction failed: {fold}")
            results[name][fold] = score
    report = {"version": VERSION, "status": "PASSED", "source_context": context,
              "configuration": params, "feature_columns": list(importance.FEATURES),
              "groups": parent["groups"], "feature_subsets": configs, "policy": POLICY,
              "metric_directions": MEASURES, "folds": parent["folds"], "results": results,
              "summary": summarize(results), "fit_count": len(configs) * len(search.FOLDS)}
    report["ablation_id"] = canonical_sha256(report)
    return report


def verify_report(report, parent, context):
    payload = dict(report)
    require(payload.pop("ablation_id", None) == canonical_sha256(payload), "Ablation identity mismatch.")
    configs = configurations()
    require(report["version"] == VERSION and report["status"] == "PASSED"
            and report["source_context"] == context and report["policy"] == POLICY
            and report["configuration"] == parent["configuration"] == search.configurations()["fast"]
            and report["feature_columns"] == list(importance.FEATURES)
            and report["groups"] == parent["groups"] and report["feature_subsets"] == configs
            and report["metric_directions"] == MEASURES and report["folds"] == parent["folds"],
            "Frozen ablation contract changed.")
    results = report["results"]
    require(set(results) == set(configs) and report["fit_count"] == len(configs) * len(search.FOLDS),
            "Ablation layout changed.")
    for name, folds in results.items():
        require(set(folds) == set(parent["folds"]), "Ablation fold set changed.")
        for fold, score in folds.items():
            validate_score(score, parent["folds"][fold])
            if name == REFERENCE:
                require(canonical_sha256(score) == canonical_sha256(parent["results"][fold]["score"]),
                        f"Parent reference mismatch: {fold}")
    require(report["summary"] == summarize(results), "Ablation summary mismatch.")
    require("selected_subset" not in report, "Subset selection is deferred.")


def run_ablation(*, verify_only=False, recompute=False):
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
            require(canonical_sha256(actual) == canonical_sha256(report), "Recomputed ablation differs.")
        require(load_parent() == (parent, context) and fingerprint(REPORT_PATH) == before,
                "Source or report changed.")
        return report, ("RECOMPUTED" if recompute else "VERIFIED" if verify_only else "REUSED")
    report = build_report(parent, context, *search.load_training())
    verify_report(report, parent, context)
    require(load_parent() == (parent, context), "Source changed during ablation.")
    return report, publish_or_verify_json(REPORT_PATH, report)
