"""Read-only external-validation comparison of frozen probability variants."""

import math
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from ml.modeling import probability_calibration as cal
from ml.modeling import imbalance_experiment as imb
from ml.modeling import xgboost_initial as initial
from ml.modeling.baseline_metrics import probabilities_to_predictions
from ml.modeling.model_config import CLASS_NAMES, EXPECTED_DATASET_ID
from ml.preprocessing.dataset_registry import canonical_sha256, publish_or_verify_json
from ml.preprocessing.feature_storage import fingerprint
from ml.preprocessing.supervised_config import BACKEND, MODEL_FEATURE_COLUMNS

VERSION = "candidate-comparison-v1"
CALIBRATION_ID = "7d5f083576a2c927162a0949abdc038418466c2269b9b1f8c90330f731ca1a58"
PARENT_ID = "2cb090788d35d993c8553c3b2843813e29546731fe05bc2311786634ceb6595f"
BASELINE_ID = "fc0db708274b659417296b86c34690653eb2f64c50c0d662e206ac44f646c543"
INITIAL_ID = "b9905f704710f570da993f885efe00ea57c08879c40167167f7a52509742f656"
REPORT_PATH = BACKEND / "reports/modeling-v1" / VERSION / "candidate_comparison.json"
MONTH_COUNTS = {"2026-04": 43200, "2026-05": 44640, "2026-06": 43185}
CLASS_COUNTS = [7608, 116091, 7326]
VARIANTS = ("unweighted_raw", "balanced_raw", "balanced_corrected", "balanced_calibrated")
ATOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_report(path, key, identity):
    report = initial.read_report(path)
    payload = dict(report)
    actual = payload.pop(key, None)
    require(actual == identity == canonical_sha256(payload), f"Invalid identity: {path}")
    return report


def snapshot():
    files = {
        cal.REPORT_PATH.relative_to(BACKEND).as_posix(): fingerprint(cal.REPORT_PATH),
        "ml/modeling/candidate_comparison.py": fingerprint(BACKEND / "ml/modeling/candidate_comparison.py"),
        "ml/modeling/explore_candidate_comparison.py": fingerprint(BACKEND / "ml/modeling/explore_candidate_comparison.py"),
    }
    return {**cal.snapshot(), **files}


def validate_calibration(report, parent, sources):
    require(report["comparison_id"] == parent["comparison_id"] == PARENT_ID,
            "Wrong weighting comparison identity.")
    require(report["dataset_id"] == parent["source_context"]["dataset_id"] == EXPECTED_DATASET_ID,
            "Wrong dataset identity.")
    require(parent["selected_candidate"] == "balanced", "Wrong selected model.")
    require(report["source_fingerprints"] == sources, "Calibration source fingerprints changed.")
    require(report["environment"] == parent["source_context"]["environment"], "Environment changed.")
    require(report["class_names"] == list(CLASS_NAMES)
            and report["feature_columns"] == list(MODEL_FEATURE_COLUMNS), "Class or feature contract changed.")
    require(report["calibration_rows"] == 129585
            and report["calibration_subset"] == parent["split_contract"]["calibration_reserved"],
            "Calibration subset changed.")
    state = report["transform"]
    require(state["class_weights"] == parent["balanced_weighting"]["class_weights"], "Class weights changed.")
    beta = state["inverse_temperature"]
    require(math.isfinite(beta) and cal.BETA_BOUNDS[0] <= beta <= cal.BETA_BOUNDS[1]
            and math.isclose(beta * state["temperature"], 1, rel_tol=0, abs_tol=ATOL), "Invalid temperature.")
    policy = report["policy"]
    require(all(policy[k] is False for k in ("base_model_fitted", "test_partition_used",
            "external_validation_used_for_new_calibration", "threshold_selected", "final_variant_selected")),
            "Calibration policy changed.")
    require(policy["calibrator_fit_partition"] == "calibration_reserved"
            and policy["calibration_sample_weight"] is None, "Calibration fitting policy changed.")
    return state


def validation_inputs(data):
    initial.validate_development_data(data)
    require(data.dataset_id == EXPECTED_DATASET_ID, "Wrong development dataset.")
    X, y, t = data.X_val, data.y_val, data.validation_timestamps
    n = sum(MONTH_COUNTS.values())
    require(len(X) == len(y) == len(t) == n and X.index.equals(y.index)
            and X.index.equals(t.index), "Validation alignment mismatch.")
    require(tuple(X.columns) == tuple(MODEL_FEATURE_COLUMNS), "Feature order mismatch.")
    require(str(y.dtype) == "int8" and np.isin(y, [0, 1, 2]).all(), "Invalid labels.")
    require(np.bincount(y.to_numpy(), minlength=3).tolist() == CLASS_COUNTS, "Validation counts changed.")
    require(tuple(t.columns) == ("open_time", "prediction_time", "target_time")
            and all(str(d) == "datetime64[us, UTC]" for d in t.dtypes)
            and not t.isna().any().any(), "Invalid timestamps.")
    minute = pd.Timedelta(minutes=1)
    require(t.open_time.diff().iloc[1:].eq(minute).all()
            and t.prediction_time.eq(t.open_time + minute).all()
            and t.target_time.eq(t.prediction_time + 15 * minute).all(), "Invalid target timeline.")
    require(t.open_time.iloc[0] == pd.Timestamp("2026-04-01T00:00:00Z")
            and t.target_time.iloc[-1] == pd.Timestamp("2026-07-01T00:00:00Z"), "Validation boundary changed.")
    months = t.open_time.dt.strftime("%Y-%m")
    require(months.value_counts().to_dict() == MONTH_COUNTS, "Monthly counts changed.")
    return X, y, months


def probability_variants(outputs, state):
    corrected = cal.inverse_weight_correction(outputs["balanced"], state["class_weights"])
    calibrated = cal.apply_temperature(corrected, state["inverse_temperature"])
    require(np.array_equal(probabilities_to_predictions(corrected),
                           probabilities_to_predictions(calibrated)), "Temperature changed class decisions.")
    return dict(zip(VARIANTS, (outputs["unweighted"], outputs["balanced"], corrected, calibrated)))


def summarize(y, p):
    result = cal.summarize(y, p)
    actual = np.asarray(y) != 1
    score = p[:, 0] + p[:, 2]
    result["movement_detection"] = {
        "prevalence": float(actual.mean()),
        "average_precision": float(average_precision_score(actual, score)) if actual.any() else None,
        "roc_auc": float(roc_auc_score(actual, score)) if actual.any() and not actual.all() else None,
    }
    m = np.asarray(result["metrics"]["confusion_matrix"])
    result["directional_outcomes"] = {
        "correct_direction": int(m[0, 0] + m[2, 2]),
        "opposite_direction": int(m[0, 2] + m[2, 0]),
        "actual_neutral": int(m[1, 0] + m[1, 2]),
        "count": int(m[:, [0, 2]].sum()),
    }
    return result


def compare_partitions(y, months, variants):
    require(len(y) == len(months) and set(months) == set(MONTH_COUNTS), "Invalid month assignment.")
    results = {}
    for name in VARIANTS:
        p = variants[name]
        total = summarize(y, p)
        monthly = {}
        for month, count in MONTH_COUNTS.items():
            mask = np.asarray(months == month)
            require(int(mask.sum()) == count, "Monthly observation count changed.")
            monthly[month] = summarize(np.asarray(y)[mask], p[mask])
        require(np.array_equal(np.sum([r["metrics"]["confusion_matrix"] for r in monthly.values()], axis=0),
                               total["metrics"]["confusion_matrix"]), "Monthly confusion matrices disagree.")
        for key in ("log_loss", "multiclass_brier_score"):
            value = sum(MONTH_COUNTS[m] * r["metrics"][key] for m, r in monthly.items()) / len(y)
            require(math.isclose(value, total["metrics"][key], rel_tol=0, abs_tol=ATOL),
                    f"Monthly loss reconciliation failed: {key}")
        results[name] = {"overall": total, "months": monthly}
    for period in ("overall", *MONTH_COUNTS):
        def get(name):
            item = results[name]
            return item["overall"] if period == "overall" else item["months"][period]
        require(get("balanced_corrected")["predictions_sha256"] == get("balanced_calibrated")["predictions_sha256"],
                "Corrected and calibrated prediction hashes differ.")
    return results


def reference_metrics():
    root = imb.RUN_DIRECTORY.parent
    baseline = verified_report(root / "baselines-v1/baseline_evaluation.json", "evaluation_id", BASELINE_ID)
    original = verified_report(root / "xgboost-initial-v1/xgboost_evaluation.json", "evaluation_id", INITIAL_ID)
    require(baseline["dataset_id"] == original["context"]["dataset_id"] == EXPECTED_DATASET_ID,
            "Reference dataset mismatch.")
    return {**baseline["results"]["validation"],
            "initial_full_training_xgboost": original["evaluation"]["results"]["validation"]}


def run_comparison(*, verify_only=False):
    if verify_only and not REPORT_PATH.is_file():
        raise FileNotFoundError(REPORT_PATH)
    before = snapshot()
    with patch.object(XGBClassifier, "fit", side_effect=AssertionError("Base fit forbidden")), \
            patch.object(cal, "fit_temperature", side_effect=AssertionError("Calibration fit forbidden")):
        frozen = verified_report(cal.REPORT_PATH, "calibration_id", CALIBRATION_ID)
        parent, status = imb.run_weighting(verify_only=True)
        require(status == "VERIFIED", "Parent not verified.")
        state = validate_calibration(frozen, parent, cal.snapshot())
        X, y, months = validation_inputs(initial.load_development_data())
        outputs, diagnostics = cal.load_probabilities(parent, X)
        results = compare_partitions(y, months, probability_variants(outputs, state))
        references = reference_metrics()
        for metrics in references.values():
            require(metrics["observations"] == len(y), "Reference observation count mismatch.")
            require(np.asarray(metrics["confusion_matrix"]).sum(axis=1).tolist() == CLASS_COUNTS,
                    "Reference class support mismatch.")
        report = {
            "version": VERSION, "status": "PASSED",
            "dataset_id": EXPECTED_DATASET_ID, "calibration_id": CALIBRATION_ID,
            "comparison_id": PARENT_ID, "baseline_id": BASELINE_ID, "initial_id": INITIAL_ID,
            "source_fingerprints": before, "environment": frozen["environment"],
            "class_names": list(CLASS_NAMES), "feature_columns": list(X.columns),
            "observations": len(y), "class_counts": CLASS_COUNTS, "month_counts": MONTH_COUNTS,
            "labels_sha256": initial.array_sha256(np.asarray(y, dtype=np.int8)),
            "transform": state, "raw_probability_diagnostics": diagnostics,
            "references": references, "results": results,
            "policy": {"partition": "validation", "base_model_fitted": False,
                       "calibrator_fitted": False, "threshold_selected": False,
                       "final_variant_selected": False, "test_partition_used": False,
                       "monthly_grouping": "UTC_open_time", "development_validation": True},
        }
        report["assessment_id"] = canonical_sha256(report)
        require(snapshot() == before, "Source changed during comparison.")
        status = publish_or_verify_json(REPORT_PATH, report, verify_only=verify_only)
    return report, status
