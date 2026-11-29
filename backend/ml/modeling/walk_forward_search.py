"""Fixed-budget chronological XGBoost search; no held-out scoring or final model."""
import math
import json
from statistics import mean

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from ml.modeling import xgboost_initial as initial
from ml.modeling import candidate_comparison as comparison
from ml.modeling.baseline_metrics import evaluate_predictions, probabilities_to_predictions
from ml.modeling.model_config import EXPECTED_DATASET_ID, CLASS_NAMES
from ml.modeling.xgboost_initial_config import MODEL_PARAMETERS
from ml.preprocessing.dataset_registry import canonical_sha256, publish_or_verify_json
from ml.preprocessing.feature_storage import fingerprint
from ml.preprocessing.supervised_config import BACKEND, MODEL_FEATURE_COLUMNS

VERSION = "walk-forward-search-v1"
PARENT_ID = "3ad58a7d3959114cf5b5164998f1a9697918778538394df1a0f8da592505adef"
REPORT_PATH = BACKEND / "reports/modeling-v1" / VERSION / "walk_forward_report.json"
FIRST_OPEN = pd.Timestamp("2024-11-01T16:39:00Z")
TRAIN_END = pd.Timestamp("2026-04-01T00:00:00Z")
TRAIN_ROWS = 742026
FOLDS = (
    ("fold_1", "2025-04-01", "2025-07-01", 216426, 131025),
    ("fold_2", "2025-07-01", "2025-10-01", 347466, 132465),
    ("fold_3", "2025-10-01", "2026-01-01", 479946, 132465),
)
# Fixed order is the final tie breaker. All use unweighted cross-entropy.
CHANGES = {
    "reference": {},
    "shallow": {"max_depth": 2},
    "deeper": {"max_depth": 6},
    "regularized": {"min_child_weight": 20, "reg_lambda": 10.0, "reg_alpha": 0.1},
    "slow": {"learning_rate": 0.025, "n_estimators": 400},
    "fast": {"learning_rate": 0.1, "n_estimators": 100},
}
IMPLEMENTATIONS = ("ml/modeling/walk_forward_search.py", "ml/modeling/explore_walk_forward.py")
POLICY = {
    "fit_partition": "training_only", "fold_type": "expanding_window",
    "sample_weight": None, "early_stopping": False, "calibration_fitted": False,
    "external_validation_scored": False, "test_partition_used": False,
    "final_model_fitted": False, "threshold_selected": False,
    "selection_order": ["mean_sign_auc_desc", "mean_log_loss_asc", "mean_movement_ap_desc", "fixed_candidate_order"],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def configurations():
    return {name: {**dict(MODEL_PARAMETERS), **changes} for name, changes in CHANGES.items()}


def source_context():
    # Import the production loaders only here, so synthetic tests need no market files.
    from ml.preprocessing import dataset_registry as registry
    from ml.preprocessing.partition_config import TRAIN
    from ml.modeling.explore_baselines import environment_snapshot
    parent = comparison.verified_report(comparison.REPORT_PATH, "assessment_id", PARENT_ID)
    require(parent["dataset_id"] == EXPECTED_DATASET_ID, "Parent dataset mismatch.")
    require(parent["calibration_id"] == comparison.CALIBRATION_ID and
            parent["comparison_id"] == comparison.PARENT_ID, "Parent lineage mismatch.")
    require(parent["baseline_id"] == comparison.BASELINE_ID and parent["initial_id"] == comparison.INITIAL_ID,
            "Reference lineage mismatch.")
    baseline = comparison.verified_report(BACKEND / "reports/modeling-v1/baselines-v1/baseline_evaluation.json",
                                          "evaluation_id", comparison.BASELINE_ID)
    original = comparison.verified_report(BACKEND / "reports/modeling-v1/xgboost-initial-v1/xgboost_evaluation.json",
                                          "evaluation_id", comparison.INITIAL_ID)
    sources = {**parent["source_fingerprints"], **baseline["implementation_fingerprints"],
               **original["context"]["implementation_fingerprints"]}
    for name, recorded in sources.items():
        require(fingerprint(BACKEND / name) == recorded, f"Approved source changed: {name}")
    env = environment_snapshot()
    require(env == parent["environment"], "Environment changed.")
    approved = registry.load_registry()
    require(approved["dataset_id"] == EXPECTED_DATASET_ID, "Registry identity changed.")
    manifest = registry.verify_partition_files(TRAIN)
    return {
        "assessment_id": PARENT_ID,
        "dataset_id": EXPECTED_DATASET_ID,
        "assessment_fingerprint": fingerprint(comparison.REPORT_PATH),
        "approved_source_fingerprints": sources,
        "registry_fingerprint": fingerprint(registry.REGISTRY_PATH),
        "training_manifest_id": canonical_sha256(manifest),
        "environment": env,
        "implementation_fingerprints": {name: fingerprint(BACKEND / name) for name in IMPLEMENTATIONS},
    }


def load_training():
    from ml.preprocessing.explore_supervised import load_supervised_training
    from ml.preprocessing.supervised_dataset import extract_xy
    from ml.preprocessing.partition_config import TRAIN
    frame = load_supervised_training()
    X, y = extract_xy(frame, TRAIN)
    t = frame.loc[:, ["open_time", "prediction_time", "target_time"]].reset_index(drop=True)
    return X, y, t


def validate_training(X, y, t):
    require(len(X) == len(y) == len(t) == TRAIN_ROWS, "Training row count changed.")
    require(X.index.equals(y.index) and X.index.equals(t.index), "Training alignment mismatch.")
    require(tuple(X.columns) == tuple(MODEL_FEATURE_COLUMNS) and X.dtypes.eq(np.dtype("float64")).all()
            and np.isfinite(X.to_numpy()).all(), "Invalid feature matrix.")
    require(str(y.dtype) == "int8" and np.isin(y, [0, 1, 2]).all(), "Invalid labels.")
    require(tuple(t.columns) == ("open_time", "prediction_time", "target_time")
            and all(str(d) == "datetime64[us, UTC]" for d in t.dtypes)
            and not t.isna().any().any(), "Invalid timestamp schema.")
    minute = pd.Timedelta(minutes=1)
    require(t.open_time.iloc[0] == FIRST_OPEN and t.target_time.iloc[-1] == TRAIN_END
            and t.open_time.diff().iloc[1:].eq(minute).all()
            and t.prediction_time.eq(t.open_time + minute).all()
            and t.target_time.eq(t.prediction_time + 15 * minute).all(), "Training timeline changed.")


def split_folds(t, specs=None):
    """Indices use anchor time and completed-target boundaries, not row shuffling."""
    folds = {}
    for name, start, end, nfit, nscore in (FOLDS if specs is None else specs):
        start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
        fit = np.flatnonzero(((t.open_time < start) & (t.target_time <= start)).to_numpy())
        score = np.flatnonzero(((t.open_time >= start) & (t.open_time < end) & (t.target_time <= end)).to_numpy())
        require(len(fit) == nfit and len(score) == nscore, f"Fold count mismatch: {name}")
        require(len(fit) > 0 and len(score) > 0 and np.all(np.diff(fit) == 1)
                and np.all(np.diff(score) == 1), "Non-contiguous fold.")
        require(t.target_time.iloc[fit[-1]] <= t.open_time.iloc[score[0]]
                and t.target_time.iloc[score[-1]] <= end, "Target boundary crossed.")
        meta = {
            "fit_rows": len(fit), "score_rows": len(score),
            "fit_first_open": t.open_time.iloc[fit[0]].isoformat(),
            "fit_last_open": t.open_time.iloc[fit[-1]].isoformat(),
            "fit_last_target": t.target_time.iloc[fit[-1]].isoformat(),
            "score_first_open": t.open_time.iloc[score[0]].isoformat(),
            "score_last_open": t.open_time.iloc[score[-1]].isoformat(),
            "score_last_target": t.target_time.iloc[score[-1]].isoformat(),
        }
        folds[name] = (fit, score, meta)
    return folds


def class_counts(y):
    a = np.asarray(y)
    require(a.ndim == 1 and np.issubdtype(a.dtype, np.integer)
            and set(a) == {0, 1, 2}, "All three classes required in each fold.")
    return np.bincount(a, minlength=3).tolist()


def metrics(y, p):
    y = np.asarray(y)
    class_counts(y)
    pred = probabilities_to_predictions(p)
    result = evaluate_predictions(y, pred, probabilities=p)
    movement = y != 1
    mass = p[:, 0] + p[:, 2]
    sign = np.divide(p[movement, 2], mass[movement], out=np.full(int(movement.sum()), 0.5), where=mass[movement] > 0)
    return {
        "metrics": result,
        "movement_ap": float(average_precision_score(movement, mass)),
        "movement_auc": float(roc_auc_score(movement, mass)),
        "movement_prevalence": float(movement.mean()),
        "sign_auc": float(roc_auc_score(y[movement] == 2, sign)),
        "probabilities_sha256": initial.array_sha256(p),
        "predictions_sha256": initial.array_sha256(pred.astype(np.int8)),
    }


def fit_and_score(X_fit, y_fit, X_score, y_score, params):
    # Do not pass scoring labels, eval_set, weights, or callbacks to fit().
    class_counts(y_fit)
    class_counts(y_score)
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
    return {**metrics(y_score, p), "raw_sha256": initial.array_sha256(raw), "normalization": diagnostics}


def summarize_candidates(results):
    summary = {}
    for name, rows in results.items():
        ordered = [rows[fold[0]] for fold in FOLDS]
        s = [r["sign_auc"] for r in ordered]
        summary[name] = {
            "mean_sign_auc": mean(s), "minimum_sign_auc": min(s),
            "mean_log_loss": mean(r["metrics"]["log_loss"] for r in ordered),
            "mean_movement_ap": mean(r["movement_ap"] for r in ordered),
            "mean_movement_auc": mean(r["movement_auc"] for r in ordered),
            "mean_directional_f1": mean(r["metrics"]["directional_macro_f1"] for r in ordered),
        }
    return summary


def choose(summary):
    return max(CHANGES, key=lambda name: (summary[name]["mean_sign_auc"], -summary[name]["mean_log_loss"], summary[name]["mean_movement_ap"], -list(CHANGES).index(name)))


def build_report(context, X, y, t):
    validate_training(X, y, t)
    folds = split_folds(t)
    params = configurations()
    results = {name: {} for name in params}
    metadata = {}
    for fold, (fi, si, meta) in folds.items():
        X_fit, y_fit = X.iloc[fi], y.iloc[fi]
        X_score, y_score = X.iloc[si], y.iloc[si]
        metadata[fold] = {**meta, "fit_class_counts": class_counts(y_fit),
                          "score_class_counts": class_counts(y_score),
                          "score_labels_sha256": initial.array_sha256(np.asarray(y_score, dtype=np.int8))}
        for name, config in params.items():
            print(f"Fitting {fold}: {name}", flush=True)
            results[name][fold] = fit_and_score(X_fit, y_fit, X_score, y_score, config)
    summary = summarize_candidates(results)
    report = {
        "version": VERSION, "status": "PASSED", "source_context": context,
        "class_names": list(CLASS_NAMES), "feature_columns": list(MODEL_FEATURE_COLUMNS),
        "policy": POLICY, "configurations": params, "folds": metadata,
        "results": results, "summary": summary, "selected_configuration": choose(summary),
        "fit_count": len(params) * len(folds),
    }
    report["search_id"] = canonical_sha256(report)
    return report


def verify_report(report, context):
    payload = dict(report)
    require(payload.pop("search_id", None) == canonical_sha256(payload), "Search identity mismatch.")
    require(report["version"] == VERSION and report["status"] == "PASSED"
            and report["source_context"] == context and report["policy"] == POLICY
            and report["configurations"] == configurations()
            and report["class_names"] == list(CLASS_NAMES)
            and report["feature_columns"] == list(MODEL_FEATURE_COLUMNS), "Frozen search contract changed.")
    names = {f[0] for f in FOLDS}
    require(set(report["folds"]) == names and set(report["results"]) == set(CHANGES)
            and report["fit_count"] == len(CHANGES) * len(FOLDS), "Search layout changed.")
    for fold, start, end, nfit, nscore in FOLDS:
        meta = report["folds"][fold]
        require(meta["fit_rows"] == nfit and meta["score_rows"] == nscore
                and sum(meta["fit_class_counts"]) == nfit and sum(meta["score_class_counts"]) == nscore,
                "Stored fold counts changed.")
        require(pd.Timestamp(meta["fit_last_target"]) == pd.Timestamp(start, tz="UTC")
                and pd.Timestamp(meta["score_first_open"]) == pd.Timestamp(start, tz="UTC")
                and pd.Timestamp(meta["score_last_target"]) == pd.Timestamp(end, tz="UTC"), "Stored boundaries changed.")
        for rows in report["results"].values():
            require(set(rows) == names, "Missing fold result.")
            r = rows[fold]
            m = r["metrics"]
            require(m["observations"] == nscore and np.asarray(m["confusion_matrix"]).sum(axis=1).tolist() == meta["score_class_counts"], "Stored metric support changed.")
            require(all(math.isfinite(r[k]) and 0 <= r[k] <= 1 for k in ("sign_auc", "movement_auc", "movement_ap")), "Invalid ranking metric.")
    summary = summarize_candidates(report["results"])
    require(summary == report["summary"] and choose(summary) == report["selected_configuration"], "Stored selection changed.")


def run_search(*, verify_only=False, recompute=False):
    require(not recompute or verify_only, "Recompute requires verify-only.")
    exists = REPORT_PATH.is_file()
    if verify_only and not exists:
        raise FileNotFoundError(REPORT_PATH)
    before = source_context()
    if exists:
        report_fp = fingerprint(REPORT_PATH)
        saved = initial.read_report(REPORT_PATH)
        verify_report(saved, before)
        if recompute:
            actual = build_report(before, *load_training())
            require(actual == saved, "Recomputed search differs from stored report.")
        require(source_context() == before and fingerprint(REPORT_PATH) == report_fp, "Source or report changed.")
        return saved, ("RECOMPUTED" if recompute else "VERIFIED" if verify_only else "REUSED")
    report = build_report(before, *load_training())
    verify_report(report, before)
    require(source_context() == before, "Source changed during search.")
    status = publish_or_verify_json(REPORT_PATH, report)
    return report, status
