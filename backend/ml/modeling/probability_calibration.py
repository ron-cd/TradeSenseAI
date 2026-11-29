"""Fit and verify probability transformations of frozen weighting candidates."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scipy.special import softmax, logsumexp

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from xgboost import XGBClassifier

from ml.modeling import imbalance_experiment as imb
from ml.modeling import xgboost_initial as initial

from ml.modeling.baseline_metrics import (
    evaluate_predictions,
    probabilities_to_predictions,
    validate_labels,
    validate_probabilities,
)

from ml.modeling.model_config import (
    CLASS_NAMES,
    EXPECTED_DATASET_ID,
)

from ml.modeling.imbalance_config import (
    SELECTION_END,
    CALIBRATION_END,
)

from ml.preprocessing.supervised_config import BACKEND

from ml.preprocessing.dataset_registry import (
    canonical_sha256,
    publish_or_verify_json,
)

from ml.preprocessing.feature_storage import fingerprint


VERSION = "calibration-v1"

PARENT_ID = (
    "2cb090788d35d993c8553c3b2843813e29546731fe05bc2311786634ceb6595f"
)

REPORT_PATH = (
    BACKEND
    / "reports/modeling-v1/calibration-v1/calibration_report.json"
)

CAL_ROWS = 129585

BINS = 10

BETA_BOUNDS = (0.05, 20.0)

BISECTION_STEPS = 60


def inverse_weight_correction(probabilities, weights):

    p = validate_probabilities(
        probabilities,
        len(probabilities),
    )

    w = np.asarray(
        weights,
        dtype=np.float64,
    )

    if (
        w.shape != (3,)
        or not np.isfinite(w).all()
        or (w <= 0).any()
    ):

        raise ValueError(
            "Expected three positive finite class weights."
        )

    q = p / w

    return validate_probabilities(
        q / q.sum(axis=1, keepdims=True),
        len(p),
    )


def log_scores(probabilities):

    p = validate_probabilities(
        probabilities,
        len(probabilities),
    )

    if not len(p) or (p <= 0).any():

        raise ValueError(
            "Temperature input must have strictly positive probabilities."
        )

    z = np.log(p)

    return z - z.max(
        axis=1,
        keepdims=True,
    )


def apply_temperature(probabilities, beta):

    if (
        not np.isfinite(beta)
        or not BETA_BOUNDS[0] <= beta <= BETA_BOUNDS[1]
    ):

        raise ValueError(
            "Inverse temperature outside frozen bounds."
        )

    z = log_scores(probabilities)

    if beta == 1.0:

        return np.asarray(
            probabilities,
            dtype=np.float64,
        ).copy()

    return validate_probabilities(
        softmax(beta * z, axis=1),
        len(z),
    )


def fit_temperature(probabilities, y):

    """Convex unweighted NLL in beta=1/T, solved by deterministic bisection."""

    z = log_scores(probabilities)

    labels = validate_labels(
        y,
        name="calibration labels",
    )

    if (
        len(labels) != len(z)
        or set(labels) != {0, 1, 2}
    ):

        raise ValueError(
            "Calibration requires aligned labels and all three classes."
        )

    true_z = z[
        np.arange(len(z)),
        labels,
    ]


    def loss(beta):

        return float(
            np.mean(
                logsumexp(beta * z, axis=1)
                - beta * true_z
            )
        )


    def gradient(beta):

        return float(
            np.mean(
                (
                    softmax(beta * z, axis=1)
                    * z
                ).sum(axis=1)
                - true_z
            )
        )


    low, high = BETA_BOUNDS

    if abs(gradient(1.0)) <= 1e-12:

        beta = 1.0

    elif gradient(low) >= 0:

        beta = low

    elif gradient(high) <= 0:

        beta = high

    else:

        for _ in range(BISECTION_STEPS):

            middle = (low + high) / 2.0

            if gradient(middle) > 0:

                high = middle

            else:

                low = middle

        beta = (low + high) / 2.0

    before, after = loss(1.0), loss(beta)

    if (
        not np.isfinite(after)
        or after > before + 1e-12
    ):

        raise ValueError(
            "Temperature optimization failed NLL check."
        )

    return {

        "inverse_temperature": beta,

        "temperature": 1.0 / beta,

        "nll_before": before,

        "nll_after": after,

        "gradient": gradient(beta),

        "at_bound": beta in BETA_BOUNDS,

    }


def reliability(scores, truth):

    p = np.asarray(
        scores,
        dtype=np.float64,
    )

    y = np.asarray(truth)

    if (
        p.ndim != 1
        or not len(p)
        or y.shape != p.shape
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
        or not np.isin(y, [0, 1]).all()
    ):

        raise ValueError(
            "Invalid reliability inputs."
        )

    edges = np.linspace(
        0.0,
        1.0,
        BINS + 1,
    )

    ids = np.clip(
        np.searchsorted(
            edges,
            p,
            side="right",
        ) - 1,
        0,
        BINS - 1,
    )

    rows, ece = [], 0.0

    for b in range(BINS):

        mask = ids == b

        n = int(mask.sum())

        confidence = (
            float(p[mask].mean())
            if n
            else None
        )

        frequency = (
            float(y[mask].mean())
            if n
            else None
        )

        gap = (
            abs(confidence - frequency)
            if n
            else None
        )

        if n:

            ece += n / len(p) * gap

        rows.append({

            "lower": float(edges[b]),

            "upper": float(edges[b + 1]),

            "count": n,

            "mean_probability": confidence,

            "observed_frequency": frequency,

            "absolute_gap": gap,

        })

    return {

        "ece": float(ece),

        "bins": rows,

    }


def summarize(y, probabilities):

    labels = validate_labels(
        y,
        name="diagnostic labels",
    )

    p = validate_probabilities(
        probabilities,
        len(labels),
    )

    pred = probabilities_to_predictions(p)

    metrics = evaluate_predictions(
        labels,
        pred,
        probabilities=p,
    )

    classwise = {

        name: reliability(
            p[:, i],
            labels == i,
        )

        for i, name in enumerate(CLASS_NAMES)

    }

    directional = labels != 1

    direction_mass = (
        p[directional, 0]
        + p[directional, 2]
    )

    sign_auc = None

    if set(labels[directional]) == {0, 2}:

        sign_score = np.divide(

            p[directional, 2],

            direction_mass,

            out=np.full(
                len(direction_mass),
                0.5,
            ),

            where=direction_mass > 0,

        )

        sign_auc = float(
            roc_auc_score(
                labels[directional] == 2,
                sign_score,
            )
        )

    return {

        "metrics": metrics,

        "top_label": reliability(
            p[np.arange(len(labels)), pred],
            pred == labels,
        ),

        "classwise": classwise,

        "classwise_ece_mean": float(
            np.mean([
                v["ece"]
                for v in classwise.values()
            ])
        ),

        "mean_probabilities": p.mean(axis=0).tolist(),

        "average_precision": {

            name: (
                float(
                    average_precision_score(
                        labels == i,
                        p[:, i],
                    )
                )
                if np.any(labels == i)
                else None
            )

            for i, name in enumerate(CLASS_NAMES)

        },

        "directional_sign_auc": sign_auc,

        "probabilities_sha256": initial.array_sha256(p),

        "predictions_sha256": initial.array_sha256(
            pred.astype(np.int8)
        ),

    }


def calibration_slice(data, parent):

    if data.dataset_id != EXPECTED_DATASET_ID:

        raise ValueError(
            "Unexpected dataset identity."
        )

    slices, contract = imb.split_training(data)

    del slices

    if contract != parent["split_contract"]:

        raise ValueError(
            "Calibration split differs from frozen parent."
        )

    t = data.train_timestamps

    mask = (

        (t.open_time >= SELECTION_END)

        & (t.open_time < CALIBRATION_END)

        & (t.target_time <= CALIBRATION_END)

    )

    pos = np.flatnonzero(
        mask.to_numpy()
    )

    if (
        len(pos) != CAL_ROWS
        or not np.all(np.diff(pos) == 1)
    ):

        raise ValueError(
            "Unexpected calibration positions."
        )

    times = t.iloc[pos]

    if (
        times.open_time.iloc[0] != SELECTION_END
        or times.target_time.iloc[-1] != CALIBRATION_END
        or not times.open_time.diff().iloc[1:].eq(
            pd.Timedelta(minutes=1)
        ).all()
    ):

        raise ValueError(
            "Calibration timestamp boundary mismatch."
        )

    X = data.X_train.iloc[pos].reset_index(drop=True)

    y = data.y_train.iloc[pos].reset_index(drop=True)

    if (
        not X.index.equals(y.index)
        or set(y) != {0, 1, 2}
    ):

        raise ValueError(
            "Calibration labels are invalid."
        )

    return X, y


def snapshot():

    root = imb.RUN_DIRECTORY.parent

    paths = [

        imb.RUN_DIRECTORY / imb.REPORT_FILENAME,

        *(
            imb.RUN_DIRECTORY / f
            for f in imb.MODEL_FILENAMES.values()
        ),

        root / "xgboost-analysis-v1/model_analysis.json",

        root / "xgboost-initial-v1/model.ubj",

        root / "xgboost-initial-v1/xgboost_evaluation.json",

        root / "baselines-v1/baseline_evaluation.json",

        *(
            BACKEND / f
            for f in imb.IMPLEMENTATION_FILES
        ),

        BACKEND / "ml/modeling/probability_calibration.py",

        BACKEND / "ml/modeling/explore_calibration.py",

    ]

    return {

        p.relative_to(BACKEND).as_posix(): fingerprint(p)

        for p in paths

    }


def load_probabilities(parent, X):

    outputs, diagnostics = {}, {}

    for name in imb.CANDIDATES:

        path = imb.RUN_DIRECTORY / imb.MODEL_FILENAMES[name]

        if (
            fingerprint(path)
            != parent["candidates"][name]["model_fingerprint"]
        ):

            raise ValueError(
                f"Model checksum mismatch: {name}"
            )

        model = initial.make_model()

        model.load_model(path)

        initial.validate_fitted_model(model)

        raw = model.predict_proba(

            X,

            validate_features=True,

            iteration_range=(

                0,

                initial.MODEL_PARAMETERS["n_estimators"],

            ),

        )

        outputs[name], diagnostics[name] = (
            initial.prepare_probabilities(
                raw,
                len(X),
            )
        )

        diagnostics[name]["raw_sha256"] = (
            initial.array_sha256(raw)
        )

    return outputs, diagnostics


def build_calibration_report(
    parent,
    before,
    X,
    y,
    outputs,
    diagnostics,
):

    weights = parent["balanced_weighting"]["class_weights"]

    corrected = inverse_weight_correction(
        outputs["balanced"],
        weights,
    )

    fitted = fit_temperature(
        corrected,
        y,
    )

    calibrated = apply_temperature(
        corrected,
        fitted["inverse_temperature"],
    )

    if not np.array_equal(

        probabilities_to_predictions(corrected),

        probabilities_to_predictions(calibrated),

    ):

        raise ValueError(
            "Temperature changed the corrected class decision."
        )

    variants = {

        "unweighted_raw": outputs["unweighted"],

        "balanced_raw": outputs["balanced"],

        "balanced_corrected": corrected,

        "balanced_calibrated": calibrated,

    }

    report = {

        "version": VERSION,

        "status": "PASSED",

        "comparison_id": parent["comparison_id"],

        "dataset_id": parent["source_context"]["dataset_id"],

        "environment": parent["source_context"]["environment"],

        "source_fingerprints": before,

        "class_names": list(CLASS_NAMES),

        "feature_columns": list(X.columns),

        "calibration_subset": (
            parent["split_contract"]["calibration_reserved"]
        ),

        "calibration_rows": len(y),

        "class_counts": np.bincount(
            np.asarray(y),
            minlength=3,
        ).tolist(),

        "labels_sha256": initial.array_sha256(
            np.asarray(y, dtype=np.int8)
        ),

        "transform": {

            "class_weights": weights,

            **fitted,

        },

        "configuration": {

            "bins": BINS,

            "inverse_temperature_bounds": list(BETA_BOUNDS),

            "bisection_steps": BISECTION_STEPS,

            "positive_probability_required_for_temperature": True,

            "decision_rule": "approved_neutral_first_argmax",

        },

        "policy": {

            "base_model_fitted": False,

            "calibrator_fit_partition": "calibration_reserved",

            "calibration_sample_weight": None,

            "scores_are_in_sample_for_calibrator": True,

            "external_validation_used_for_new_calibration": False,

            "test_partition_used": False,

            "threshold_selected": False,

            "final_variant_selected": False,

        },

        "raw_probability_diagnostics": diagnostics,

        "results": {

            name: summarize(y, p)

            for name, p in variants.items()

        },

    }

    report["calibration_id"] = canonical_sha256(report)

    return report


def run_calibration(*, verify_only=False):

    if verify_only and not REPORT_PATH.is_file():

        raise FileNotFoundError(REPORT_PATH)

    before = snapshot()

    with patch.object(

        XGBClassifier,

        "fit",

        side_effect=AssertionError(
            "Base fitting forbidden."
        ),

    ):

        parent, status = imb.run_weighting(
            verify_only=True
        )

        if (
            status != "VERIFIED"
            or parent["comparison_id"] != PARENT_ID
            or parent["selected_candidate"] != "balanced"
            or parent["source_context"]["dataset_id"]
            != EXPECTED_DATASET_ID
        ):

            raise ValueError(
                "Unapproved weighting parent."
            )

        X, y = calibration_slice(
            initial.load_development_data(),
            parent,
        )

        outputs, diagnostics = load_probabilities(
            parent,
            X,
        )

        report = build_calibration_report(
            parent,
            before,
            X,
            y,
            outputs,
            diagnostics,
        )

        if snapshot() != before:

            raise ValueError(
                "Source changed during calibration."
            )

        status = publish_or_verify_json(

            REPORT_PATH,

            report,

            verify_only=verify_only,

        )

    return report, status