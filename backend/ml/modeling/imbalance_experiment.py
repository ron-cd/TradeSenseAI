"""Training-only weighting comparison with reserved calibration data."""

import json
import os
import shutil
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd


from ml.modeling import xgboost_initial as initial

from ml.modeling.baseline_metrics import (
    evaluate_predictions,
    probabilities_to_predictions,
)

from ml.modeling.imbalance_config import (
    EXPERIMENT_VERSION,
    REPORT_VERSION,
    EXPECTED_ANALYSIS_ID,
    FIT_END,
    SELECTION_END,
    CALIBRATION_END,
    EXPECTED_COUNTS,
    CANDIDATES,
    MODEL_FILENAMES,
    REPORT_FILENAME,
    RUN_DIRECTORY,
    FIXED_MODEL_PARAMETERS,
)

from ml.preprocessing.dataset_registry import canonical_sha256

from ml.preprocessing.feature_storage import fingerprint

from ml.preprocessing.supervised_config import BACKEND


# ============================================================
# Implementation Provenance
# ============================================================


IMPLEMENTATION_FILES = (

    "ml/modeling/imbalance_config.py",

    "ml/modeling/imbalance_experiment.py",

    "ml/modeling/explore_imbalance.py",

)


# ============================================================
# Chronological Training-Only Split
# ============================================================


def split_training(data):

    """
    Return fitting and selection subsets.

    Calibration observations are reserved by timestamp.

    No calibration X/y arrays are returned.
    """

    initial.validate_development_data(data)


    stamps = data.train_timestamps


    if (

        len(stamps) != len(data.X_train)

        or not stamps.index.equals(data.X_train.index)

    ):

        raise ValueError(
            "Training timestamps and model inputs are misaligned."
        )


    opens = stamps["open_time"]

    targets = stamps["target_time"]


    if not (

        opens.is_monotonic_increasing

        and opens.is_unique

    ):

        raise ValueError(
            "Training opens are not strictly ordered."
        )


    if not (

        targets == opens + pd.Timedelta(minutes=16)

    ).all():

        raise ValueError(
            "Target boundaries do not match the horizon contract."
        )


    # --------------------------------------------------------
    # Fitting observations
    # --------------------------------------------------------

    fit = (

        (opens < FIT_END)

        & (targets <= FIT_END)

    )


    # --------------------------------------------------------
    # Internal-selection observations
    # --------------------------------------------------------

    selection = (

        (opens >= FIT_END)

        & (opens < SELECTION_END)

        & (targets <= SELECTION_END)

    )


    # --------------------------------------------------------
    # Reserved calibration observations
    # --------------------------------------------------------

    calibration = (

        (opens >= SELECTION_END)

        & (opens < CALIBRATION_END)

        & (targets <= CALIBRATION_END)

    )


    purged = ~(
        fit | selection | calibration
    )


    counts = {

        "fit": int(fit.sum()),

        "selection": int(selection.sum()),

        "calibration_reserved": int(calibration.sum()),

        "purged": int(purged.sum()),

    }


    if counts != EXPECTED_COUNTS:

        raise ValueError(
            f"Incorrect internal chronological split: {counts}"
        )


    # --------------------------------------------------------
    # Verify that the only purges come from the two
    # approved internal target boundaries.
    # --------------------------------------------------------

    purged_opens = opens[purged]


    expected_purge = (

        (

            (opens < FIT_END)

            & (targets > FIT_END)

        )

        |

        (

            (opens >= FIT_END)

            & (opens < SELECTION_END)

            & (targets > SELECTION_END)

        )

    )


    if not purged.equals(expected_purge):

        raise ValueError(
            "Unexpected purged observations."
        )


    if opens.iloc[0] != pd.Timestamp(
        "2024-11-01T16:39:00Z"
    ):

        raise ValueError(
            "Unexpected global training warm-up boundary."
        )


    if stamps["target_time"].iloc[-1] != CALIBRATION_END:

        raise ValueError(
            "Unexpected final training target boundary."
        )


    # --------------------------------------------------------
    # Construct fitting and selection data only.
    # --------------------------------------------------------

    fit_positions = np.flatnonzero(
        fit.to_numpy()
    )


    selection_positions = np.flatnonzero(
        selection.to_numpy()
    )


    slices = {

        "X_fit": (

            data.X_train

            .iloc[fit_positions]

            .reset_index(drop=True)

        ),

        "y_fit": (

            data.y_train

            .iloc[fit_positions]

            .reset_index(drop=True)

        ),

        "X_selection": (

            data.X_train

            .iloc[selection_positions]

            .reset_index(drop=True)

        ),

        "y_selection": (

            data.y_train

            .iloc[selection_positions]

            .reset_index(drop=True)

        ),

    }


    # --------------------------------------------------------
    # Contiguous positions within each approved subset.
    # --------------------------------------------------------

    for name, positions in (

        ("fit", fit_positions),

        ("selection", selection_positions),

    ):

        if (

            len(positions) == 0

            or not np.all(np.diff(positions) == 1)

        ):

            raise ValueError(
                f"Non-contiguous {name} subset."
            )


    if int(calibration.sum()) == 0:

        raise ValueError(
            "Missing reserved calibration subset."
        )


    # --------------------------------------------------------
    # Metadata contains boundaries and counts only.
    # No calibration labels or features are exported.
    # --------------------------------------------------------

    metadata = {

        "counts": counts,

        "fit": {

            "first_open": (

                opens.iloc[fit_positions[0]].isoformat()

            ),

            "last_open": (

                opens.iloc[fit_positions[-1]].isoformat()

            ),

            "last_target": (

                targets.iloc[fit_positions[-1]].isoformat()

            ),

        },

        "selection": {

            "first_open": (

                opens.iloc[selection_positions[0]].isoformat()

            ),

            "last_open": (

                opens.iloc[selection_positions[-1]].isoformat()

            ),

            "last_target": (

                targets.iloc[selection_positions[-1]].isoformat()

            ),

        },

        "calibration_reserved": {

            "first_open": (

                opens[calibration].iloc[0].isoformat()

            ),

            "last_open": (

                opens[calibration].iloc[-1].isoformat()

            ),

            "last_target": (

                targets[calibration].iloc[-1].isoformat()

            ),

        },

        "purged_first_and_second_boundaries": {

            "first": purged_opens.iloc[0].isoformat(),

            "last": purged_opens.iloc[-1].isoformat(),

        },

    }


    return slices, metadata


# ============================================================
# Balanced Sample Weights
# ============================================================


def balanced_weights(y_fit):

    values = np.asarray(
        y_fit
    )


    if (

        values.ndim != 1

        or not np.issubdtype(values.dtype, np.integer)

    ):

        raise ValueError(
            "Fit labels must be a one-dimensional integer array."
        )


    if (

        values.size == 0

        or not np.isin(values, [0, 1, 2]).all()

    ):

        raise ValueError(
            "Invalid fitting labels."
        )


    counts = np.bincount(
        values,
        minlength=3,
    )


    if np.any(counts == 0):

        raise ValueError(
            "All three classes are required for balanced weighting."
        )


    class_weights = (

        len(values)

        / (

            3.0 * counts.astype(np.float64)

        )

    )


    weights = class_weights[values].astype(
        np.float64
    )


    if (

        not np.isfinite(weights).all()

        or (weights <= 0).any()

    ):

        raise ValueError(
            "Invalid positive finite training weights."
        )


    if not np.isclose(

        weights.sum(),

        len(values),

        rtol=1e-12,

        atol=1e-8,

    ):

        raise ValueError(
            "Balanced weights should sum to fitting observations."
        )


    return weights, {

        "counts": counts.tolist(),

        "class_weights": class_weights.tolist(),

        "sum_of_weights": float(
            weights.sum()
        ),

        "fit_rows": int(
            len(values)
        ),

    }


# ============================================================
# Fit One Approved Candidate
# ============================================================


def fit_candidate(slices, candidate, weights):

    if candidate not in CANDIDATES:

        raise ValueError(
            "Unapproved model candidate."
        )


    model = initial.make_model()


    kwargs = (

        {}

        if candidate == "unweighted"

        else {"sample_weight": weights}

    )


    # Only internal-fitting data is passed to fit().
    #
    # Selection, calibration and external validation
    # observations are never supplied to this call.

    model.fit(

        slices["X_fit"],

        slices["y_fit"],

        **kwargs,

    )


    initial.validate_fitted_model(
        model
    )


    return model


# ============================================================
# Evaluate One Candidate on Internal Selection
# ============================================================


def evaluate_selection(model, slices):

    raw = model.predict_proba(

        slices["X_selection"],

        validate_features=True,

        iteration_range=(

            0,

            FIXED_MODEL_PARAMETERS["n_estimators"],

        ),

    )


    probabilities, diagnostics = (

        initial.prepare_probabilities(

            raw,

            len(slices["X_selection"]),

        )

    )


    predictions = probabilities_to_predictions(
        probabilities
    )


    return {

        "metrics": evaluate_predictions(

            slices["y_selection"],

            predictions,

            probabilities=probabilities,

        ),

        "probability_diagnostics": diagnostics,

        "prediction_fingerprints": {

            "raw_probabilities_sha256": (

                initial.array_sha256(raw)

            ),

            "probabilities_sha256": (

                initial.array_sha256(probabilities)

            ),

            "predictions_sha256": (

                initial.array_sha256(

                    predictions.astype(np.int8)

                )

            ),

        },

    }


# ============================================================
# Predeclared Candidate Selection
# ============================================================


def choose_candidate(results):

    def score(candidate):

        metrics = results[candidate]["metrics"]


        return (

            metrics["directional_macro_f1"],

            metrics["balanced_accuracy"],

            metrics["macro_f1"],

            -metrics["log_loss"],

            1 if candidate == "unweighted" else 0,

        )


    return max(
        CANDIDATES,
        key=score,
    )


# ============================================================
# Verify the Approved Phase 3.4 Parent
# ============================================================


def verify_parent():

    from ml.modeling.explore_model_analysis import (
        run_model_analysis,
        REPORT_PATH,
    )


    parent, status = run_model_analysis(

        verify_only=True

    )


    if (

        status != "VERIFIED"

        or parent["analysis_id"] != EXPECTED_ANALYSIS_ID

    ):

        raise ValueError(
            "Approved Phase 3.4 report identity changed."
        )


    return {

        "analysis_id": parent["analysis_id"],

        "dataset_id": parent["dataset_id"],

        "analysis_report_fingerprint": (

            fingerprint(REPORT_PATH)

        ),

        "original_model_fingerprint": (

            parent["source_fingerprints"]

            ["artifacts"]

            ["model"]

        ),

        "environment": parent["environment"],

        "implementation_fingerprints": {

            name: fingerprint(BACKEND / name)

            for name in IMPLEMENTATION_FILES

        },

    }


# ============================================================
# Deterministic Comparison Report
# ============================================================


def build_report(

    context,

    split_info,

    weights_info,

    results,

    fingerprints,

):

    payload = {

        "report_version": REPORT_VERSION,

        "experiment_version": EXPERIMENT_VERSION,

        "status": "PASSED",

        "source_context": context,

        "split_contract": split_info,

        "model_parameters": dict(
            FIXED_MODEL_PARAMETERS
        ),

        "candidates": {

            name: {

                **results[name],

                "model_fingerprint": fingerprints[name],

            }

            for name in CANDIDATES

        },

        "balanced_weighting": weights_info,

        "selected_candidate": choose_candidate(
            results
        ),

        "selection_policy": {

            "objective_order": [

                "directional_macro_f1",

                "balanced_accuracy",

                "macro_f1",

                "negative_log_loss",

                "prefer_unweighted_tie",

            ],

            "selection_labels_used": True,

            "calibration_labels_used": False,

            "validation_labels_used": False,

            "test_data_used": False,

            "calibration_fitted": False,

            "fixed_parameters_except_sample_weight": True,

            "retraining_full_training_data": False,

        },

    }


    return {

        **payload,

        "comparison_id": canonical_sha256(payload),

    }


# ============================================================
# Strict Existing Report Reader
# ============================================================


def _read_report(path):

    def no_duplicates(pairs):

        result = {}


        for key, value in pairs:

            if key in result:

                raise ValueError(
                    "Duplicate JSON key."
                )


            result[key] = value


        return result


    report = json.loads(

        Path(path).read_text(
            encoding="utf-8"
        ),

        object_pairs_hook=no_duplicates,

        parse_constant=lambda value: (

            _ for _ in ()

        ).throw(

            ValueError("Nonfinite JSON")

        ),

    )


    if not isinstance(report, dict):

        raise ValueError(
            "Report must be a JSON object."
        )


    content = {

        key: value

        for key, value in report.items()

        if key != "comparison_id"

    }


    if canonical_sha256(content) != report.get(
        "comparison_id"
    ):

        raise ValueError(
            "Stored comparison identity mismatch."
        )


    return report


# ============================================================
# Create, Reuse or Verify the Experiment
# ============================================================


def run_weighting(*, verify_only=False):

    # --------------------------------------------------------
    # Verify that previous fixed model parameters
    # have not been silently changed.
    # --------------------------------------------------------

    if FIXED_MODEL_PARAMETERS != dict(
        initial.MODEL_PARAMETERS
    ):

        raise ValueError(
            "Frozen XGBoost model parameters changed."
        )


    exists = RUN_DIRECTORY.exists()


    if verify_only and not exists:

        raise FileNotFoundError(
            "No saved weighting experiment to verify."
        )


    if exists:

        files = {

            path.name

            for path in RUN_DIRECTORY.iterdir()

        }


        required = (

            set(MODEL_FILENAMES.values())

            | {REPORT_FILENAME}

        )


        if (

            files != required

            or not all(

                (RUN_DIRECTORY / name).is_file()

                for name in required

            )

        ):

            raise ValueError(
                "Incomplete or unexpected weighting experiment."
            )


    # --------------------------------------------------------
    # Reverify the original model, baseline and analysis.
    # --------------------------------------------------------

    context = verify_parent()


    data = initial.load_development_data()


    slices, split_info = split_training(
        data
    )


    weights, weights_info = balanced_weights(
        slices["y_fit"]
    )


    if data.dataset_id != context["dataset_id"]:

        raise ValueError(
            "Development dataset does not match parent."
        )


    # ========================================================
    # Existing Experiment: Verify Without Fitting
    # ========================================================

    if exists:

        before = {

            name: fingerprint(

                RUN_DIRECTORY / filename

            )

            for name, filename in MODEL_FILENAMES.items()

        }


        before_report = fingerprint(

            RUN_DIRECTORY / REPORT_FILENAME

        )


        report = _read_report(

            RUN_DIRECTORY / REPORT_FILENAME

        )


        if (

            report.get("source_context") != context

            or report.get("split_contract") != split_info

            or report.get("model_parameters")

            != FIXED_MODEL_PARAMETERS

            or report.get("balanced_weighting")

            != weights_info

        ):

            raise ValueError(
                "Stored source or split/weighting configuration changed."
            )


        results = {}


        for name in CANDIDATES:

            if (

                report["candidates"][name]["model_fingerprint"]

                != before[name]

            ):

                raise ValueError(
                    "Stored model checksum mismatch."
                )


            model = initial.make_model()


            model.load_model(

                RUN_DIRECTORY / MODEL_FILENAMES[name]

            )


            initial.validate_fitted_model(
                model
            )


            results[name] = evaluate_selection(

                model,

                slices,

            )


        expected = build_report(

            context,

            split_info,

            weights_info,

            results,

            before,

        )


        if report != expected:

            raise ValueError(
                "Stored report and recomputed candidate metrics differ."
            )


        if verify_parent() != context:

            raise ValueError(
                "Source context changed during verification."
            )


        if (

            before_report

            != fingerprint(

                RUN_DIRECTORY / REPORT_FILENAME

            )

            or any(

                before[name]

                != fingerprint(

                    RUN_DIRECTORY / filename

                )

                for name, filename in MODEL_FILENAMES.items()

            )

        ):

            raise ValueError(
                "Stored experiment changed during verification."
            )


        return (

            report,

            "VERIFIED" if verify_only else "REUSED",

        )


    # ========================================================
    # New Experiment: Fit Both Candidates Once
    # ========================================================

    RUN_DIRECTORY.parent.mkdir(

        parents=True,

        exist_ok=True,

    )


    stage = Path(

        tempfile.mkdtemp(

            prefix=".imbalance-stage-",

            dir=RUN_DIRECTORY.parent,

        )

    )


    try:

        results = {}

        fingerprints = {}


        for name in CANDIDATES:

            print(

                f"Fitting candidate on internal FIT only: {name}",

                flush=True,

            )


            model = fit_candidate(

                slices,

                name,

                weights,

            )


            results[name] = evaluate_selection(

                model,

                slices,

            )


            path = stage / MODEL_FILENAMES[name]


            model.save_model(path)


            fingerprints[name] = fingerprint(
                path
            )


            # ------------------------------------------------
            # Verify native XGBoost save/load consistency.
            # ------------------------------------------------

            restored = initial.make_model()


            restored.load_model(path)


            initial.validate_fitted_model(
                restored
            )


            if evaluate_selection(

                restored,

                slices,

            ) != results[name]:

                raise ValueError(
                    f"Model save/load mismatch: {name}"
                )


        report = build_report(

            context,

            split_info,

            weights_info,

            results,

            fingerprints,

        )


        # ----------------------------------------------------
        # Stage a deterministic report.
        # ----------------------------------------------------

        (

            stage / REPORT_FILENAME

        ).write_text(

            json.dumps(

                report,

                sort_keys=True,

                indent=4,

                ensure_ascii=True,

                allow_nan=False,

            ) + "\n",

            encoding="utf-8",

        )


        if _read_report(

            stage / REPORT_FILENAME

        ) != report:

            raise ValueError(
                "Staged report verification failed."
            )


        # ----------------------------------------------------
        # Ensure no parent provenance changed during fitting.
        # ----------------------------------------------------

        if verify_parent() != context:

            raise ValueError(
                "Source context changed during publication."
            )


        if RUN_DIRECTORY.exists():

            raise FileExistsError(
                "Another weighting experiment already exists."
            )


        # Same-filesystem directory publication.
        # No existing experiment is intentionally replaced.

        os.rename(

            stage,

            RUN_DIRECTORY,

        )


        return report, "CREATED"


    finally:

        if stage.exists():

            shutil.rmtree(
                stage
            )