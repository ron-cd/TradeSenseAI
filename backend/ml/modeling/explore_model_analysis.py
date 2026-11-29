"""Analyze the frozen initial XGBoost experiment without fitting a model."""

import argparse
import time

import numpy as np

from ml.modeling import model_analysis as analysis
from ml.modeling import xgboost_initial as initial

from ml.modeling.baseline_metrics import probabilities_to_predictions
from ml.modeling.model_config import (
    CLASS_NAMES,
    EXPECTED_DATASET_ID,
    MODELING_VERSION,
)

from ml.preprocessing.dataset_registry import (
    canonical_sha256,
    publish_or_verify_json,
)
from ml.preprocessing.feature_storage import fingerprint
from ml.preprocessing.supervised_config import BACKEND


ANALYSIS_VERSION = "xgboost-analysis-v1"

EXPECTED_XGBOOST_EVALUATION_ID = (
    "b9905f704710f570da993f885efe00ea57c08879c40167167f7a52509742f656"
)

REPORT_PATH = (
    BACKEND
    / "reports"
    / MODELING_VERSION
    / ANALYSIS_VERSION
    / "model_analysis.json"
)

IMPLEMENTATION_FILES = (
    "ml/modeling/model_analysis.py",
    "ml/modeling/explore_model_analysis.py",
)


def source_snapshot():
    paths = {
        "model": (
            initial.RUN_DIRECTORY
            / initial.MODEL_FILENAME
        ),
        "xgboost_report": (
            initial.RUN_DIRECTORY
            / initial.REPORT_FILENAME
        ),
        "baseline_report": initial.BASELINE_REPORT_PATH,
    }

    return {
        "artifacts": {
            name: fingerprint(path)
            for name, path in paths.items()
        },
        "implementation": {
            name: fingerprint(BACKEND / name)
            for name in IMPLEMENTATION_FILES
        },
    }


def require_metrics_match(actual, expected, prefix="metrics"):
    """Compare this report's metric subset with the frozen evaluation."""

    for name, value in actual.items():
        reference = expected[name]
        location = f"{prefix}.{name}"

        if isinstance(value, dict):
            require_metrics_match(
                value,
                reference,
                location,
            )

        elif isinstance(value, float):
            analysis.require_close(
                value,
                reference,
                location,
            )

        elif value != reference:
            raise ValueError(
                f"Frozen metric mismatch: {location}."
            )


def load_frozen_inputs():
    source, _ = initial.run_initial_xgboost(
        verify_only=True
    )

    if source["evaluation_id"] != EXPECTED_XGBOOST_EVALUATION_ID:
        raise ValueError(
            "The approved XGBoost evaluation ID changed."
        )

    if source["context"]["dataset_id"] != EXPECTED_DATASET_ID:
        raise ValueError(
            "The approved dataset ID changed."
        )

    snapshot = source_snapshot()

    if (
        snapshot["artifacts"]["model"]
        != source["model_artifact"]["fingerprint"]
    ):
        raise ValueError(
            "The model changed after source verification."
        )

    report_path = (
        initial.RUN_DIRECTORY
        / initial.REPORT_FILENAME
    )

    if initial.read_report(report_path) != source:
        raise ValueError(
            "The XGBoost report changed after source verification."
        )

    if (
        snapshot["artifacts"]["baseline_report"]
        != source["context"]["baseline_report_fingerprint"]
    ):
        raise ValueError(
            "The baseline report changed after source verification."
        )

    baseline = initial.read_report(
        initial.BASELINE_REPORT_PATH
    )

    if (
        baseline["evaluation_id"]
        != source["context"]["baseline_evaluation_id"]
    ):
        raise ValueError(
            "Baseline evaluation linkage failed."
        )

    baseline_training = baseline["results"]["training_class_prior"]

    counts = np.array(
        [
            baseline_training["class_counts"][name]
            for name in CLASS_NAMES
        ],
        dtype=np.int64,
    )

    if (
        baseline_training["fitted_on"] != "train"
        or np.any(counts <= 0)
        or int(counts.sum()) != baseline_training["training_rows"]
    ):
        raise ValueError(
            "Invalid frozen training-prior counts."
        )

    return source, baseline, counts, snapshot


def run_model_analysis(*, verify_only=False):
    if verify_only and not REPORT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing analysis report: {REPORT_PATH}"
        )

    source, baseline, training_counts, before = load_frozen_inputs()

    data = initial.load_development_data()
    initial.validate_development_data(data)

    if data.dataset_id != source["context"]["dataset_id"]:
        raise ValueError(
            "Loaded development dataset identity changed."
        )

    observed_counts = np.bincount(
        data.y_train.to_numpy(),
        minlength=3,
    )

    if not np.array_equal(
        observed_counts,
        training_counts,
    ):
        raise ValueError(
            "Training labels disagree with the frozen prior."
        )

    training_prior = np.asarray(
        baseline["results"]["training_class_prior"][
            "class_probabilities"
        ],
        dtype=np.float64,
    )

    if not np.array_equal(
        training_prior,
        training_counts / training_counts.sum(),
    ):
        raise ValueError(
            "Frozen training probabilities disagree with their counts."
        )

    model = initial.make_model()

    model.load_model(
        initial.RUN_DIRECTORY
        / initial.MODEL_FILENAME
    )

    if (
        initial.validate_fitted_model(model)
        != source["evaluation"]["fitted_model"]
    ):
        raise ValueError(
            "Fitted model metadata changed."
        )

    results = {}

    partitions = (
        (
            "training",
            data.X_train,
            data.y_train,
            data.train_timestamps,
        ),
        (
            "validation",
            data.X_val,
            data.y_val,
            data.validation_timestamps,
        ),
    )

    for partition, X, y, timestamps in partitions:
        raw = model.predict_proba(
            X,
            validate_features=True,
            iteration_range=(
                0,
                initial.MODEL_PARAMETERS["n_estimators"],
            ),
        )

        probabilities, diagnostics = initial.prepare_probabilities(
            raw,
            len(X),
        )

        predictions = probabilities_to_predictions(
            probabilities
        )

        hashes = {
            "raw_probabilities_sha256": initial.array_sha256(raw),
            "probabilities_sha256": initial.array_sha256(
                probabilities
            ),
            "predictions_sha256": initial.array_sha256(
                predictions.astype(np.int8)
            ),
        }

        if (
            hashes
            != source["evaluation"]["prediction_fingerprints"][partition]
        ):
            raise ValueError(
                f"Frozen prediction fingerprints changed: {partition}."
            )

        if (
            diagnostics
            != source["evaluation"]["probability_diagnostics"][partition]
        ):
            raise ValueError(
                f"Probability normalization changed: {partition}."
            )

        result = analysis.analyze_partition(
            y,
            probabilities,
            timestamps,
            training_prior,
            include_directional_rows=(
                partition == "validation"
            ),
        )

        require_metrics_match(
            result["summary"],
            source["evaluation"]["results"][partition],
        )

        for name in (
            "log_loss",
            "multiclass_brier_score",
        ):
            analysis.require_close(
                result["overall_losses"][name]["training_prior_mean"],
                baseline["results"][partition]["training_class_prior"][name],
                f"{partition} frozen training prior {name}",
            )

        result["prediction_fingerprints"] = hashes
        results[partition] = result

    initial.require_same_context(
        source["context"]
    )

    if source_snapshot() != before:
        raise ValueError(
            "A source artifact or analysis implementation changed."
        )

    report = {
        "analysis_version": ANALYSIS_VERSION,
        "status": "PASSED",
        "dataset_id": source["context"]["dataset_id"],
        "xgboost_evaluation_id": source["evaluation_id"],
        "baseline_evaluation_id": baseline["evaluation_id"],
        "environment": source["context"]["environment"],
        "source_fingerprints": before,
        "feature_columns": source["feature_columns"],
        "class_ids": source["class_ids"],
        "class_names": source["class_names"],
        "training_prior": training_prior.tolist(),
        "policy": {
            "prediction_rule": "approved_neutral_first_argmax",
            "probability_normalization": (
                "unchanged_phase_3_3_float64_row_sum"
            ),
            "loss_comparison_atol": analysis.LOSS_ATOL,
            "loss_difference": "model_minus_frozen_training_prior",
            "brier_convention": (
                "unscaled_multiclass_sum_over_all_three_coordinates"
            ),
            "class_loss_slices": "group_by_actual_class",
            "quantile_method": "linear",
            "standard_deviation_ddof": 0,
            "histogram_bins": (
                "left_closed_right_open_except_closed_final_bin"
            ),
            "average_precision": "exact_non_interpolated_full_scores",
            "pr_curve_export": (
                "unique_linspace_indices_including_both_endpoints"
            ),
            "pr_curve_max_points": analysis.PR_MAX_POINTS,
            "sampled_curve_reproduces_exact_ap": False,
            "pr_terminal_threshold": None,
            "monthly_grouping": "UTC_open_time_anchor_month",
            "additional_monthly_exclusions": 0,
            "neutral_margin": "P(NEUTRAL)-max(P(DOWN),P(UP))",
            "new_temporal_group_when_gap_exceeds_minutes": (
                analysis.PROXIMITY_MINUTES
            ),
            "temporal_groups_are_independent_observations": False,
            "directional_row_export_partition": "validation",
            "model_fitted": False,
            "threshold_selected": False,
            "calibration_applied": False,
            "test_partition_used": False,
            "performance_gate_applied": False,
        },
        "results": results,
    }

    report["analysis_id"] = canonical_sha256(report)

    status = publish_or_verify_json(
        REPORT_PATH,
        report,
        verify_only=verify_only,
    )

    return report, status


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
    )

    args = parser.parse_args(argv)

    started = time.perf_counter()

    report, status = run_model_analysis(
        verify_only=args.verify_only
    )

    print("\n" + "=" * 72)
    print("TradeSense AI - Model Evaluation and Error Analysis")
    print("=" * 72)

    print(f"Analysis version: {ANALYSIS_VERSION}")
    print(f"Artifact status: {status}")
    print(f"Analysis ID: {report['analysis_id']}")

    for partition, result in report["results"].items():
        print(
            f"\n{partition.upper()} - "
            f"{result['summary']['observations']:,} observations"
        )

        print(
            "Class        Support    Model log loss    "
            "Prior log loss    AP      Reference AP"
        )

        for name in CLASS_NAMES:
            loss = result["losses_by_actual_class"][name]
            ranking = result["one_vs_rest"][name]

            ap = ranking["average_precision"]

            print(
                f"{name:<9} {loss['observations']:>9,}"
                f" {loss['log_loss']['model_mean']:>17.6f}"
                f" {loss['log_loss']['training_prior_mean']:>17.6f}"
                f" {ap:>8.6f}"
                f" {ranking['prevalence']:>13.6f}"
            )

        print(
            "\nAnchor month      Rows      Macro F1    "
            "Log loss    Directional predictions"
        )

        for month in result["months"]:
            metrics = month["classification"]

            count = sum(
                metrics["per_class"][name]["predicted_count"]
                for name in ("DOWN", "UP")
            )

            print(
                f"{month['anchor_month']:<12}"
                f" {metrics['observations']:>9,}"
                f" {metrics['macro_f1']:>13.6f}"
                f" {month['losses']['log_loss']['model_mean']:>11.6f}"
                f" {count:>26,}"
            )

        directional = result["directional_forecasts"]

        print(
            f"\nDirectional predictions: "
            f"{directional['count']:,}"
        )

        print(
            f"Temporal proximity groups: "
            f"{directional['group_count']:,}"
        )

        print(
            f"Directional outcomes: "
            f"{directional['outcomes']}"
        )

    print("\nFrozen probability and prediction identities: PASSED")
    print("Class, monthly, margin and group reconciliation: PASSED")
    print("Original model, reports and source context: UNCHANGED")
    print("PASSED refers to report verification.")
    print("No model was fitted. Test data remained sealed.")

    print(f"\nReport: {REPORT_PATH}")

    print(
        f"Elapsed: "
        f"{time.perf_counter() - started:.2f} seconds\n"
    )


if __name__ == "__main__":
    main()