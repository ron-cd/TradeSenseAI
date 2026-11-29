import argparse

import platform

from time import perf_counter

from importlib.metadata import version


from ml.modeling.model_config import (
    MODELING_VERSION,
    EXPECTED_DATASET_ID,
    PROTECTED_PACKAGES,
    MODEL_PACKAGES,
    CLASS_IDS,
    CLASS_NAMES,
)


from ml.modeling.environment import (
    installed_packages,
    verify_protected_environment,
    verify_inventory,
    load_installation_state,
    expected_inventory,
    run_pip,
)


from ml.modeling.explore_modeling import (
    validate_development_data,
)


from ml.modeling.baseline_metrics import (
    METRICS_VERSION,
    TIE_BREAK_ORDER,
    PROBABILITY_ATOL,
)


from ml.modeling.baseline_classifiers import (
    BASELINE_VERSION,
    BASELINE_NAMES,
    MOMENTUM_FEATURE,
    MOMENTUM_THRESHOLD,
    evaluate_baselines,
)


from ml.preprocessing.supervised_config import (
    BACKEND,
    MODEL_FEATURE_COLUMNS,
    EXPECTED_TRAIN_CLASS_COUNTS,
)


from ml.preprocessing.dataset_loader import (
    load_development_data,
)


from ml.preprocessing.dataset_registry import (
    canonical_sha256,
    publish_or_verify_json,
)


from ml.preprocessing.feature_storage import (
    fingerprint,
)


# ============================================================
# Baseline Report Configuration
# ============================================================


REPORT_VERSION = "baseline-evaluation-v1"


REPORT_PATH = (

    BACKEND

    / "reports"

    / MODELING_VERSION

    / BASELINE_VERSION

    / "baseline_evaluation.json"

)


IMPLEMENTATION_FILES = (

    "ml/modeling/model_config.py",

    "ml/modeling/environment.py",

    "ml/modeling/explore_modeling.py",

    "ml/modeling/baseline_metrics.py",

    "ml/modeling/baseline_classifiers.py",

    "ml/modeling/explore_baselines.py",

)


# ============================================================
# Read-Only Modeling Environment Verification
# ============================================================


def environment_snapshot():

    state = load_installation_state()


    inventory = installed_packages()


    verify_protected_environment(
        inventory
    )


    verify_inventory(
        inventory,
        expected_inventory(state),
    )


    runtime = {

        "python": platform.python_version(),

    }


    packages = {

        **dict(PROTECTED_PACKAGES),

        **dict(MODEL_PACKAGES),

    }


    for name, expected in packages.items():

        actual = version(name)


        if actual != expected:

            raise ValueError(
                f"Modeling runtime mismatch: {name}"
            )


        runtime[name] = actual


    return {

        "runtime": runtime,

        "package_inventory_sha256": (

            canonical_sha256(inventory)

        ),

    }


# ============================================================
# Implementation Provenance
# ============================================================


def implementation_snapshot():

    return {

        name: fingerprint(BACKEND / name)

        for name in IMPLEMENTATION_FILES

    }


# ============================================================
# Construct Deterministic Baseline Report
# ============================================================


def build_report(data, environment, implementations):

    validate_development_data(data)


    if data.dataset_id != EXPECTED_DATASET_ID:

        raise ValueError(
            "Unapproved baseline dataset identity."
        )


    results = evaluate_baselines(

        data.X_train,

        data.y_train,

        data.X_val,

        data.y_val,

    )


    prior = results["training_class_prior"]


    if prior["class_counts"] != dict(
        EXPECTED_TRAIN_CLASS_COUNTS
    ):

        raise ValueError(
            "Training class counts differ "
            "from the approved dataset contract."
        )


    if prior["majority_class_id"] != 1:

        raise ValueError(
            "Unexpected training majority class."
        )


    payload = {

        "report_version": REPORT_VERSION,

        "modeling_version": MODELING_VERSION,

        "baseline_version": BASELINE_VERSION,

        "metrics_version": METRICS_VERSION,

        "status": "PASSED",

        "dataset_id": data.dataset_id,

        "environment": environment,

        "implementation_fingerprints": implementations,

        "feature_columns": list(
            MODEL_FEATURE_COLUMNS
        ),

        "class_ids": list(CLASS_IDS),

        "class_names": list(CLASS_NAMES),

        "partition_rows": {

            "train": len(data.X_train),

            "validation": len(data.X_val),

        },

        "configuration": {

            "baseline_names": list(BASELINE_NAMES),

            "momentum_feature": MOMENTUM_FEATURE,

            "momentum_threshold": MOMENTUM_THRESHOLD,

            "momentum_threshold_inclusive": True,

            "tie_break_order": list(
                TIE_BREAK_ORDER
            ),

            "probability_atol": PROBABILITY_ATOL,

            "zero_division": 0,

            "macro_average_includes_all_classes": True,

            "balanced_accuracy_observed_classes_only": True,

            "brier_convention": "unscaled_multiclass",

            "hard_prediction_probability_metrics": None,

        },

        "evaluation_policy": {

            "prior_fit_partition": "train",

            "validation_used_for_fitting": False,

            "momentum_threshold_optimized": False,

            "random_market_data_split": False,

            "test_partition_used": False,

            "test_statistics_reported": False,

            "xgboost_classifier_trained": False,

            "trading_backtest_performed": False,

        },

        "results": results,

    }


    return {

        **payload,

        "evaluation_id": canonical_sha256(payload),

    }


# ============================================================
# Run Baseline Evaluation
# ============================================================


def run_baseline_evaluation(*, verify_only=False):

    if verify_only and not REPORT_PATH.is_file():

        raise FileNotFoundError(
            "Baseline evaluation report does not exist."
        )


    environment_before = environment_snapshot()

    implementation_before = implementation_snapshot()


    # Verify dependency consistency without installing anything.

    run_pip("check")


    # --------------------------------------------------------
    # Load only verified development data
    # --------------------------------------------------------

    data = load_development_data()


    # --------------------------------------------------------
    # Fit training priors and evaluate both partitions
    # --------------------------------------------------------

    report = build_report(

        data,

        environment_before,

        implementation_before,

    )


    # --------------------------------------------------------
    # Check implementation and runtime integrity again
    # --------------------------------------------------------

    if environment_snapshot() != environment_before:

        raise ValueError(
            "Modeling environment changed during evaluation."
        )


    if implementation_snapshot() != implementation_before:

        raise ValueError(
            "Modeling implementation changed during evaluation."
        )


    # --------------------------------------------------------
    # Publish or verify deterministic report
    # --------------------------------------------------------

    status = publish_or_verify_json(

        REPORT_PATH,

        report,

        verify_only=verify_only,

    )


    return report, status


# ============================================================
# Display Aggregate Evaluation Results
# ============================================================


def format_metric(value):

    if value is None:

        return "N/A"


    return f"{value:.6f}"


def print_comparison(name, results):

    print()

    print("=" * 100)

    print(f"{name.upper()} BASELINE COMPARISON")

    print("=" * 100)


    print(

        f"{'Baseline':24s}"

        f"{'Accuracy':>12s}"

        f"{'Balanced':>12s}"

        f"{'Macro F1':>12s}"

        f"{'Dir. F1':>12s}"

        f"{'Log loss':>12s}"

        f"{'Brier':>12s}"

    )


    print("-" * 100)


    for baseline in BASELINE_NAMES:

        result = results[baseline]


        print(

            f"{baseline:24s}"

            f"{result['accuracy']:12.6f}"

            f"{result['balanced_accuracy']:12.6f}"

            f"{result['macro_f1']:12.6f}"

            f"{result['directional_macro_f1']:12.6f}"

            f"{format_metric(result['log_loss']):>12s}"

            f"{format_metric(result['multiclass_brier_score']):>12s}"

        )


# ============================================================
# Display Per-Class Validation Metrics
# ============================================================


def print_class_details(name, result):

    print()

    print("-" * 75)

    print(name)

    print("-" * 75)


    print(

        f"{'Class':12s}"

        f"{'Precision':>12s}"

        f"{'Recall':>12s}"

        f"{'F1':>12s}"

        f"{'Support':>12s}"

        f"{'Predicted':>12s}"

    )


    for class_name in CLASS_NAMES:

        metrics = result["per_class"][class_name]


        print(

            f"{class_name:12s}"

            f"{metrics['precision']:12.6f}"

            f"{metrics['recall']:12.6f}"

            f"{metrics['f1']:12.6f}"

            f"{metrics['support']:12,d}"

            f"{metrics['predicted_count']:12,d}"

        )


    print()

    print("Confusion matrix:")

    print("Rows = actual, columns = predicted")

    print("Class order = DOWN, NEUTRAL, UP")


    for row in result["confusion_matrix"]:

        print(

            "  ".join(
                f"{value:10,d}"
                for value in row
            )

        )


    print()

    print(

        "Directional prediction rate:",

        f"{result['directional_prediction_rate']:.4%}",

    )


# ============================================================
# Display Complete Baseline Summary
# ============================================================


def print_summary(report, status, elapsed):

    results = report["results"]

    prior = results["training_class_prior"]


    print()

    print("Dataset ID:")

    print(report["dataset_id"])


    print()

    print("Evaluation ID:")

    print(report["evaluation_id"])


    print()

    print("Training rows:", report["partition_rows"]["train"])

    print(

        "Validation rows:",

        report["partition_rows"]["validation"],

    )


    print()

    print("Training-fitted class priors:")


    for i, name in enumerate(CLASS_NAMES):

        count = prior["class_counts"][name]

        probability = prior["class_probabilities"][i]


        print(

            f"{name:8s}: "

            f"{count:>8,d} "

            f"({probability:.4%})"

        )


    print_comparison(

        "Training",

        results["training"],

    )


    print_comparison(

        "Validation",

        results["validation"],

    )


    print()

    print("=" * 75)

    print("VALIDATION CLASSIFICATION DETAILS")

    print("=" * 75)


    for name in BASELINE_NAMES:

        print_class_details(

            name,

            results["validation"][name],

        )


    print()

    print("Training-only prior estimation: PASSED")

    print("Fixed benchmark configuration: PASSED")

    print("Classification metric evaluation: PASSED")

    print("Modeling environment integrity: PASSED")

    print("Implementation fingerprint integrity: PASSED")


    print()

    print("Report status:", status)

    print("Report path:")

    print(REPORT_PATH)


    print()

    print(f"Elapsed execution: {elapsed:.2f} seconds")


    print()

    print("No test partition requested.")

    print("No test predictions generated.")

    print("No XGBoost classifier trained.")

    print("No trading backtest performed.")


    print()

    print("BASELINE EVALUATION: PASSED")


# ============================================================
# Command-Line Execution
# ============================================================


def main():

    parser = argparse.ArgumentParser(

        description="TradeSense AI baseline evaluation"

    )


    parser.add_argument(

        "--verify-only",

        action="store_true",

    )


    args = parser.parse_args()


    started = perf_counter()


    print("=" * 75)

    print("TradeSense AI - Baseline Classifiers and Evaluation")

    print("=" * 75)


    print(f"Baseline version: {BASELINE_VERSION}")

    print(f"Metrics version: {METRICS_VERSION}")


    report, status = run_baseline_evaluation(

        verify_only=args.verify_only,

    )


    print_summary(

        report,

        status,

        perf_counter() - started,

    )


if __name__ == "__main__":

    main()