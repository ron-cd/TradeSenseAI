"""Command-line entry point for the initial XGBoost experiment."""

import argparse

from time import perf_counter

from ml.modeling.xgboost_initial import (
    COMPARISON_METRICS,
    run_initial_xgboost,
)

from ml.modeling.xgboost_initial_config import (
    MODEL_FILENAME,
    REPORT_FILENAME,
    RUN_DIRECTORY,
)


def print_metrics(name, metrics):
    print(f"\n{name}")

    for key in COMPARISON_METRICS:
        value = metrics[key]

        if value is None:
            rendered = "N/A"
        else:
            rendered = f"{value:.9f}"

        print(
            f"  {key:27s} {rendered}"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
    )

    parser.add_argument(
        "--retrain-check",
        action="store_true",
    )

    args = parser.parse_args()

    if args.retrain_check and not args.verify_only:
        parser.error(
            "--retrain-check requires --verify-only"
        )

    started = perf_counter()

    report, status = run_initial_xgboost(
        verify_only=args.verify_only,
        retrain_check=args.retrain_check,
    )

    evaluation = report["evaluation"]

    print("\n" + "=" * 65)

    print(
        "TradeSense AI - Initial XGBoost Classifier"
    )

    print("=" * 65)

    print(
        f"Artifact status: {status}"
    )

    print(
        f"Evaluation ID: {report['evaluation_id']}"
    )

    print(
        f"Dataset ID: {report['context']['dataset_id']}"
    )

    print(
        "Boosting rounds: "
        f"{evaluation['fitted_model']['boosting_rounds']}"
    )

    print(
        "Individual trees: "
        f"{evaluation['fitted_model']['tree_count']}"
    )

    for partition in (
        "training",
        "validation",
    ):
        metrics = evaluation["results"][partition]

        print_metrics(
            f"XGBOOST - {partition.upper()}",
            metrics,
        )

        print(
            f"  observations                {metrics['observations']:,}"
        )

        print(
            "  confusion matrix: rows actual, "
            "columns predicted [DOWN, NEUTRAL, UP]"
        )

        for row in metrics["confusion_matrix"]:
            print(
                f"    {row}"
            )

    for name, metrics in report["context"]["baseline_validation"].items():
        print_metrics(
            f"VALIDATION BASELINE - {name}",
            metrics,
        )

    print(
        "\nProbability diagnostics:"
    )

    for partition, values in evaluation["probability_diagnostics"].items():
        print(
            f"  {partition}: {values}"
        )

    if args.retrain_check:
        print(
            "\nSame-runtime retraining check: PASSED"
        )

    print(
        f"\nModel: {RUN_DIRECTORY / MODEL_FILENAME}"
    )

    print(
        f"Report: {RUN_DIRECTORY / REPORT_FILENAME}"
    )

    print(
        f"Elapsed: {perf_counter() - started:.2f} seconds"
    )

    print(
        "\nFit used training data only. Test data remains sealed."
    )

    print(
        "PASSED denotes execution and verification, "
        "not predictive quality."
    )


if __name__ == "__main__":
    main()