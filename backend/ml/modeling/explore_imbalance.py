"""Execute and verify the fixed Phase 3.5A weighting comparison."""

import argparse

from time import perf_counter


from ml.modeling.imbalance_config import (
    CANDIDATES,
    EXPERIMENT_VERSION,
    MODEL_FILENAMES,
    REPORT_FILENAME,
    RUN_DIRECTORY,
)

from ml.modeling.imbalance_experiment import (
    run_weighting,
)


# ============================================================
# Display Helpers
# ============================================================


def metric_string(value):

    if value is None:

        return "N/A"

    return f"{value:.6f}"


# ============================================================
# Display the Verified Experiment
# ============================================================


def print_report(report, status, elapsed):

    print("=" * 76)

    print(
        "TradeSense AI - Phase 3.5A: Class Imbalance Comparison"
    )

    print("=" * 76)


    print(
        f"Experiment version: {EXPERIMENT_VERSION}"
    )

    print(
        f"Artifact status: {status}"
    )

    print(
        f"Comparison ID: {report['comparison_id']}"
    )

    print(
        f"Dataset ID: {report['source_context']['dataset_id']}"
    )


    # --------------------------------------------------------
    # Internal chronological split
    # --------------------------------------------------------


    print()

    print(
        "Chronological split (training period only):"
    )


    for name, count in report["split_contract"]["counts"].items():

        print(
            f"  {name:22s} {count:>10,d}"
        )


    # --------------------------------------------------------
    # Fitting-only class weights
    # --------------------------------------------------------


    print()

    print(
        "Weights estimated from fitting labels only:"
    )


    for index, name in enumerate((
        "DOWN",
        "NEUTRAL",
        "UP",
    )):

        count = report["balanced_weighting"]["counts"][index]

        weight = report["balanced_weighting"]["class_weights"][index]


        print(

            f"  {name:10s}"

            f" {count:>10,d} rows"

            f"  weight={weight:.6f}"

        )


    # --------------------------------------------------------
    # Internal-selection comparison
    # --------------------------------------------------------


    print()

    print(
        "INTERNAL-SELECTION METRICS "
        "(October-December 2025)"
    )


    print(

        f"{'Candidate':14s}"

        f" {'Accuracy':>10s}"

        f" {'Balanced':>10s}"

        f" {'Macro F1':>10s}"

        f" {'Dir. F1':>10s}"

        f" {'Log loss':>10s}"

        f" {'Brier':>10s}"

    )


    print("-" * 86)


    for candidate in CANDIDATES:

        metrics = (

            report["candidates"][candidate]["metrics"]

        )


        print(

            f"{candidate:14s}"

            f" {metric_string(metrics['accuracy']):>10s}"

            f" {metric_string(metrics['balanced_accuracy']):>10s}"

            f" {metric_string(metrics['macro_f1']):>10s}"

            f" {metric_string(metrics['directional_macro_f1']):>10s}"

            f" {metric_string(metrics['log_loss']):>10s}"

            f" {metric_string(metrics['multiclass_brier_score']):>10s}"

        )


    # --------------------------------------------------------
    # Selected candidate
    # --------------------------------------------------------


    print()

    print(
        "Selected candidate for Phase 3.5B:"
    )


    print(
        f"  {report['selected_candidate']}"
    )


    # --------------------------------------------------------
    # Permanent artifacts
    # --------------------------------------------------------


    print()

    print(
        "Approved model artifacts:"
    )


    for candidate in CANDIDATES:

        path = (

            RUN_DIRECTORY

            / MODEL_FILENAMES[candidate]

        )


        print(
            f"  {candidate}: {path}"
        )


    print()

    print(
        f"Report: {RUN_DIRECTORY / REPORT_FILENAME}"
    )


    print(
        f"Elapsed execution: {elapsed:.2f} seconds"
    )


    # --------------------------------------------------------
    # Development and calibration protections
    # --------------------------------------------------------


    print()

    print(
        "Calibration labels: UNUSED for experiment "
        "fitting and selection"
    )


    print(
        "External validation labels: UNUSED "
        "for candidate selection"
    )


    print(
        "Sealed test: UNUSED"
    )


    print(
        "No probability calibration, threshold optimization "
        "or parameter search."
    )


    print()

    print(
        "PHASE 3.5A EXPERIMENT VERIFICATION: PASSED"
    )


    print(
        "PASSED means the comparison workflow completed, "
        "not that either candidate is profitable."
    )


# ============================================================
# Command-Line Interface
# ============================================================


def main(argv=None):

    parser = argparse.ArgumentParser(

        description=__doc__

    )


    parser.add_argument(

        "--verify-only",

        action="store_true",

    )


    args = parser.parse_args(argv)


    started = perf_counter()


    report, status = run_weighting(

        verify_only=args.verify_only,

    )


    print_report(

        report,

        status,

        perf_counter() - started,

    )


if __name__ == "__main__":

    main()