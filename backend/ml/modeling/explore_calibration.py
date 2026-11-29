"""Run Phase 3.5B with targeted sealed-file guards."""

import argparse
import os
import sys

from contextlib import ExitStack
from unittest.mock import patch

from ml.modeling.probability_calibration import (
    run_calibration,
    REPORT_PATH,
)


def guard_path(value):

    try:

        path = os.fsdecode(
            os.fspath(value)
        ).replace("\\", "/").lower()

    except TypeError:

        return

    parts = path.split("/")

    forbidden = {

        "candles_2026-07.parquet",

        "candles_2026-08.parquet",

        "candles_2026-09.parquet",

        "candles_2026-10.parquet",

        "test_supervised.parquet",

    }

    if (

        parts[-1] in forbidden

        or (
            "test" in parts
            and parts[-1] == "supervised_manifest.json"
        )

        or (
            "supervised-v1" in parts
            and "test" in parts
        )

    ):

        raise AssertionError(
            f"Forbidden test-file access: {path}"
        )


def guarded(reader):

    def wrapped(*args, **kwargs):

        if args:

            guard_path(args[0])

        for key in ("path", "source", "where"):

            if key in kwargs:

                guard_path(kwargs[key])

        return reader(*args, **kwargs)

    return wrapped


def print_report(report, status):

    print(
        "\nTradeSense AI - Phase 3.5B Probability Calibration"
    )

    print("Artifact status:", status)

    print("Calibration ID:", report["calibration_id"])

    print("Parent comparison ID:", report["comparison_id"])

    print("Calibration rows:", report["calibration_rows"])

    print("Temperature:", report["transform"]["temperature"])

    print(
        "\nCALIBRATION-FIT DIAGNOSTICS (not independent evaluation)"
    )

    print(

        f"{'Variant':24s} "

        f"{'Log loss':>10s} "

        f"{'Brier':>10s} "

        f"{'Top ECE':>10s} "

        f"{'Class ECE':>10s} "

        f"{'Dir F1':>10s}"

    )

    for name, result in report["results"].items():

        m = result["metrics"]

        print(

            f"{name:24s} "

            f"{m['log_loss']:10.6f} "

            f"{m['multiclass_brier_score']:10.6f} "

            f"{result['top_label']['ece']:10.6f} "

            f"{result['classwise_ece_mean']:10.6f} "

            f"{m['directional_macro_f1']:10.6f}"

        )

    print(
        "\nOriginal source and model fingerprints: UNCHANGED"
    )

    print("Base model no-fit guard: PASSED")

    print("Targeted sealed test-file guard: PASSED")

    print(
        "No new external-validation comparison or final variant selection."
    )

    print("Report:", REPORT_PATH)

    print("PHASE 3.5B: PASSED")


def main(argv=None):

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
    )

    args = parser.parse_args(argv)

    import pandas as pd
    import pyarrow.parquet as pq


    def audit(event, arguments):

        if event == "open" and arguments:

            guard_path(arguments[0])


    sys.addaudithook(audit)

    with ExitStack() as stack:

        for module, name in (

            (pd, "read_parquet"),

            (pq, "ParquetFile"),

            (pq, "read_table"),

        ):

            stack.enter_context(

                patch.object(

                    module,

                    name,

                    guarded(
                        getattr(module, name)
                    ),

                )

            )

        report, status = run_calibration(
            verify_only=args.verify_only
        )

    print_report(
        report,
        status,
    )


if __name__ == "__main__":

    main()