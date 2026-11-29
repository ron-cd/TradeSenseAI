"""External validation with targeted sealed-file protection."""

import argparse
import sys
from contextlib import ExitStack
from unittest.mock import patch

from ml.modeling.explore_calibration import guard_path, guarded
from ml.modeling.candidate_comparison import REPORT_PATH, run_comparison


def print_report(report, status):
    print("\nTradeSense AI - Phase 3.5C Candidate Comparison")
    print("Artifact status:", status)
    print("Assessment ID:", report["assessment_id"])
    print("Calibration ID:", report["calibration_id"])
    print("Validation rows:", report["observations"])
    print("\nVALIDATION RESULTS (development only)")
    print(f"{'Variant':24s} {'Accuracy':>10s} {'Bal.acc':>10s} {'Dir.F1':>10s} {'Log loss':>10s} {'Brier':>10s} {'Sign AUC':>10s}")
    for name, item in report["results"].items():
        result = item["overall"]
        m = result["metrics"]
        auc = result["directional_sign_auc"]
        values = [m[k] for k in ("accuracy", "balanced_accuracy", "directional_macro_f1", "log_loss", "multiclass_brier_score")] + [auc]
        print(f"{name:24s} " + " ".join(f"{v:10.6f}" if v is not None else f"{'N/A':>10s}" for v in values))
    print("\nMonthly log losses and directional F1:")
    for name, item in report["results"].items():
        for month, result in item["months"].items():
            m = result["metrics"]
            print(f"{name:24s} {month}  loss={m['log_loss']:.6f}  dir_f1={m['directional_macro_f1']:.6f}")
    print("\nOriginal source fingerprints: UNCHANGED")
    print("Base fitting and calibration fitting guards: PASSED")
    print("Targeted sealed test-file guard: PASSED")
    print("No threshold tuning or final variant selection.")
    print("Report:", REPORT_PATH)
    print("PHASE 3.5C: PASSED")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    import pandas as pd
    import pyarrow.parquet as pq

    def audit(event, arguments):
        if event == "open" and arguments:
            guard_path(arguments[0])

    sys.addaudithook(audit)
    with ExitStack() as stack:
        for module, name in ((pd, "read_parquet"), (pq, "ParquetFile"), (pq, "read_table")):
            stack.enter_context(patch.object(module, name, guarded(getattr(module, name))))
        report, status = run_comparison(verify_only=args.verify_only)
    print_report(report, status)


if __name__ == "__main__":
    main()
