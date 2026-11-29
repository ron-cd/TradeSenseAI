"""Display Phase 3.7A and reuse the approved held-out file guards."""
import argparse
import sys
from contextlib import ExitStack
from unittest.mock import patch

from ml.modeling import feature_importance as importance
from ml.modeling.explore_walk_forward import guard_path, guarded


def print_report(report, status):
    print("\nTradeSense AI - Phase 3.7A Feature Importance")
    print("Artifact status:", status)
    print("Importance ID:", report["importance_id"])
    print("Parent search ID:", report["source_context"]["search_id"])
    print("Recorded temporary fits:", report["fit_count"])
    print("\nFeature ranking (equal-fold normalized total gain)")
    print(f"{'Feature':30s} {'Gain %':>10s} {'Splits %':>10s} {'Folds':>7s}")
    for name in report["summary"]["ranking"]:
        row = report["summary"]["features"][name]
        print(f"{name:30s} {100*row['mean_total_gain_share']:10.4f} {100*row['mean_split_share']:10.4f} {row['folds_used']:7d}")
    print("\nGroup importance (not ablation results)")
    for name, row in report["summary"]["groups"].items():
        print(f"{name:24s} {100*row['mean_total_gain_share']:9.4f}% gain")
    if status in ("REUSED", "VERIFIED"):
        print("Saved report/source verification only; predictions not recomputed.")
    else:
        print("All three parent fold predictions and metrics reproduced.")
    print("No feature removed; no final model or calibrator fitted.")
    print("Report:", importance.REPORT_PATH)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)
    if args.recompute and not args.verify_only:
        parser.error("--recompute requires --verify-only")
    import pandas as pd
    import pyarrow.parquet as pq
    from xgboost import XGBClassifier

    def audit(event, arguments):
        if event == "open" and arguments:
            guard_path(arguments[0])
    sys.addaudithook(audit)
    with ExitStack() as stack:
        for module, name in ((pd, "read_parquet"), (pq, "ParquetFile"), (pq, "read_table")):
            stack.enter_context(patch.object(module, name, guarded(getattr(module, name))))
        if not args.recompute and (args.verify_only or importance.REPORT_PATH.is_file()):
            stack.enter_context(patch.object(XGBClassifier, "fit", side_effect=AssertionError("Unexpected fit during report verification.")))
        report, status = importance.run_importance(verify_only=args.verify_only, recompute=args.recompute)
    print_report(report, status)
    print("Targeted validation/test access guard: PASSED")
    print("PHASE 3.7A: PASSED")


if __name__ == "__main__":
    main()
