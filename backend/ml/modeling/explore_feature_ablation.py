"""Run Phase 3.7B with the established held-out file guards."""
import argparse
import sys
from contextlib import ExitStack
from unittest.mock import patch

from ml.modeling import feature_ablation as ablation
from ml.modeling.explore_walk_forward import guard_path, guarded


def print_report(report, status):
    print("\nTradeSense AI - Phase 3.7B Feature Ablation")
    print("Artifact status:", status)
    print("Ablation ID:", report["ablation_id"])
    print("Parent importance ID:", report["source_context"]["importance_id"])
    print("Recorded temporary fits:", report["fit_count"])
    print("\nEqual-fold means; deltas are candidate minus reference")
    print(f"{'Candidate':28s} {'N':>3s} {'Sign AUC':>10s} {'Delta sign':>11s} {'Move AP':>10s} {'Move AUC':>10s} {'Log loss':>10s} {'Dir F1':>10s}")
    for name in report["feature_subsets"]:
        row = report["summary"][name]
        m = row["mean_metrics"]
        print(f"{name:28s} {len(report['feature_subsets'][name]):3d} {m['sign_auc']:10.6f} {row['mean_deltas']['sign_auc']:+11.6f} {m['movement_ap']:10.6f} {m['movement_auc']:10.6f} {m['log_loss']:10.6f} {m['directional_macro_f1']:10.6f}")
    print("\nPaired conditional sign AUC changes by fold")
    for name, row in report["summary"].items():
        changes = " ".join(f"{f}: {d['sign_auc']:+.6f}" for f, d in row["fold_deltas"].items())
        print(f"{name:28s} {changes}")
    if status in ("REUSED", "VERIFIED"):
        print("Saved report/source verification only; predictions not recomputed.")
    else:
        print("All parent full-feature fold predictions and metrics reproduced.")
    print("No feature subset selected; no final model or calibrator fitted.")
    print("Report:", ablation.REPORT_PATH)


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
        if not args.recompute and (args.verify_only or ablation.REPORT_PATH.is_file()):
            stack.enter_context(patch.object(XGBClassifier, "fit", side_effect=AssertionError("Unexpected fit during report verification.")))
        report, status = ablation.run_ablation(verify_only=args.verify_only, recompute=args.recompute)
    print_report(report, status)
    print("Targeted validation/test access guard: PASSED")
    print("PHASE 3.7B: PASSED")


if __name__ == "__main__":
    main()
