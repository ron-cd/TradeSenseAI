"""Run the fixed search with targeted validation/test file guards."""
import argparse
import os
import sys
from contextlib import ExitStack
from unittest.mock import patch

from ml.modeling import walk_forward_search as search
from ml.modeling.explore_calibration import guard_path as test_guard


def guard_path(value):
    test_guard(value)
    try:
        path = os.fsdecode(os.fspath(value)).replace("\\", "/").lower()
    except TypeError:
        return
    parts = path.split("/")
    if (parts[-1] in {"candles_2026-04.parquet", "candles_2026-05.parquet", "candles_2026-06.parquet", "validation_supervised.parquet"}
            or ("supervised-v1" in parts and "validation" in parts)):
        raise AssertionError(f"Forbidden validation-data access: {path}")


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
    print("\nTradeSense AI - Phase 3.6 Walk-Forward Search")
    print("Artifact status:", status)
    print("Search ID:", report["search_id"])
    print("Recorded candidate fits:", report["fit_count"])
    print(f"{'Candidate':16s} {'Sign AUC':>10s} {'Min AUC':>10s} {'Move AP':>10s} {'Log loss':>10s}")
    for name, row in report["summary"].items():
        print(f"{name:16s} {row['mean_sign_auc']:10.6f} {row['minimum_sign_auc']:10.6f} {row['mean_movement_ap']:10.6f} {row['mean_log_loss']:10.6f}")
    print("Selected search configuration:", report["selected_configuration"])
    print("Targeted validation/test access guard: PASSED")
    print("No final model or calibration fitted; no threshold tuning.")
    if status in ("VERIFIED", "REUSED"):
        print("Saved report/source verification only; predictions not recomputed.")
    print("Report:", search.REPORT_PATH)
    print("PHASE 3.6 SEARCH: PASSED")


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
        if not args.recompute and (args.verify_only or search.REPORT_PATH.is_file()):
            stack.enter_context(patch.object(XGBClassifier, "fit", side_effect=AssertionError("Unexpected fit during report verification.")))
        report, status = search.run_search(verify_only=args.verify_only, recompute=args.recompute)
    print_report(report, status)


if __name__ == "__main__":
    main()
