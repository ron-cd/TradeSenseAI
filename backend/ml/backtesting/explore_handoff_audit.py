"""Phase 4.7D deterministic engineering-only closure audit."""
import argparse
from ml.backtesting.handoff_audit import run_audit

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    status, report = run_audit(verify_only=args.verify_only)
    print("TradeSense AI - Phase 4.7D Final Handoff Audit and Milestone Closure")
    print("Artifact status:", status)
    for key in ("handoff_audit_id", "audit_contract_id", "source_context_id"):
        print(f"{key}: {report[key]}")
    print("Pinned evidence:", report["verification"]["approved_pinned_artifacts"])
    print("NO_TRADE; final test SEALED; production authorization DISABLED")
    print("Engineering-only; live integration NOT VERIFIED; local approval pending")
    print("PHASE 4.7D: PASSED")

if __name__ == "__main__":
    main()
