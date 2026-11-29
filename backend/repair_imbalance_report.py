"""One-time provenance migration for the Phase 3.5A display-only fix.

No fitting, no model replacement, and no change to the numerical results.
Use --check-only for an offline preflight. Default mode verifies the revised
report against live predictions in a staging directory before publishing.
"""

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
OLD_ID = "856577d4a58681df342b5ec47949fccf39ef1f97e3a98ce90a8fdc3b219fd182"
NEW_ID = "2cb090788d35d993c8553c3b2843813e29546731fe05bc2311786634ceb6595f"
RUNNER = "ml/modeling/explore_imbalance.py"
NEW_RUNNER = {
    "bytes": 5869,
    "sha256": "877b3caca72b8c898f897ff6ede28bf6ad9fa55beb4285a3d314686ac8d965eb",
}
MODELS = ("unweighted", "balanced")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(path):
    content = path.read_bytes()
    return {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def identity(report):
    payload = {k: v for k, v in report.items() if k != "comparison_id"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def read_report(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate report key: {key}")
            result[key] = value
        return result

    report = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    require(isinstance(report, dict), "Expected a JSON object.")
    require(identity(report) == report.get("comparison_id"), "Report identity mismatch.")
    return report


def prepare(root):
    parent = root / "reports/modeling-v1"
    directory = parent / "imbalance-v1"
    archive = parent / ".imbalance-repair"
    current = directory / "imbalance_report.json"
    backup = archive / f"imbalance_report.{OLD_ID}.json"
    require(directory.is_dir(), "Existing weighting experiment required.")
    require({p.name for p in directory.iterdir()} ==
            {"imbalance_report.json", "unweighted.ubj", "balanced.ubj"},
            "Unexpected or incomplete experiment directory.")
    current_report = read_report(current)
    current_id = current_report["comparison_id"]
    require(current_id in (OLD_ID, NEW_ID), "This repair is only for the uploaded experiment.")
    original_path = current if current_id == OLD_ID else backup
    original = read_report(original_path)
    require(original["comparison_id"] == OLD_ID, "Original report identity mismatch.")
    if backup.exists():
        require(backup.read_bytes() == original_path.read_bytes(), "Original backup differs.")
    context = original["source_context"]
    implementations = context["implementation_fingerprints"]
    require(set(implementations) == {RUNNER, "ml/modeling/imbalance_config.py",
                                    "ml/modeling/imbalance_experiment.py"},
            "Unexpected implementation inventory.")
    require(fingerprint(archive / "explore_imbalance.original.py.txt") == implementations[RUNNER],
            "Archived original runner differs.")
    require(fingerprint(root / RUNNER) == NEW_RUNNER, "Corrected runner differs. Re-extract exact ZIP bytes.")
    for name, expected in implementations.items():
        if name != RUNNER:
            require(fingerprint(root / name) == expected, f"Source changed: {name}")
    require(fingerprint(parent / "xgboost-analysis-v1/model_analysis.json") ==
            context["analysis_report_fingerprint"], "Parent analysis changed.")
    require(fingerprint(parent / "xgboost-initial-v1/model.ubj") ==
            context["original_model_fingerprint"], "Original XGBoost model changed.")
    for name in MODELS:
        require(fingerprint(directory / f"{name}.ubj") ==
                original["candidates"][name]["model_fingerprint"], f"Model changed: {name}")
    revised = copy.deepcopy(original)
    revised["source_context"]["implementation_fingerprints"][RUNNER] = NEW_RUNNER.copy()
    revised["comparison_id"] = identity(revised)
    require(revised["comparison_id"] == NEW_ID, "Unexpected revised comparison ID.")
    if current_id == NEW_ID:
        require(current_report == revised, "Revised report differs.")
    return directory, current, backup, original, revised, current_id


def guard_path(value):
    try:
        path = os.fsdecode(os.fspath(value)).replace("\\", "/").lower()
    except TypeError:
        return
    parts = path.split("/")
    forbidden = {"candles_2026-07.parquet", "candles_2026-08.parquet",
                 "candles_2026-09.parquet", "candles_2026-10.parquet",
                 "test_supervised.parquet"}
    if (parts[-1] in forbidden or
            ("test" in parts and parts[-1] == "supervised_manifest.json") or
            ("supervised-v1" in parts and "test" in parts)):
        raise AssertionError(f"Forbidden test-file access: {path}")


def audit_hook(event, arguments):
    if event == "open" and arguments:
        guard_path(arguments[0])


def guarded(function):
    def wrapped(*args, **kwargs):
        if args:
            guard_path(args[0])
        for key in ("path", "source", "where"):
            if key in kwargs:
                guard_path(kwargs[key])
        return function(*args, **kwargs)
    return wrapped


def live_verify(directory, revised):
    import pandas as pd
    import pyarrow.parquet as pq
    from xgboost import XGBClassifier
    from ml.modeling import imbalance_experiment as exp

    sys.addaudithook(audit_hook)
    with ExitStack() as stack:
        for module, name in ((pd, "read_parquet"), (pq, "ParquetFile"), (pq, "read_table")):
            stack.enter_context(patch.object(module, name, guarded(getattr(module, name))))
        stack.enter_context(patch.object(XGBClassifier, "fit", side_effect=AssertionError("Refitting forbidden.")))
        # Only the artifact directory is redirected; the original verifier and
        # all its dataset, provenance, checksum and prediction checks remain active.
        stack.enter_context(patch.object(exp, "RUN_DIRECTORY", directory))
        report, status = exp.run_weighting(verify_only=True)
    require(status == "VERIFIED" and report == revised, "Live verification did not match revised report.")


def repair(root=ROOT, *, check_only=False):
    directory, current, backup, original, revised, current_id = prepare(root)
    print("Original comparison ID:", OLD_ID)
    print("Revised comparison ID: ", NEW_ID)
    print("Offline artifact and source checks: PASSED", flush=True)
    if check_only:
        print("Preflight only; no report changed and no predictions recomputed.")
        return
    if current_id == NEW_ID:
        live_verify(directory, revised)
        print("Already migrated. Live verification: PASSED")
        print("No-refit and targeted sealed-test access guards: PASSED")
        return
    old_bytes = current.read_bytes()
    with tempfile.TemporaryDirectory(prefix=".imbalance-repair-stage-", dir=directory.parent) as name:
        stage = Path(name)
        for candidate in MODELS:
            shutil.copyfile(directory / f"{candidate}.ubj", stage / f"{candidate}.ubj")
        staged_report = stage / current.name
        staged_report.write_text(json.dumps(revised, sort_keys=True, indent=4,
                                            ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
        print("Verifying the staged report and saved model predictions without fitting...", flush=True)
        live_verify(stage, revised)
        # Recheck original artifact and source bytes immediately before publication.
        require(prepare(root)[-1] == OLD_ID and current.read_bytes() == old_bytes,
                "Original experiment changed during repair.")
        backup.parent.mkdir(parents=True, exist_ok=True)
        if backup.exists():
            require(backup.read_bytes() == old_bytes, "Original backup differs.")
        else:
            with backup.open("xb") as stream:
                stream.write(old_bytes)
                stream.flush()
                os.fsync(stream.fileno())
        # Same-volume atomic report replacement; neither .ubj file is touched.
        os.replace(staged_report, current)
    require(prepare(root)[-1] == NEW_ID, "Published report verification failed.")
    print("Original report archived:", backup)
    print("Live prediction verification: PASSED")
    print("No-refit and targeted sealed-test access guards: PASSED")
    print("Both original model checksums: UNCHANGED")
    print("PHASE 3.5A REPORT REPAIR: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    repair(check_only=args.check_only)
