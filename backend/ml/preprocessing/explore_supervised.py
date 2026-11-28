
import argparse

import json

import shutil

import tempfile


from pathlib import Path

from time import perf_counter


import pandas as pd


from ml.preprocessing.create_labels import (
    LABEL_DIR,
    LABEL_FILENAME,
)


from ml.preprocessing.export_features import (
    DESTINATION,
    storage_context,
    load_source,
    load_training_features,
)


from ml.preprocessing.feature_storage import (
    fingerprint,
)


from ml.preprocessing.partition_config import (
    TRAIN,
    expected_counts,
)


from ml.preprocessing.supervised_config import (
    BACKEND,

    SUPERVISED_VERSION,
    FEATURE_VERSION,
    LABEL_VERSION,
    PARTITION_VERSION,
    AUDIT_VERSION,

    MODEL_FEATURE_COLUMNS,

    TRAIN_DESTINATION,
    TRAIN_FILENAME,
    AUDIT_REPORT_PATH,

    EXPECTED_TRAIN_CLASS_COUNTS,
)


from ml.preprocessing.supervised_dataset import (
    build_supervised,
    extract_xy,
    write_supervised,
    verify_supervised,
)


# ============================================================
# Source Artifact Paths
# ============================================================


def artifact_paths():

    return {

        "training_features": (

            Path(DESTINATION)

            / "train_features.parquet"

        ),

        "feature_manifest": (

            Path(DESTINATION)

            / "feature_manifest.json"

        ),

        "training_labels": (

            Path(LABEL_DIR)

            / LABEL_FILENAME

        ),

        "label_manifest": (

            Path(LABEL_DIR)

            / "label_manifest.json"

        ),

    }


# ============================================================
# Implementation Fingerprints
# ============================================================


IMPLEMENTATION_FILES = (

    "app/features/indicators.py",

    "app/features/feature_pipeline.py",

    "ml/preprocessing/label_config.py",

    "ml/preprocessing/create_labels.py",

    "ml/preprocessing/feature_storage.py",

    "ml/preprocessing/export_features.py",

    "ml/preprocessing/partition_config.py",

    "ml/preprocessing/dataset_split.py",

    "ml/preprocessing/leakage_audit.py",

    "ml/preprocessing/explore_leakage.py",

    "ml/preprocessing/supervised_config.py",

    "ml/preprocessing/supervised_dataset.py",

    "ml/preprocessing/explore_supervised.py",

)


# ============================================================
# Capture Current Input Provenance
# ============================================================


def input_snapshot():

    return {

        "artifacts": {

            name: fingerprint(path)

            for name, path in artifact_paths().items()

        },

        "leakage_audit_report": (

            fingerprint(AUDIT_REPORT_PATH)

        ),

        "implementation": {

            name: fingerprint(BACKEND / name)

            for name in IMPLEMENTATION_FILES

        },

    }


# ============================================================
# Leakage Audit Authorization
# ============================================================


def validate_audit_report(report, artifacts):

    expected_versions = {

        "audit_version": AUDIT_VERSION,

        "feature_version": FEATURE_VERSION,

        "label_version": LABEL_VERSION,

        "partition_version": PARTITION_VERSION,

        "status": "PASSED",

    }


    for name, value in expected_versions.items():

        if report.get(name) != value:

            raise ValueError(
                f"Invalid leakage audit field: {name}"
            )


    # --------------------------------------------------------
    # Verify training-only audit scope
    # --------------------------------------------------------

    expected_scope = {

        "actual_training_data_only": True,

        "actual_validation_prices_loaded": False,

        "actual_test_prices_loaded": False,

        "supervised_dataset_exported": False,

        "model_trained": False,

    }


    if report.get("scope") != expected_scope:

        raise ValueError(
            "Unexpected leakage audit scope."
        )


    # --------------------------------------------------------
    # Require current artifact fingerprint correspondence
    # --------------------------------------------------------

    initial = report.get(
        "artifact_loading", {}
    ).get(
        "initial_fingerprints"
    )


    final = report.get(
        "final_integrity", {}
    )


    if initial != artifacts:

        raise ValueError(
            "Current artifacts do not match initial audit fingerprints."
        )


    if final.get("final_fingerprints") != artifacts:

        raise ValueError(
            "Current artifacts do not match final audit fingerprints."
        )


    if final.get("artifacts_unchanged") is not True:

        raise ValueError(
            "Audit artifact integrity was not verified."
        )


    if final.get(
        "source_and_implementation_unchanged"
    ) is not True:

        raise ValueError(
            "Audit source integrity was not verified."
        )


    # --------------------------------------------------------
    # Verify independent label audit results
    # --------------------------------------------------------

    label_audit = report.get(
        "label_audit", {}
    )


    expected = expected_counts(TRAIN)


    if (

        label_audit.get("verified_labels")
        != expected["labels"]

        or label_audit.get("target_boundary_violations") != 0

        or label_audit.get("maximum_return_error") != 0.0

    ):

        raise ValueError(
            "Training label audit requirements not satisfied."
        )


    # --------------------------------------------------------
    # Verify the aligned training results
    # --------------------------------------------------------

    alignment = report.get(
        "alignment", {}
    )


    if alignment.get("aligned_rows") != expected["supervised"]:

        raise ValueError(
            "Audit supervised row count mismatch."
        )


    if alignment.get("model_input_shape") != [

        expected["supervised"],

        len(MODEL_FEATURE_COLUMNS),

    ]:

        raise ValueError(
            "Audit model input shape mismatch."
        )


    if alignment.get("class_counts") != EXPECTED_TRAIN_CLASS_COUNTS:

        raise ValueError(
            "Audit training class distribution mismatch."
        )


    # --------------------------------------------------------
    # Verify the approved historical context policy
    # --------------------------------------------------------

    policies = report.get(
        "policies", {}
    )


    for policy in (

        "continuous_historical_context",

        "single_global_warmup",

        "fit_preprocessing_on_training_only",

        "feature_selection_on_development_data_only",

        "final_test_reserved_for_evaluation",

    ):

        if policies.get(policy) is not True:

            raise ValueError(
                f"Missing audit policy: {policy}"
            )


# ============================================================
# Load Existing Leakage Audit
# ============================================================


def authorize_inputs(inputs):

    with AUDIT_REPORT_PATH.open(
        encoding="utf-8"
    ) as handle:

        report = json.load(handle)


    validate_audit_report(

        report,

        inputs["artifacts"],

    )


# ============================================================
# Reconstruct Training Dataset
# ============================================================


def reconstruct_training(
    source_paths,
    features,
):

    candles = load_source(
        source_paths
    )


    labels = pd.read_parquet(

        artifact_paths()["training_labels"],

        engine="pyarrow",

    )


    return build_supervised(

        candles,

        features,

        labels,

        TRAIN,

    )


# ============================================================
# Verify Inputs Remained Unchanged
# ============================================================


def verify_inputs_unchanged(
    before,
    source_before,
    provenance,
):

    if before != input_snapshot():

        raise ValueError(
            "Supervised inputs changed during execution."
        )


    if source_before != provenance():

        raise ValueError(
            "Source provenance changed during execution."
        )


# ============================================================
# Supervised Training Dataset Export
# ============================================================


def execute(
    *,
    verify_only=False,
    recompute=False,
):

    if recompute and not verify_only:

        raise ValueError(
            "Recompute requires verify-only mode."
        )


    destination = TRAIN_DESTINATION


    if verify_only and not destination.is_dir():

        raise FileNotFoundError(
            "Supervised training dataset does not exist."
        )


    # --------------------------------------------------------
    # Record current provenance
    # --------------------------------------------------------

    before = input_snapshot()


    authorize_inputs(before)


    (

        _,

        _,

        source_paths,

        provenance,

        _,

        _,

    ) = storage_context()


    source_before = provenance()


    # The existing feature loader performs the previously
    # approved artifact and source verification.

    features = load_training_features()


    # --------------------------------------------------------
    # Existing artifact: verify and reuse without rewriting
    # --------------------------------------------------------

    if destination.exists():

        expected_frame = None


        if recompute:

            expected_frame = reconstruct_training(

                source_paths,

                features,

            )


        frame, manifest = verify_supervised(

            TRAIN,

            destination,

            TRAIN_FILENAME,

            before,

            expected_frame=expected_frame,

        )


        verify_inputs_unchanged(

            before,

            source_before,

            provenance,

        )


        status = (

            "VERIFIED"

            if verify_only

            else "REUSED"

        )


        return frame, manifest, status


    # --------------------------------------------------------
    # New artifact: construct from verified inputs
    # --------------------------------------------------------

    frame = reconstruct_training(

        source_paths,

        features,

    )


    destination.parent.mkdir(

        parents=True,

        exist_ok=True,

    )


    # Create staging on the same filesystem as the final
    # destination, allowing directory-level publication.

    staging = Path(

        tempfile.mkdtemp(

            prefix=".train-staging-",

            dir=destination.parent,

        )

    )


    try:

        write_supervised(

            frame,

            TRAIN,

            staging,

            TRAIN_FILENAME,

            before,

        )


        # Read back the entire staged artifact and
        # compare every value before publication.

        restored, manifest = verify_supervised(

            TRAIN,

            staging,

            TRAIN_FILENAME,

            before,

            expected_frame=frame,

        )


        verify_inputs_unchanged(

            before,

            source_before,

            provenance,

        )


        if destination.exists():

            raise FileExistsError(
                "Destination appeared during export."
            )


        staging.rename(destination)


    finally:

        if staging.exists():

            shutil.rmtree(staging)


    return restored, manifest, "CREATED"


# ============================================================
# Reusable Training Dataset Loader
# ============================================================


def load_supervised_training():

    frame, _, _ = execute(

        verify_only=True,

    )


    return frame


# ============================================================
# Reusable Training X/y Loader
# ============================================================


def load_training_xy():

    frame = load_supervised_training()


    return extract_xy(

        frame,

        TRAIN,

    )


# ============================================================
# Display Execution Results
# ============================================================


def print_summary(
    frame,
    manifest,
    status,
    elapsed,
    *,
    recompute,
):

    X, y = extract_xy(

        frame,

        TRAIN,

    )


    print(
        f"\nArtifact status: {status}"
    )


    print(
        "Leakage audit authorization: PASSED"
    )


    print(
        "Source and artifact integrity: PASSED"
    )


    print(
        f"\nSupervised shape: {frame.shape}"
    )


    print(
        f"Model input shape: {X.shape}"
    )


    print(
        f"Target shape: {y.shape}"
    )


    print(
        f"Target dtype: {y.dtype}"
    )


    print(
        f"Excluded final features: "
        f"{manifest['feature_rows_excluded']:,}"
    )


    print(
        f"Excluded warm-up labels: "
        f"{manifest['label_rows_excluded']:,}"
    )


    print(
        f"\nFirst aligned candle: "
        f"{manifest['first_open_time']}"
    )


    print(
        f"Last aligned candle: "
        f"{manifest['last_open_time']}"
    )


    print(
        f"Last target completion: "
        f"{manifest['last_target_time']}"
    )


    print(
        "\nSupervised class distribution:"
    )


    for name, count in manifest["class_counts"].items():

        print(

            f"{name:8s}: "

            f"{count:>8,} "

            f"({count / len(frame):.4%})"

        )


    print(

        "\nMajority-class baseline: "

        f"{manifest['majority_class_baseline']:.4%}"

    )


    print(
        "\nSupervised schema: PASSED"
    )


    print(
        "Timestamp and target boundary verification: PASSED"
    )


    print(
        "Missing and non-finite value verification: PASSED"
    )


    print(
        "Physical Parquet schema and compression: PASSED"
    )


    print(
        "Artifact checksum and manifest: PASSED"
    )


    print(
        "Model input allowlist: PASSED"
    )


    if status == "CREATED":

        print(
            "Initial exact Parquet round trip: PASSED"
        )


    elif recompute:

        print(
            "Independent supervised reconstruction: PASSED"
        )


    else:

        print(
            "Existing artifact verified without rewriting."
        )


    size = manifest["artifact"]["bytes"]


    memory = int(
        frame.memory_usage(deep=True).sum()
    )


    print(
        f"\nParquet compression: {manifest['compression']}"
    )


    print(
        f"Parquet size: {size / 1024**2:.2f} MiB "
        f"({size:,} bytes)"
    )


    print(
        f"DataFrame logical memory: "
        f"{memory / 1024**2:.2f} MiB"
    )


    print(
        f"SHA-256: {manifest['artifact']['sha256']}"
    )


    print(
        f"\nArtifact directory:\n{TRAIN_DESTINATION}"
    )


    print(
        f"\nElapsed storage execution: {elapsed:.2f} seconds"
    )


    print(
        "\nSUPERVISED TRAINING DATASET VERIFICATION COMPLETE"
    )


    print(
        "Actual market data came from training only."
    )


    print(
        "Validation and test prices were not loaded."
    )


    print(
        "Original source artifacts remain unchanged."
    )


    print(
        "No model was trained."
    )


# ============================================================
# Main Execution
# ============================================================


def main():

    parser = argparse.ArgumentParser(

        description="TradeSense AI supervised training dataset"

    )


    parser.add_argument(

        "--verify-only",

        action="store_true",

    )


    parser.add_argument(

        "--recompute",

        action="store_true",

    )


    args = parser.parse_args()


    if args.recompute and not args.verify_only:

        parser.error(
            "--recompute requires --verify-only"
        )


    started = perf_counter()


    print("=" * 65)

    print("TradeSense AI - Supervised Training Dataset")

    print("=" * 65)


    print(
        f"Dataset version: {SUPERVISED_VERSION}"
    )


    print(
        f"Feature version: {FEATURE_VERSION}"
    )


    print(
        f"Label version: {LABEL_VERSION}"
    )


    print(
        f"Partition version: {PARTITION_VERSION}"
    )


    print(
        f"Leakage audit version: {AUDIT_VERSION}"
    )


    print(
        f"Approved ML features: {len(MODEL_FEATURE_COLUMNS)}"
    )


    frame, manifest, status = execute(

        verify_only=args.verify_only,

        recompute=args.recompute,

    )


    elapsed = perf_counter() - started


    print_summary(

        frame,

        manifest,

        status,

        elapsed,

        recompute=args.recompute,

    )


if __name__ == "__main__":

    main()
