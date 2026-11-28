import argparse

import json

import shutil

import sys

import tempfile


from pathlib import Path

from time import perf_counter


import pandas as pd


from app.features.feature_pipeline import (
    REQUIRED_CANDLE_COLUMNS,
)


from ml.preprocessing.partition_config import (
    DATA_START,
    CANDLE_INTERVAL,

    VALIDATION,
    TEST,

    expected_counts,
)


from ml.preprocessing.dataset_split import (
    validate_timeline,
)


from ml.preprocessing.feature_storage import (
    fingerprint,
)


from ml.preprocessing.export_features import (
    load_training_features,
)


from ml.preprocessing.explore_supervised import (
    input_snapshot as training_input_snapshot,
    load_supervised_training,
)


from ml.preprocessing.supervised_config import (
    BACKEND,
    SUPERVISED_ROOT,
    SUPERVISED_VERSION,

    TRAIN_DESTINATION,
    TRAIN_FILENAME,
    MANIFEST_FILENAME,
)


from ml.preprocessing.supervised_dataset import (
    write_supervised,
    verify_supervised,
    extract_xy,
)


from ml.preprocessing.heldout_dataset import (
    HELDOUT_VERSION,

    require_heldout_partition,
    require_seal_access,

    validate_context,
    build_heldout,
)


# ============================================================
# Historical Source Configuration
# ============================================================


CANDLE_ROOT = (

    BACKEND

    / "data"

    / "processed"

    / "BTCUSDT"

    / "1m"

    / "BTCUSDT-1m-2024-11_to_2026-10-v1"

    / "candles-v1"

)


PROCESSED_MANIFEST_FILENAME = (
    "processed_manifest.json"
)


# ============================================================
# Additional Implementation Fingerprints
# ============================================================


HELDOUT_IMPLEMENTATION_FILES = (

    "ml/preprocessing/heldout_dataset.py",

    "ml/preprocessing/explore_heldout.py",

)


# ============================================================
# Required Monthly Source Files
# ============================================================


def required_months(partition):

    require_heldout_partition(partition)


    months = pd.date_range(

        DATA_START,

        partition.end,

        freq="MS",

        inclusive="left",

    )


    return tuple(

        month.strftime("%Y-%m")

        for month in months

    )


# ============================================================
# Dataset Destination
# ============================================================


def destination_for(partition):

    require_heldout_partition(partition)


    return (

        SUPERVISED_ROOT

        / partition.name

    )


def filename_for(partition):

    require_heldout_partition(partition)


    return (

        f"{partition.name}_supervised.parquet"

    )


# ============================================================
# Verify Selected Monthly Source Fingerprints
# ============================================================


def verified_month_paths(root, partition):

    require_heldout_partition(partition)


    root = Path(root)


    manifest_path = (

        root

        / PROCESSED_MANIFEST_FILENAME

    )


    manifest_before = fingerprint(

        manifest_path

    )


    with manifest_path.open(

        encoding="utf-8"

    ) as handle:

        manifest = json.load(handle)


    records = manifest.get("files")


    if not isinstance(records, list):

        raise ValueError(
            "Unexpected processed manifest format."
        )


    by_filename = {}


    for record in records:

        name = record["filename"]


        if name in by_filename:

            raise ValueError(
                "Duplicate processed manifest filename."
            )


        by_filename[name] = record


    paths = []

    verified = {}


    # --------------------------------------------------------
    # Only inspect the selected partition's required months
    # --------------------------------------------------------

    for month in required_months(partition):

        filename = (

            f"candles_{month}.parquet"

        )


        if filename not in by_filename:

            raise ValueError(
                f"Missing source manifest entry: {filename}"
            )


        record = by_filename[filename]


        if record["period"] != month:

            raise ValueError(
                f"Incorrect source period: {filename}"
            )


        path = root / filename


        actual = fingerprint(path)


        expected = {

            "bytes": record["size_bytes"],

            "sha256": record["sha256"],

        }


        if actual != expected:

            raise ValueError(
                f"Source fingerprint mismatch: {filename}"
            )


        start = pd.Timestamp(

            f"{month}-01",

            tz="UTC",

        )


        end = (

            start

            + pd.offsets.MonthBegin(1)

        )


        expected_rows = int(

            (end - start)

            // CANDLE_INTERVAL

        )


        if record["candle_count"] != expected_rows:

            raise ValueError(
                f"Source manifest count mismatch: {filename}"
            )


        paths.append(path)


        verified[filename] = actual


    if fingerprint(manifest_path) != manifest_before:

        raise ValueError(
            "Processed manifest changed during verification."
        )


    provenance = {

        "processed_manifest": manifest_before,

        "source_files": verified,

    }


    return tuple(paths), provenance


# ============================================================
# Read Selected Historical Context
# ============================================================


def read_context(paths, partition):

    require_heldout_partition(partition)


    expected_names = tuple(

        f"candles_{month}.parquet"

        for month in required_months(partition)

    )


    paths = tuple(

        Path(path)

        for path in paths

    )


    actual_names = tuple(

        path.name

        for path in paths

    )


    if actual_names != expected_names:

        raise ValueError(
            "Unexpected historical source file selection."
        )


    frames = []


    for path, month in zip(

        paths,

        required_months(partition),

    ):

        frame = pd.read_parquet(

            path,

            columns=list(REQUIRED_CANDLE_COLUMNS),

            engine="pyarrow",

        )


        frame = frame.loc[

            :,

            list(REQUIRED_CANDLE_COLUMNS),

        ]


        times = validate_timeline(frame)


        start = pd.Timestamp(

            f"{month}-01",

            tz="UTC",

        )


        end = (

            start

            + pd.offsets.MonthBegin(1)

        )


        expected_rows = int(

            (end - start)

            // CANDLE_INTERVAL

        )


        if (

            len(frame) != expected_rows

            or times.iloc[0] != start

            or times.iloc[-1] != (
                end - CANDLE_INTERVAL
            )

        ):

            raise ValueError(
                f"Incorrect monthly candle coverage: {path.name}"
            )


        frames.append(frame)


        # Structural information only.
        # Never print prices or statistical distributions.

        print(

            f"Loaded: {path.name} "

            f"({len(frame):,} candles)"

        )


    candles = pd.concat(

        frames,

        ignore_index=True,

    )


    validate_context(

        candles,

        partition,

    )


    return candles


# ============================================================
# Current Input Provenance
# ============================================================


def capture_inputs(partition):

    require_heldout_partition(partition)


    paths, candle_provenance = verified_month_paths(

        CANDLE_ROOT,

        partition,

    )


    inputs = {

        "heldout_version": HELDOUT_VERSION,

        "training_inputs": training_input_snapshot(),

        "training_supervised": {

            "artifact": fingerprint(

                TRAIN_DESTINATION / TRAIN_FILENAME

            ),

            "manifest": fingerprint(

                TRAIN_DESTINATION / MANIFEST_FILENAME

            ),

        },

        "candle_provenance": candle_provenance,

        "heldout_implementation": {

            name: fingerprint(BACKEND / name)

            for name in HELDOUT_IMPLEMENTATION_FILES

        },

        "policies": {

            "continuous_history": True,

            "partition_local_labels": True,

            "additional_warmup": False,

            "test_statistics_reported": False,

            "test_reserved_for_final_evaluation": True,

        },

    }


    # The test artifact also depends on the verified,
    # already constructed validation artifact.

    if partition == TEST:

        directory = destination_for(VALIDATION)


        inputs["validation_supervised"] = {

            "artifact": fingerprint(

                directory

                / filename_for(VALIDATION)

            ),

            "manifest": fingerprint(

                directory

                / MANIFEST_FILENAME

            ),

        }


    return paths, inputs


# ============================================================
# Verify All Input Fingerprints Remain Unchanged
# ============================================================


def require_unchanged_inputs(
    partition,
    before,
):

    _, after = capture_inputs(partition)


    if before != after:

        raise ValueError(
            "Held-out inputs changed during execution."
        )


# ============================================================
# Reject Held-Out Distribution Fields
# ============================================================


def require_private_manifest(manifest):

    forbidden = {

        "class_counts",

        "class_distribution",

        "majority_class_baseline",

        "feature_statistics",

        "correlation_matrix",

    }


    def inspect(value):

        if isinstance(value, dict):

            if forbidden.intersection(value):

                raise ValueError(
                    "Held-out manifest contains "
                    "prohibited statistical fields."
                )


            for item in value.values():

                inspect(item)


        elif isinstance(value, list):

            for item in value:

                inspect(item)


    inspect(manifest)


# ============================================================
# Internal Construction and Verification
# ============================================================


def _execute(
    partition,
    *,
    verify_only=False,
    recompute=False,
    seal_test=False,
):

    # Authorization must happen before any file access.

    require_seal_access(

        partition,

        seal_test=seal_test,

    )


    if recompute and not verify_only:

        raise ValueError(
            "Recompute requires verify-only mode."
        )


    destination = destination_for(partition)

    filename = filename_for(partition)


    if verify_only and not destination.is_dir():

        raise FileNotFoundError(
            "Requested held-out dataset does not exist."
        )


    # --------------------------------------------------------
    # Capture current input fingerprints
    # --------------------------------------------------------

    paths, before = capture_inputs(partition)


    # --------------------------------------------------------
    # Verify permanent training dataset
    # --------------------------------------------------------

    training = load_supervised_training()


    del training


    # --------------------------------------------------------
    # Require verified validation before processing test
    # --------------------------------------------------------

    if partition == TEST:

        previous, _, _, _ = _execute(

            VALIDATION,

            verify_only=True,

        )


        del previous


    evidence = None


    # --------------------------------------------------------
    # Existing dataset: verification and safe reuse
    # --------------------------------------------------------

    if destination.exists():

        expected_frame = None


        if recompute:

            training_features = load_training_features()


            context = read_context(

                paths,

                partition,

            )


            expected_frame, evidence = build_heldout(

                context,

                partition,

                training_features,

                seal_test=seal_test,

            )


            del context

            del training_features


        frame, manifest = verify_supervised(

            partition,

            destination,

            filename,

            before,

            expected_frame=expected_frame,

        )


        require_private_manifest(manifest)


        require_unchanged_inputs(

            partition,

            before,

        )


        status = (

            "VERIFIED"

            if verify_only

            else "REUSED"

        )


        return frame, manifest, status, evidence


    # --------------------------------------------------------
    # New dataset: continuous historical calculation
    # --------------------------------------------------------

    training_features = load_training_features()


    context = read_context(

        paths,

        partition,

    )


    frame, evidence = build_heldout(

        context,

        partition,

        training_features,

        seal_test=seal_test,

    )


    del context

    del training_features


    # --------------------------------------------------------
    # Prepare temporary staging directory
    # --------------------------------------------------------

    destination.parent.mkdir(

        parents=True,

        exist_ok=True,

    )


    staging = Path(

        tempfile.mkdtemp(

            prefix=f".{partition.name}-staging-",

            dir=destination.parent,

        )

    )


    try:

        # Write using the existing supervised-v1
        # schema and compression policy.

        write_supervised(

            frame,

            partition,

            staging,

            filename,

            before,

        )


        # Verify every stored value before publication.

        restored, manifest = verify_supervised(

            partition,

            staging,

            filename,

            before,

            expected_frame=frame,

        )


        require_private_manifest(manifest)


        require_unchanged_inputs(

            partition,

            before,

        )


        if destination.exists():

            raise FileExistsError(
                "Destination appeared during export."
            )


        staging.rename(destination)


    finally:

        if staging.exists():

            shutil.rmtree(staging)


    return restored, manifest, "CREATED", evidence


# ============================================================
# Public Validation Dataset Loader
# ============================================================


def load_supervised_validation():

    frame, _, _, _ = _execute(

        VALIDATION,

        verify_only=True,

    )


    return frame


# ============================================================
# Public Validation X/y Loader
# ============================================================


def load_validation_xy():

    frame = load_supervised_validation()


    return extract_xy(

        frame,

        VALIDATION,

    )


# ============================================================
# Public Development Dataset Loader
# ============================================================


def load_development_xy(partition):

    # Test is deliberately not available through
    # this model-development interface.

    if partition == TEST:

        raise PermissionError(
            "Test data is reserved for final evaluation."
        )


    if partition != VALIDATION:

        raise ValueError(
            "Expected validation partition. "
            "Use load_training_xy for training."
        )


    return load_validation_xy()


# ============================================================
# Structural Verification Summary
# ============================================================


def public_summary(
    manifest,
    status,
    evidence,
):

    require_private_manifest(manifest)


    return {

        "partition": manifest["partition"],

        "status": status,

        "rows": manifest["rows"],

        "columns": len(manifest["columns"]),

        "feature_count": manifest["feature_count"],

        "first_open_time": (
            manifest["first_open_time"]
        ),

        "last_open_time": (
            manifest["last_open_time"]
        ),

        "last_target_time": (
            manifest["last_target_time"]
        ),

        "compression": manifest["compression"],

        "artifact_bytes": (
            manifest["artifact"]["bytes"]
        ),

        "artifact_sha256": (
            manifest["artifact"]["sha256"]
        ),

        "evidence": evidence,

    }


# ============================================================
# Public Held-Out Construction Operation
# ============================================================


def run_heldout(
    partition,
    *,
    verify_only=False,
    recompute=False,
    seal_test=False,
):

    frame, manifest, status, evidence = _execute(

        partition,

        verify_only=verify_only,

        recompute=recompute,

        seal_test=seal_test,

    )


    del frame


    # Return only structural metadata.
    # Never return a test DataFrame through this API.

    return public_summary(

        manifest,

        status,

        evidence,

    )


# ============================================================
# Display Structural Results Only
# ============================================================


def print_summary(result, elapsed):

    print(

        f"\nPartition: {result['partition']}"

    )


    print(

        f"Artifact status: {result['status']}"

    )


    print(

        f"Supervised shape: "

        f"({result['rows']}, {result['columns']})"

    )


    print(

        f"Approved ML features: "

        f"{result['feature_count']}"

    )


    print(

        f"First aligned candle: "

        f"{result['first_open_time']}"

    )


    print(

        f"Last aligned candle: "

        f"{result['last_open_time']}"

    )


    print(

        f"Last target completion: "

        f"{result['last_target_time']}"

    )


    print(

        "\nMonthly source fingerprints: PASSED"

    )


    print(

        "Permanent training artifact integrity: PASSED"

    )


    print(

        "Supervised schema and data types: PASSED"

    )


    print(

        "Timestamp and target boundaries: PASSED"

    )


    print(

        "Physical Parquet schema and compression: PASSED"

    )


    print(

        "Artifact checksum and manifest: PASSED"

    )


    print(

        "Original input fingerprints unchanged: PASSED"

    )


    evidence = result["evidence"]


    if evidence is not None:

        print(

            f"\nContinuous historical context: "

            f"{evidence['historical_context_rows']:,}"

        )


        print(

            f"Partition candles: "

            f"{evidence['partition_candles']:,}"

        )


        print(

            f"Ready features: "

            f"{evidence['ready_features']:,}"

        )


        print(

            f"Eligible labels: "

            f"{evidence['eligible_labels']:,}"

        )


        print(

            f"Additional warm-up exclusions: "

            f"{evidence['additional_warmup_exclusions']}"

        )


        print(

            f"Label boundary exclusions: "

            f"{evidence['label_boundary_exclusions']}"

        )


        print(

            f"Target boundary violations: "

            f"{evidence['target_boundary_violations']}"

        )


        training = evidence[

            "training_feature_reproducibility"

        ]


        print(

            f"\nTraining feature values compared: "

            f"{training['values_compared']:,}"

        )


        print(

            f"Training maximum absolute error: "

            f"{training['maximum_absolute_error']:.12e}"

        )


        print(

            "Training feature reproducibility: PASSED"

        )


        validation = evidence.get(

            "validation_feature_reproducibility"

        )


        if validation is not None:

            print(

                f"\nValidation feature values compared: "

                f"{validation['values_compared']:,}"

            )


            print(

                f"Validation maximum absolute error: "

                f"{validation['maximum_absolute_error']:.12e}"

            )


            print(

                "Validation feature reproducibility: PASSED"

            )


        print(

            "\nIndependent label audit: PASSED"

        )


        print(

            "Continuous historical calculation: PASSED"

        )


        if result["status"] == "CREATED":

            print(

                "Initial exact Parquet round trip: PASSED"

            )


        else:

            print(

                "Independent held-out reconstruction: PASSED"

            )


    else:

        print(

            "\nExisting artifact verified without rewriting."

        )


    size = result["artifact_bytes"]


    print(

        f"\nParquet compression: "

        f"{result['compression']}"

    )


    print(

        f"Parquet size: "

        f"{size / 1024**2:.2f} MiB "

        f"({size:,} bytes)"

    )


    print(

        f"SHA-256: {result['artifact_sha256']}"

    )


    print(

        f"\nElapsed execution: {elapsed:.2f} seconds"

    )


    if result["partition"] == TEST.name:

        print(

            "\nTest dataset remains logically sealed."

        )


    else:

        print(

            "\nActual test candle files were not loaded."

        )


    print(

        "Held-out class distributions were not reported."

    )


    print(

        "No model was trained or evaluated."

    )


    print(

        "\nHELD-OUT DATASET VERIFICATION COMPLETE"

    )


# ============================================================
# Command-Line Execution
# ============================================================


def main():

    parser = argparse.ArgumentParser(

        description=(

            "TradeSense AI held-out dataset construction"

        )

    )


    parser.add_argument(

        "--partition",

        required=True,

        choices=[

            "validation",

            "test",

        ],

    )


    parser.add_argument(

        "--verify-only",

        action="store_true",

    )


    parser.add_argument(

        "--recompute",

        action="store_true",

    )


    parser.add_argument(

        "--seal-test",

        action="store_true",

    )


    args = parser.parse_args()


    partition = (

        VALIDATION

        if args.partition == "validation"

        else TEST

    )


    if args.recompute and not args.verify_only:

        parser.error(

            "--recompute requires --verify-only"

        )


    if partition == TEST and not args.seal_test:

        parser.error(

            "Test processing requires --seal-test"

        )


    if partition == VALIDATION and args.seal_test:

        parser.error(

            "--seal-test is only for the test partition"

        )


    started = perf_counter()


    print("=" * 65)

    print("TradeSense AI - Held-Out Dataset Construction")

    print("=" * 65)


    print(

        f"Dataset version: {SUPERVISED_VERSION}"

    )


    print(

        f"Held-out version: {HELDOUT_VERSION}"

    )


    try:

        result = run_heldout(

            partition,

            verify_only=args.verify_only,

            recompute=args.recompute,

            seal_test=args.seal_test,

        )


    except Exception as exc:

        if partition != TEST:

            raise


        # Suppress test-data values that might otherwise
        # appear inside numerical comparison exceptions.

        print(

            f"\nSealed test operation failed: "

            f"{type(exc).__name__}. "

            "Detailed data values were suppressed.",

            file=sys.stderr,

        )


        return 1


    elapsed = perf_counter() - started


    print_summary(

        result,

        elapsed,

    )


    return 0


if __name__ == "__main__":

    raise SystemExit(main())