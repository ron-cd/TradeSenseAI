import argparse

import sys

from time import perf_counter


from ml.preprocessing.partition_config import (
    TRAIN,
    VALIDATION,
    TEST,
)


from ml.preprocessing.explore_supervised import (
    execute as verify_training,
)


from ml.preprocessing.explore_heldout import (
    run_heldout,
)


from ml.preprocessing.dataset_registry import (
    REGISTRY_VERSION,

    REGISTRY_PATH,
    READINESS_PATH,

    FINAL_PARTITIONS,

    EXPECTED_TOTAL_ROWS,
    EXPECTED_TOTAL_BYTES,

    build_registry,
    load_registry,

    verify_partition_files,
    verify_links,

    publish_or_verify_json,
)


from ml.preprocessing.dataset_loader import (
    load_development_data,
)


# ============================================================
# Structural Readiness Report
# ============================================================


def build_readiness_report(registry):

    return {

        "report_version": "dataset-readiness-v1",

        "status": "PASSED",

        "registry_version": REGISTRY_VERSION,

        "dataset_id": registry["dataset_id"],

        "supervised_version": (

            registry["schema"]["supervised_version"]

        ),

        "total_supervised_rows": EXPECTED_TOTAL_ROWS,

        "total_parquet_bytes": EXPECTED_TOTAL_BYTES,

        "feature_count": (

            registry["schema"]["feature_count"]

        ),

        "supervised_column_count": len(

            registry["schema"]["columns"]

        ),

        "partition_rows": {

            name: record["rows"]

            for name, record in registry["partitions"].items()

        },

        "checks": {

            "approved_artifact_fingerprints": True,

            "approved_partition_manifest_fingerprints": True,

            "ordered_schema_consistency": True,

            "data_type_consistency": True,

            "chronological_partition_isolation": True,

            "partition_local_target_boundaries": True,

            "training_provenance": True,

            "validation_provenance": True,

            "test_provenance": True,

            "validation_to_test_manifest_linkage": True,

            "shared_historical_source_fingerprints": True,

            "runtime_consistency": True,

            "original_artifacts_unchanged": True,

        },

        "scope": {

            "full_structural_and_provenance_verification": True,

            "independent_reconstruction": (

                "Available through explicit recompute mode"

            ),

            "model_trained": False,

            "model_evaluated": False,

            "heldout_statistics_reported": False,

            "test_predictions_generated": False,

        },

        "development_policy": {

            "allowed_partitions": [

                TRAIN.name,

                VALIDATION.name,

            ],

            "test_reserved_for_final_evaluation": True,

            "test_available_to_development_loader": False,

        },

        "limitations": [

            "Test sealing is application-level, not encryption.",

            "Artifact hashes detect changes but are not digital signatures.",

            "Dataset verification does not establish predictive usefulness.",

            "Model-level leakage protection remains required.",

            "Live inference equivalence has not yet been verified.",

        ],

    }


# ============================================================
# Verify Held-Out Structural Result
# ============================================================


def require_matching_summary(result, record):

    expected = {

        "partition": record["partition"],

        "rows": record["rows"],

        "columns": 32,

        "feature_count": 28,

        "first_open_time": record["first_open_time"],

        "last_open_time": record["last_open_time"],

        "last_target_time": record["last_target_time"],

        "artifact_bytes": record["artifact"]["bytes"],

        "artifact_sha256": record["artifact"]["sha256"],

    }


    for key, value in expected.items():

        if result.get(key) != value:

            raise ValueError(
                f"Held-out verification result mismatch: {key}"
            )


    if result.get("status") != "VERIFIED":

        raise ValueError(
            "Expected held-out verification-only status."
        )


# ============================================================
# Complete Dataset Verification
# ============================================================


def run_final_verification(

    *,

    seal_test=False,

    verify_only=False,

    recompute=False,

):

    # Authorization is required before any dataset access.

    if not seal_test:

        raise PermissionError(
            "Complete verification requires sealed-test authorization."
        )


    if recompute and not verify_only:

        raise ValueError(
            "Recompute requires verify-only mode."
        )


    # --------------------------------------------------------
    # Establish the expected global registry
    # --------------------------------------------------------

    registry = build_registry()


    report = build_readiness_report(registry)


    # If final metadata already exists, require it to match.
    # Verification-only mode must never create missing files.

    for path, expected in (

        (REGISTRY_PATH, registry),

        (READINESS_PATH, report),

    ):

        if verify_only or path.exists():

            publish_or_verify_json(

                path,

                expected,

                verify_only=True,

            )


    # --------------------------------------------------------
    # Verify all six approved artifact identities
    # --------------------------------------------------------

    before = {

        partition.name: verify_partition_files(partition)

        for partition in FINAL_PARTITIONS

    }


    verify_links(

        before[TRAIN.name],

        before[VALIDATION.name],

        before[TEST.name],

    )


    # --------------------------------------------------------
    # Verify training through its original approved loader
    # --------------------------------------------------------

    print("\n[1/3] Verifying training dataset...")


    training, training_manifest, training_status = (

        verify_training(

            verify_only=True,

            recompute=recompute,

        )

    )


    if training_status != "VERIFIED":

        raise ValueError(
            "Unexpected training verification status."
        )


    if training_manifest != before[TRAIN.name]:

        raise ValueError(
            "Training manifest changed during verification."
        )


    if len(training) != registry["partitions"][TRAIN.name]["rows"]:

        raise ValueError(
            "Training dataset row count mismatch."
        )


    del training


    print("Training dataset: PASSED")


    # --------------------------------------------------------
    # Verify validation without opening test files
    # --------------------------------------------------------

    print("\n[2/3] Verifying validation dataset...")


    validation = run_heldout(

        VALIDATION,

        verify_only=True,

        recompute=recompute,

    )


    require_matching_summary(

        validation,

        registry["partitions"][VALIDATION.name],

    )


    print("Validation dataset: PASSED")


    # --------------------------------------------------------
    # Explicitly authorized sealed test verification
    # --------------------------------------------------------

    print("\n[3/3] Verifying sealed test dataset...")


    test = run_heldout(

        TEST,

        seal_test=True,

        verify_only=True,

        recompute=recompute,

    )


    require_matching_summary(

        test,

        registry["partitions"][TEST.name],

    )


    print("Sealed test dataset: PASSED")


    # --------------------------------------------------------
    # Verify all original artifacts again
    # --------------------------------------------------------

    after = {

        partition.name: verify_partition_files(partition)

        for partition in FINAL_PARTITIONS

    }


    if before != after:

        raise ValueError(
            "Partition manifests changed during final verification."
        )


    verify_links(

        after[TRAIN.name],

        after[VALIDATION.name],

        after[TEST.name],

    )


    if build_registry() != registry:

        raise ValueError(
            "Registry configuration changed during verification."
        )


    # --------------------------------------------------------
    # Publish metadata only after successful verification
    # --------------------------------------------------------

    registry_status = publish_or_verify_json(

        REGISTRY_PATH,

        registry,

        verify_only=verify_only,

    )


    report_status = publish_or_verify_json(

        READINESS_PATH,

        report,

        verify_only=verify_only,

    )


    return {

        "registry": registry,

        "registry_status": registry_status,

        "report_status": report_status,

        "recomputed": recompute,

    }


# ============================================================
# Display Final Structural Summary
# ============================================================


def print_final_summary(result, elapsed):

    registry = result["registry"]


    print("\n" + "=" * 65)

    print("FINAL DATASET VERIFICATION RESULTS")

    print("=" * 65)


    print(

        f"\nRegistry status: "

        f"{result['registry_status']}"

    )


    print(

        f"Readiness report status: "

        f"{result['report_status']}"

    )


    print(

        f"Dataset ID: {registry['dataset_id']}"

    )


    print("\nPermanent dataset inventory:")


    for partition in FINAL_PARTITIONS:

        record = registry["partitions"][partition.name]


        print(

            f"  {partition.name:12s}: "

            f"{record['rows']:>9,} rows"

        )


    print(

        f"\nTotal supervised observations: "

        f"{registry['total_supervised_rows']:,}"

    )


    print(

        f"Supervised columns: "

        f"{len(registry['schema']['columns'])}"

    )


    print(

        f"Approved model inputs: "

        f"{registry['schema']['feature_count']}"

    )


    print(

        f"\nCombined Parquet storage: "

        f"{registry['total_parquet_bytes'] / 1024**2:.2f} MiB"

    )


    print(

        f"Combined artifact bytes: "

        f"{registry['total_parquet_bytes']:,}"

    )


    print("\nApproved artifact fingerprints: PASSED")

    print("Partition manifest fingerprints: PASSED")

    print("Common schema and data types: PASSED")

    print("Chronological partition isolation: PASSED")

    print("Target boundary verification: PASSED")

    print("Shared historical source provenance: PASSED")

    print("Training and validation linkage: PASSED")

    print("Validation-to-test linkage: PASSED")

    print("Runtime and implementation integrity: PASSED")

    print("Original artifacts unchanged: PASSED")


    if result["recomputed"]:

        print(

            "Independent partition reconstruction: PASSED"

        )


    print(

        "\nGlobal registry:"

        f"\n{REGISTRY_PATH}"

    )


    print(

        "\nDataset readiness report:"

        f"\n{READINESS_PATH}"

    )


    print(

        f"\nElapsed execution: {elapsed:.2f} seconds"

    )


    print("\nTest dataset remains logically sealed.")

    print("Held-out class distributions were not reported.")

    print("No model was trained or evaluated.")


    print("\nFINAL DATASET READINESS: PASSED")


# ============================================================
# Development-Only Verification
# ============================================================


def verify_development_loader():

    data = load_development_data()


    print("\nDevelopment dataset ID:")

    print(data.dataset_id)


    print("\nTraining X shape:", data.X_train.shape)

    print("Training y shape:", data.y_train.shape)

    print("Training target dtype:", data.y_train.dtype)


    print("\nValidation X shape:", data.X_val.shape)

    print("Validation y shape:", data.y_val.shape)

    print("Validation target dtype:", data.y_val.dtype)


    print(

        "\nTraining timestamp shape:",

        data.train_timestamps.shape,

    )


    print(

        "Validation timestamp shape:",

        data.validation_timestamps.shape,

    )


    print("\nDevelopment data verification: PASSED")

    print("No test artifact or test-period candles accessed.")

    print("No model was trained or evaluated.")


# ============================================================
# Command-Line Interface
# ============================================================


def main():

    parser = argparse.ArgumentParser(

        description="TradeSense AI final dataset verification"

    )


    parser.add_argument(

        "--seal-test",

        action="store_true",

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

        "--development-only",

        action="store_true",

    )


    args = parser.parse_args()


    if args.development_only:

        if (

            args.seal_test

            or args.recompute

            or args.verify_only

        ):

            parser.error(

                "--development-only must be used independently"

            )


        verify_development_loader()


        return 0


    if not args.seal_test:

        parser.error(

            "Complete verification requires --seal-test"

        )


    if args.recompute and not args.verify_only:

        parser.error(

            "--recompute requires --verify-only"

        )


    started = perf_counter()


    print("=" * 65)

    print("TradeSense AI - Final Dataset Verification")

    print("=" * 65)


    print(

        f"Registry version: {REGISTRY_VERSION}"

    )


    try:

        result = run_final_verification(

            seal_test=args.seal_test,

            verify_only=args.verify_only,

            recompute=args.recompute,

        )


    except Exception as exc:

        # Avoid exposing test observations through
        # detailed numerical comparison exceptions.

        print(

            f"\nFinal verification failed: "

            f"{type(exc).__name__}. "

            "Detailed values suppressed.",

            file=sys.stderr,

        )


        return 1


    print_final_summary(

        result,

        perf_counter() - started,

    )


    return 0


if __name__ == "__main__":

    raise SystemExit(main())