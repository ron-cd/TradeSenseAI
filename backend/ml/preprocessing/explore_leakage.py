
import json

from pathlib import Path

from time import perf_counter

import pandas as pd


from app.features.feature_pipeline import (
    FEATURE_COLUMNS,
    build_features,
    extract_model_inputs,
    validate_ready_features,
)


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
    PARTITION_VERSION,
    CANDLE_INTERVAL,
    TRAIN,
    VALIDATION,
    TEST,
    expected_counts,
)


from ml.preprocessing.dataset_split import (
    select_partition,
    build_partition_plan,
    verify_feature_timestamps,
)


from ml.preprocessing.leakage_audit import (
    AUDIT_VERSION,
    LABEL_THRESHOLD,
    LABEL_ATOL,
    FEATURE_ATOL,
    FEATURE_RTOL,

    audit_labels,
    audit_alignment,
    audit_feature_causality,
    audit_partition_extension,

    synthetic_candles,
    diagnose_short_context,
)


# ============================================================
# Report Configuration
# ============================================================


BACKEND = Path(__file__).resolve().parents[2]


REPORT_DIR = (
    BACKEND
    / "reports"
    / PARTITION_VERSION
)


REPORT_PATH = (
    REPORT_DIR
    / "leakage_audit.json"
)


EXPECTED_LABEL_COUNTS = {

    "DOWN": 53541,

    "NEUTRAL": 636119,

    "UP": 53365,

}


# ============================================================
# Report Utilities
# ============================================================


def write_report(report):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    temporary_path = REPORT_PATH.with_suffix(
        ".json.tmp"
    )


    temporary_path.write_text(

        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        ),

        encoding="utf-8",

    )


    temporary_path.replace(
        REPORT_PATH
    )


def heading(title):

    print("\n" + "=" * 65)

    print(title)

    print("=" * 65)


def print_class_counts(counts):

    total = sum(counts.values())


    for name, count in counts.items():

        percentage = (
            count / total * 100
        )


        print(
            f"{name:8s}: "
            f"{count:>8,} "
            f"({percentage:.4f}%)"
        )


# ============================================================
# Artifact Fingerprints
# ============================================================


def artifact_fingerprints():

    label_path = (
        Path(LABEL_DIR)
        / LABEL_FILENAME
    )


    files = {

        "training_features": (
            DESTINATION
            / "train_features.parquet"
        ),

        "feature_manifest": (
            DESTINATION
            / "feature_manifest.json"
        ),

        "training_labels": label_path,

        "label_manifest": (
            Path(LABEL_DIR)
            / "label_manifest.json"
        ),

    }


    return {

        name: fingerprint(path)

        for name, path in files.items()

    }


# ============================================================
# Forbidden Column Audit
# ============================================================


def audit_forbidden_columns(features):

    forbidden = [

        "future_close",

        "future_return",

        "reference_close",

        "prediction_time",

        "target_time",

        "label",

        "label_id",

    ]


    sample = features.tail(10).copy()


    X = extract_model_inputs(sample)


    if tuple(X.columns) != tuple(FEATURE_COLUMNS):

        raise ValueError(
            "Approved feature allowlist mismatch."
        )


    rejected = []


    for column in forbidden:

        contaminated = sample.copy()

        contaminated[column] = 1.0


        try:

            extract_model_inputs(
                contaminated
            )


        except (ValueError, TypeError):

            rejected.append(column)


        else:

            raise ValueError(
                f"Contaminated input accepted: {column}"
            )


    return {

        "approved_feature_count": len(
            FEATURE_COLUMNS
        ),

        "timestamp_excluded_from_X": (
            "open_time" not in X.columns
        ),

        "rejected_columns": rejected,

    }


# ============================================================
# Complete Training Leakage Audit
# ============================================================


def run_audit(report):

    # --------------------------------------------------------
    # Stage 1 - Artifact and source integrity
    # --------------------------------------------------------

    heading(
        "STAGE 1 - ARTIFACT AND SOURCE INTEGRITY"
    )


    before = artifact_fingerprints()


    (
        _,
        _,
        source_paths,
        provenance,
        _,
        _,
    ) = storage_context()


    source_before = provenance()


    print(
        "\nLoading approved training candles only..."
    )


    candles = load_source(
        source_paths
    )


    candles = select_partition(
        candles,
        TRAIN,
    )


    print(
        "\nLoading verified training features..."
    )


    features = load_training_features()


    validate_ready_features(features)


    verify_feature_timestamps(
        features,
        TRAIN,
    )


    print(
        "\nLoading existing training labels..."
    )


    label_path = (
        Path(LABEL_DIR)
        / LABEL_FILENAME
    )


    labels = pd.read_parquet(
        label_path,
        engine="pyarrow",
    )


    expected = expected_counts(TRAIN)


    if len(candles) != expected["candles"]:

        raise ValueError(
            "Training candle count mismatch."
        )


    if len(features) != expected["features"]:

        raise ValueError(
            "Training feature count mismatch."
        )


    if len(labels) != expected["labels"]:

        raise ValueError(
            "Training label count mismatch."
        )


    print(
        f"\nTraining candles: {len(candles):,}"
    )


    print(
        f"Training feature shape: {features.shape}"
    )


    print(
        f"Training labels: {len(labels):,}"
    )


    print(
        "Verified feature artifact loading: PASSED"
    )


    report["artifact_loading"] = {

        "training_candles": int(len(candles)),

        "training_features": int(len(features)),

        "training_labels": int(len(labels)),

        "initial_fingerprints": before,

    }


    # --------------------------------------------------------
    # Stage 2 - Independent label verification
    # --------------------------------------------------------

    heading(
        "STAGE 2 - INDEPENDENT LABEL VERIFICATION"
    )


    label_result = audit_labels(
        candles,
        labels,
    )


    if (
        label_result["class_counts"]
        != EXPECTED_LABEL_COUNTS
    ):

        raise ValueError(
            "Original training class distribution mismatch."
        )


    print(
        f"\nVerified labels: "
        f"{label_result['verified_labels']:,}"
    )


    print(
        "Reference closing prices: PASSED"
    )


    print(
        "Future closing prices: PASSED"
    )


    print(
        "Prediction timestamps: PASSED"
    )


    print(
        "Target timestamps: PASSED"
    )


    print(
        "Future return reconstruction: PASSED"
    )


    print(
        "Label IDs and names: PASSED"
    )


    print(
        f"Maximum future return error: "
        f"{label_result['maximum_return_error']:.12e}"
    )


    print(
        f"Target boundary violations: "
        f"{label_result['target_boundary_violations']}"
    )


    print(
        "\nOriginal training class distribution:"
    )


    print_class_counts(
        label_result["class_counts"]
    )


    print(
        "\nINDEPENDENT LABEL AUDIT: PASSED"
    )


    report["label_audit"] = label_result


    # --------------------------------------------------------
    # Stage 3 - Feature-label alignment
    # --------------------------------------------------------

    heading(
        "STAGE 3 - FEATURE-LABEL ALIGNMENT"
    )


    plan = build_partition_plan(
        candles,
        TRAIN,
    )


    alignment = audit_alignment(

        features,

        labels,

        plan,

        FEATURE_COLUMNS,

        extract_model_inputs,

    )


    if (
        alignment["aligned_rows"]
        != expected["supervised"]
    ):

        raise ValueError(
            "Supervised alignment count mismatch."
        )


    print(
        f"\nStored feature rows: "
        f"{alignment['feature_rows']:,}"
    )


    print(
        f"Stored label rows: "
        f"{alignment['label_rows']:,}"
    )


    print(
        f"Excluded final features: "
        f"{alignment['features_excluded']:,}"
    )


    print(
        f"Excluded warm-up labels: "
        f"{alignment['labels_excluded']:,}"
    )


    print(
        f"Aligned observations: "
        f"{alignment['aligned_rows']:,}"
    )


    print(
        f"Model input shape: "
        f"{tuple(alignment['model_input_shape'])}"
    )


    print(
        f"First aligned candle: "
        f"{alignment['first_aligned_open']}"
    )


    print(
        f"Last aligned candle: "
        f"{alignment['last_aligned_open']}"
    )


    print(
        "\nAligned training class distribution:"
    )


    print_class_counts(
        alignment["class_counts"]
    )


    majority_baseline = (

        max(
            alignment["class_counts"].values()
        )

        / alignment["aligned_rows"]

    )


    print(
        f"\nAligned majority-class baseline: "
        f"{majority_baseline:.4%}"
    )


    alignment["majority_class_baseline"] = float(
        majority_baseline
    )


    print(
        "\nEXACT FEATURE-LABEL ALIGNMENT: PASSED"
    )


    forbidden = audit_forbidden_columns(
        features
    )


    for column in forbidden["rejected_columns"]:

        print(
            f"Forbidden column {column}: REJECTED"
        )


    print(
        "Approved model input allowlist: PASSED"
    )


    report["alignment"] = alignment

    report["forbidden_columns"] = forbidden


    # --------------------------------------------------------
    # Stage 4 - Actual training feature causality
    # --------------------------------------------------------

    heading(
        "STAGE 4 - FEATURE CAUSALITY"
    )


    samples = {

        "early_training": (

            candles.iloc[:3200]

            .copy()

            .reset_index(drop=True)

        ),

        "late_training": (

            candles.iloc[-3200:]

            .copy()

            .reset_index(drop=True)

        ),

    }


    causality = {}


    for name, sample in samples.items():

        print(
            f"\nHistorical sample: {name}"
        )


        results = audit_feature_causality(

            sample,

            build_features,

            FEATURE_COLUMNS,

            cutoff_positions=[
                999,
                1599,
                2399,
            ],

        )


        causality[name] = results


        for result in results:

            print(
                f"\nCutoff: {result['cutoff']}"
            )


            print(
                f"Historical rows compared: "
                f"{result['prefix']['rows']:,}"
            )


            print(
                "Historical prefix invariance: PASSED"
            )


            print(
                "Future price and volume mutation: PASSED"
            )


            print(
                "Later features changed: CONFIRMED"
            )


            print(
                f"Prefix maximum error: "
                f"{result['prefix']['maximum_absolute_error']:.12e}"
            )


            print(
                f"Mutation maximum error: "
                f"{result['future_mutation']['maximum_absolute_error']:.12e}"
            )


    print(
        "\nFEATURE CAUSALITY AUDIT: PASSED"
    )


    report["feature_causality"] = causality


    # --------------------------------------------------------
    # Stage 5 - Synthetic partition isolation
    # --------------------------------------------------------

    heading(
        "STAGE 5 - SYNTHETIC PARTITION ISOLATION"
    )


    # Use the complete actual training history,
    # followed by artificial validation candles.

    synthetic_validation = synthetic_candles(

        VALIDATION.start,

        64,

        base_price=float(
            candles["close"].iloc[-1]
        ) * 1.12,

    )


    train_boundary = audit_partition_extension(

        candles,

        features,

        synthetic_validation,

        build_features,

        FEATURE_COLUMNS,

    )


    print(
        "\nTraining-to-validation boundary:"
    )


    print(
        f"Historical features compared: "
        f"{train_boundary['rows']:,}"
    )


    print(
        f"Feature values compared: "
        f"{train_boundary['values_compared']:,}"
    )


    print(
        f"Synthetic validation candles: "
        f"{train_boundary['synthetic_future_rows']}"
    )


    print(
        f"Maximum absolute error: "
        f"{train_boundary['maximum_absolute_error']:.12e}"
    )


    print(
        "Training partition isolation: PASSED"
    )


    # Test the second chronological boundary using
    # a fully synthetic validation history window.

    synthetic_history_start = (

        VALIDATION.end

        - 2400 * CANDLE_INTERVAL

    )


    synthetic_history = synthetic_candles(

        synthetic_history_start,

        2400,

        base_price=100.0,

    )


    history_features = build_features(
        synthetic_history
    )


    synthetic_test = synthetic_candles(

        TEST.start,

        64,

        base_price=125.0,

    )


    validation_boundary = audit_partition_extension(

        synthetic_history,

        history_features,

        synthetic_test,

        build_features,

        FEATURE_COLUMNS,

    )


    print(
        "\nValidation-to-test boundary:"
    )


    print(
        f"Synthetic historical features compared: "
        f"{validation_boundary['rows']:,}"
    )


    print(
        f"Synthetic test candles: "
        f"{validation_boundary['synthetic_future_rows']}"
    )


    print(
        f"Maximum absolute error: "
        f"{validation_boundary['maximum_absolute_error']:.12e}"
    )


    print(
        "Synthetic validation partition isolation: PASSED"
    )


    report["partition_isolation"] = {

        "train_to_validation": train_boundary,

        "validation_to_test_synthetic": (
            validation_boundary
        ),

    }


    # --------------------------------------------------------
    # Stage 6 - Recursive indicator diagnostics
    # --------------------------------------------------------

    heading(
        "STAGE 6 - RECURSIVE INDICATOR DIAGNOSTICS"
    )


    checkpoints = [

        len(candles) // 4,

        len(candles) // 2,

        len(candles) - 1,

    ]


    context_lengths = [

        1000,

        2000,

        5000,

    ]


    diagnostics = diagnose_short_context(

        candles,

        features,

        build_features,

        FEATURE_COLUMNS,

        checkpoints,

        context_lengths,

    )


    for result in diagnostics:

        print(
            f"\nCheckpoint: {result['checkpoint']}"
        )


        print(
            f"Historical context: "
            f"{result['context_candles']:,} candles"
        )


        outside = result[
            "features_outside_tolerance"
        ]


        print(
            f"Features outside comparison tolerance: "
            f"{len(outside)}"
        )


        if outside:

            for name in outside:

                error = result[
                    "absolute_errors"
                ][name]


                print(
                    f"  {name:28s} "
                    f"{error:.12e}"
                )


        else:

            print(
                "All features within comparison tolerance."
            )


    print(
        "\nShort-context measurements: COMPLETED"
    )


    print(
        "Continuous history remains the reference policy."
    )


    print(
        "Short-context differences are diagnostic."
    )


    report["short_context_diagnostics"] = diagnostics


    # --------------------------------------------------------
    # Stage 7 - Final artifact integrity
    # --------------------------------------------------------

    heading(
        "STAGE 7 - FINAL ARTIFACT INTEGRITY"
    )


    after = artifact_fingerprints()


    source_after = provenance()


    if before != after:

        raise ValueError(
            "Existing dataset artifact changed during audit."
        )


    if source_before != source_after:

        raise ValueError(
            "Source or implementation provenance changed."
        )


    print(
        "\nOriginal feature artifact: UNCHANGED"
    )


    print(
        "Original feature manifest: UNCHANGED"
    )


    print(
        "Original label artifact: UNCHANGED"
    )


    print(
        "Original label manifest: UNCHANGED"
    )


    print(
        "Training source fingerprints: UNCHANGED"
    )


    print(
        "Implementation fingerprints: UNCHANGED"
    )


    print(
        "\nFINAL ARTIFACT INTEGRITY: PASSED"
    )


    report["final_integrity"] = {

        "artifacts_unchanged": True,

        "source_and_implementation_unchanged": True,

        "final_fingerprints": after,

    }


# ============================================================
# Main Execution
# ============================================================


def main():

    started = perf_counter()


    report = {

        "audit_version": AUDIT_VERSION,

        "partition_version": PARTITION_VERSION,

        "feature_version": "feature-v1",

        "label_version": "label-v1",

        "status": "RUNNING",

        "scope": {

            "actual_training_data_only": True,

            "actual_validation_prices_loaded": False,

            "actual_test_prices_loaded": False,

            "supervised_dataset_exported": False,

            "model_trained": False,

        },

        "tolerances": {

            "label_threshold": LABEL_THRESHOLD,

            "label_absolute": LABEL_ATOL,

            "feature_absolute": FEATURE_ATOL,

            "feature_relative": FEATURE_RTOL,

        },

        "policies": {

            "continuous_historical_context": True,

            "single_global_warmup": True,

            "fit_preprocessing_on_training_only": True,

            "feature_selection_on_development_data_only": True,

            "final_test_reserved_for_evaluation": True,

            "short_context_live_equivalence_verified": False,

        },

    }


    write_report(report)


    heading(
        "TradeSense AI - Complete Leakage Audit"
    )


    print(
        f"Audit version: {AUDIT_VERSION}"
    )


    print(
        f"Approved ML inputs: {len(FEATURE_COLUMNS)}"
    )


    try:

        run_audit(report)


    except Exception as exc:

        report["status"] = "FAILED"

        report["error"] = str(exc)

        report["elapsed_seconds"] = (
            perf_counter() - started
        )


        write_report(report)


        raise


    report["status"] = "PASSED"


    report["elapsed_seconds"] = (
        perf_counter() - started
    )


    write_report(report)


    heading(
        "COMPLETE LEAKAGE AUDIT FINISHED"
    )


    print(
        "Data-level audit status: PASSED"
    )


    print(
        f"\nElapsed: "
        f"{report['elapsed_seconds']:.2f} seconds"
    )


    print(
        f"\nAudit report:\n{REPORT_PATH}"
    )


    print()

    print(
        "Actual market data came from training only."
    )


    print(
        "Validation and test continuations were synthetic."
    )


    print(
        "Original candle, feature and label artifacts "
        "remain unchanged."
    )


    print(
        "No permanent supervised dataset was exported."
    )


    print(
        "No model was trained."
    )


if __name__ == "__main__":

    main()
