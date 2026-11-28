import hashlib

import json

import os

import tempfile

from pathlib import Path


from ml.preprocessing.partition_config import (
    TRAIN,
    VALIDATION,
    TEST,

    FIRST_READY_OPEN,
    CANDLE_INTERVAL,
    PREDICTION_HORIZON,
    WARMUP_CANDLES,

    expected_counts,
)


from ml.preprocessing.supervised_config import (
    BACKEND,
    SUPERVISED_ROOT,

    SUPERVISED_VERSION,
    FEATURE_VERSION,
    LABEL_VERSION,
    PARTITION_VERSION,
    AUDIT_VERSION,
    MANIFEST_VERSION,

    SUPERVISED_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    TIMESTAMP_COLUMNS,
    TARGET_COLUMN,

    TIMESTAMP_DTYPE,
    FEATURE_DTYPE,
    TARGET_DTYPE,
    PARQUET_COMPRESSION,

    EXPECTED_TRAIN_CLASS_COUNTS,
    MANIFEST_FILENAME,
)


from ml.preprocessing.supervised_dataset import (
    runtime_versions,
)


from ml.preprocessing.feature_storage import (
    fingerprint,
)


from ml.preprocessing.heldout_dataset import (
    HELDOUT_VERSION,
    LABEL_THRESHOLD,
    LABEL_ATOL,
)


from ml.preprocessing.explore_heldout import (
    required_months,
    require_private_manifest,
)


# ============================================================
# Registry Configuration
# ============================================================


REGISTRY_VERSION = "dataset-registry-v1"


REGISTRY_PATH = (
    SUPERVISED_ROOT
    / "dataset_manifest.json"
)


READINESS_PATH = (
    BACKEND
    / "reports"
    / SUPERVISED_VERSION
    / "dataset_readiness.json"
)


FINAL_PARTITIONS = (
    TRAIN,
    VALIDATION,
    TEST,
)


DEVELOPMENT_PARTITIONS = (
    TRAIN,
    VALIDATION,
)


EXPECTED_TOTAL_ROWS = 1050156

EXPECTED_TOTAL_BYTES = 249488098


REGISTRY_IMPLEMENTATION_FILES = (

    "ml/preprocessing/dataset_registry.py",

    "ml/preprocessing/dataset_loader.py",

    "ml/preprocessing/explore_final_dataset.py",

)


# ============================================================
# Previously Approved Runtime
# ============================================================


APPROVED_RUNTIME = {

    "python": "3.14.4",

    "numpy": "2.5.5",

    "pandas": "3.1.1",

    "pyarrow": "26.0.1",

}


# ============================================================
# Previously Approved Artifact Fingerprints
# ============================================================


APPROVED_ARTIFACTS = {

    "train": {

        "artifact": {

            "filename": "train_supervised.parquet",

            "bytes": 167731385,

            "sha256": (
                "00ed33c3671432abcf4119cf617fcda2c4"
                "e7c695ce2f317509fb40c938c40cd9"
            ),

        },

        "manifest": {

            "filename": MANIFEST_FILENAME,

            "bytes": 7899,

            "sha256": (
                "e6a8a416d26d3f7c4ec325be65f8f1ca"
                "ec1d0a7119ff33147da0bde14e6b37bd"
            ),

        },

    },

    "validation": {

        "artifact": {

            "filename": "validation_supervised.parquet",

            "bytes": 36019508,

            "sha256": (
                "f00cc5fbded3908b2f3df4e22f90a97b"
                "51d21ab666eeb6bde188f272b776db58"
            ),

        },

        "manifest": {

            "filename": MANIFEST_FILENAME,

            "bytes": 13563,

            "sha256": (
                "3c74a3fc99b1cd2dd840b0f95c356fbb"
                "94d51b799d2ab8a7664ad4adb30bde79"
            ),

        },

    },

    "test": {

        "artifact": {

            "filename": "test_supervised.parquet",

            "bytes": 45737205,

            "sha256": (
                "ba72854a595111564aa24244f397ac2b"
                "6f99cb637cf7e9b642b49238dc784c28"
            ),

        },

        "manifest": {

            "filename": MANIFEST_FILENAME,

            "bytes": 14753,

            "sha256": (
                "3e92d304cafcfeeb10e00424c3f215c888"
                "639d2e5782bb003bb281c6079ad7c5"
            ),

        },

    },

}


# ============================================================
# Deterministic JSON Representation
# ============================================================


def canonical_bytes(value):

    return json.dumps(

        value,

        sort_keys=True,

        separators=(",", ":"),

        ensure_ascii=True,

        allow_nan=False,

    ).encode("utf-8")


def canonical_sha256(value):

    return hashlib.sha256(

        canonical_bytes(value)

    ).hexdigest()


def read_json(path):

    with Path(path).open(

        encoding="utf-8"

    ) as handle:

        result = json.load(handle)


    if not isinstance(result, dict):

        raise ValueError(
            "Expected a JSON object."
        )


    return result


# ============================================================
# Partition Approval
# ============================================================


def require_partition(partition):

    if partition not in FINAL_PARTITIONS:

        raise ValueError(
            "Unapproved dataset partition."
        )


def require_development_partition(partition):

    if partition == TEST:

        raise PermissionError(
            "Test is reserved for final evaluation."
        )


    if partition not in DEVELOPMENT_PARTITIONS:

        raise ValueError(
            "Expected training or validation partition."
        )


# ============================================================
# Common Supervised Schema
# ============================================================


def schema_contract():

    dtypes = {

        column: TIMESTAMP_DTYPE

        for column in TIMESTAMP_COLUMNS

    }


    dtypes.update({

        column: FEATURE_DTYPE

        for column in MODEL_FEATURE_COLUMNS

    })


    dtypes[TARGET_COLUMN] = TARGET_DTYPE


    return {

        "manifest_version": MANIFEST_VERSION,

        "supervised_version": SUPERVISED_VERSION,

        "feature_version": FEATURE_VERSION,

        "label_version": LABEL_VERSION,

        "partition_version": PARTITION_VERSION,

        "audit_version": AUDIT_VERSION,

        "symbol": "BTCUSDT",

        "market": "spot",

        "interval": "1m",

        "columns": list(SUPERVISED_COLUMNS),

        "feature_columns": list(MODEL_FEATURE_COLUMNS),

        "feature_count": len(MODEL_FEATURE_COLUMNS),

        "target_column": TARGET_COLUMN,

        "dtypes": dtypes,

        "compression": PARQUET_COMPRESSION,

        "runtime": dict(APPROVED_RUNTIME),

    }


# ============================================================
# Expected Partition Metadata
# ============================================================


def partition_record(partition):

    require_partition(partition)


    counts = expected_counts(partition)


    first_open = max(

        partition.start,

        FIRST_READY_OPEN,

    )


    last_open = (

        partition.end

        - PREDICTION_HORIZON

        - CANDLE_INTERVAL

    )


    approved = APPROVED_ARTIFACTS[partition.name]


    return {

        "partition": partition.name,

        "partition_start": str(partition.start),

        "partition_end_exclusive": str(partition.end),

        "rows": counts["supervised"],

        "first_open_time": str(first_open),

        "last_open_time": str(last_open),

        "first_prediction_time": str(

            first_open + CANDLE_INTERVAL

        ),

        "last_target_time": str(

            last_open

            + CANDLE_INTERVAL

            + PREDICTION_HORIZON

        ),

        "feature_rows_excluded": (

            counts["features"]

            - counts["supervised"]

        ),

        "label_rows_excluded": (

            counts["labels"]

            - counts["supervised"]

        ),

        "artifact": dict(approved["artifact"]),

        "manifest": dict(approved["manifest"]),

    }


# ============================================================
# Global Chronological Contract
# ============================================================


def validate_partition_contract():

    total_rows = 0

    total_bytes = 0


    previous = None


    for partition in FINAL_PARTITIONS:

        record = partition_record(partition)


        if previous is not None:

            if previous.end != partition.start:

                raise ValueError(
                    "Partition boundaries are not contiguous."
                )


        first_open = max(

            partition.start,

            FIRST_READY_OPEN,

        )


        last_open = (

            partition.end

            - PREDICTION_HORIZON

            - CANDLE_INTERVAL

        )


        actual_rows = int(

            (last_open - first_open)

            // CANDLE_INTERVAL

        ) + 1


        if actual_rows != record["rows"]:

            raise ValueError(
                "Partition row count mismatch."
            )


        last_target = (

            last_open

            + CANDLE_INTERVAL

            + PREDICTION_HORIZON

        )


        if last_target != partition.end:

            raise ValueError(
                "Invalid final target boundary."
            )


        if previous is not None:

            previous_last_open = (

                previous.end

                - PREDICTION_HORIZON

                - CANDLE_INTERVAL

            )


            if previous_last_open >= first_open:

                raise ValueError(
                    "Supervised partitions overlap."
                )


        total_rows += record["rows"]

        total_bytes += record["artifact"]["bytes"]


        previous = partition


    if total_rows != EXPECTED_TOTAL_ROWS:

        raise ValueError(
            "Global supervised row count mismatch."
        )


    if total_bytes != EXPECTED_TOTAL_BYTES:

        raise ValueError(
            "Global artifact size mismatch."
        )


# ============================================================
# Build Deterministic Global Registry
# ============================================================


def build_registry():

    validate_partition_contract()


    if runtime_versions() != APPROVED_RUNTIME:

        raise ValueError(
            "Current runtime differs from approved runtime."
        )


    payload = {

        "registry_version": REGISTRY_VERSION,

        "schema": schema_contract(),

        "heldout_version": HELDOUT_VERSION,

        "total_supervised_rows": EXPECTED_TOTAL_ROWS,

        "total_parquet_bytes": EXPECTED_TOTAL_BYTES,

        "partitions": {

            partition.name: partition_record(partition)

            for partition in FINAL_PARTITIONS

        },

        "prediction_contract": {

            "candle_interval_minutes": int(

                CANDLE_INTERVAL.total_seconds() // 60

            ),

            "prediction_horizon_minutes": int(

                PREDICTION_HORIZON.total_seconds() // 60

            ),

            "label_threshold": LABEL_THRESHOLD,

            "label_absolute_tolerance": LABEL_ATOL,

            "warmup_candles": WARMUP_CANDLES,

            "class_ids": {

                "DOWN": 0,

                "NEUTRAL": 1,

                "UP": 2,

            },

        },

        "policies": {

            "continuous_historical_context": True,

            "single_global_warmup": True,

            "partition_local_labels": True,

            "fit_preprocessing_on_training_only": True,

            "development_partitions": [

                TRAIN.name,

                VALIDATION.name,

            ],

            "test_reserved_for_final_evaluation": True,

            "test_data_available_to_development": False,

            "heldout_statistics_reported": False,

        },

        "registry_implementation": {

            name: fingerprint(BACKEND / name)

            for name in REGISTRY_IMPLEMENTATION_FILES

        },

    }


    return {

        **payload,

        "dataset_id": canonical_sha256(payload),

    }


# ============================================================
# Global Registry Verification
# ============================================================


def validate_registry(registry):

    expected = build_registry()


    if canonical_bytes(registry) != canonical_bytes(expected):

        raise ValueError(
            "Global dataset registry mismatch."
        )


def load_registry(path=None):

    if path is None:

        path = REGISTRY_PATH


    registry = read_json(path)


    validate_registry(registry)


    return registry


# ============================================================
# Individual Partition Manifest Validation
# ============================================================


def validate_partition_manifest(partition, manifest):

    record = partition_record(partition)


    expected = {

        **schema_contract(),

        **{

            key: value

            for key, value in record.items()

            if key != "manifest"

        },

    }


    for key, value in expected.items():

        if (

            key not in manifest

            or canonical_bytes(manifest[key])

            != canonical_bytes(value)

        ):

            raise ValueError(
                f"Partition manifest mismatch: "
                f"{partition.name}/{key}"
            )


    if partition == TRAIN:

        expected_class_counts = dict(

            EXPECTED_TRAIN_CLASS_COUNTS

        )


        if manifest.get("class_counts") != expected_class_counts:

            raise ValueError(
                "Training class distribution mismatch."
            )


        baseline = (

            max(expected_class_counts.values())

            / record["rows"]

        )


        if manifest.get("majority_class_baseline") != baseline:

            raise ValueError(
                "Training majority baseline mismatch."
            )


    else:

        require_private_manifest(manifest)


# ============================================================
# Exact Approved File Verification
# ============================================================


def check_approved_file(path, record):

    if fingerprint(path) != {

        "bytes": record["bytes"],

        "sha256": record["sha256"],

    }:

        raise ValueError(
            f"Approved fingerprint mismatch: {Path(path).name}"
        )


# ============================================================
# Verify One Partition's Artifact and Manifest
# ============================================================


def verify_partition_files(partition):

    require_partition(partition)


    record = partition_record(partition)


    directory = (

        SUPERVISED_ROOT

        / partition.name

    )


    artifact_path = (

        directory

        / record["artifact"]["filename"]

    )


    manifest_path = (

        directory

        / record["manifest"]["filename"]

    )


    check_approved_file(

        manifest_path,

        record["manifest"],

    )


    manifest = read_json(manifest_path)


    validate_partition_manifest(

        partition,

        manifest,

    )


    check_approved_file(

        artifact_path,

        record["artifact"],

    )


    check_approved_file(

        manifest_path,

        record["manifest"],

    )


    return manifest


# ============================================================
# Expected Parent Artifact References
# ============================================================


def parent_reference(partition):

    record = partition_record(partition)


    return {

        name: {

            "bytes": record[name]["bytes"],

            "sha256": record[name]["sha256"],

        }

        for name in ("artifact", "manifest")

    }


# ============================================================
# Held-Out Provenance Link Verification
# ============================================================


def verify_links(

    training_manifest,

    validation_manifest,

    test_manifest=None,

):

    train_inputs = training_manifest["input_fingerprints"]


    validation_inputs = (

        validation_manifest["input_fingerprints"]

    )


    expected_policies = {

        "continuous_history": True,

        "partition_local_labels": True,

        "additional_warmup": False,

        "test_statistics_reported": False,

        "test_reserved_for_final_evaluation": True,

    }


    heldout = [

        (VALIDATION, validation_inputs),

    ]


    if test_manifest is not None:

        heldout.append((

            TEST,

            test_manifest["input_fingerprints"],

        ))


    for partition, inputs in heldout:

        if inputs.get("heldout_version") != HELDOUT_VERSION:

            raise ValueError(
                "Held-out version mismatch."
            )


        if inputs.get("training_inputs") != train_inputs:

            raise ValueError(
                "Shared training provenance mismatch."
            )


        if inputs.get("training_supervised") != parent_reference(TRAIN):

            raise ValueError(
                "Training artifact linkage mismatch."
            )


        if inputs.get("policies") != expected_policies:

            raise ValueError(
                "Held-out policy mismatch."
            )


        sources = inputs["candle_provenance"]["source_files"]


        expected_names = {

            f"candles_{month}.parquet"

            for month in required_months(partition)

        }


        if set(sources) != expected_names:

            raise ValueError(
                "Unexpected monthly source records."
            )


    # Development verification stops here.
    # No test manifest is needed for this branch.

    if test_manifest is None:

        return


    test_inputs = test_manifest["input_fingerprints"]


    if test_inputs.get("validation_supervised") != parent_reference(VALIDATION):

        raise ValueError(
            "Validation-to-test linkage mismatch."
        )


    if (

        test_inputs["heldout_implementation"]

        != validation_inputs["heldout_implementation"]

    ):

        raise ValueError(
            "Held-out implementation provenance mismatch."
        )


    validation_source = validation_inputs["candle_provenance"]

    test_source = test_inputs["candle_provenance"]


    if (

        validation_source["processed_manifest"]

        != test_source["processed_manifest"]

    ):

        raise ValueError(
            "Processed candle manifest mismatch."
        )


    for filename, expected in validation_source["source_files"].items():

        if test_source["source_files"].get(filename) != expected:

            raise ValueError(
                "Shared historical source fingerprint mismatch."
            )


# ============================================================
# Safe Metadata Publication
# ============================================================


def publish_or_verify_json(

    path,

    expected,

    *,

    verify_only=False,

):

    path = Path(path)


    if path.exists():

        actual = read_json(path)


        if canonical_bytes(actual) != canonical_bytes(expected):

            raise ValueError(
                f"Existing metadata mismatch: {path.name}"
            )


        return "VERIFIED" if verify_only else "REUSED"


    if verify_only:

        raise FileNotFoundError(path)


    path.parent.mkdir(

        parents=True,

        exist_ok=True,

    )


    temporary = None


    try:

        with tempfile.NamedTemporaryFile(

            mode="w",

            encoding="utf-8",

            newline="\n",

            prefix=".metadata-",

            suffix=".tmp",

            dir=path.parent,

            delete=False,

        ) as handle:

            temporary = Path(handle.name)


            json.dump(

                expected,

                handle,

                indent=4,

                allow_nan=False,

            )


            handle.write("\n")

            handle.flush()

            os.fsync(handle.fileno())


        # Publish without replacing an existing destination.
        # This uses a same-filesystem hard link.

        try:

            os.link(temporary, path)


        except FileExistsError:

            return publish_or_verify_json(

                path,

                expected,

                verify_only=True,

            )


    finally:

        if temporary is not None:

            temporary.unlink(missing_ok=True)


    return "CREATED"