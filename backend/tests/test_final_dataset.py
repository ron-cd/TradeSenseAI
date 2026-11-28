import copy

import hashlib


import pandas as pd

import pytest


from ml.preprocessing.partition_config import (
    TRAIN,
    VALIDATION,
    TEST,
)


from ml.preprocessing.supervised_config import (
    EXPECTED_TRAIN_CLASS_COUNTS,
    MODEL_FEATURE_COLUMNS,
    TIMESTAMP_COLUMNS,
)


from ml.preprocessing.feature_storage import (
    fingerprint,
)


from ml.preprocessing import (
    dataset_registry as registry,

    dataset_loader as loader,

    explore_final_dataset as final,

)


# ============================================================
# Synthetic Partition Manifest Fixtures
# ============================================================


def make_manifest(partition):

    record = registry.partition_record(partition)


    result = {

        **registry.schema_contract(),

        **{

            key: value

            for key, value in record.items()

            if key != "manifest"

        },

    }


    if partition == TRAIN:

        counts = dict(EXPECTED_TRAIN_CLASS_COUNTS)


        result["class_counts"] = counts


        result["majority_class_baseline"] = (

            max(counts.values())

            / record["rows"]

        )


    return result


@pytest.fixture
def manifests():

    train = make_manifest(TRAIN)

    validation = make_manifest(VALIDATION)

    test = make_manifest(TEST)


    training_inputs = {

        "synthetic_training_provenance": True,

    }


    train["input_fingerprints"] = training_inputs


    policies = {

        "continuous_history": True,

        "partition_local_labels": True,

        "additional_warmup": False,

        "test_statistics_reported": False,

        "test_reserved_for_final_evaluation": True,

    }


    for partition, manifest in (

        (VALIDATION, validation),

        (TEST, test),

    ):

        source_files = {

            f"candles_{month}.parquet": {

                "bytes": 100,

                "sha256": "a" * 64,

            }

            for month in registry.required_months(partition)

        }


        manifest["input_fingerprints"] = {

            "heldout_version": registry.HELDOUT_VERSION,

            "training_inputs": copy.deepcopy(

                training_inputs

            ),

            "training_supervised": (

                registry.parent_reference(TRAIN)

            ),

            "candle_provenance": {

                "processed_manifest": {

                    "bytes": 100,

                    "sha256": "b" * 64,

                },

                "source_files": source_files,

            },

            "heldout_implementation": {

                "synthetic.py": {

                    "bytes": 100,

                    "sha256": "c" * 64,

                },

            },

            "policies": copy.deepcopy(policies),

        }


    test["input_fingerprints"]["validation_supervised"] = (

        registry.parent_reference(VALIDATION)

    )


    return {

        TRAIN.name: train,

        VALIDATION.name: validation,

        TEST.name: test,

    }


# ============================================================
# Approved Global Dataset Contract
# ============================================================


def test_registry_contract():

    result = registry.build_registry()


    assert result["total_supervised_rows"] == 1050156

    assert result["total_parquet_bytes"] == 249488098


    assert result["partitions"][TRAIN.name]["rows"] == 742026

    assert result["partitions"][VALIDATION.name]["rows"] == 131025

    assert result["partitions"][TEST.name]["rows"] == 177105


    assert len(result["schema"]["columns"]) == 32

    assert len(result["schema"]["feature_columns"]) == 28


    assert len(result["dataset_id"]) == 64


    assert len(result["registry_implementation"]) == 3


    assert result["policies"]["test_data_available_to_development"] is False


# ============================================================
# Deterministic Dataset Identity
# ============================================================


def test_canonical_identity():

    first = registry.build_registry()

    second = registry.build_registry()


    assert first == second


    reordered = dict(

        reversed(list(first.items()))

    )


    assert registry.canonical_bytes(first) == (

        registry.canonical_bytes(reordered)

    )


    payload = first.copy()


    dataset_id = payload.pop("dataset_id")


    assert dataset_id == hashlib.sha256(

        registry.canonical_bytes(payload)

    ).hexdigest()


# ============================================================
# Reject Changed Global Registry
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "rows",

        "schema",

        "dataset_id",

        "extra_field",

        "implementation",

    ],

)
def test_invalid_registry(problem):

    result = registry.build_registry()


    if problem == "rows":

        result["total_supervised_rows"] -= 1


    elif problem == "schema":

        result["schema"]["columns"].reverse()


    elif problem == "dataset_id":

        result["dataset_id"] = "0" * 64


    elif problem == "extra_field":

        result["unexpected_field"] = True


    elif problem == "implementation":

        name = next(

            iter(result["registry_implementation"])

        )


        result["registry_implementation"][name]["sha256"] = (

            "0" * 64

        )


    with pytest.raises(

        ValueError,

        match="registry mismatch",

    ):

        registry.validate_registry(result)


# ============================================================
# Valid Individual Partition Manifests
# ============================================================


@pytest.mark.parametrize(

    "partition",

    [

        TRAIN,

        VALIDATION,

        TEST,

    ],

)
def test_partition_manifest(partition, manifests):

    registry.validate_partition_manifest(

        partition,

        manifests[partition.name],

    )


# ============================================================
# Reject Incorrect Partition Metadata
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "rows",

        "dtype",

        "target_boundary",

        "prohibited_statistics",

    ],

)
def test_invalid_partition_manifest(
    manifests,
    problem,
):

    manifest = manifests[VALIDATION.name]


    if problem == "rows":

        manifest["rows"] -= 1


    elif problem == "dtype":

        manifest["dtypes"][MODEL_FEATURE_COLUMNS[0]] = (

            "float32"

        )


    elif problem == "target_boundary":

        manifest["last_target_time"] = (

            "2026-07-01 00:01:00+00:00"

        )


    elif problem == "prohibited_statistics":

        manifest["class_counts"] = {

            "DOWN": 1,

        }


    with pytest.raises(ValueError):

        registry.validate_partition_manifest(

            VALIDATION,

            manifest,

        )


# ============================================================
# Correct Cross-Partition Provenance
# ============================================================


@pytest.mark.parametrize(

    "include_test",

    [

        False,

        True,

    ],

)
def test_valid_provenance_links(
    manifests,
    include_test,
):

    registry.verify_links(

        manifests[TRAIN.name],

        manifests[VALIDATION.name],

        manifests[TEST.name] if include_test else None,

    )


# ============================================================
# Reject Incorrect Provenance Links
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "training_inputs",

        "training_reference",

        "validation_reference",

        "shared_source",

        "unexpected_month",

        "implementation",

    ],

)
def test_invalid_provenance_links(
    manifests,
    problem,
):

    train = manifests[TRAIN.name]

    validation = manifests[VALIDATION.name]

    test = manifests[TEST.name]


    validation_inputs = validation["input_fingerprints"]

    test_inputs = test["input_fingerprints"]


    if problem == "training_inputs":

        test_inputs["training_inputs"] = {}


    elif problem == "training_reference":

        validation_inputs["training_supervised"]["artifact"]["sha256"] = (

            "0" * 64

        )


    elif problem == "validation_reference":

        test_inputs["validation_supervised"]["manifest"]["sha256"] = (

            "0" * 64

        )


    elif problem == "shared_source":

        test_inputs["candle_provenance"]["source_files"][

            "candles_2024-11.parquet"

        ]["sha256"] = "0" * 64


    elif problem == "unexpected_month":

        validation_inputs["candle_provenance"]["source_files"][

            "candles_2026-07.parquet"

        ] = {

            "bytes": 100,

            "sha256": "a" * 64,

        }


    elif problem == "implementation":

        test_inputs["heldout_implementation"] = {}


    with pytest.raises(ValueError):

        registry.verify_links(

            train,

            validation,

            test,

        )


# ============================================================
# Safe Metadata Creation and Reuse
# ============================================================


def test_metadata_publication(tmp_path):

    path = tmp_path / "dataset_manifest.json"


    expected = {

        "dataset_id": "synthetic-dataset",

        "rows": 100,

    }


    assert registry.publish_or_verify_json(

        path,

        expected,

    ) == "CREATED"


    before = fingerprint(path)


    modification_time = path.stat().st_mtime_ns


    assert registry.publish_or_verify_json(

        path,

        expected,

    ) == "REUSED"


    assert registry.publish_or_verify_json(

        path,

        expected,

        verify_only=True,

    ) == "VERIFIED"


    assert fingerprint(path) == before


    assert path.stat().st_mtime_ns == modification_time


# ============================================================
# Verification-Only Must Not Create Metadata
# ============================================================


def test_missing_metadata_verify_only(tmp_path):

    path = tmp_path / "missing.json"


    with pytest.raises(FileNotFoundError):

        registry.publish_or_verify_json(

            path,

            {"rows": 100},

            verify_only=True,

        )


    assert not path.exists()


# ============================================================
# Refuse to Replace Incorrect Existing Metadata
# ============================================================


def test_metadata_conflict(tmp_path):

    path = tmp_path / "dataset_manifest.json"


    registry.publish_or_verify_json(

        path,

        {"rows": 100},

    )


    before = path.read_bytes()


    with pytest.raises(

        ValueError,

        match="metadata mismatch",

    ):

        registry.publish_or_verify_json(

            path,

            {"rows": 200},

        )


    assert path.read_bytes() == before


# ============================================================
# Detect Modified Artifact Bytes
# ============================================================


def test_modified_artifact(tmp_path):

    path = tmp_path / "synthetic.parquet"


    path.write_bytes(b"original")


    record = {

        "filename": path.name,

        **fingerprint(path),

    }


    registry.check_approved_file(

        path,

        record,

    )


    path.write_bytes(b"modified")


    with pytest.raises(

        ValueError,

        match="fingerprint mismatch",

    ):

        registry.check_approved_file(

            path,

            record,

        )


# ============================================================
# Test Access Rejected Before Development File Access
# ============================================================


@pytest.mark.parametrize(

    "function",

    [

        loader.load_development_partition,

        loader.load_development_xy,

    ],

)
def test_development_rejects_test(
    monkeypatch,
    function,
):

    def unexpected_access():

        raise AssertionError(

            "Development file access must not occur."

        )


    monkeypatch.setattr(

        loader,

        "development_snapshot",

        unexpected_access,

    )


    with pytest.raises(PermissionError):

        function(TEST)


# ============================================================
# Full Verification Requires Authorization
# ============================================================


def test_full_requires_authorization(monkeypatch):

    def unexpected_access():

        raise AssertionError(

            "Registry access must not occur."

        )


    monkeypatch.setattr(

        final,

        "build_registry",

        unexpected_access,

    )


    with pytest.raises(PermissionError):

        final.run_final_verification()


# ============================================================
# Recompute Requires Verification-Only Mode
# ============================================================


def test_recompute_requires_verify_only():

    with pytest.raises(

        ValueError,

        match="Recompute requires",

    ):

        final.run_final_verification(

            seal_test=True,

            recompute=True,

        )


# ============================================================
# Unified Development Loader Test
# ============================================================


def test_unified_development_loader(
    monkeypatch,
    manifests,
):

    visited = []


    approved_registry = registry.build_registry()


    timestamps = pd.date_range(

        "2025-01-01",

        periods=2,

        freq="min",

        tz="UTC",

    ).as_unit("us")


    frame = pd.DataFrame({

        "open_time": timestamps,

        "prediction_time": (

            timestamps + pd.Timedelta(minutes=1)

        ),

        "target_time": (

            timestamps + pd.Timedelta(minutes=16)

        ),

        **{

            name: [0.0, 1.0]

            for name in MODEL_FEATURE_COLUMNS

        },

        "label_id": pd.Series(

            [0, 2],

            dtype="int8",

        ),

    })


    def fake_verify_partition(partition):

        if partition == TEST:

            raise AssertionError(

                "Development attempted test access."

            )


        visited.append(partition)


        return manifests[partition.name]


    def fake_extract_xy(frame, partition):

        assert partition in (TRAIN, VALIDATION)


        return (

            frame[list(MODEL_FEATURE_COLUMNS)].copy(),

            frame["label_id"].copy(),

        )


    monkeypatch.setattr(

        loader,

        "load_registry",

        lambda: approved_registry,

    )


    monkeypatch.setattr(

        loader,

        "verify_partition_files",

        fake_verify_partition,

    )


    monkeypatch.setattr(

        loader,

        "load_supervised_training",

        lambda: frame.copy(),

    )


    monkeypatch.setattr(

        loader,

        "load_supervised_validation",

        lambda: frame.copy(),

    )


    monkeypatch.setattr(

        loader,

        "extract_xy",

        fake_extract_xy,

    )


    data = loader.load_development_data()


    assert data.dataset_id == approved_registry["dataset_id"]


    assert data.X_train.shape == (2, 28)

    assert data.X_val.shape == (2, 28)


    assert data.y_train.shape == (2,)

    assert data.y_val.shape == (2,)


    assert tuple(data.train_timestamps.columns) == (

        TIMESTAMP_COLUMNS

    )


    assert tuple(data.validation_timestamps.columns) == (

        TIMESTAMP_COLUMNS

    )


    assert visited == [

        TRAIN,

        VALIDATION,

        TRAIN,

        VALIDATION,

    ]


    assert not hasattr(data, "X_test")

    assert not hasattr(data, "y_test")


# ============================================================
# Reject Inputs Changed During Development Loading
# ============================================================


def test_development_inputs_changed(monkeypatch):

    before = {

        "registry": {"dataset_id": "original"},

    }


    monkeypatch.setattr(

        loader,

        "development_snapshot",

        lambda: {

            "registry": {"dataset_id": "changed"},

        },

    )


    with pytest.raises(

        ValueError,

        match="changed during loading",

    ):

        loader.require_unchanged_development(before)


# ============================================================
# Mocked Full Verification Fixture
# ============================================================


@pytest.fixture
def full_verification_environment(
    monkeypatch,
    tmp_path,
    manifests,
):

    approved_registry = registry.build_registry()


    registry_path = (

        tmp_path / "dataset_manifest.json"

    )


    readiness_path = (

        tmp_path / "dataset_readiness.json"

    )


    visits = []


    def fake_training(
        *,
        verify_only,
        recompute,
    ):

        assert verify_only is True


        visits.append((TRAIN.name, recompute))


        frame = pd.DataFrame(

            index=range(742026)

        )


        return (

            frame,

            manifests[TRAIN.name],

            "VERIFIED",

        )


    def fake_heldout(
        partition,
        *,
        verify_only,
        recompute,
        seal_test=False,
    ):

        assert verify_only is True


        assert seal_test == (partition == TEST)


        visits.append((partition.name, recompute))


        record = registry.partition_record(partition)


        return {

            "partition": partition.name,

            "rows": record["rows"],

            "columns": 32,

            "feature_count": 28,

            "first_open_time": record["first_open_time"],

            "last_open_time": record["last_open_time"],

            "last_target_time": record["last_target_time"],

            "artifact_bytes": record["artifact"]["bytes"],

            "artifact_sha256": record["artifact"]["sha256"],

            "status": "VERIFIED",

        }


    monkeypatch.setattr(

        final,

        "REGISTRY_PATH",

        registry_path,

    )


    monkeypatch.setattr(

        final,

        "READINESS_PATH",

        readiness_path,

    )


    monkeypatch.setattr(

        final,

        "build_registry",

        lambda: approved_registry,

    )


    monkeypatch.setattr(

        final,

        "verify_partition_files",

        lambda partition: manifests[partition.name],

    )


    monkeypatch.setattr(

        final,

        "verify_training",

        fake_training,

    )


    monkeypatch.setattr(

        final,

        "run_heldout",

        fake_heldout,

    )


    return registry_path, readiness_path, visits


# ============================================================
# Complete Registry Creation and Verification
# ============================================================


def test_full_verification_modes(
    full_verification_environment,
):

    registry_path, readiness_path, visits = (

        full_verification_environment

    )


    created = final.run_final_verification(

        seal_test=True,

    )


    assert created["registry_status"] == "CREATED"

    assert created["report_status"] == "CREATED"


    initial = {

        "registry": fingerprint(registry_path),

        "report": fingerprint(readiness_path),

    }


    reused = final.run_final_verification(

        seal_test=True,

    )


    assert reused["registry_status"] == "REUSED"

    assert reused["report_status"] == "REUSED"


    verified = final.run_final_verification(

        seal_test=True,

        verify_only=True,

        recompute=True,

    )


    assert verified["registry_status"] == "VERIFIED"

    assert verified["report_status"] == "VERIFIED"

    assert verified["recomputed"] is True


    assert created["registry"] == reused["registry"]

    assert created["registry"] == verified["registry"]


    assert fingerprint(registry_path) == initial["registry"]

    assert fingerprint(readiness_path) == initial["report"]


    report = registry.read_json(readiness_path)


    assert report["status"] == "PASSED"

    assert report["scope"]["model_trained"] is False


    assert report["dataset_id"] == (

        created["registry"]["dataset_id"]

    )


    assert visits == [

        (TRAIN.name, False),

        (VALIDATION.name, False),

        (TEST.name, False),

        (TRAIN.name, False),

        (VALIDATION.name, False),

        (TEST.name, False),

        (TRAIN.name, True),

        (VALIDATION.name, True),

        (TEST.name, True),

    ]


# ============================================================
# Failed Verification Must Not Publish New Metadata
# ============================================================


def test_failed_verification_does_not_publish(
    monkeypatch,
    full_verification_environment,
):

    registry_path, readiness_path, _ = (

        full_verification_environment

    )


    def fail_training(**kwargs):

        raise ValueError(

            "Synthetic verification failure."

        )


    monkeypatch.setattr(

        final,

        "verify_training",

        fail_training,

    )


    with pytest.raises(

        ValueError,

        match="Synthetic verification failure",

    ):

        final.run_final_verification(

            seal_test=True,

        )


    assert not registry_path.exists()

    assert not readiness_path.exists()