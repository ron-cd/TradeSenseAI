import json


import numpy as np

import pandas as pd

import pytest


from app.features.feature_pipeline import (
    build_features,
    FEATURE_COLUMNS,
)


from ml.preprocessing.partition_config import (
    DATA_START,
    CANDLE_INTERVAL,

    TRAIN,
    VALIDATION,
    TEST,

    expected_counts,
)


from ml.preprocessing.dataset_split import (
    select_partition,
)


from ml.preprocessing.feature_storage import (
    fingerprint,
)


from ml.preprocessing.leakage_audit import (
    synthetic_candles,
)


from ml.preprocessing.supervised_config import (
    SUPERVISED_COLUMNS,
    MANIFEST_FILENAME,
)


from ml.preprocessing.supervised_dataset import (
    write_supervised,
    verify_supervised,
)


from ml.preprocessing.heldout_dataset import (
    require_seal_access,

    expected_context_rows,
    validate_context,

    build_partition_labels,
    require_exact_features,
    build_heldout,
)


from ml.preprocessing import explore_heldout


# ============================================================
# Approved Monthly Source Selection
# ============================================================


@pytest.mark.parametrize(

    "partition, count, last_month",

    [

        (VALIDATION, 20, "2026-06"),

        (TEST, 24, "2026-10"),

    ],

)
def test_required_months(
    partition,
    count,
    last_month,
):

    months = explore_heldout.required_months(

        partition

    )


    assert len(months) == count


    assert months[0] == "2024-11"


    assert months[-1] == last_month


# ============================================================
# Reject Invalid Test Access
# ============================================================


@pytest.mark.parametrize(

    "partition, seal_test, error",

    [

        (TEST, False, PermissionError),

        (VALIDATION, True, ValueError),

        (TRAIN, False, ValueError),

    ],

)
def test_invalid_seal_access(
    partition,
    seal_test,
    error,
):

    with pytest.raises(error):

        require_seal_access(

            partition,

            seal_test=seal_test,

        )


# ============================================================
# Accept Approved Construction Operations
# ============================================================


@pytest.mark.parametrize(

    "partition, seal_test",

    [

        (VALIDATION, False),

        (TEST, True),

    ],

)
def test_valid_seal_access(
    partition,
    seal_test,
):

    require_seal_access(

        partition,

        seal_test=seal_test,

    )


# ============================================================
# Development Loader Must Reject Test
# ============================================================


def test_development_loader_rejects_test():

    with pytest.raises(

        PermissionError,

        match="reserved",

    ):

        explore_heldout.load_development_xy(

            TEST

        )


# ============================================================
# Development Loader Routes Validation Correctly
# ============================================================


def test_development_loader_routes_validation(
    monkeypatch,
):

    expected = (

        object(),

        object(),

    )


    monkeypatch.setattr(

        explore_heldout,

        "load_validation_xy",

        lambda: expected,

    )


    actual = explore_heldout.load_development_xy(

        VALIDATION

    )


    assert actual is expected


# ============================================================
# Synthetic Processed Manifest Fixture
# ============================================================


@pytest.fixture
def source_manifest(tmp_path):

    records = []


    validation_months = (

        explore_heldout.required_months(

            VALIDATION

        )

    )


    for month in explore_heldout.required_months(TEST):

        filename = (

            f"candles_{month}.parquet"

        )


        path = tmp_path / filename


        start = pd.Timestamp(

            f"{month}-01",

            tz="UTC",

        )


        end = (

            start

            + pd.offsets.MonthBegin(1)

        )


        count = int(

            (end - start)

            // CANDLE_INTERVAL

        )


        if month in validation_months:

            # These are synthetic bytes used only to
            # test fingerprint and file selection logic.
            # They are not real Parquet datasets.

            path.write_bytes(

                f"synthetic-{month}".encode("utf-8")

            )


            info = fingerprint(path)


        else:

            # Test-period manifest entries exist,
            # but their source files do not.

            info = {

                "bytes": 100,

                "sha256": "a" * 64,

            }


        records.append({

            "period": month,

            "filename": filename,

            "candle_count": count,

            "size_bytes": info["bytes"],

            "sha256": info["sha256"],

        })


    manifest_path = (

        tmp_path

        / "processed_manifest.json"

    )


    manifest_path.write_text(

        json.dumps({"files": records}),

        encoding="utf-8",

    )


    return tmp_path


# ============================================================
# Validation Does Not Require Test Source Files
# ============================================================


def test_validation_source_selection(
    source_manifest,
):

    paths, provenance = (

        explore_heldout.verified_month_paths(

            source_manifest,

            VALIDATION,

        )

    )


    assert len(paths) == 20


    assert paths[0].name == (

        "candles_2024-11.parquet"

    )


    assert paths[-1].name == (

        "candles_2026-06.parquet"

    )


    assert len(

        provenance["source_files"]

    ) == 20


    assert (

        "candles_2026-07.parquet"

        not in provenance["source_files"]

    )


# ============================================================
# Test Requires Its Complete Source Coverage
# ============================================================


def test_missing_test_source(
    source_manifest,
):

    with pytest.raises(FileNotFoundError):

        explore_heldout.verified_month_paths(

            source_manifest,

            TEST,

        )


# ============================================================
# Reject Changed Monthly Source Fingerprint
# ============================================================


def test_changed_monthly_source(
    source_manifest,
):

    path = (

        source_manifest

        / "candles_2026-04.parquet"

    )


    path.write_bytes(

        b"CHANGED"

    )


    with pytest.raises(

        ValueError,

        match="fingerprint mismatch",

    ):

        explore_heldout.verified_month_paths(

            source_manifest,

            VALIDATION,

        )


# ============================================================
# Reject Incorrect Source Manifest Counts
# ============================================================


def test_invalid_manifest_count(
    source_manifest,
):

    path = (

        source_manifest

        / "processed_manifest.json"

    )


    manifest = json.loads(

        path.read_text(encoding="utf-8")

    )


    manifest["files"][0]["candle_count"] -= 1


    path.write_text(

        json.dumps(manifest),

        encoding="utf-8",

    )


    with pytest.raises(

        ValueError,

        match="manifest count mismatch",

    ):

        explore_heldout.verified_month_paths(

            source_manifest,

            VALIDATION,

        )


# ============================================================
# Reject Unexpected File List Before Reading
# ============================================================


def test_invalid_read_context_paths(
    source_manifest,
):

    with pytest.raises(

        ValueError,

        match="file selection",

    ):

        explore_heldout.read_context(

            [

                source_manifest

                / "candles_2026-07.parquet"

            ],

            VALIDATION,

        )


# ============================================================
# Complete Synthetic Historical Context
# ============================================================


@pytest.fixture(scope="module")
def full_context():

    return synthetic_candles(

        DATA_START,

        expected_context_rows(TEST),

    )


# ============================================================
# Reference Synthetic Training Features
# ============================================================


@pytest.fixture(scope="module")
def training_features(full_context):

    train = select_partition(

        full_context,

        TRAIN,

    )


    return build_features(train)


# ============================================================
# Reject Incorrect Historical Context
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "missing_earlier_history",

        "extra_future_history",

    ],

)
def test_invalid_context(
    full_context,
    problem,
):

    if problem == "missing_earlier_history":

        context = select_partition(

            full_context,

            VALIDATION,

        )


    else:

        context = full_context


    with pytest.raises(

        ValueError,

        match="context",

    ):

        validate_context(

            context,

            VALIDATION,

        )


# ============================================================
# Partition-Specific Label Verification
# ============================================================


@pytest.mark.parametrize(

    "partition",

    [

        VALIDATION,

        TEST,

    ],

)
def test_partition_labels(
    full_context,
    partition,
):

    candles = select_partition(

        full_context,

        partition,

    )


    labels = build_partition_labels(

        candles,

        partition,

    )


    expected = expected_counts(partition)


    assert len(labels) == expected["labels"]


    assert len(candles) - len(labels) == 15


    assert labels["open_time"].iloc[0] == (

        partition.start

    )


    assert labels["open_time"].iloc[-1] == (

        partition.end

        - 16 * CANDLE_INTERVAL

    )


    assert labels["target_time"].iloc[-1] == (

        partition.end

    )


    assert (

        labels["target_time"]

        <= partition.end

    ).all()


    np.testing.assert_array_equal(

        labels["reference_close"].to_numpy(),

        candles["close"].iloc[:-15].to_numpy(),

    )


    np.testing.assert_array_equal(

        labels["future_close"].to_numpy(),

        candles["close"].iloc[15:].to_numpy(),

    )


# ============================================================
# Reject Incorrect Label Source Partition
# ============================================================


def test_wrong_label_context(full_context):

    with pytest.raises(

        ValueError,

        match="partition candle count",

    ):

        build_partition_labels(

            full_context,

            VALIDATION,

        )


# ============================================================
# Complete Synthetic Held-Out Construction Fixture
# ============================================================


@pytest.fixture(

    scope="module",

    params=[

        VALIDATION,

        TEST,

    ],

    ids=[

        "validation",

        "test",

    ],

)
def constructed_dataset(
    request,
    full_context,
    training_features,
):

    partition = request.param


    context = full_context.iloc[

        :expected_context_rows(partition)

    ]


    frame, evidence = build_heldout(

        context,

        partition,

        training_features,

        seal_test=(partition == TEST),

    )


    return partition, frame, evidence


# ============================================================
# Successful Continuous Held-Out Construction
# ============================================================


def test_heldout_construction(
    constructed_dataset,
):

    partition, frame, evidence = (

        constructed_dataset

    )


    counts = expected_counts(partition)


    assert frame.shape == (

        counts["supervised"],

        32,

    )


    assert tuple(frame.columns) == (

        SUPERVISED_COLUMNS

    )


    assert frame["open_time"].iloc[0] == (

        partition.start

    )


    assert frame["target_time"].iloc[-1] == (

        partition.end

    )


    assert evidence["ready_features"] == (

        counts["features"]

    )


    assert evidence[

        "additional_warmup_exclusions"

    ] == 0


    assert evidence[

        "label_boundary_exclusions"

    ] == 15


    assert evidence[

        "target_boundary_violations"

    ] == 0


    training = evidence[

        "training_feature_reproducibility"

    ]


    assert training["rows"] == 742041


    assert training["maximum_absolute_error"] == 0.0


    if partition == TEST:

        validation = evidence[

            "validation_feature_reproducibility"

        ]


        assert validation["rows"] == 131040


        assert (

            validation["maximum_absolute_error"]

            == 0.0

        )


# ============================================================
# Reject Changed Earlier Feature Values
# ============================================================


def test_changed_historical_features(
    training_features,
):

    expected = training_features.head(3).copy()


    actual = expected.copy()


    actual.loc[

        actual.index[0],

        FEATURE_COLUMNS[0],

    ] += 1.0


    with pytest.raises(ValueError):

        require_exact_features(

            actual,

            expected,

            name="Synthetic historical comparison",

        )


# ============================================================
# Reject Statistical Fields in Held-Out Manifests
# ============================================================


@pytest.mark.parametrize(

    "manifest",

    [

        {"class_counts": {}},

        {"majority_class_baseline": 0.9},

        {

            "nested": {

                "feature_statistics": {}

            }

        },

    ],

)
def test_prohibited_manifest_statistics(
    manifest,
):

    with pytest.raises(

        ValueError,

        match="prohibited statistical fields",

    ):

        explore_heldout.require_private_manifest(

            manifest

        )


# ============================================================
# Accept Structural Metadata
# ============================================================


def test_private_manifest():

    manifest = {

        "partition": "test",

        "rows": 177105,

        "feature_count": 28,

        "artifact": {

            "bytes": 100,

            "sha256": "a" * 64,

        },

    }


    explore_heldout.require_private_manifest(

        manifest

    )


# ============================================================
# Public Construction Returns Metadata, Not Test Data
# ============================================================


def test_public_summary_does_not_return_data(
    monkeypatch,
):

    synthetic_frame = pd.DataFrame({

        "label_id": [0, 1, 2],

    })


    manifest = {

        "partition": "test",

        "rows": 177105,

        "columns": list(SUPERVISED_COLUMNS),

        "feature_count": 28,

        "first_open_time": "2026-07-01 00:00:00+00:00",

        "last_open_time": "2026-10-31 23:44:00+00:00",

        "last_target_time": "2026-11-01 00:00:00+00:00",

        "compression": "zstd",

        "artifact": {

            "bytes": 100,

            "sha256": "a" * 64,

        },

    }


    monkeypatch.setattr(

        explore_heldout,

        "_execute",

        lambda *args, **kwargs: (

            synthetic_frame,

            manifest,

            "VERIFIED",

            None,

        ),

    )


    result = explore_heldout.run_heldout(

        TEST,

        seal_test=True,

        verify_only=True,

    )


    assert result["partition"] == "test"


    assert result["rows"] == 177105


    assert "label_id" not in result


    assert "class_counts" not in result


    assert not any(

        isinstance(value, pd.DataFrame)

        for value in result.values()

    )


# ============================================================
# Exact Held-Out Parquet Round Trip
# ============================================================


def test_heldout_storage_roundtrip(
    constructed_dataset,
    tmp_path,
):

    partition, frame, _ = constructed_dataset


    filename = (

        f"{partition.name}_supervised.parquet"

    )


    inputs = {

        "synthetic_test": True,

    }


    write_supervised(

        frame,

        partition,

        tmp_path,

        filename,

        inputs,

    )


    restored, manifest = verify_supervised(

        partition,

        tmp_path,

        filename,

        inputs,

        expected_frame=frame,

    )


    pd.testing.assert_frame_equal(

        restored,

        frame,

        check_exact=True,

    )


    assert (

        tmp_path / MANIFEST_FILENAME

    ).is_file()


    explore_heldout.require_private_manifest(

        manifest

    )


    assert "class_counts" not in manifest


    assert "majority_class_baseline" not in manifest


# ============================================================
# Reject Unauthorized Test Access Before Any File I/O
# ============================================================


def test_access_denied_before_file_access(
    monkeypatch,
):

    def unexpected_access(*args, **kwargs):

        raise AssertionError(

            "File access should not occur."

        )


    monkeypatch.setattr(

        explore_heldout,

        "capture_inputs",

        unexpected_access,

    )


    with pytest.raises(PermissionError):

        explore_heldout.run_heldout(

            TEST,

            seal_test=False,

        )