
import copy

import json


import numpy as np

import pandas as pd

import pytest


from app.features.feature_pipeline import (
    build_features,
)


from ml.preprocessing.partition_config import (
    TRAIN,
    VALIDATION,

    CANDLE_INTERVAL,
    PREDICTION_HORIZON,
    WARMUP_CANDLES,

    expected_counts,
)


from ml.preprocessing.dataset_split import (
    select_partition,
)


from ml.preprocessing.leakage_audit import (
    synthetic_candles,
    classify_returns,
)


from ml.preprocessing.supervised_config import (
    MODEL_FEATURE_COLUMNS,
    SUPERVISED_COLUMNS,

    TIMESTAMP_DTYPE,
    TARGET_DTYPE,

    MANIFEST_FILENAME,

    AUDIT_VERSION,
    FEATURE_VERSION,
    LABEL_VERSION,
    PARTITION_VERSION,

    EXPECTED_TRAIN_CLASS_COUNTS,
)


from ml.preprocessing.supervised_dataset import (
    build_supervised,
    validate_supervised,
    extract_xy,
    write_supervised,
    verify_supervised,
    verify_physical_parquet,
)


from ml.preprocessing.explore_supervised import (
    validate_audit_report,
)


# ============================================================
# Synthetic Source Data
# ============================================================


@pytest.fixture(scope="module")
def source_data():

    # Supply sufficient earlier historical context.
    # All generated prices and volumes are artificial.

    context_start = (

        VALIDATION.start

        - (WARMUP_CANDLES - 1) * CANDLE_INTERVAL

    )


    context = synthetic_candles(

        context_start,

        VALIDATION.candle_count + WARMUP_CANDLES - 1,

    )


    features = build_features(context)


    candles = select_partition(

        context,

        VALIDATION,

    )


    # Construct synthetic prediction labels.

    horizon = 15


    close = candles["close"].to_numpy()


    opens = (

        candles["open_time"]

        .iloc[:-horizon]

        .reset_index(drop=True)

    )


    reference = close[:-horizon]

    future = close[horizon:]


    returns = future / reference - 1.0


    ids = classify_returns(returns)


    names = np.array([

        "DOWN",

        "NEUTRAL",

        "UP",

    ])


    labels = pd.DataFrame({

        "open_time": opens,

        "prediction_time": (

            opens + CANDLE_INTERVAL

        ),

        "target_time": (

            opens

            + CANDLE_INTERVAL

            + PREDICTION_HORIZON

        ),

        "reference_close": reference,

        "future_close": future,

        "future_return": returns,

        "label": names[ids],

        "label_id": ids,

    })


    return candles, features, labels


# ============================================================
# Valid Supervised Dataset Fixture
# ============================================================


@pytest.fixture(scope="module")
def supervised(source_data):

    candles, features, labels = source_data


    return build_supervised(

        candles,

        features,

        labels,

        VALIDATION,

    )


# ============================================================
# Configuration Verification
# ============================================================


def test_supervised_schema():

    assert len(MODEL_FEATURE_COLUMNS) == 28

    assert len(SUPERVISED_COLUMNS) == 32


    assert len(set(SUPERVISED_COLUMNS)) == 32


    assert SUPERVISED_COLUMNS[:3] == (

        "open_time",

        "prediction_time",

        "target_time",

    )


    assert SUPERVISED_COLUMNS[-1] == "label_id"


# ============================================================
# Successful Supervised Construction
# ============================================================


def test_valid_supervised(
    supervised,
    source_data,
):

    _, features, labels = source_data


    assert supervised.shape == (

        131025,

        32,

    )


    assert tuple(
        supervised.columns
    ) == SUPERVISED_COLUMNS


    assert supervised["open_time"].iloc[0] == (

        VALIDATION.start

    )


    assert supervised["target_time"].iloc[-1] == (

        VALIDATION.end

    )


    assert supervised["label_id"].dtype == np.dtype(

        TARGET_DTYPE

    )


    assert str(
        supervised["open_time"].dtype
    ) == TIMESTAMP_DTYPE


    # Feature values must not change during the join.

    np.testing.assert_array_equal(

        supervised[list(MODEL_FEATURE_COLUMNS)].to_numpy(),

        features[list(MODEL_FEATURE_COLUMNS)]
        .iloc[:-15]
        .to_numpy(),

    )


    np.testing.assert_array_equal(

        supervised["label_id"].to_numpy(),

        labels["label_id"].to_numpy(),

    )


# ============================================================
# Reject Corrupted Supervised Datasets
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "missing_row",

        "incorrect_dtype",

        "extra_column",

        "column_order",

        "missing_value",

        "non_finite",

        "invalid_target",

        "incorrect_target_time",

    ],

)
def test_invalid_supervised(
    supervised,
    problem,
):

    frame = supervised.copy()


    column = MODEL_FEATURE_COLUMNS[0]


    if problem == "missing_row":

        frame = frame.iloc[1:]


    elif problem == "incorrect_dtype":

        frame[column] = frame[column].astype(
            "float32"
        )


    elif problem == "extra_column":

        frame["future_return"] = 0.01


    elif problem == "column_order":

        columns = list(frame.columns)


        columns[3], columns[4] = (

            columns[4],

            columns[3],

        )


        frame = frame[columns]


    elif problem == "missing_value":

        frame.loc[0, column] = np.nan


    elif problem == "non_finite":

        frame.loc[0, column] = np.inf


    elif problem == "invalid_target":

        frame.loc[0, "label_id"] = 3


    elif problem == "incorrect_target_time":

        frame.loc[0, "target_time"] += (

            CANDLE_INTERVAL

        )


    with pytest.raises(ValueError):

        validate_supervised(

            frame,

            VALIDATION,

        )


# ============================================================
# Reject Invalid Feature and Label Sources
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "missing_feature",

        "missing_label",

        "shifted_label",

        "corrupted_return",

        "forbidden_feature",

    ],

)
def test_invalid_sources(
    source_data,
    problem,
):

    candles, features, labels = source_data


    features = features.copy()

    labels = labels.copy()


    if problem == "missing_feature":

        features = features.iloc[1:]


    elif problem == "missing_label":

        labels = labels.iloc[:-1]


    elif problem == "shifted_label":

        labels["open_time"] += (

            CANDLE_INTERVAL

        )


    elif problem == "corrupted_return":

        labels.loc[0, "future_return"] += 0.01


    elif problem == "forbidden_feature":

        features["future_close"] = 100.0


    with pytest.raises(ValueError):

        build_supervised(

            candles,

            features,

            labels,

            VALIDATION,

        )


# ============================================================
# Model Input and Target Extraction
# ============================================================


def test_extract_xy(supervised):

    X, y = extract_xy(

        supervised,

        VALIDATION,

    )


    assert X.shape == (

        131025,

        28,

    )


    assert y.shape == (

        131025,

    )


    assert tuple(X.columns) == MODEL_FEATURE_COLUMNS


    assert y.dtype == np.dtype("int8")


    forbidden = {

        "open_time",

        "prediction_time",

        "target_time",

        "future_close",

        "future_return",

        "label",

        "label_id",

    }


    assert forbidden.isdisjoint(X.columns)


    np.testing.assert_array_equal(

        y.to_numpy(),

        supervised["label_id"].to_numpy(),

    )


# ============================================================
# Synthetic Parquet Storage Fixture
# ============================================================


@pytest.fixture
def stored_dataset(
    supervised,
    tmp_path,
):

    filename = "synthetic_supervised.parquet"


    inputs = {

        "synthetic_test": True,

    }


    write_supervised(

        supervised,

        VALIDATION,

        tmp_path,

        filename,

        inputs,

    )


    return tmp_path, filename, inputs


# ============================================================
# Exact Storage Round Trip
# ============================================================


def test_storage_roundtrip(
    supervised,
    stored_dataset,
):

    directory, filename, inputs = stored_dataset


    restored, manifest = verify_supervised(

        VALIDATION,

        directory,

        filename,

        inputs,

        expected_frame=supervised,

    )


    pd.testing.assert_frame_equal(

        restored,

        supervised,

        check_exact=True,

    )


    assert manifest["rows"] == 131025


    assert manifest["compression"] == "zstd"


    assert "class_counts" not in manifest


    assert "majority_class_baseline" not in manifest


# ============================================================
# Reject Changed Input Provenance
# ============================================================


def test_changed_input_fingerprints(
    stored_dataset,
):

    directory, filename, _ = stored_dataset


    with pytest.raises(

        ValueError,

        match="provenance mismatch",

    ):

        verify_supervised(

            VALIDATION,

            directory,

            filename,

            {"synthetic_test": False},

        )


# ============================================================
# Reject Corrupted Manifest
# ============================================================


def test_corrupted_manifest(
    stored_dataset,
):

    directory, filename, inputs = stored_dataset


    manifest_path = (

        directory / MANIFEST_FILENAME

    )


    report = json.loads(

        manifest_path.read_text(
            encoding="utf-8"
        )

    )


    report["rows"] += 1


    manifest_path.write_text(

        json.dumps(report),

        encoding="utf-8",

    )


    with pytest.raises(

        ValueError,

        match="manifest mismatch",

    ):

        verify_supervised(

            VALIDATION,

            directory,

            filename,

            inputs,

        )


# ============================================================
# Reject Incorrect Parquet Compression
# ============================================================


def test_wrong_compression(
    supervised,
    tmp_path,
):

    path = tmp_path / "wrong_compression.parquet"


    supervised.head(3).to_parquet(

        path,

        engine="pyarrow",

        compression="snappy",

        index=False,

    )


    with pytest.raises(

        ValueError,

        match="compression",

    ):

        verify_physical_parquet(path)


# ============================================================
# Reject Corrupted Parquet Artifact
# ============================================================


def test_corrupted_artifact(
    stored_dataset,
):

    directory, filename, inputs = stored_dataset


    path = directory / filename


    with path.open("ab") as handle:

        handle.write(b"CORRUPTED")


    with pytest.raises(

        ValueError,

        match="fingerprint mismatch",

    ):

        verify_supervised(

            VALIDATION,

            directory,

            filename,

            inputs,

        )


# ============================================================
# Synthetic Leakage Audit Report Fixture
# ============================================================


@pytest.fixture
def audit_report():

    artifacts = {

        "training_features": {

            "bytes": 100,

            "sha256": "a" * 64,

        },

    }


    counts = expected_counts(TRAIN)


    report = {

        "audit_version": AUDIT_VERSION,

        "feature_version": FEATURE_VERSION,

        "label_version": LABEL_VERSION,

        "partition_version": PARTITION_VERSION,

        "status": "PASSED",

        "scope": {

            "actual_training_data_only": True,

            "actual_validation_prices_loaded": False,

            "actual_test_prices_loaded": False,

            "supervised_dataset_exported": False,

            "model_trained": False,

        },

        "artifact_loading": {

            "initial_fingerprints": (

                copy.deepcopy(artifacts)

            ),

        },

        "final_integrity": {

            "artifacts_unchanged": True,

            "source_and_implementation_unchanged": True,

            "final_fingerprints": (

                copy.deepcopy(artifacts)

            ),

        },

        "label_audit": {

            "verified_labels": counts["labels"],

            "target_boundary_violations": 0,

            "maximum_return_error": 0.0,

        },

        "alignment": {

            "aligned_rows": counts["supervised"],

            "model_input_shape": [

                counts["supervised"],

                28,

            ],

            "class_counts": dict(

                EXPECTED_TRAIN_CLASS_COUNTS

            ),

        },

        "policies": {

            "continuous_historical_context": True,

            "single_global_warmup": True,

            "fit_preprocessing_on_training_only": True,

            "feature_selection_on_development_data_only": True,

            "final_test_reserved_for_evaluation": True,

        },

    }


    return report, artifacts


# ============================================================
# Accept a Matching Successful Audit
# ============================================================


def test_valid_audit_report(audit_report):

    report, artifacts = audit_report


    validate_audit_report(

        report,

        artifacts,

    )


# ============================================================
# Reject Invalid Audit Authorization
# ============================================================


@pytest.mark.parametrize(

    "problem",

    [

        "failed_audit",

        "stale_fingerprint",

        "held_out_access",

        "incorrect_alignment",

        "invalid_policy",

    ],

)
def test_invalid_audit_report(
    audit_report,
    problem,
):

    report, artifacts = audit_report


    if problem == "failed_audit":

        report["status"] = "FAILED"


    elif problem == "stale_fingerprint":

        artifacts["training_features"]["sha256"] = (

            "b" * 64

        )


    elif problem == "held_out_access":

        report["scope"]["actual_test_prices_loaded"] = True


    elif problem == "incorrect_alignment":

        report["alignment"]["aligned_rows"] -= 1


    elif problem == "invalid_policy":

        report["policies"]["single_global_warmup"] = False


    with pytest.raises(ValueError):

        validate_audit_report(

            report,

            artifacts,

        )
