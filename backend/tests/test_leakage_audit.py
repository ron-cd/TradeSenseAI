
import numpy as np
import pandas as pd
import pytest


from app.features.feature_pipeline import (
    FEATURE_COLUMNS,
    build_features,
    extract_model_inputs,
)

from ml.preprocessing.partition_config import (
    DATA_START,
    CANDLE_INTERVAL,
    PREDICTION_HORIZON,
    WARMUP_CANDLES,
)

from ml.preprocessing.leakage_audit import (
    classify_returns,
    audit_labels,
    audit_alignment,
    audit_feature_causality,
    audit_partition_extension,
    diagnose_short_context,
    synthetic_candles,
)


# ============================================================
# Synthetic Fixtures
# ============================================================


@pytest.fixture(scope="module")
def candles():

    return synthetic_candles(
        DATA_START,
        2400,
    )


@pytest.fixture(scope="module")
def features(candles):

    return build_features(candles)


@pytest.fixture
def labels(candles):

    horizon = 15

    close = candles["close"].to_numpy()

    opens = candles["open_time"].iloc[:-horizon]


    reference = close[:-horizon]

    future = close[horizon:]

    returns = future / reference - 1.0


    ids = np.where(
        returns <= -0.003,
        0,
        np.where(
            returns >= 0.003,
            2,
            1,
        ),
    )


    names = np.array([
        "DOWN",
        "NEUTRAL",
        "UP",
    ])


    return pd.DataFrame({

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

    }).reset_index(drop=True)


@pytest.fixture
def plan(candles):

    positions = np.arange(len(candles))

    feature_ok = (
        positions >= WARMUP_CANDLES - 1
    )

    label_ok = (
        positions < len(candles) - 15
    )


    return pd.DataFrame({

        "open_time": candles["open_time"],

        "feature_eligible": feature_ok,

        "label_eligible": label_ok,

        "supervised_eligible": (
            feature_ok & label_ok
        ),

    })


# ============================================================
# Threshold Boundary Tests
# ============================================================


@pytest.mark.parametrize(
    "future_return, expected",
    [
        (-0.004, 0),

        (-0.003, 0),

        (-0.003 + 0.5e-12, 0),

        (-0.003 + 2e-12, 1),

        (0.0, 1),

        (0.003 - 2e-12, 1),

        (0.003 - 0.5e-12, 2),

        (0.003, 2),

        (0.004, 2),
    ],
)
def test_label_threshold(
    future_return,
    expected,
):

    actual = classify_returns([
        future_return,
    ])


    assert actual[0] == expected


# ============================================================
# Correct Label Reconstruction
# ============================================================


def test_valid_labels(candles, labels):

    result = audit_labels(
        candles,
        labels,
    )


    assert result["verified_labels"] == 2385

    assert result["excluded_tail_candles"] == 15

    assert result["target_boundary_violations"] == 0

    assert result["maximum_return_error"] == 0.0


    assert sum(
        result["class_counts"].values()
    ) == 2385


# ============================================================
# Deliberately Corrupted Labels
# ============================================================


@pytest.mark.parametrize(
    "problem",
    [
        "reference_close",
        "future_close",
        "future_return",
        "label",
        "label_id",
        "open_time",
        "prediction_time",
        "target_time",
        "drop",
        "duplicate",
    ],
)
def test_corrupted_labels(
    candles,
    labels,
    problem,
):

    changed = labels.copy()


    if problem == "reference_close":

        changed.loc[0, "reference_close"] += 1.0


    elif problem == "future_close":

        changed.loc[0, "future_close"] += 1.0


    elif problem == "future_return":

        changed.loc[0, "future_return"] += 0.01


    elif problem == "label":

        changed.loc[0, "label"] = "INVALID"


    elif problem == "label_id":

        changed.loc[0, "label_id"] = 9


    elif problem == "open_time":

        changed["open_time"] += CANDLE_INTERVAL


    elif problem == "prediction_time":

        changed["prediction_time"] += CANDLE_INTERVAL


    elif problem == "target_time":

        changed.loc[
            changed.index[-1],
            "target_time",
        ] += CANDLE_INTERVAL


    elif problem == "drop":

        changed = changed.iloc[:-1]


    elif problem == "duplicate":

        changed.loc[1, "open_time"] = (
            changed.loc[0, "open_time"]
        )


    with pytest.raises(ValueError):

        audit_labels(
            candles,
            changed,
        )


# ============================================================
# Correct Feature-Label Alignment
# ============================================================


def test_valid_alignment(
    features,
    labels,
    plan,
):

    result = audit_alignment(

        features,

        labels,

        plan,

        FEATURE_COLUMNS,

        extract_model_inputs,

    )


    assert result["feature_rows"] == 1401

    assert result["label_rows"] == 2385

    assert result["aligned_rows"] == 1386

    assert result["features_excluded"] == 15

    assert result["labels_excluded"] == 999

    assert result["model_input_shape"] == [
        1386,
        28,
    ]


# ============================================================
# Alignment Failure Detection
# ============================================================


@pytest.mark.parametrize(
    "problem",
    [
        "missing_feature",
        "shifted_feature",
        "missing_label",
        "extra_feature",
    ],
)
def test_invalid_alignment(
    features,
    labels,
    plan,
    problem,
):

    changed_features = features.copy()

    changed_labels = labels.copy()


    if problem == "missing_feature":

        changed_features = (
            changed_features.iloc[1:]
        )


    elif problem == "shifted_feature":

        changed_features["open_time"] += (
            CANDLE_INTERVAL
        )


    elif problem == "missing_label":

        changed_labels = (
            changed_labels.iloc[:-1]
        )


    elif problem == "extra_feature":

        changed_features["future_return"] = 0.1


    with pytest.raises(ValueError):

        audit_alignment(

            changed_features,

            changed_labels,

            plan,

            FEATURE_COLUMNS,

            extract_model_inputs,

        )


# ============================================================
# Forbidden Model Inputs
# ============================================================


@pytest.mark.parametrize(
    "column",
    [
        "future_return",
        "future_close",
        "label_id",
        "target_time",
    ],
)
def test_forbidden_inputs(
    features,
    column,
):

    contaminated = features.copy()


    contaminated[column] = 1.0


    with pytest.raises(
        (ValueError, TypeError)
    ):

        extract_model_inputs(
            contaminated
        )


# ============================================================
# Real Feature Engine Causality
# ============================================================


def test_feature_causality(candles):

    result = audit_feature_causality(

        candles,

        build_features,

        FEATURE_COLUMNS,

        cutoff_positions=[
            999,
            1599,
        ],

    )


    assert len(result) == 2


    assert all(
        item["later_features_changed"]
        for item in result
    )


# ============================================================
# Intentionally Noncausal Feature Builder
# ============================================================


def test_detect_noncausal_builder(candles):

    def noncausal_builder(frame):

        result = build_features(frame)


        # Deliberately introduce a global calculation
        # that depends on future candle prices.

        result["rsi_14"] += float(
            frame["close"].mean()
        )


        return result


    with pytest.raises(
        ValueError,
        match="feature comparison failed",
    ):

        audit_feature_causality(

            candles,

            noncausal_builder,

            FEATURE_COLUMNS,

            cutoff_positions=[1599],

        )


# ============================================================
# Synthetic Partition Continuation
# ============================================================


def test_partition_extension(
    candles,
    features,
):

    future_start = (

        candles["open_time"].iloc[-1]

        + CANDLE_INTERVAL

    )


    future = synthetic_candles(
        future_start,
        64,
        base_price=120.0,
    )


    result = audit_partition_extension(

        candles,

        features,

        future,

        build_features,

        FEATURE_COLUMNS,

    )


    assert result["rows"] == len(features)

    assert result["synthetic_future_rows"] == 64


# ============================================================
# Short Historical Context Diagnostic
# ============================================================


def test_short_context(
    candles,
    features,
):

    results = diagnose_short_context(

        candles,

        features,

        build_features,

        FEATURE_COLUMNS,

        checkpoints=[2399],

        context_lengths=[
            1000,
            2000,
        ],

    )


    assert len(results) == 2


    for result in results:

        errors = result["absolute_errors"]


        assert len(errors) == 28


        assert all(
            np.isfinite(error)
            and error >= 0

            for error in errors.values()
        )
