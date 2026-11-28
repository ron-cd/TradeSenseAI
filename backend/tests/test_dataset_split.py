
from datetime import timedelta

import pandas as pd
import pytest


from ml.preprocessing.partition_config import (
    CANDLE_INTERVAL,
    DATA_START,
    DATA_END,
    FIRST_READY_OPEN,
    PARTITIONS,
    TRAIN,
    VALIDATION,
    TEST,
    Partition,
    expected_counts,
)


from ml.preprocessing.dataset_split import (
    validate_timeline,
    select_partition,
    select_historical_context,
    build_partition_plan,
    verify_feature_timestamps,
)


# ============================================================
# Synthetic Timestamp Fixtures
# ============================================================


@pytest.fixture(scope="module")
def timeline():

    return pd.DataFrame({

        "open_time": pd.date_range(
            DATA_START,
            DATA_END,
            freq="min",
            inclusive="left",
        ),

    })


def small_timeline():

    return pd.DataFrame({

        "open_time": pd.date_range(
            DATA_START,
            periods=5,
            freq="min",
        ),

    })


# ============================================================
# Complete Partition Selection
# ============================================================


@pytest.mark.parametrize(
    "partition",
    PARTITIONS,
)
def test_select_partition(timeline, partition):

    selected = select_partition(
        timeline,
        partition,
    )


    assert len(selected) == partition.candle_count


    assert selected["open_time"].iloc[0] == (
        partition.start
    )


    assert selected["open_time"].iloc[-1] == (
        partition.end - CANDLE_INTERVAL
    )


# ============================================================
# Continuous Batch Historical Context
# ============================================================


@pytest.mark.parametrize(
    "partition, count",
    [
        (TRAIN, 743040),

        (VALIDATION, 874080),

        (TEST, 1051200),
    ],
)
def test_batch_context(
    timeline,
    partition,
    count,
):

    context = select_historical_context(
        timeline,
        partition,
    )


    assert len(context) == count


    assert context["open_time"].iloc[0] == (
        DATA_START
    )


    assert context["open_time"].iloc[-1] == (
        partition.end - CANDLE_INTERVAL
    )


# ============================================================
# Prediction-Specific Context
# ============================================================


@pytest.mark.parametrize(
    "partition",
    PARTITIONS,
)
def test_prediction_context(
    timeline,
    partition,
):

    cutoff = (
        partition.start
        + timedelta(minutes=7)
    )


    context = select_historical_context(
        timeline,
        partition,
        through_open=cutoff,
    )


    assert context["open_time"].iloc[-1] == cutoff


    assert (
        context["open_time"] <= cutoff
    ).all()


    assert len(context) == (
        (cutoff - DATA_START)
        // CANDLE_INTERVAL
        + 1
    )


# ============================================================
# Invalid Historical Cutoffs
# ============================================================


@pytest.mark.parametrize(
    "cutoff",
    [
        VALIDATION.start - CANDLE_INTERVAL,

        VALIDATION.end,
    ],
)
def test_invalid_cutoff(timeline, cutoff):

    with pytest.raises(
        ValueError,
        match="Cutoff outside",
    ):

        select_historical_context(
            timeline,
            VALIDATION,
            through_open=cutoff,
        )


# ============================================================
# Incomplete Partition Rejection
# ============================================================


def test_incomplete_partition(timeline):

    with pytest.raises(
        ValueError,
        match="coverage",
    ):

        select_partition(
            timeline.iloc[1:],
            TRAIN,
        )


# ============================================================
# Missing Historical Context
# ============================================================


def test_missing_historical_context(timeline):

    validation = select_partition(
        timeline,
        VALIDATION,
    )


    with pytest.raises(
        ValueError,
        match="coverage",
    ):

        select_historical_context(
            validation,
            VALIDATION,
        )


# ============================================================
# Unavailable Future Cutoff
# ============================================================


def test_unavailable_cutoff(timeline):

    train = select_partition(
        timeline,
        TRAIN,
    )


    with pytest.raises(
        ValueError,
        match="coverage",
    ):

        select_historical_context(
            train,
            VALIDATION,
            through_open=VALIDATION.start,
        )


# ============================================================
# Unapproved Partition Rejection
# ============================================================


def test_unapproved_partition(timeline):

    other = Partition(
        "other",
        TRAIN.start,
        TRAIN.end,
    )


    with pytest.raises(
        ValueError,
        match="Unapproved",
    ):

        select_partition(
            timeline,
            other,
        )


# ============================================================
# Partition Plans and Eligibility Masks
# ============================================================


@pytest.mark.parametrize(
    "partition",
    PARTITIONS,
)
def test_partition_plan(
    timeline,
    partition,
):

    plan = build_partition_plan(
        timeline,
        partition,
    )


    counts = expected_counts(partition)


    assert len(plan) == counts["candles"]


    assert (
        plan["feature_eligible"].sum()
        == counts["features"]
    )


    assert (
        plan["label_eligible"].sum()
        == counts["labels"]
    )


    assert (
        plan["supervised_eligible"].sum()
        == counts["supervised"]
    )


    # Verify prediction timestamps.

    assert (
        plan["prediction_time"]
        - plan["open_time"]
        == CANDLE_INTERVAL
    ).all()


    # Verify the 15-minute target horizon.

    assert (
        plan["target_time"]
        - plan["prediction_time"]
        == timedelta(minutes=15)
    ).all()


    # Verify the last eligible label.

    labels = plan.loc[
        plan["label_eligible"]
    ]


    assert (
        labels["target_time"].iloc[-1]
        == partition.end
    )


    assert (
        labels["open_time"].iloc[-1]
        == partition.end - timedelta(minutes=16)
    )


    # The final 15 candles remain valid features,
    # but they cannot receive partition-safe labels.

    assert not (
        plan["label_eligible"]
        .tail(15)
        .any()
    )


    assert (
        plan["feature_eligible"]
        .tail(15)
        .all()
    )


    # Validation and test should not repeat warm-up.

    assert (
        plan["feature_eligible"].iloc[0]
        == (partition != TRAIN)
    )


    # Verify the supervised eligibility intersection.

    assert (
        plan["supervised_eligible"]
        == (
            plan["feature_eligible"]
            & plan["label_eligible"]
        )
    ).all()


    verify_feature_timestamps(
        plan.loc[plan["feature_eligible"]],
        partition,
    )


# ============================================================
# Global Training Warm-up
# ============================================================


def test_training_warmup(timeline):

    plan = build_partition_plan(
        timeline,
        TRAIN,
    )


    assert not (
        plan["feature_eligible"]
        .iloc[:999]
        .any()
    )


    assert (
        plan["feature_eligible"]
        .iloc[999:]
        .all()
    )


    assert (
        plan["open_time"].iloc[999]
        == FIRST_READY_OPEN
    )


# ============================================================
# Incorrect Feature Timestamp Coverage
# ============================================================


def test_feature_timestamp_rejection(timeline):

    train = select_partition(
        timeline,
        TRAIN,
    )


    # Reject a feature frame that has not removed warm-up.

    with pytest.raises(
        ValueError,
        match="coverage",
    ):

        verify_feature_timestamps(
            train,
            TRAIN,
        )


    # Reject a feature frame that removes too many rows.

    with pytest.raises(
        ValueError,
        match="coverage",
    ):

        verify_feature_timestamps(
            train.iloc[1000:],
            TRAIN,
        )


# ============================================================
# Metadata-Only Partition Plan
# ============================================================


def test_no_price_or_target_columns_in_plan(timeline):

    train = select_partition(
        timeline,
        TRAIN,
    )


    # Deliberately introduce unrelated columns.

    train["close"] = 100.0

    train["future_return"] = 0.5

    train["label_id"] = 2


    plan = build_partition_plan(
        train,
        TRAIN,
    )


    assert list(plan.columns) == [

        "open_time",

        "prediction_time",

        "target_time",

        "feature_eligible",

        "label_eligible",

        "supervised_eligible",

    ]


# ============================================================
# Future-Data Context Protection
# ============================================================


def test_future_changes_do_not_enter_context(timeline):

    frame = timeline.copy()

    frame["close"] = 100.0


    cutoff = (
        DATA_START
        + timedelta(minutes=1000)
    )


    original = select_historical_context(
        frame,
        TRAIN,
        through_open=cutoff,
    )


    # Modify only future observations.

    frame.loc[
        frame["open_time"] > cutoff,
        "close",
    ] = 999.0


    changed = select_historical_context(
        frame,
        TRAIN,
        through_open=cutoff,
    )


    # The allowed historical context must remain identical.

    pd.testing.assert_frame_equal(
        original,
        changed,
        check_exact=True,
    )


    # Confirm that the returned context is independent
    # of the original DataFrame.

    changed.loc[0, "close"] = 1.0


    assert frame["close"].iloc[0] == 100.0


# ============================================================
# Invalid Timeline Conditions
# ============================================================


@pytest.mark.parametrize(
    "problem",
    [
        "empty",
        "missing_column",
        "duplicate_column",
        "missing_time",
        "duplicate_time",
        "out_of_order",
        "gap",
        "naive",
        "non_utc",
        "off_minute",
        "outside_coverage",
        "string_time",
    ],
)
def test_invalid_timeline(problem):

    frame = small_timeline()


    if problem == "empty":

        frame = frame.iloc[:0]


    elif problem == "missing_column":

        frame = frame.rename(
            columns={"open_time": "time"}
        )


    elif problem == "duplicate_column":

        frame = pd.concat(
            [frame, frame],
            axis=1,
        )


    elif problem == "missing_time":

        frame.loc[0, "open_time"] = pd.NaT


    elif problem == "duplicate_time":

        frame.loc[1, "open_time"] = (
            frame.loc[0, "open_time"]
        )


    elif problem == "out_of_order":

        frame = frame.iloc[::-1]


    elif problem == "gap":

        frame = frame.drop(index=2)


    elif problem == "naive":

        frame["open_time"] = (
            frame["open_time"]
            .dt.tz_localize(None)
        )


    elif problem == "non_utc":

        frame["open_time"] = (
            frame["open_time"]
            .dt.tz_convert("Asia/Manila")
        )


    elif problem == "off_minute":

        frame["open_time"] += (
            timedelta(seconds=1)
        )


    elif problem == "outside_coverage":

        frame["open_time"] -= CANDLE_INTERVAL


    elif problem == "string_time":

        frame["open_time"] = (
            frame["open_time"]
            .astype(str)
        )


    with pytest.raises(ValueError):

        validate_timeline(frame)


# ============================================================
# Invalid Input Type
# ============================================================


def test_wrong_type():

    with pytest.raises(TypeError):

        validate_timeline([])


# ============================================================
# Timestamp Precision Compatibility
# ============================================================


@pytest.mark.parametrize(
    "unit",
    ["us", "ns"],
)
def test_timestamp_precision(unit):

    frame = small_timeline()


    frame["open_time"] = (
        frame["open_time"]
        .dt.as_unit(unit)
    )


    validate_timeline(frame)
