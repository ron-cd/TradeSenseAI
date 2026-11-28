
from datetime import (
    datetime,
    timedelta,
    timezone,
)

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
    partition_for,
    prediction_window,

    label_eligible,
    feature_eligible,
    supervised_eligible,

    expected_counts,
    require_minute_utc,
)


# ============================================================
# Expected Dataset Counts
# ============================================================


@pytest.mark.parametrize(
    "partition, expected",
    [
        (
            TRAIN,
            (743040, 742041, 743025, 742026),
        ),

        (
            VALIDATION,
            (131040, 131040, 131025, 131025),
        ),

        (
            TEST,
            (177120, 177120, 177105, 177105),
        ),
    ],
)
def test_expected_counts(partition, expected):

    actual = expected_counts(partition)

    assert tuple(actual.values()) == expected


# ============================================================
# Complete Dataset Coverage
# ============================================================


def test_partitions_cover_dataset():

    assert TRAIN.start == DATA_START

    assert TRAIN.end == VALIDATION.start

    assert VALIDATION.end == TEST.start

    assert TEST.end == DATA_END


    total = sum(
        partition.candle_count
        for partition in PARTITIONS
    )


    assert total == 1_051_200


# ============================================================
# Inclusive and Exclusive Boundaries
# ============================================================


@pytest.mark.parametrize(
    "partition",
    PARTITIONS,
)
def test_half_open_boundaries(partition):

    assert (
        partition_for(partition.start)
        == partition
    )


    last_candle = (
        partition.end - CANDLE_INTERVAL
    )


    assert (
        partition_for(last_candle)
        == partition
    )


    assert not partition.contains(
        partition.end
    )


    assert not partition.contains(
        partition.start - CANDLE_INTERVAL
    )


# ============================================================
# Reject Out-of-Coverage Timestamps
# ============================================================


@pytest.mark.parametrize(
    "time",
    [
        DATA_START - CANDLE_INTERVAL,
        DATA_END,
    ],
)
def test_outside_coverage(time):

    with pytest.raises(ValueError):

        partition_for(time)


# ============================================================
# Label Horizon Boundary Protection
# ============================================================


@pytest.mark.parametrize(
    "partition",
    PARTITIONS,
)
def test_label_boundary(partition):

    last = (
        partition.end
        - timedelta(minutes=16)
    )


    prediction, target = prediction_window(
        last
    )


    assert prediction == (
        partition.end
        - timedelta(minutes=15)
    )


    assert target == partition.end


    assert label_eligible(
        last,
        partition,
    )


    # All final 15 candles must be excluded
    # from the partition's prediction labels.

    for minutes in range(1, 16):

        invalid_open_time = (
            partition.end
            - timedelta(minutes=minutes)
        )


        assert not label_eligible(
            invalid_open_time,
            partition,
        )


    assert not label_eligible(
        partition.start - CANDLE_INTERVAL,
        partition,
    )


    assert not label_eligible(
        partition.end,
        partition,
    )


# ============================================================
# Prediction Timeline
# ============================================================


def test_prediction_timeline():

    prediction, target = prediction_window(
        DATA_START
    )


    assert prediction == (
        DATA_START
        + timedelta(minutes=1)
    )


    assert target == (
        DATA_START
        + timedelta(minutes=16)
    )


    assert target - prediction == (
        timedelta(minutes=15)
    )


# ============================================================
# Global Warm-up Policy
# ============================================================


def test_global_warmup():

    expected_first = datetime(
        2024, 11, 1,
        16, 39,
        tzinfo=timezone.utc,
    )


    assert FIRST_READY_OPEN == expected_first


    assert not feature_eligible(
        FIRST_READY_OPEN - CANDLE_INTERVAL,
        TRAIN,
    )


    assert feature_eligible(
        FIRST_READY_OPEN,
        TRAIN,
    )


    assert supervised_eligible(
        FIRST_READY_OPEN,
        TRAIN,
    )


# ============================================================
# No Repeated Partition Warm-up
# ============================================================


@pytest.mark.parametrize(
    "partition",
    [
        VALIDATION,
        TEST,
    ],
)
def test_no_new_warmup(partition):

    assert feature_eligible(
        partition.start,
        partition,
    )


    assert supervised_eligible(
        partition.start,
        partition,
    )


# ============================================================
# Valid Features Without Future Labels
# ============================================================


@pytest.mark.parametrize(
    "partition",
    PARTITIONS,
)
def test_final_features_without_labels(partition):

    last = (
        partition.end - CANDLE_INTERVAL
    )


    assert feature_eligible(
        last,
        partition,
    )


    assert not supervised_eligible(
        last,
        partition,
    )


# ============================================================
# Invalid Timestamp Handling
# ============================================================


@pytest.mark.parametrize(
    "time",
    [
        DATA_START.replace(tzinfo=None),

        DATA_START.astimezone(
            timezone(
                timedelta(hours=8)
            )
        ),

        DATA_START + timedelta(seconds=1),

        DATA_START + timedelta(microseconds=1),
    ],
)
def test_invalid_timestamps(time):

    with pytest.raises(ValueError):

        require_minute_utc(time)


# ============================================================
# Invalid Timestamp Type
# ============================================================


def test_wrong_timestamp_type():

    with pytest.raises(TypeError):

        require_minute_utc(
            "2024-11-01"
        )


# ============================================================
# Invalid Partition Configuration
# ============================================================


def test_invalid_partition():

    with pytest.raises(ValueError):

        Partition(
            "invalid",
            DATA_START,
            DATA_START,
        )
