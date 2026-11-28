
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


# ============================================================
# Partition Configuration
# ============================================================


UTC = timezone.utc

CANDLE_INTERVAL = timedelta(minutes=1)

PREDICTION_HORIZON = timedelta(minutes=15)

WARMUP_CANDLES = 1_000

PARTITION_VERSION = "partition-v1"


DATA_START = datetime(
    2024, 11, 1,
    tzinfo=UTC,
)

DATA_END = datetime(
    2026, 11, 1,
    tzinfo=UTC,
)


FIRST_READY_OPEN = (
    DATA_START
    + (WARMUP_CANDLES - 1) * CANDLE_INTERVAL
)


# ============================================================
# Timestamp Validation
# ============================================================


def require_minute_utc(value):
    """Validate and normalize a UTC minute timestamp."""

    if not isinstance(value, datetime):

        raise TypeError(
            "Expected a datetime."
        )


    if value.utcoffset() != timedelta(0):

        raise ValueError(
            "Timestamp must be UTC-aware."
        )


    if (
        value.second
        or value.microsecond
        or getattr(value, "nanosecond", 0)
    ):

        raise ValueError(
            "Timestamp must be minute-aligned."
        )


    return value.astimezone(UTC)


# ============================================================
# Immutable Partition Contract
# ============================================================


@dataclass(frozen=True)
class Partition:

    name: str

    start: datetime

    end: datetime


    def __post_init__(self):

        object.__setattr__(
            self,
            "start",
            require_minute_utc(self.start),
        )

        object.__setattr__(
            self,
            "end",
            require_minute_utc(self.end),
        )


        if self.end <= self.start:

            raise ValueError(
                "Partition end must follow start."
            )


    @property
    def candle_count(self):

        return (
            (self.end - self.start)
            // CANDLE_INTERVAL
        )


    def contains(self, open_time):

        open_time = require_minute_utc(
            open_time
        )

        return (
            self.start <= open_time < self.end
        )


# ============================================================
# Approved Chronological Partitions
# ============================================================


TRAIN = Partition(
    name="train",

    start=DATA_START,

    end=datetime(
        2026, 4, 1,
        tzinfo=UTC,
    ),
)


VALIDATION = Partition(
    name="validation",

    start=TRAIN.end,

    end=datetime(
        2026, 7, 1,
        tzinfo=UTC,
    ),
)


TEST = Partition(
    name="test",

    start=VALIDATION.end,

    end=DATA_END,
)


PARTITIONS = (
    TRAIN,
    VALIDATION,
    TEST,
)


# ============================================================
# Partition Identification
# ============================================================


def partition_for(open_time):
    """Return the partition containing a candle."""

    open_time = require_minute_utc(
        open_time
    )


    for partition in PARTITIONS:

        if partition.contains(open_time):

            return partition


    raise ValueError(
        "Candle outside approved dataset coverage."
    )


# ============================================================
# Prediction and Target Timestamps
# ============================================================


def prediction_window(open_time):
    """Return logical prediction and target times."""

    open_time = require_minute_utc(
        open_time
    )


    prediction_time = (
        open_time + CANDLE_INTERVAL
    )

    target_time = (
        prediction_time + PREDICTION_HORIZON
    )


    return prediction_time, target_time


# ============================================================
# Label Boundary Eligibility
# ============================================================


def label_eligible(open_time, partition):
    """Check whether a target stays within its partition."""

    if not partition.contains(open_time):

        return False


    _, target_time = prediction_window(
        open_time
    )


    return target_time <= partition.end


# ============================================================
# Feature Warm-up Eligibility
# ============================================================


def feature_eligible(open_time, partition):
    """Check timestamp eligibility after global warm-up."""

    open_time = require_minute_utc(
        open_time
    )


    return (
        partition.contains(open_time)
        and open_time >= FIRST_READY_OPEN
    )


# ============================================================
# Supervised Observation Eligibility
# ============================================================


def supervised_eligible(open_time, partition):
    """Require both feature and label eligibility."""

    return (
        feature_eligible(open_time, partition)
        and label_eligible(open_time, partition)
    )


# ============================================================
# Expected Dataset Dimensions
# ============================================================


def expected_counts(partition):
    """Calculate theoretical counts from time boundaries."""

    ready_start = max(
        partition.start,
        FIRST_READY_OPEN,
    )

    label_end = (
        partition.end - PREDICTION_HORIZON
    )


    def count(start, end):

        return max(
            0,
            (end - start) // CANDLE_INTERVAL,
        )


    return {
        "candles": partition.candle_count,

        "features": count(
            ready_start,
            partition.end,
        ),

        "labels": count(
            partition.start,
            label_end,
        ),

        "supervised": count(
            ready_start,
            label_end,
        ),
    }


# ============================================================
# Partition Contract Exploration
# ============================================================


def main():

    print(
        f"TradeSense AI - {PARTITION_VERSION}\n"
    )

    print(
        f"First globally ready candle: "
        f"{FIRST_READY_OPEN}\n"
    )


    for partition in PARTITIONS:

        print(
            f"Partition: {partition.name}"
        )

        print(
            f"Start (inclusive): {partition.start}"
        )

        print(
            f"End (exclusive):   {partition.end}"
        )


        last_labeled = (
            partition.end
            - PREDICTION_HORIZON
            - CANDLE_INTERVAL
        )

        print(
            f"Last labeled candle: {last_labeled}"
        )


        for name, value in expected_counts(
            partition
        ).items():

            print(
                f"{name:12s}: {value:,}"
            )


        print()


    print(
        "Contract estimates only. "
        "No market data loaded."
    )


if __name__ == "__main__":

    main()
