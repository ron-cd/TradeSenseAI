
import pandas as pd


from ml.preprocessing.partition_config import (
    CANDLE_INTERVAL,
    PREDICTION_HORIZON,
    DATA_START,
    DATA_END,
    FIRST_READY_OPEN,
    PARTITIONS,
    expected_counts,
    require_minute_utc,
)


# ============================================================
# Chronological Timeline Validation
# ============================================================


def validate_timeline(frame):
    """Require a nonempty, continuous UTC minute sequence."""

    if not isinstance(frame, pd.DataFrame):

        raise TypeError(
            "Expected a pandas DataFrame."
        )


    if frame.empty:

        raise ValueError(
            "Empty timeline."
        )


    if not frame.columns.is_unique:

        raise ValueError(
            "Duplicate column names."
        )


    if "open_time" not in frame.columns:

        raise ValueError(
            "Missing open_time column."
        )


    times = frame["open_time"]


    if (
        not isinstance(times.dtype, pd.DatetimeTZDtype)
        or str(times.dt.tz) != "UTC"
    ):

        raise ValueError(
            "Timestamps must use UTC."
        )


    if times.isna().any():

        raise ValueError(
            "Missing timestamps."
        )


    if not times.eq(
        times.dt.floor("min")
    ).all():

        raise ValueError(
            "Timestamps must be minute-aligned."
        )


    if times.duplicated().any():

        raise ValueError(
            "Duplicate timestamps."
        )


    if not times.is_monotonic_increasing:

        raise ValueError(
            "Timestamps are out of order."
        )


    if not times.diff().iloc[1:].eq(
        CANDLE_INTERVAL
    ).all():

        raise ValueError(
            "Gap in candle timeline."
        )


    if (
        times.iloc[0] < DATA_START
        or times.iloc[-1] >= DATA_END
    ):

        raise ValueError(
            "Timeline outside approved coverage."
        )


    return times


# ============================================================
# Approved Partition Validation
# ============================================================


def _require_partition(partition):

    if partition not in PARTITIONS:

        raise ValueError(
            "Unapproved partition."
        )


# ============================================================
# Complete Timestamp Coverage
# ============================================================


def _require_span(times, start, end):
    """Require every minute in the half-open interval [start, end)."""

    count = (
        (end - start)
        // CANDLE_INTERVAL
    )


    if (
        len(times) != count
        or times.empty
        or times.iloc[0] != start
        or times.iloc[-1] != end - CANDLE_INTERVAL
    ):

        raise ValueError(
            "Incomplete or incorrect timestamp coverage."
        )


# ============================================================
# Internal Chronological Selection
# ============================================================


def _select_span(frame, start, end):

    times = validate_timeline(frame)


    mask = (
        (times >= start)
        & (times < end)
    )


    selected = (
        frame.loc[mask]
        .copy()
        .reset_index(drop=True)
    )


    _require_span(
        selected["open_time"],
        start,
        end,
    )


    return selected


# ============================================================
# Complete Partition Selection
# ============================================================


def select_partition(candles, partition):
    """Return exactly the candles owned by an approved partition."""

    _require_partition(partition)


    return _select_span(
        candles,
        partition.start,
        partition.end,
    )


# ============================================================
# Continuous Historical Context
# ============================================================


def select_historical_context(
    candles,
    partition,
    *,
    through_open=None,
):
    """Return history from DATA_START through an inclusive candle cutoff.

    Omit through_open only for causal batch feature calculation.
    The caller must supply completed candles.
    """

    _require_partition(partition)


    if through_open is None:

        through_open = (
            partition.end - CANDLE_INTERVAL
        )

    else:

        through_open = require_minute_utc(
            through_open
        )


    if not partition.contains(through_open):

        raise ValueError(
            "Cutoff outside requested partition."
        )


    end = through_open + CANDLE_INTERVAL


    return _select_span(
        candles,
        DATA_START,
        end,
    )


# ============================================================
# Partition Eligibility Plan
# ============================================================


def build_partition_plan(candles, partition):
    """Build timestamp metadata and eligibility masks, not price labels."""

    _require_partition(partition)


    # Work with timestamps only.
    # Never copy price columns into the plan.

    times = validate_timeline(candles)


    mask = (
        (times >= partition.start)
        & (times < partition.end)
    )


    opens = (
        times.loc[mask]
        .reset_index(drop=True)
    )


    _require_span(
        opens,
        partition.start,
        partition.end,
    )


    # Calculate logical candle completion times.

    prediction = (
        opens + CANDLE_INTERVAL
    )


    # Calculate theoretical target completion times.

    target = (
        prediction + PREDICTION_HORIZON
    )


    # Apply global feature warm-up.

    feature_ok = (
        opens >= FIRST_READY_OPEN
    )


    # Reject target horizons crossing the partition end.

    label_ok = (
        target <= partition.end
    )


    plan = pd.DataFrame({

        "open_time": opens,

        "prediction_time": prediction,

        "target_time": target,

        "feature_eligible": feature_ok,

        "label_eligible": label_ok,

        "supervised_eligible": (
            feature_ok & label_ok
        ),

    })


    # Verify all calculated dimensions.

    actual = {

        "candles": len(plan),

        "features": int(
            feature_ok.sum()
        ),

        "labels": int(
            label_ok.sum()
        ),

        "supervised": int(
            plan["supervised_eligible"].sum()
        ),

    }


    if actual != expected_counts(partition):

        raise ValueError(
            "Partition eligibility counts "
            "do not match contract."
        )


    return plan


# ============================================================
# Ready Feature Timestamp Verification
# ============================================================


def verify_feature_timestamps(features, partition):
    """Require exactly the complete feature-ready timestamp interval."""

    _require_partition(partition)


    times = validate_timeline(features)


    start = max(
        partition.start,
        FIRST_READY_OPEN,
    )


    _require_span(
        times,
        start,
        partition.end,
    )


    if len(times) != expected_counts(partition)["features"]:

        raise ValueError(
            "Unexpected feature timestamp count."
        )
