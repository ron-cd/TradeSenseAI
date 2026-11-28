
import numpy as np
import pandas as pd
import pytest

from ml.preprocessing.label_config import (
    RETURN_TOLERANCE,
)

from ml.preprocessing.create_labels import (
    LabelValidationError,
    classify_returns,
    create_labels,
    summarize_labels,
    write_label_file,
    verify_parquet_labels,
)


def make_candles(
    count=17,
    start="2025-01-01 10:00:00",
):
    """Create fictional completed one-minute candles."""

    return pd.DataFrame({
        "open_time": pd.date_range(
            start=start,
            periods=count,
            freq="min",
            tz="UTC",
        ),

        "close": np.full(
            count,
            95000.0,
            dtype=np.float64,
        ),
    })


@pytest.mark.parametrize(
    "future_return,expected_id",
    [
        (-0.004, 0),
        (-0.003, 0),
        (-0.003 + RETURN_TOLERANCE / 2, 0),
        (-0.003 + RETURN_TOLERANCE * 10, 1),
        (0.0, 1),
        (0.003 - RETURN_TOLERANCE * 10, 1),
        (0.003 - RETURN_TOLERANCE / 2, 2),
        (0.003, 2),
        (0.004, 2),
    ],
)
def test_classification_boundaries(
    future_return,
    expected_id,
):

    result = classify_returns(
        np.array([future_return])
    )

    assert result[0] == expected_id

    assert result.dtype == np.int8


@pytest.mark.parametrize(
    "invalid_return",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_invalid_returns(invalid_return):

    with pytest.raises(LabelValidationError):

        classify_returns(
            np.array([invalid_return])
        )


def test_horizon_and_label_alignment():

    candles = make_candles()

    candles.loc[15, "close"] = 95475.0
    candles.loc[16, "close"] = 94500.0

    labels = create_labels(candles)

    # 17 candles minus 15 incomplete horizons.
    assert len(labels) == 2

    first = labels.iloc[0]
    second = labels.iloc[1]

    assert first["reference_close"] == 95000.0
    assert first["future_close"] == 95475.0

    assert first["future_return"] == pytest.approx(
        0.005
    )

    assert first["label"] == "UP"
    assert first["label_id"] == 2

    assert second["label"] == "DOWN"
    assert second["label_id"] == 0

    assert first["prediction_time"] == pd.Timestamp(
        "2025-01-01 10:01:00",
        tz="UTC",
    )

    assert first["target_time"] == pd.Timestamp(
        "2025-01-01 10:16:00",
        tz="UTC",
    )

    assert (
        first["target_time"]
        - first["prediction_time"]
        == pd.Timedelta(minutes=15)
    )

    summary = summarize_labels(labels)

    assert summary["class_counts"] == {
        "DOWN": 1,
        "NEUTRAL": 0,
        "UP": 1,
    }


def test_partition_isolation():
    """Training labels cannot use validation prices."""

    candles = make_candles(count=32)

    train = candles.iloc[:16].copy()

    labels_before = create_labels(train)

    # Simulate changes to future validation prices.
    candles.loc[16:, "close"] = 110000.0

    labels_after = create_labels(
        candles.iloc[:16].copy()
    )

    pd.testing.assert_frame_equal(
        labels_before,
        labels_after,
    )

    assert len(labels_after) == 1

    partition_end = (
        train["open_time"].iloc[-1]
        + pd.Timedelta(minutes=1)
    )

    assert (
        labels_after["target_time"] <= partition_end
    ).all()


def test_cross_month_label():

    candles = make_candles(
        count=16,
        start="2025-01-31 23:50:00",
    )

    labels = create_labels(candles)

    assert len(labels) == 1

    assert labels.iloc[0]["prediction_time"] == (
        pd.Timestamp(
            "2025-01-31 23:51:00",
            tz="UTC",
        )
    )

    assert labels.iloc[0]["target_time"] == (
        pd.Timestamp(
            "2025-02-01 00:06:00",
            tz="UTC",
        )
    )


@pytest.mark.parametrize(
    "problem",
    [
        "gap",
        "duplicate",
        "unsorted",
        "zero_price",
        "missing_price",
        "infinite_price",
        "naive_timestamp",
        "off_minute",
        "short_input",
    ],
)
def test_invalid_candles(problem):

    candles = make_candles()

    if problem == "gap":

        candles.loc[16, "open_time"] += (
            pd.Timedelta(minutes=1)
        )

    elif problem == "duplicate":

        candles.loc[16, "open_time"] = (
            candles.loc[15, "open_time"]
        )

    elif problem == "unsorted":

        candles = candles.iloc[::-1].copy()

    elif problem == "zero_price":

        candles.loc[0, "close"] = 0.0

    elif problem == "missing_price":

        candles.loc[0, "close"] = np.nan

    elif problem == "infinite_price":

        candles.loc[0, "close"] = np.inf

    elif problem == "naive_timestamp":

        candles["open_time"] = (
            candles["open_time"]
            .dt.tz_localize(None)
        )

    elif problem == "off_minute":

        candles["open_time"] += (
            pd.Timedelta(seconds=1)
        )

    elif problem == "short_input":

        candles = candles.iloc[:15].copy()

    with pytest.raises(LabelValidationError):

        create_labels(candles)


def test_label_parquet_round_trip(tmp_path):

    candles = make_candles()

    labels = create_labels(candles)

    file_path = tmp_path / "labels.parquet"

    write_label_file(
        labels,
        file_path,
    )

    assert file_path.is_file()

    restored_count = verify_parquet_labels(
        file_path,
        labels,
    )

    assert restored_count == len(labels)


def test_modified_labels_are_rejected(tmp_path):

    candles = make_candles()

    labels = create_labels(candles)

    modified = labels.copy()

    modified.loc[0, "label_id"] = 2

    file_path = tmp_path / "modified.parquet"

    modified.to_parquet(
        file_path,
        engine="pyarrow",
        index=False,
    )

    with pytest.raises(AssertionError):

        verify_parquet_labels(
            file_path,
            labels,
        )
