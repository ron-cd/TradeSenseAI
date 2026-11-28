
import json

import pandas as pd
import pytest

from ml.preprocessing import explore_labels as loader


@pytest.fixture
def synthetic_loader(tmp_path, monkeypatch):
    """Simulate the verified monthly training dataset."""

    periods = pd.period_range(
        start="2024-11",
        end="2026-03",
        freq="M",
    )

    records = []
    reads = []

    for period in periods:

        start = period.start_time
        end = (period + 1).start_time

        candle_count = int(
            (end - start)
            / pd.Timedelta(minutes=1)
        )

        records.append({
            "period": str(period),
            "filename": f"candles_{period}.parquet",
            "sha256": "synthetic-hash",
            "candle_count": candle_count,
        })

    # Reserved-period sentinel.
    # Any attempt to read this month must fail.
    records.append({
        "period": "2026-04",
        "filename": "candles_2026-04.parquet",
        "sha256": "reserved",
        "candle_count": 43200,
    })

    manifest = {
        "dataset_id": "synthetic-training-test",
        "round_trip_verified": True,
        "numerical_validation_completed": True,
        "files": records,
    }

    manifest_path = (
        tmp_path / loader.MANIFEST_FILENAME
    )

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        loader,
        "OUTPUT_DIR",
        tmp_path,
    )

    def fake_sha256(file_path):

        if file_path.name == "candles_2026-04.parquet":
            pytest.fail(
                "Reserved-period file was accessed."
            )

        return "synthetic-hash"

    def fake_read_parquet(
        file_path,
        columns=None,
        **kwargs,
    ):

        period_text = (
            file_path.stem.removeprefix("candles_")
        )

        if not (
            "2024-11" <= period_text < "2026-04"
        ):
            pytest.fail(
                "Non-training prices were requested."
            )

        reads.append((
            period_text,
            list(columns),
        ))

        period = pd.Period(
            period_text,
            freq="M",
        )

        times = pd.date_range(
            start=period.start_time,
            end=(period + 1).start_time,
            freq="min",
            inclusive="left",
            tz="UTC",
        )

        monthly = pd.DataFrame({
            "open_time": times,
            "open": 100.0,
            "high": 102.0,
            "low": 98.0,
            "close": 101.0,
            "volume": 10.0,
            "taker_buy_base_asset_volume": 6.0,
        })

        return monthly[list(columns)].copy()

    monkeypatch.setattr(
        loader,
        "calculate_sha256",
        fake_sha256,
    )

    monkeypatch.setattr(
        loader.pd,
        "read_parquet",
        fake_read_parquet,
    )

    return reads


def test_default_column_selection(synthetic_loader):
    """Earlier scripts must remain backward compatible."""

    candles = loader.load_training_candles()

    assert list(candles.columns) == [
        "open_time",
        "close",
    ]

    assert len(candles) == 743040

    assert len(synthetic_loader) == 17

    assert all(
        columns == ["open_time", "close"]
        for _, columns in synthetic_loader
    )


def test_custom_column_selection(synthetic_loader):
    """Volume and price-action columns must be supported."""

    columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "taker_buy_base_asset_volume",
    ]

    candles = loader.load_training_candles(
        columns=columns,
    )

    assert list(candles.columns) == columns

    assert len(candles) == 743040

    assert len(synthetic_loader) == 17

    assert all(
        selected == columns
        for _, selected in synthetic_loader
    )

    assert candles["open_time"].iloc[0] == (
        pd.Timestamp(
            "2024-11-01",
            tz="UTC",
        )
    )

    assert candles["open_time"].iloc[-1] == (
        pd.Timestamp(
            "2026-03-31 23:59",
            tz="UTC",
        )
    )

    assert candles["volume"].eq(10).all()


def test_missing_required_columns(synthetic_loader):
    """The loader requires open_time and close."""

    with pytest.raises(ValueError):

        loader.load_training_candles(
            columns=["volume"],
        )

    assert synthetic_loader == []
