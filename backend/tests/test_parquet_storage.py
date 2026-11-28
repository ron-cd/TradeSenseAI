
import pandas as pd
import pytest

from ml.preprocessing.export_parquet import (
    CANDLE_SCHEMA,
    to_arrow_table,
    write_parquet,
    verify_parquet,
)


def make_dataframe():
    """Create two fictional normalized candles."""

    open_times = pd.date_range(
        start="2025-01-01 00:00:00",
        periods=2,
        freq="min",
        tz="UTC",
    )

    close_times = (
        open_times
        + pd.Timedelta(minutes=1)
        - pd.Timedelta(microseconds=1)
    )

    return pd.DataFrame({
        "open_time": open_times,
        "open": [95000.0, 95050.0],
        "high": [95100.0, 95120.0],
        "low": [94900.0, 95020.0],
        "close": [95050.0, 95100.0],
        "volume": [12.5, 10.2],
        "close_time": close_times,
        "quote_asset_volume": [
            1187812.50,
            969510.00,
        ],
        "number_of_trades": [350, 280],
        "taker_buy_base_asset_volume": [
            7.2,
            5.1,
        ],
        "taker_buy_quote_asset_volume": [
            684180.0,
            484755.0,
        ],
    })


def test_parquet_round_trip(tmp_path):

    df = make_dataframe()

    table = to_arrow_table(df)

    assert table.schema.equals(
        CANDLE_SCHEMA,
        check_metadata=False,
    )

    file_path = tmp_path / "candles.parquet"

    write_parquet(
        table,
        file_path,
    )

    assert file_path.is_file()

    count = verify_parquet(
        file_path,
        table,
    )

    assert count == 2


def test_invalid_dataframe_schema():

    df = make_dataframe()

    df = df.drop(columns=["volume"])

    with pytest.raises(
        ValueError,
        match="Unexpected DataFrame",
    ):

        to_arrow_table(df)


def test_modified_parquet_is_rejected(tmp_path):

    original = make_dataframe()

    expected_table = to_arrow_table(original)

    modified = original.copy()

    modified.loc[0, "close"] += 0.01

    modified_table = to_arrow_table(modified)

    file_path = tmp_path / "modified.parquet"

    write_parquet(
        modified_table,
        file_path,
    )

    with pytest.raises(
        ValueError,
        match="Parquet content mismatch",
    ):

        verify_parquet(
            file_path,
            expected_table,
        )
