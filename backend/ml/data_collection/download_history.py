
import argparse
import json
import time

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

from app.market.binance_client import BinanceClient


SYMBOL = "BTCUSDT"
INTERVAL = "1m"

MINUTE_MS = 60_000
CANDLES_PER_DAY = 1440
MAX_BATCH_SIZE = 1000
REQUEST_DELAY = 0.25

BACKEND_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = BACKEND_DIR / "data" / "raw"


def to_milliseconds(value):
    """Convert a UTC datetime into Unix milliseconds."""

    return int(value.timestamp() * 1000)


def to_datetime(value):
    """Convert Unix milliseconds into a UTC datetime."""

    return datetime.fromtimestamp(
        value / 1000,
        tz=timezone.utc,
    )


def download_day(client, day):
    """Download one complete UTC day of historical candles."""

    start = datetime(
        day.year,
        day.month,
        day.day,
        tzinfo=timezone.utc,
    )

    end = start + timedelta(days=1)

    start_ms = to_milliseconds(start)
    end_ms = to_milliseconds(end)

    server_time = client.get_server_time()

    if end_ms > server_time:
        raise ValueError(
            "The requested UTC day has not completed yet."
        )

    print(f"\nSymbol: {SYMBOL}")
    print(f"Interval: {INTERVAL}")
    print(f"Start: {start}")
    print(f"End (exclusive): {end}")
    print(f"Expected candles: {CANDLES_PER_DAY}")

    all_candles = []
    cursor = start_ms
    batch_number = 0

    while cursor < end_ms:
        batch_number += 1

        remaining = (end_ms - cursor) // MINUTE_MS

        batch_size = min(
            MAX_BATCH_SIZE,
            remaining,
        )

        batch_end = cursor + batch_size * MINUTE_MS

        print(f"\nDownloading batch {batch_number}...")
        print(f"From: {to_datetime(cursor)}")
        print(f"Requested candles: {batch_size}")

        candles = client.get_historical_klines(
            symbol=SYMBOL,
            start_time=cursor,
            end_time=batch_end - 1,
            limit=batch_size,
        )

        if len(candles) != batch_size:
            raise ValueError(
                f"Batch {batch_number}: "
                f"expected {batch_size} candles, "
                f"received {len(candles)}."
            )

        # Verify every candle belongs to the expected minute.
        for index, candle in enumerate(candles):
            expected_open = cursor + index * MINUTE_MS
            expected_close = expected_open + MINUTE_MS - 1

            if candle[0] != expected_open:
                raise ValueError(
                    "Unexpected candle opening timestamp: "
                    f"{candle[0]}; expected {expected_open}."
                )

            if candle[6] != expected_close:
                raise ValueError(
                    "Unexpected candle closing timestamp: "
                    f"{candle[6]}; expected {expected_close}."
                )

        all_candles.extend(candles)

        cursor = batch_end

        print(f"Received: {len(candles)}")
        print(
            f"Progress: {len(all_candles)}"
            f"/{CANDLES_PER_DAY}"
        )

        if cursor < end_ms:
            time.sleep(REQUEST_DELAY)

    if len(all_candles) != CANDLES_PER_DAY:
        raise ValueError("Historical dataset is incomplete.")

    return all_candles


def save_raw_data(client, candles, day):
    """Preserve the original candle values and metadata."""

    output_dir = RAW_DATA_DIR / SYMBOL / INTERVAL / "rest"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = output_dir / (
        f"{SYMBOL}-{INTERVAL}-{day.isoformat()}.json"
    )

    dataset = {
        "metadata": {
            "exchange": "Binance",
            "market": "Spot",
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "date_utc": day.isoformat(),
            "source": f"{client.BASE_URL}/api/v3/klines",
            "timestamp_unit": "milliseconds",
            "timezone": "UTC",
            "candle_count": len(candles),
            "columns": client.KLINE_COLUMNS,
            "downloaded_at": datetime.now(
                timezone.utc
            ).isoformat(),
        },
        "candles": candles,
    }

    # Exclusive creation prevents overwriting existing raw data.
    with output_file.open("x", encoding="utf-8") as file:
        json.dump(dataset, file, indent=2)

    return output_file


def main():
    parser = argparse.ArgumentParser(
        description="TradeSense AI historical data downloader"
    )

    parser.add_argument(
        "--date",
        required=True,
        type=date.fromisoformat,
        help="UTC date in YYYY-MM-DD format",
    )

    args = parser.parse_args()

    client = BinanceClient()

    print("=" * 60)
    print("TradeSense AI - Historical Data Downloader")
    print("=" * 60)

    try:
        candles = download_day(client, args.date)

        output_file = save_raw_data(
            client,
            candles,
            args.date,
        )

        print("\n" + "=" * 60)
        print("HISTORICAL DOWNLOAD SUCCESSFUL")
        print("=" * 60)

        print(f"Total candles: {len(candles)}")
        print(f"First candle: {to_datetime(candles[0][0])}")
        print(f"Last candle: {to_datetime(candles[-1][0])}")
        print(f"Saved to: {output_file}")

    except requests.HTTPError as error:
        response = error.response

        if response is not None:
            status = response.status_code

            if status in (418, 429):
                retry_after = response.headers.get(
                    "Retry-After",
                    "Not provided",
                )

                print(f"\nBinance rate limit: HTTP {status}")
                print(f"Retry-After (seconds): {retry_after}")
                print("Stopping downloads. Do not retry immediately.")

            else:
                print(f"\nHTTP error: {error}")

        raise SystemExit(1) from error

    except (
        requests.RequestException,
        ValueError,
        OSError,
    ) as error:
        print(f"\nDownload failed: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
