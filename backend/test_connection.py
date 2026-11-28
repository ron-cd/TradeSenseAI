
import requests
import pandas as pd

from app.market.binance_client import BinanceClient


def main():
    client = BinanceClient()

    print("=" * 60)
    print("TradeSense AI - Binance Connection Test")
    print("=" * 60)

    try:
        # Step 1: Test connectivity.
        print("\n[1] Testing Binance connectivity...")

        if not client.ping():
            raise RuntimeError("Unexpected ping response.")

        print("Connection successful!")

        # Step 2: Retrieve server time.
        print("\n[2] Retrieving Binance server time...")

        server_time = client.get_server_time()

        server_datetime = pd.to_datetime(
            server_time,
            unit="ms",
            utc=True,
        )

        print(f"Server time (UTC): {server_datetime}")

        # Step 3: Retrieve completed candlesticks.
        print("\n[3] Retrieving BTCUSDT candlesticks...")

        df = client.get_klines(
            symbol="BTCUSDT",
            limit=10,
        )

        print(f"Candles received: {len(df)}")

        # Step 4: Display OHLCV data.
        print("\n[4] Market data:")

        columns = [
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]

        print(df[columns].to_string(index=False))

        # Step 5: Inspect the dataset.
        print("\n[5] Dataset information:")

        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        print("\nData types:")
        print(df.dtypes)

        # Step 6: Display the latest completed candle.
        latest = df.iloc[-1]

        print("\n[6] Latest completed candle:")
        print(f"Open time:  {latest['open_time']}")
        print(f"Close time: {latest['close_time']}")
        print(f"Open:       {latest['open']:,.2f} USDT")
        print(f"High:       {latest['high']:,.2f} USDT")
        print(f"Low:        {latest['low']:,.2f} USDT")
        print(f"Close:      {latest['close']:,.2f} USDT")
        print(f"Volume:     {latest['volume']:.5f} BTC")

        print("\n" + "=" * 60)
        print("PHASE 1.2 CONNECTION TEST PASSED")
        print("=" * 60)

    except (requests.RequestException, ValueError, RuntimeError) as error:
        print(f"\nConnection test failed: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
