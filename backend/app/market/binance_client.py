
import requests
import pandas as pd


class BinanceClient:
    BASE_URL = "https://data-api.binance.vision"
    TIMEOUT = 15

    KLINE_COLUMNS = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_asset_volume",
        "number_of_trades",
        "taker_buy_base_asset_volume",
        "taker_buy_quote_asset_volume",
        "ignore",
    ]

    NUMERIC_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "taker_buy_base_asset_volume",
        "taker_buy_quote_asset_volume",
    ]

    def _get(self, endpoint, params=None):
        """Send a public GET request to Binance."""

        url = f"{self.BASE_URL}{endpoint}"

        response = requests.get(
            url,
            params=params,
            timeout=self.TIMEOUT,
        )

        response.raise_for_status()

        return response.json()

    def ping(self):
        """Test connectivity with Binance."""

        result = self._get("/api/v3/ping")

        return result == {}

    def get_server_time(self):
        """Retrieve Binance server time in milliseconds."""

        data = self._get("/api/v3/time")

        return int(data["serverTime"])

    def get_klines(self, symbol="BTCUSDT", limit=10):
        """Retrieve completed one-minute candlesticks."""

        if not 1 <= limit <= 1000:
            raise ValueError("Limit must be between 1 and 1000.")

        server_time = self.get_server_time()

        # Calculate the start of the current minute.
        current_minute = (server_time // 60_000) * 60_000

        # End of the most recent completed minute.
        end_time = current_minute - 1

        params = {
            "symbol": symbol.upper(),
            "interval": "1m",
            "limit": limit,
            "endTime": end_time,
        }

        raw_data = self._get(
            "/api/v3/klines",
            params=params,
        )

        if not isinstance(raw_data, list) or not raw_data:
            raise ValueError("Binance returned no valid candles.")

        if any(
            not isinstance(row, list) or len(row) != 12
            for row in raw_data
        ):
            raise ValueError("Unexpected Binance candle format.")

        # Convert raw data into a pandas DataFrame.
        df = pd.DataFrame(
            raw_data,
            columns=self.KLINE_COLUMNS,
        )

        # Convert timestamps into UTC datetime values.
        df["open_time"] = pd.to_datetime(
            df["open_time"],
            unit="ms",
            utc=True,
        )

        df["close_time"] = pd.to_datetime(
            df["close_time"],
            unit="ms",
            utc=True,
        )

        # Convert price and volume strings into numbers.
        for column in self.NUMERIC_COLUMNS:
            df[column] = pd.to_numeric(
                df[column],
                errors="raise",
            ).astype("float64")

        df["number_of_trades"] = pd.to_numeric(
            df["number_of_trades"],
            errors="raise",
        ).astype("int64")

        # Remove the unused field.
        df = df.drop(columns=["ignore"])

        # Additional protection against unfinished candles.
        cutoff = pd.to_datetime(
            end_time,
            unit="ms",
            utc=True,
        )

        df = df[df["close_time"] <= cutoff]

        # Ensure chronological ordering.
        df = df.sort_values("open_time")
        df = df.reset_index(drop=True)

        if df.empty:
            raise ValueError("No completed candles available.")

        return df
    
    
    def get_historical_klines(
        self,
        symbol,
        start_time,
        end_time,
        limit=1000,
    ):
        """Retrieve a batch of raw historical 1-minute candles."""

        if not 1 <= limit <= 1000:
            raise ValueError("Limit must be between 1 and 1000.")

        if start_time >= end_time:
            raise ValueError("Start time must be before end time.")

        params = {
            "symbol": symbol.upper(),
            "interval": "1m",
            "startTime": start_time,
            "endTime": end_time,
            "limit": limit,
            "timeZone": "0",
        }

        raw_data = self._get(
            "/api/v3/klines",
            params=params,
        )

        if not isinstance(raw_data, list):
            raise ValueError("Unexpected Binance response format.")

        if any(
            not isinstance(row, list) or len(row) != 12
            for row in raw_data
        ):
            raise ValueError("Unexpected candle format.")

        return raw_data

