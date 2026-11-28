"""Phase 2.7C CLI: export or verify the frozen feature-v1 training dataset."""
import argparse
import importlib.metadata as metadata
from pathlib import Path
import platform
from time import perf_counter

import pandas as pd

from ml.preprocessing import feature_storage as storage

BACKEND = Path(__file__).resolve().parents[2]
DESTINATION = BACKEND / "data" / "processed" / "features" / "feature-v1" / "train"
FIRST = "2024-11-01T00:00:00+00:00"
LAST = "2026-03-31T23:59:00+00:00"
SOURCE_ROWS = 743_040
WARMUP = 1000
LABEL_ROWS = 743_025
MONTHS = tuple(str(p) for p in pd.period_range("2024-11", "2026-03", freq="M"))
FROZEN_COLUMNS = (
    "sma_20_distance", "sma_50_distance", "sma_200_distance", "ema_7_distance",
    "ema_25_distance", "ema_50_distance", "ema_99_distance", "ema_200_distance",
    "rsi_14", "macd_line_relative", "macd_signal_relative", "macd_histogram_relative",
    "stoch_rsi_k", "stoch_rsi_d", "atr_14_relative", "bb_20_bandwidth",
    "bb_20_percent_b", "relative_volume_20", "taker_buy_volume_ratio",
    "candle_body_relative", "upper_wick_relative", "lower_wick_relative",
    "candle_range_relative", "return_1", "return_5", "return_15", "return_60",
    "obv_change_20_relative",
)
FROZEN_FAMILIES = {"trend": "trend-v1", "momentum": "momentum-v1",
                   "volatility": "volatility-v1", "volume_price": "volume-price-v1",
                   "obv": "obv-v1"}
SOURCE_COLUMNS = ("open_time", "open", "high", "low", "close", "volume",
                  "taker_buy_base_asset_volume")


def training_paths(source_dir):
    """Explicit whitelist: never glob or open validation/test months."""
    return {f"candles_{month}.parquet": Path(source_dir) / f"candles_{month}.parquet"
            for month in MONTHS}


def load_source(paths):
    """Read exactly the files being fingerprinted and check each monthly boundary."""
    frames = []
    for month in MONTHS:
        name = f"candles_{month}.parquet"
        path = paths[name]
        frame = pd.read_parquet(path, engine="pyarrow", columns=list(SOURCE_COLUMNS))
        first = pd.Timestamp(f"{month}-01", tz="UTC")
        next_month = first + pd.offsets.MonthBegin(1)
        last = next_month - pd.Timedelta(minutes=1)
        count = int((next_month - first) / pd.Timedelta(minutes=1))
        t = frame["open_time"]
        if (len(frame) != count or not isinstance(t.dtype, pd.DatetimeTZDtype)
                or str(t.dt.tz) != "UTC" or t.isna().any()
                or t.iloc[0] != first or t.iloc[-1] != last
                or not t.diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all()):
            raise ValueError(f"Invalid training candle boundaries or continuity: {name}")
        # The verified source uses microsecond UTC timestamps. Require that
        # conversion preserves every timestamp (no precision loss).
        converted = t.astype(storage.TIME_DTYPE)
        if not t.eq(converted).all():
            raise ValueError(f"Timestamp precision loss: {name}")
        frame["open_time"] = converted
        frames.append(frame)
        print(f"Loaded: {name} ({count:,} candles)")
    candles = pd.concat(frames, ignore_index=True)
    if len(candles) != SOURCE_ROWS:
        raise ValueError("Unexpected training candle count.")
    return candles


def storage_context(source_dir=None):
    """Resolve the approved contract and its current provenance."""
    from app.features import indicators, feature_pipeline as pipeline
    from ml.preprocessing import label_config

    if (pipeline.FEATURE_VERSION != "feature-v1"
            or tuple(pipeline.FEATURE_COLUMNS) != FROZEN_COLUMNS
            or tuple(pipeline.FEATURE_OUTPUT_COLUMNS) != ("open_time", *FROZEN_COLUMNS)
            or pipeline.FEATURE_WARMUP_CANDLES != WARMUP
            or pipeline.FEATURE_FAMILY_VERSIONS != FROZEN_FAMILIES
            or tuple(pipeline.REQUIRED_CANDLE_COLUMNS) != SOURCE_COLUMNS
            or label_config.EXPECTED_TRAIN_CANDLES != SOURCE_ROWS
            or label_config.EXPECTED_TRAIN_LABELS != LABEL_ROWS):
        raise ValueError("Current project does not match the approved feature-v1 contract.")
    if source_dir is None:
        try:
            from ml.preprocessing.export_parquet import OUTPUT_DIR
        except ImportError as exc:
            raise ValueError("Cannot resolve candle OUTPUT_DIR; specify --source-dir") from exc
        source_dir = Path(OUTPUT_DIR)
    source_dir = Path(source_dir).resolve()
    paths = training_paths(source_dir)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing approved training source files:\n" + "\n".join(missing))

    spec = storage.FeatureSpec("feature-v1", FROZEN_COLUMNS, FIRST, LAST, SOURCE_ROWS, WARMUP, {
        "symbol": "BTCUSDT", "market": "spot", "interval": "1m",
        "feature_family_versions": FROZEN_FAMILIES,
        "required_candle_columns": list(SOURCE_COLUMNS),
        "approved_settings": {
            "sma_periods": [20, 50, 200], "ema_periods": [7, 25, 50, 99, 200],
            "rsi_period": 14, "macd_periods": [12, 26, 9],
            "stochastic_rsi_periods": [14, 14, 3, 3],
            "atr_period": 14, "bollinger_period": 20, "bollinger_multiplier": 2.0,
            "bollinger_ddof": 0, "relative_volume_period": 20,
            "return_periods": [1, 5, 15, 60], "obv_period": 20,
            "obv_zero_volume_fallback": 0, "relative_volume_zero_window_fallback": 1,
            "taker_buy_zero_volume_fallback": 0.5,
            "outlier_clipping": False,
        },
        "features_removed": [], "labels_included": False,
        "potential_supervised_rows": LABEL_ROWS - WARMUP + 1,
    })
    code_paths = {
        "app/features/indicators.py": Path(indicators.__file__),
        "app/features/feature_pipeline.py": Path(pipeline.__file__),
        "ml/preprocessing/feature_storage.py": Path(storage.__file__),
        "ml/preprocessing/export_features.py": Path(__file__),
        "ml/preprocessing/label_config.py": Path(label_config.__file__),
    }

    def provenance():
        return {"source_files": storage.fingerprint_files(paths),
                "implementation_files": storage.fingerprint_files(code_paths),
                "runtime": {"python": platform.python_version(),
                            **{name: metadata.version(name) for name in ("numpy", "pandas", "pyarrow")}}}

    def build():
        print("Loading training-period candles only...")
        return pipeline.build_features(load_source(paths))

    return spec, source_dir, paths, provenance, build, pipeline.validate_ready_features


def load_training_features(source_dir=None):
    """Read-only verified loader for later supervised dataset construction."""
    spec, _, _, provenance, _, validator = storage_context(source_dir)
    _, features, _ = storage.store_or_verify(
        DESTINATION, spec, provenance, validator=validator, verify_only=True)
    return features


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path,
                        help="Directory containing verified monthly candle Parquet files")
    parser.add_argument("--verify-only", action="store_true",
                        help="Verify an existing dataset; never create or overwrite files")
    parser.add_argument("--recompute", action="store_true",
                        help="With --verify-only, also rebuild in memory and compare all values")
    args = parser.parse_args(argv)
    if args.recompute and not args.verify_only:
        parser.error("--recompute requires --verify-only")

    spec, source_dir, paths, provenance, build, validator = storage_context(args.source_dir)
    start = perf_counter()
    print("TradeSense AI - Feature Storage and Verification")
    print(f"Feature version: {spec.version}")
    print(f"Training source directory: {source_dir}")
    print(f"Training source files: {len(paths)}")
    print(f"Artifact directory: {DESTINATION}")
    print(f"Mode: {'verify-only' if args.verify_only else 'export or reuse'}")
    status, features, manifest = storage.store_or_verify(
        DESTINATION, spec, provenance, builder=build,
        validator=validator, verify_only=args.verify_only)
    if args.recompute:
        rebuilt = build()
        storage.validate_frame(rebuilt, spec)
        pd.testing.assert_frame_equal(features, rebuilt, check_exact=True, check_dtype=True)
        if provenance() != manifest["provenance"]:
            raise ValueError("Provenance changed during recomputation.")
        print("Independent feature recomputation: PASSED")
    print(f"Artifact status: {status.upper()}")
    print(f"Source candles: {SOURCE_ROWS:,}")
    print(f"Warm-up exclusions: {WARMUP - 1:,}")
    print(f"Ready feature shape: {features.shape}")
    print(f"ML inputs: {len(spec.columns)}")
    print(f"First ready candle: {features['open_time'].iloc[0]}")
    print(f"Last ready candle: {features['open_time'].iloc[-1]}")
    print("Timestamp, schema, data quality: PASSED")
    print("Source and implementation fingerprints: PASSED")
    print("Parquet physical schema and compression: PASSED")
    print("Artifact checksum and manifest: PASSED")
    if status == "created":
        print("Exact numerical Parquet round trip: PASSED")
    else:
        print("Existing artifact verified without rewriting.")
    artifact = manifest["artifact"]
    print(f"Parquet compression: {storage.COMPRESSION}")
    print(f"Parquet size: {artifact['bytes'] / 1024**2:.2f} MiB ({artifact['bytes']:,} bytes)")
    memory = features.memory_usage(deep=True).sum()
    print(f"DataFrame logical memory: {memory / 1024**2:.2f} MiB")
    print(f"Logical memory / file size: {memory / artifact['bytes']:.2f}x")
    print(f"SHA-256: {artifact['sha256']}")
    print(f"Potential supervised observations: {LABEL_ROWS - WARMUP + 1:,}")
    print(f"Elapsed: {perf_counter() - start:.2f} seconds")
    print("FEATURE STORAGE AND VERIFICATION COMPLETE")
    print("Training-period candles only; no labels or validation/test prices loaded.")
    print("Original candle and label artifacts were not modified. No model was trained.")


if __name__ == "__main__":
    main()
