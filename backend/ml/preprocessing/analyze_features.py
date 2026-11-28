"""Phase 2.7B: build training features, analyze, and write research reports."""

import json
from pathlib import Path
from time import perf_counter

from app.features.feature_pipeline import (
    FEATURE_VERSION,
    FEATURE_COLUMNS,
    FEATURE_WARMUP_CANDLES,
    FEATURE_FAMILY_VERSIONS,
    REQUIRED_CANDLE_COLUMNS,
    build_features,
    extract_model_inputs,
)
from app.features.indicators import (
    TREND_FEATURE_COLUMNS,
    MOMENTUM_FEATURE_COLUMNS,
    VOLATILITY_FEATURE_COLUMNS,
    VOLUME_PRICE_FEATURE_COLUMNS,
    OBV_FEATURE_COLUMNS,
)
from ml.preprocessing.explore_labels import load_training_candles
from ml.preprocessing.label_config import EXPECTED_TRAIN_CANDLES, EXPECTED_TRAIN_LABELS
from ml.preprocessing.feature_analysis import (
    HIGH_CORRELATION,
    NEAR_CONSTANT_FRACTION,
    describe_features,
    rank_correlations,
    verify_identities,
    heatmap_html,
)

REPORT_DIR = Path(__file__).resolve().parents[2] / "reports" / FEATURE_VERSION

FAMILY_COLUMNS = {
    "trend": TREND_FEATURE_COLUMNS,
    "momentum": MOMENTUM_FEATURE_COLUMNS,
    "volatility": VOLATILITY_FEATURE_COLUMNS,
    "volume_price": VOLUME_PRICE_FEATURE_COLUMNS,
    "obv": OBV_FEATURE_COLUMNS,
}
FAMILY_BY_FEATURE = {
    name: family for family, columns in FAMILY_COLUMNS.items() for name in columns
}


def main():
    start = perf_counter()
    print("=" * 65)
    print("TradeSense AI - Complete Feature Analysis")
    print("=" * 65)
    print(f"Feature version: {FEATURE_VERSION}")
    print(f"Correlation threshold: {HIGH_CORRELATION}")
    print(f"Near-constant threshold: {NEAR_CONSTANT_FRACTION:.1%}")
    print("Loading training-period candles only...")

    candles = load_training_candles(columns=list(REQUIRED_CANDLE_COLUMNS))
    if len(candles) != EXPECTED_TRAIN_CANDLES:
        raise ValueError("Unexpected training candle count.")
    features = build_features(candles)
    X = extract_model_inputs(features)
    expected_rows = EXPECTED_TRAIN_CANDLES - (FEATURE_WARMUP_CANDLES - 1)
    if X.shape != (expected_rows, 28) or tuple(X.columns) != FEATURE_COLUMNS:
        raise ValueError("Unexpected analysis schema or shape.")
    if tuple(name for names in FAMILY_COLUMNS.values() for name in names) != FEATURE_COLUMNS:
        raise ValueError("Unexpected feature family order.")
    print(f"\nSource candles: {len(candles):,}")
    print(f"Analysis matrix: {X.shape}")
    print(f"First ready candle: {features['open_time'].iloc[0]}")
    print(f"Last ready candle: {features['open_time'].iloc[-1]}")
    print("Feature schema and data quality: PASSED")

    print("\nCalculating descriptive statistics...")
    stats = describe_features(X)
    stats.insert(0, "family", [FAMILY_BY_FEATURE[name] for name in stats.index])
    constants = stats.index[stats["constant"]].tolist()
    near_constants = stats.index[stats["near_constant"]].tolist()
    print(stats[["mean", "std", "min", "50%", "max", "most_common_fraction"]]
          .to_string(float_format=lambda x: f"{x:.8g}"))
    print(f"\nConstant features: {len(constants)} {constants}")
    print(f"Near-constant features: {len(near_constants)} {near_constants}")

    print("\nCalculating Pearson correlations...")
    corr, pairs = rank_correlations(X, FAMILY_BY_FEATURE)
    if corr.shape != (28, 28) or len(pairs) != 378:
        raise ValueError("Unexpected correlation dimensions.")
    high = pairs.loc[pairs["high_correlation"]].copy()
    cross = pairs.loc[pairs["pair_type"].eq("cross-family")]
    within = pairs.loc[pairs["pair_type"].eq("within-family")]
    undefined = int(pairs["correlation"].isna().sum())
    print(f"Correlation matrix: {corr.shape}")
    print(f"Unique feature pairs: {len(pairs)}")
    print(f"Within-family pairs: {len(within)}")
    print(f"Cross-family pairs: {len(cross)}")
    print(f"Undefined correlations: {undefined}")
    print(f"Highly correlated pairs: {len(high)}")
    print(f"High within-family: {int(high['pair_type'].eq('within-family').sum())}")
    print(f"High cross-family: {int(high['pair_type'].eq('cross-family').sum())}")
    cols = ["feature_a", "feature_b", "correlation", "pair_type"]
    print("\nAll highly correlated pairs (unrounded threshold):")
    print(high[cols].to_string(index=False, float_format=lambda x: f"{x:.10f}")
          if not high.empty else "None")
    print("\nTop 15 cross-family pairs:")
    print(cross.dropna(subset=["correlation"]).head(15)[cols].to_string(
        index=False, float_format=lambda x: f"{x:.8f}"))

    print("\nMathematical identity verification:")
    identities, gap = verify_identities(features, candles)
    for item in identities:
        print(f"{item['identity']}: PASSED | max error={item['max_absolute_error']:.3e}")
    print("\nOpening gap / candle body diagnostics:")
    for name, value in gap.items():
        print(f"{name}: {value}")

    summary = {
        "feature_version": FEATURE_VERSION,
        "feature_family_versions": dict(FEATURE_FAMILY_VERSIONS),
        "scope": "training-period ready features only; labels not loaded",
        "source_candles": len(candles),
        "ready_rows": len(X),
        "feature_count": X.shape[1],
        "feature_columns": list(FEATURE_COLUMNS),
        "first_open_time": features["open_time"].iloc[0].isoformat(),
        "last_open_time": features["open_time"].iloc[-1].isoformat(),
        "warmup_excluded": FEATURE_WARMUP_CANDLES - 1,
        "potential_supervised_rows": EXPECTED_TRAIN_LABELS - (FEATURE_WARMUP_CANDLES - 1),
        "high_correlation_threshold": HIGH_CORRELATION,
        "near_constant_fraction": NEAR_CONSTANT_FRACTION,
        "unique_pairs": len(pairs),
        "within_family_pairs": len(within),
        "cross_family_pairs": len(cross),
        "undefined_pairs": undefined,
        "high_pairs": len(high),
        "high_within_family_pairs": int(high["pair_type"].eq("within-family").sum()),
        "high_cross_family_pairs": int(high["pair_type"].eq("cross-family").sum()),
        "constant_features": constants,
        "near_constant_features": near_constants,
        "highly_correlated_pairs": high.to_dict(orient="records"),
        "identities": identities,
        "opening_gap_diagnostics": gap,
        "features_removed": [],
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    # Only derived research reports are replaced on a repeat run.
    stats.to_csv(REPORT_DIR / "feature_statistics.csv", float_format="%.17g")
    corr.to_csv(REPORT_DIR / "correlation_matrix.csv", float_format="%.17g", na_rep="")
    pairs.to_csv(REPORT_DIR / "correlation_pairs.csv", index=False, float_format="%.17g", na_rep="")
    high.to_csv(REPORT_DIR / "high_correlations.csv", index=False, float_format="%.17g")
    (REPORT_DIR / "correlation_heatmap.html").write_text(heatmap_html(corr, FAMILY_BY_FEATURE), encoding="utf-8")
    (REPORT_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"\nResearch reports: {REPORT_DIR}")
    print(f"Total analysis time: {perf_counter() - start:.2f} seconds")
    if constants or near_constants or undefined:
        print("REVIEW REQUIRED: inspect flagged features and undefined correlations.")
    print("=" * 65)
    print("COMPLETE FEATURE ANALYSIS FINISHED")
    print("=" * 65)
    print("Training-period features only; labels were not loaded.")
    print("No features were removed. No permanent feature dataset was exported.")
    print("No model was trained. Original source and label files remain unchanged by this script.")


if __name__ == "__main__":
    main()
