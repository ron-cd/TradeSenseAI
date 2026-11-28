import numpy as np
import pandas as pd
import pytest

from ml.preprocessing.feature_analysis import (
    describe_features,
    rank_correlations,
    verify_identities,
    heatmap_html,
    validate_matrix,
)


def make_matrix():
    x = np.arange(1000, dtype=np.float64)
    return pd.DataFrame({
        "a": x,
        "b": -2 * x,
        "c": x % 7,
        "constant": np.ones(len(x)),
        "near": np.r_[np.zeros(999), 1.0],
    })


def family_map(X):
    return {name: "first" if name in ("a", "c") else "second" for name in X.columns}


def test_statistics_and_constant_screen():
    X = make_matrix()
    stats = describe_features(X)
    assert list(stats.index) == list(X.columns)
    assert stats.loc["a", "mean"] == pytest.approx(499.5)
    assert stats.loc["a", "variance"] == pytest.approx(np.var(X.a, ddof=1))
    assert stats.loc["a", "50%"] == pytest.approx(499.5)
    assert stats.loc["a", "distinct_values"] == 1000
    assert stats.loc["constant", "constant"]
    assert not stats.loc["constant", "near_constant"]
    assert stats.loc["near", "near_constant"]
    assert stats.loc["near", "most_common_fraction"] == pytest.approx(0.999)
    assert not stats.loc["c", "near_constant"]


def test_near_constant_below_threshold():
    X = pd.DataFrame({"a": np.r_[np.zeros(998), 1.0, 2.0]})
    assert not describe_features(X).loc["a", "near_constant"]


def test_full_pair_count_and_uniqueness():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(100, 28)), columns=[f"f{i}" for i in range(28)])
    corr, pairs = rank_correlations(X, family_map(X))
    assert corr.shape == (28, 28)
    assert len(pairs) == 378
    assert len({frozenset((a, b)) for a, b in zip(pairs.feature_a, pairs.feature_b)}) == 378
    assert not (pairs.feature_a == pairs.feature_b).any()
    assert pairs["rank"].tolist() == list(range(1, 379))
    assert pairs.absolute_correlation.is_monotonic_decreasing
    np.testing.assert_allclose(corr, corr.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(corr), 1.0, atol=1e-12)


def test_negative_correlation_and_family_classification():
    X = make_matrix()
    corr, pairs = rank_correlations(X, family_map(X))
    assert corr.loc["a", "b"] == pytest.approx(-1)
    first = pairs.iloc[0]
    assert (first.feature_a, first.feature_b) == ("a", "b")
    assert first.high_correlation
    assert first.pair_type == "cross-family"
    ac = pairs[(pairs.feature_a == "a") & (pairs.feature_b == "c")].iloc[0]
    assert ac.pair_type == "within-family"
    assert not ac.high_correlation


def test_constant_correlations_undefined():
    X = make_matrix()
    corr, pairs = rank_correlations(X, family_map(X))
    assert corr.loc["constant"].isna().all()
    undefined = pairs[pairs.correlation.isna()]
    assert len(undefined) == 4
    assert not undefined.high_correlation.any()
    assert pairs.tail(4).correlation.isna().all()


@pytest.mark.parametrize("problem", ["nan", "inf", "float32", "duplicate", "short", "empty_columns"])
def test_invalid_matrix(problem):
    X = make_matrix()
    if problem == "nan":
        X.loc[0, "a"] = np.nan
    elif problem == "inf":
        X.loc[0, "a"] = np.inf
    elif problem == "float32":
        X["a"] = X.a.astype("float32")
    elif problem == "duplicate":
        X = pd.concat([X, X[["a"]]], axis=1)
    elif problem == "short":
        X = X.iloc[:1]
    else:
        X = X.iloc[:, :0]
    with pytest.raises(ValueError):
        validate_matrix(X)


def test_family_mapping_mismatch():
    with pytest.raises(ValueError, match="family mapping"):
        rank_correlations(make_matrix(), {})


def make_identity_data():
    times = pd.date_range("2025-01-01", periods=3, freq="min", tz="UTC")
    candles = pd.DataFrame({"open_time": times, "open": [100., 100., 105.], "close": [100., 102., 104.]})
    body = (candles.close.iloc[1:].to_numpy() - candles.open.iloc[1:].to_numpy()) / candles.open.iloc[1:].to_numpy()
    ret = candles.close.iloc[1:].to_numpy() / candles.close.iloc[:-1].to_numpy() - 1
    features = pd.DataFrame({
        "open_time": times[1:],
        "macd_line_relative": [.003, -.004],
        "macd_signal_relative": [.002, -.003],
        "macd_histogram_relative": [.001, -.001],
        "bb_20_bandwidth": [.01, .02],
        "bb_20_percent_b": [.8, .3],
        "sma_20_distance": [.003, -.004],
        "candle_body_relative": body,
        "upper_wick_relative": [.001, .002],
        "lower_wick_relative": [.002, .003],
        "candle_range_relative": np.abs(body) + np.array([.003, .005]),
        "return_1": ret,
    })
    return features, candles


def test_identities_and_open_gap():
    features, candles = make_identity_data()
    report, gap = verify_identities(features, candles)
    assert len(report) == 4
    assert all(item["passed"] and item["rows"] == 2 for item in report)
    assert max(item["max_absolute_error"] for item in report) < 1e-12
    assert gap["zero_opening_gap_count"] == 1
    assert gap["nonzero_opening_gap_count"] == 1
    assert gap["max_absolute_body_return_difference"] > 0


@pytest.mark.parametrize("column", ["macd_histogram_relative", "sma_20_distance", "candle_range_relative", "return_1"])
def test_broken_identity_rejected(column):
    features, candles = make_identity_data()
    features.loc[0, column] += 0.01
    with pytest.raises(ValueError, match="Mathematical identity failed"):
        verify_identities(features, candles)


def test_identity_misalignment_rejected():
    features, candles = make_identity_data()
    features["open_time"] += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="timestamps"):
        verify_identities(features, candles)


def test_heatmap_standalone_and_escaped():
    X = make_matrix().rename(columns={"a": "a<script>"})
    families = family_map(X)
    corr, _ = rank_correlations(X, families)
    html = heatmap_html(corr, families)
    assert html.startswith("<!doctype html>")
    assert "a&lt;script&gt;" in html
    assert html.count('type="button"') == 25
    assert 'class="cell high"' in html
    assert "N/A" in html
    assert "addEventListener" in html
    assert "https://" not in html
