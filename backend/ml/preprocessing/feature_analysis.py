"""Training-only descriptive analysis of an already validated feature matrix."""

from html import escape
from itertools import combinations

import numpy as np
import pandas as pd

HIGH_CORRELATION = 0.95
NEAR_CONSTANT_FRACTION = 0.999
PERCENTILES = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]


def validate_matrix(X):
    """Fail early on an invalid numerical analysis input."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a DataFrame.")
    if len(X) < 2 or X.shape[1] == 0 or not X.columns.is_unique:
        raise ValueError("Need at least two rows and unique feature columns.")
    if not all(dtype == np.dtype("float64") for dtype in X.dtypes):
        raise ValueError("All analysis features must use float64.")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite analysis inputs.")


def describe_features(X):
    """Preserve native units; screen exact-value concentration."""
    validate_matrix(X)
    stats = X.describe(percentiles=PERCENTILES).T
    stats["variance"] = X.var(ddof=1)
    stats["range"] = stats["max"] - stats["min"]
    counts = []
    shares = []
    for name in X.columns:
        frequencies = X[name].value_counts(sort=False)
        counts.append(len(frequencies))
        shares.append(float(frequencies.max() / len(X)))
    stats["distinct_values"] = counts
    stats["most_common_fraction"] = shares
    stats["constant"] = stats["distinct_values"].eq(1)
    stats["near_constant"] = (~stats["constant"]) & (
        stats["most_common_fraction"] >= NEAR_CONSTANT_FRACTION
    )
    stats.index.name = "feature"
    return stats


def rank_correlations(X, family_by_feature):
    """Return the Pearson matrix and every unordered feature pair once."""
    validate_matrix(X)
    if set(family_by_feature) != set(X.columns):
        raise ValueError("Feature family mapping does not match X.")
    corr = X.corr(method="pearson")
    # A constant column has no defined Pearson correlation.
    # Explicitly preserve this fact even if a library changes its behavior.
    constants = X.columns[X.nunique().eq(1)]
    corr.loc[constants, :] = np.nan
    corr.loc[:, constants] = np.nan
    records = []
    for a, b in combinations(X.columns, 2):
        value = float(corr.loc[a, b])
        fa, fb = family_by_feature[a], family_by_feature[b]
        records.append({
            "feature_a": a,
            "feature_b": b,
            "family_a": fa,
            "family_b": fb,
            "pair_type": "within-family" if fa == fb else "cross-family",
            "correlation": value,
            "absolute_correlation": abs(value),
            "high_correlation": bool(np.isfinite(value) and abs(value) >= HIGH_CORRELATION),
        })
    columns = ["feature_a", "feature_b", "family_a", "family_b", "pair_type",
               "correlation", "absolute_correlation", "high_correlation"]
    pairs = pd.DataFrame(records, columns=columns).sort_values(
        "absolute_correlation", ascending=False, na_position="last", kind="stable"
    ).reset_index(drop=True)
    pairs.insert(0, "rank", np.arange(1, len(pairs) + 1))
    return corr, pairs


def verify_identities(features, candles):
    """Check known identities on all ready rows and report residuals."""
    # The ready features must be the contiguous suffix of the source candles.
    n = len(features)
    start = len(candles) - n
    if n == 0 or start < 1:
        raise ValueError("Need aligned features and previous source close.")
    expected_times = candles["open_time"].iloc[start:].reset_index(drop=True)
    if not features["open_time"].reset_index(drop=True).equals(expected_times):
        raise ValueError("Identity source timestamps do not match.")

    opens = candles["open"].to_numpy(dtype=np.float64)[start:]
    previous_close = candles["close"].to_numpy(dtype=np.float64)[start - 1:-1]
    gap = opens / previous_close - 1.0
    body = features["candle_body_relative"].to_numpy()
    ret1 = features["return_1"].to_numpy()

    definitions = [
        ("MACD histogram", features["macd_histogram_relative"],
         features["macd_line_relative"] - features["macd_signal_relative"]),
        ("Bollinger/SMA distance", features["sma_20_distance"],
         features["bb_20_bandwidth"] * (features["bb_20_percent_b"] - 0.5)),
        ("Candle range", features["candle_range_relative"],
         features["candle_body_relative"].abs() + features["upper_wick_relative"]
         + features["lower_wick_relative"]),
        ("Opening gap/body/return 1", ret1, (1.0 + gap) * (1.0 + body) - 1.0),
    ]
    results = []
    for name, actual, expected in definitions:
        actual = np.asarray(actual, dtype=np.float64)
        expected = np.asarray(expected, dtype=np.float64)
        residual = np.abs(actual - expected)
        passed = bool(np.allclose(actual, expected, rtol=1e-9, atol=1e-12))
        if not passed:
            raise ValueError(f"Mathematical identity failed: {name}")
        results.append({"identity": name, "rows": n, "passed": passed,
                        "max_absolute_error": float(residual.max())})

    gap_summary = {
        "zero_opening_gap_count": int(np.count_nonzero(opens == previous_close)),
        "nonzero_opening_gap_count": int(np.count_nonzero(opens != previous_close)),
        "exact_body_return_equality_count": int(np.count_nonzero(body == ret1)),
        "max_absolute_body_return_difference": float(np.max(np.abs(body - ret1))),
        "max_absolute_opening_gap": float(np.max(np.abs(gap))),
    }
    return results, gap_summary


def _cell_color(value):
    if not np.isfinite(value):
        return "#d1d5db"
    base = np.array([37, 99, 235] if value >= 0 else [185, 28, 28])
    rgb = np.rint(255 + (base - 255) * abs(value)).astype(int)
    return "#%02x%02x%02x" % tuple(rgb)


def heatmap_html(corr, family_by_feature):
    """Standalone interactive HTML report; no plotting library or CDN."""
    names = list(corr.columns)
    if list(corr.index) != names or set(family_by_feature) != set(names):
        raise ValueError("Heatmap matrix and feature mapping must align.")
    headers = ''.join(f'<th scope="col" title="{escape(str(n), quote=True)}">{i:02d}</th>'
                      for i, n in enumerate(names, 1))
    rows = []
    for i, a in enumerate(names, 1):
        cells = []
        for b in names:
            value = float(corr.loc[a, b])
            display = f"{value:.2f}" if np.isfinite(value) else "N/A"
            exact = f"{value:.12f}" if np.isfinite(value) else "undefined (zero variance or numerical issue)"
            detail = escape(f"{a} / {b}: {exact}", quote=True)
            high = a != b and np.isfinite(value) and abs(value) >= HIGH_CORRELATION
            color = "white" if np.isfinite(value) and abs(value) >= 0.70 else "#111827"
            cells.append(f'<td><button type="button" class="cell{" high" if high else ""}" '
                         f'style="background:{_cell_color(value)};color:{color}" '
                         f'title="{detail}" aria-label="{detail}" data-detail="{detail}">{display}</button></td>')
        label = escape(f"{i:02d}  {a}")
        rows.append(f'<tr><th scope="row" title="{escape(family_by_feature[a], quote=True)}">{label}</th>{"".join(cells)}</tr>')
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TradeSense AI - Feature correlations</title>
<style>
* {{box-sizing:border-box}} body {{margin:24px;font:14px system-ui,sans-serif;color:#172033;background:#f8fafc}}
h1 {{font-size:24px;margin-bottom:6px}} p {{line-height:1.5}} .panel {{background:white;border:1px solid #dbe2ea;border-radius:8px;padding:14px}}
.scroll {{overflow:auto;max-height:75vh}} table {{border-collapse:separate;border-spacing:1px;width:max-content}}
th {{background:#f1f5f9;white-space:nowrap;padding:4px;text-align:left}} thead th {{position:sticky;top:0;z-index:2;text-align:center}}
tbody th {{position:sticky;left:0;z-index:1}} thead th:first-child {{left:0;z-index:3}}
td {{padding:0}} .cell {{border:1px solid transparent;border-radius:2px;width:48px;height:32px;font:11px system-ui;cursor:pointer}}
.high {{border:2px solid #e5a000}} .cell:focus-visible {{outline:3px solid #0f172a;outline-offset:1px}}
#detail {{min-height:2em;font-weight:600;overflow-wrap:anywhere}} .swatch {{display:inline-block;width:90px;height:12px;background:linear-gradient(90deg,#b91c1c,white,#2563eb);border:1px solid #cbd5e1;vertical-align:middle}}
</style></head><body><h1>TradeSense AI | Pearson correlation matrix</h1>
<p>Training-period feature observations only. Select or hover over a cell to inspect the coefficient. Column numbers correspond to the numbered row labels.</p>
<p><span class="swatch"></span> -1 to +1 &nbsp; | &nbsp; Gold outline: |r| &ge; {HIGH_CORRELATION} (excluding self-correlations) &nbsp; | &nbsp; Gray N/A: undefined.</p>
<div class="panel"><p id="detail" aria-live="polite">Select a feature pair.</p><div class="scroll">
<table><thead><tr><th scope="col">Feature</th>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>
</div></div><script>document.querySelectorAll('.cell').forEach(b=>{{const show=()=>document.getElementById('detail').textContent=b.dataset.detail; b.addEventListener('click',show); b.addEventListener('focus',show); b.addEventListener('mouseenter',show);}});</script>
</body></html>'''
