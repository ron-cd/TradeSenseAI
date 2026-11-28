
import numpy as np
import pandas as pd


from ml.preprocessing.partition_config import (
    CANDLE_INTERVAL,
    PREDICTION_HORIZON,
    WARMUP_CANDLES,
)

from ml.preprocessing.dataset_split import (
    validate_timeline,
)


# ============================================================
# Leakage Audit Configuration
# ============================================================


AUDIT_VERSION = "leakage-audit-v1"

LABEL_THRESHOLD = 0.003

LABEL_ATOL = 1e-12

FEATURE_ATOL = 1e-12

FEATURE_RTOL = 1e-10


LABEL_NAMES = np.array([
    "DOWN",
    "NEUTRAL",
    "UP",
])


LABEL_COLUMNS = (
    "open_time",
    "prediction_time",
    "target_time",
    "reference_close",
    "future_close",
    "future_return",
    "label",
    "label_id",
)


# ============================================================
# Strict Timestamp Comparison
# ============================================================


def require_same_times(actual, expected, name):

    actual = actual.reset_index(drop=True)

    expected = expected.reset_index(drop=True)


    for times in (actual, expected):

        if (
            not isinstance(times.dtype, pd.DatetimeTZDtype)
            or str(times.dt.tz) != "UTC"
            or times.isna().any()
        ):

            raise ValueError(
                f"{name}: invalid UTC timestamps."
            )


    if (
        len(actual) != len(expected)
        or not actual.eq(expected).all()
    ):

        raise ValueError(
            f"{name}: timestamp mismatch."
        )


# ============================================================
# Independent Label Classification
# ============================================================


def classify_returns(returns):

    values = np.asarray(
        returns,
        dtype=np.float64,
    )


    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite future returns."
        )


    down = (
        (values <= -LABEL_THRESHOLD)
        | (
            np.abs(values + LABEL_THRESHOLD)
            <= LABEL_ATOL
        )
    )


    up = (
        (values >= LABEL_THRESHOLD)
        | (
            np.abs(values - LABEL_THRESHOLD)
            <= LABEL_ATOL
        )
    )


    return np.select(
        [down, up],
        [0, 2],
        default=1,
    ).astype(np.int64)


# ============================================================
# Numeric Column Verification
# ============================================================


def numeric_values(frame, column):

    series = frame[column]


    if not pd.api.types.is_numeric_dtype(series.dtype):

        raise ValueError(
            f"{column}: expected numeric values."
        )


    values = series.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )


    if not np.isfinite(values).all():

        raise ValueError(
            f"{column}: non-finite values."
        )


    return values


# ============================================================
# Independent Prediction Label Audit
# ============================================================


def audit_labels(candles, labels):

    times = validate_timeline(candles)

    validate_timeline(labels)


    if set(labels.columns) != set(LABEL_COLUMNS):

        raise ValueError(
            "Unexpected label schema."
        )


    horizon = (
        PREDICTION_HORIZON
        // CANDLE_INTERVAL
    )


    if len(candles) <= horizon:

        raise ValueError(
            "Insufficient candles for label audit."
        )


    close = numeric_values(
        candles,
        "close",
    )


    if (close <= 0).any():

        raise ValueError(
            "Closing prices must be positive."
        )


    # Construct independent expected observations.

    reference = close[:-horizon]

    future = close[horizon:]

    returns = future / reference - 1.0

    expected_ids = classify_returns(returns)


    expected_open = (
        times.iloc[:-horizon]
        .reset_index(drop=True)
    )


    expected_prediction = (
        expected_open + CANDLE_INTERVAL
    )


    expected_target = (
        expected_prediction
        + PREDICTION_HORIZON
    )


    require_same_times(
        labels["open_time"],
        expected_open,
        "Label open_time",
    )


    require_same_times(
        labels["prediction_time"],
        expected_prediction,
        "Prediction time",
    )


    require_same_times(
        labels["target_time"],
        expected_target,
        "Target time",
    )


    # Verify exact closing-price references.

    actual_reference = numeric_values(
        labels,
        "reference_close",
    )


    actual_future = numeric_values(
        labels,
        "future_close",
    )


    if not np.array_equal(
        actual_reference,
        reference,
    ):

        raise ValueError(
            "Reference closing price mismatch."
        )


    if not np.array_equal(
        actual_future,
        future,
    ):

        raise ValueError(
            "Future closing price mismatch."
        )


    # Verify independently reconstructed future returns.

    actual_returns = numeric_values(
        labels,
        "future_return",
    )


    if not np.allclose(
        actual_returns,
        returns,
        rtol=0,
        atol=LABEL_ATOL,
    ):

        raise ValueError(
            "Future return mismatch."
        )


    # Verify class IDs and class names.

    if (
        not pd.api.types.is_integer_dtype(
            labels["label_id"].dtype
        )
        or labels["label_id"].isna().any()
    ):

        raise ValueError(
            "Invalid label_id data type."
        )


    actual_ids = labels["label_id"].to_numpy()


    if not np.array_equal(
        actual_ids,
        expected_ids,
    ):

        raise ValueError(
            "Label ID mismatch."
        )


    if not np.array_equal(
        classify_returns(actual_returns),
        expected_ids,
    ):

        raise ValueError(
            "Stored return classification mismatch."
        )


    if (
        labels["label"].isna().any()
        or not np.array_equal(
            labels["label"].to_numpy(),
            LABEL_NAMES[expected_ids],
        )
    ):

        raise ValueError(
            "Label name mismatch."
        )


    partition_end = (
        times.iloc[-1] + CANDLE_INTERVAL
    )


    if (
        labels["target_time"] > partition_end
    ).any():

        raise ValueError(
            "Target horizon crosses candle boundary."
        )


    return {

        "verified_labels": int(len(labels)),

        "excluded_tail_candles": int(horizon),

        "target_boundary_violations": 0,

        "maximum_return_error": float(
            np.max(
                np.abs(actual_returns - returns)
            )
        ),

        "class_counts": {

            str(name): int(
                np.count_nonzero(actual_ids == i)
            )

            for i, name in enumerate(LABEL_NAMES)

        },

    }


# ============================================================
# Feature Comparison
# ============================================================


def compare_features(
    actual,
    expected,
    feature_columns,
    *,
    name,
):

    schema = (
        "open_time",
        *feature_columns,
    )


    if (
        tuple(actual.columns) != schema
        or tuple(expected.columns) != schema
    ):

        raise ValueError(
            f"{name}: feature schema mismatch."
        )


    require_same_times(
        actual["open_time"],
        expected["open_time"],
        name,
    )


    if actual.empty:

        raise ValueError(
            f"{name}: empty feature comparison."
        )


    a = actual[list(feature_columns)].to_numpy()

    b = expected[list(feature_columns)].to_numpy()


    if (
        a.dtype != np.float64
        or b.dtype != np.float64
    ):

        raise ValueError(
            f"{name}: expected float64 features."
        )


    if (
        not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):

        raise ValueError(
            f"{name}: non-finite feature values."
        )


    if not np.allclose(
        a,
        b,
        rtol=FEATURE_RTOL,
        atol=FEATURE_ATOL,
    ):

        error = np.max(
            np.abs(a - b)
        )


        raise ValueError(
            f"{name}: feature comparison failed. "
            f"Maximum absolute error: {error}"
        )


    return {

        "rows": int(len(actual)),

        "values_compared": int(a.size),

        "maximum_absolute_error": float(
            np.max(np.abs(a - b))
        ),

    }


# ============================================================
# Future Candle Mutation
# ============================================================


def mutate_future_candles(
    candles,
    cutoff_position,
):

    if not 0 <= cutoff_position < len(candles) - 1:

        raise ValueError(
            "Mutation requires historical and future rows."
        )


    changed = (
        candles.copy()
        .reset_index(drop=True)
    )


    future_start = cutoff_position + 1

    count = len(changed) - future_start


    # Vary prices while preserving each candle's
    # internal OHLC ordering.

    positions = np.arange(count)

    price_factor = (
        1.12
        + 0.04 * np.sin(positions / 5.0)
    )


    volume_factor = (
        2.5
        + 0.5 * np.cos(positions / 7.0)
    )


    for column in (
        "open",
        "high",
        "low",
        "close",
    ):

        changed.loc[
            future_start:,
            column,
        ] *= price_factor


    # Scale both volume columns together.

    for column in (
        "volume",
        "taker_buy_base_asset_volume",
    ):

        changed.loc[
            future_start:,
            column,
        ] *= volume_factor


    return changed


# ============================================================
# Feature Causality Audit
# ============================================================


def audit_feature_causality(
    candles,
    builder,
    feature_columns,
    cutoff_positions,
):

    validate_timeline(candles)


    baseline = builder(candles)

    results = []


    for position in cutoff_positions:

        if not (
            WARMUP_CANDLES - 1
            <= position
            < len(candles) - 1
        ):

            raise ValueError(
                "Invalid causality audit cutoff."
            )


        cutoff = candles["open_time"].iloc[
            position
        ]


        expected = baseline.loc[
            baseline["open_time"] <= cutoff
        ]


        # ----------------------------------------------------
        # Independent historical prefix calculation
        # ----------------------------------------------------

        prefix = candles.iloc[
            :position + 1
        ].copy()


        prefix_features = builder(prefix)


        prefix_result = compare_features(
            prefix_features,
            expected,
            feature_columns,
            name="Historical prefix invariance",
        )


        # ----------------------------------------------------
        # Change future prices and volumes
        # ----------------------------------------------------

        changed = mutate_future_candles(
            candles,
            position,
        )


        pd.testing.assert_frame_equal(
            candles.iloc[:position + 1]
            .reset_index(drop=True),

            changed.iloc[:position + 1]
            .reset_index(drop=True),

            check_exact=True,
        )


        changed_features = builder(changed)


        historical_features = changed_features.loc[
            changed_features["open_time"] <= cutoff
        ]


        mutation_result = compare_features(
            historical_features,
            expected,
            feature_columns,
            name="Future mutation invariance",
        )


        # ----------------------------------------------------
        # Verify that the mutation was not ineffective
        # ----------------------------------------------------

        original_future = baseline.loc[
            baseline["open_time"] > cutoff,
            list(feature_columns),
        ].to_numpy()


        modified_future = changed_features.loc[
            changed_features["open_time"] > cutoff,
            list(feature_columns),
        ].to_numpy()


        if (
            original_future.shape
            != modified_future.shape
            or original_future.size == 0
        ):

            raise ValueError(
                "Unexpected future feature coverage."
            )


        if np.allclose(
            original_future,
            modified_future,
            atol=FEATURE_ATOL,
            rtol=FEATURE_RTOL,
        ):

            raise ValueError(
                "Future mutation did not change later features."
            )


        results.append({

            "cutoff": str(cutoff),

            "prefix": prefix_result,

            "future_mutation": mutation_result,

            "later_features_changed": True,

        })


    return results


# ============================================================
# Synthetic Candle Generation
# ============================================================


def synthetic_candles(
    start,
    rows,
    *,
    base_price=100.0,
):

    if rows <= 0 or base_price <= 0:

        raise ValueError(
            "Invalid synthetic candle configuration."
        )


    positions = np.arange(
        rows,
        dtype=np.float64,
    )


    close = base_price * (

        1.0

        + 0.015 * np.sin(positions / 17.0)

        + 0.003 * np.cos(positions / 3.0)

    )


    opening = np.concatenate([
        [base_price],
        close[:-1],
    ])


    high = np.maximum(
        opening,
        close,
    ) * 1.001


    low = np.minimum(
        opening,
        close,
    ) * 0.999


    volume = (
        20.0
        + 5.0 * np.sin(positions / 9.0)
    )


    taker_ratio = (
        0.5
        + 0.2 * np.cos(positions / 11.0)
    )


    return pd.DataFrame({

        "open_time": pd.date_range(
            start,
            periods=rows,
            freq="min",
        ).as_unit("us"),

        "open": opening,

        "high": high,

        "low": low,

        "close": close,

        "volume": volume,

        "taker_buy_base_asset_volume": (
            volume * taker_ratio
        ),

    })


# ============================================================
# Partition Extension Audit
# ============================================================


def audit_partition_extension(
    candles,
    baseline_features,
    synthetic_future,
    builder,
    feature_columns,
):

    times = validate_timeline(candles)

    future_times = validate_timeline(
        synthetic_future
    )


    cutoff = times.iloc[-1]


    if future_times.iloc[0] != (
        cutoff + CANDLE_INTERVAL
    ):

        raise ValueError(
            "Synthetic continuation is not contiguous."
        )


    combined = pd.concat(
        [candles, synthetic_future],
        ignore_index=True,
    )


    validate_timeline(combined)


    extended = builder(combined)


    historical = extended.loc[
        extended["open_time"] <= cutoff
    ]


    result = compare_features(
        historical,
        baseline_features,
        feature_columns,
        name="Partition extension invariance",
    )


    added = extended.loc[
        extended["open_time"] > cutoff
    ]


    require_same_times(
        added["open_time"],
        future_times,
        "Synthetic continuation coverage",
    )


    result["synthetic_future_rows"] = int(
        len(added)
    )


    result["historical_cutoff"] = str(
        cutoff
    )


    return result


# ============================================================
# Exact Feature-Label Alignment Audit
# ============================================================


def audit_alignment(
    features,
    labels,
    plan,
    feature_columns,
    extractor,
):

    validate_timeline(features)

    validate_timeline(labels)


    if tuple(features.columns) != (
        "open_time",
        *feature_columns,
    ):

        raise ValueError(
            "Unexpected feature schema."
        )


    expected_features = plan.loc[
        plan["feature_eligible"],
        "open_time",
    ]


    expected_labels = plan.loc[
        plan["label_eligible"],
        "open_time",
    ]


    expected_supervised = plan.loc[
        plan["supervised_eligible"],
        "open_time",
    ]


    require_same_times(
        features["open_time"],
        expected_features,
        "Complete feature coverage",
    )


    require_same_times(
        labels["open_time"],
        expected_labels,
        "Complete label coverage",
    )


    # Select the approved timestamp intersection.

    aligned_features = features.loc[

        features["open_time"].isin(
            expected_supervised
        )

    ].reset_index(drop=True)


    aligned_labels = labels.loc[

        labels["open_time"].isin(
            expected_supervised
        )

    ].reset_index(drop=True)


    require_same_times(
        aligned_features["open_time"],
        expected_supervised,
        "Supervised feature alignment",
    )


    require_same_times(
        aligned_labels["open_time"],
        expected_supervised,
        "Supervised label alignment",
    )


    if aligned_features.empty:

        raise ValueError(
            "No supervised observations."
        )


    # Use the existing production model-input extractor.

    X = extractor(aligned_features)


    if tuple(X.columns) != tuple(feature_columns):

        raise ValueError(
            "Forbidden or incorrectly ordered model inputs."
        )


    pd.testing.assert_frame_equal(

        X.reset_index(drop=True),

        aligned_features[list(feature_columns)]
        .reset_index(drop=True),

        check_exact=True,

    )


    if not np.isfinite(X.to_numpy()).all():

        raise ValueError(
            "Non-finite model inputs."
        )


    y = aligned_labels["label_id"]


    if (
        y.isna().any()
        or not y.isin([0, 1, 2]).all()
    ):

        raise ValueError(
            "Invalid supervised target IDs."
        )


    return {

        "feature_rows": int(len(features)),

        "label_rows": int(len(labels)),

        "aligned_rows": int(len(X)),

        "features_excluded": int(
            len(features) - len(X)
        ),

        "labels_excluded": int(
            len(labels) - len(y)
        ),

        "model_input_shape": [
            int(n) for n in X.shape
        ],

        "first_aligned_open": str(
            aligned_features["open_time"].iloc[0]
        ),

        "last_aligned_open": str(
            aligned_features["open_time"].iloc[-1]
        ),

        "class_counts": {

            str(name): int((y == i).sum())

            for i, name in enumerate(LABEL_NAMES)

        },

    }


# ============================================================
# Short Historical Context Diagnostics
# ============================================================


def diagnose_short_context(
    candles,
    full_features,
    builder,
    feature_columns,
    checkpoints,
    context_lengths,
):

    results = []


    for position in checkpoints:

        timestamp = candles["open_time"].iloc[
            position
        ]


        reference = full_features.loc[
            full_features["open_time"] == timestamp,
            list(feature_columns),
        ]


        if len(reference) != 1:

            raise ValueError(
                "Missing continuous-history reference."
            )


        reference_values = (
            reference.iloc[0].to_numpy()
        )


        for length in context_lengths:

            if (
                length < WARMUP_CANDLES
                or position + 1 < length
            ):

                raise ValueError(
                    "Invalid short-context length."
                )


            window = candles.iloc[

                position + 1 - length:
                position + 1

            ].copy().reset_index(drop=True)


            calculated = builder(window)


            if calculated["open_time"].iloc[-1] != timestamp:

                raise ValueError(
                    "Short-context timestamp mismatch."
                )


            current = calculated[
                list(feature_columns)
            ].iloc[-1].to_numpy()


            if not np.isfinite(current).all():

                raise ValueError(
                    "Non-finite short-context features."
                )


            errors = np.abs(
                current - reference_values
            )


            close = np.isclose(
                current,
                reference_values,
                atol=FEATURE_ATOL,
                rtol=FEATURE_RTOL,
            )


            results.append({

                "checkpoint": str(timestamp),

                "context_candles": int(length),

                "features_outside_tolerance": [

                    name

                    for name, matches in zip(
                        feature_columns,
                        close,
                    )

                    if not matches

                ],

                "absolute_errors": {

                    name: float(error)

                    for name, error in zip(
                        feature_columns,
                        errors,
                    )

                },

            })


    return results
