import numpy as np

import pandas as pd


from app.features.feature_pipeline import (
    FEATURE_COLUMNS,
    build_features,
)


from ml.preprocessing.partition_config import (
    DATA_START,
    FIRST_READY_OPEN,
    CANDLE_INTERVAL,
    PREDICTION_HORIZON,

    TRAIN,
    VALIDATION,
    TEST,

    expected_counts,
)


from ml.preprocessing.dataset_split import (
    validate_timeline,
    select_partition,
    verify_feature_timestamps,
)


from ml.preprocessing.leakage_audit import (
    LABEL_COLUMNS,
    LABEL_THRESHOLD,
    LABEL_ATOL,

    audit_labels,
    compare_features,
    require_same_times,
)


from ml.preprocessing.supervised_dataset import (
    build_supervised,
)


# ============================================================
# Held-Out Dataset Configuration
# ============================================================


HELDOUT_VERSION = "heldout-v1"


HELDOUT_PARTITIONS = (
    VALIDATION,
    TEST,
)


# ============================================================
# Approved Held-Out Partition Validation
# ============================================================


def require_heldout_partition(partition):

    if partition not in HELDOUT_PARTITIONS:

        raise ValueError(
            "Expected validation or test partition."
        )


# ============================================================
# Test Partition Access Protection
# ============================================================


def require_seal_access(
    partition,
    *,
    seal_test=False,
):

    require_heldout_partition(partition)


    if partition == TEST and not seal_test:

        raise PermissionError(
            "Test construction and storage verification "
            "require explicit sealed-test authorization."
        )


    if partition == VALIDATION and seal_test:

        raise ValueError(
            "Sealed-test authorization is only for test."
        )


# ============================================================
# Required Historical Context Length
# ============================================================


def expected_context_rows(partition):

    require_heldout_partition(partition)


    return int(

        (partition.end - DATA_START)

        // CANDLE_INTERVAL

    )


# ============================================================
# Continuous Historical Context Verification
# ============================================================


def validate_context(candles, partition):

    require_heldout_partition(partition)


    times = validate_timeline(candles)


    if len(candles) != expected_context_rows(partition):

        raise ValueError(
            "Incorrect historical context length."
        )


    if times.iloc[0] != DATA_START:

        raise ValueError(
            "Historical context must start at DATA_START."
        )


    expected_last = (

        partition.end

        - CANDLE_INTERVAL

    )


    if times.iloc[-1] != expected_last:

        raise ValueError(
            "Historical context does not end "
            "at the requested partition boundary."
        )


# ============================================================
# Partition-Specific Prediction Label Construction
# ============================================================


def build_partition_labels(candles, partition):

    require_heldout_partition(partition)


    times = validate_timeline(candles)


    expected = expected_counts(partition)


    if len(candles) != expected["candles"]:

        raise ValueError(
            "Incorrect partition candle count."
        )


    if (

        times.iloc[0] != partition.start

        or times.iloc[-1] != (
            partition.end - CANDLE_INTERVAL
        )

    ):

        raise ValueError(
            "Label source contains incorrect "
            "partition boundaries."
        )


    if not pd.api.types.is_numeric_dtype(
        candles["close"].dtype
    ):

        raise ValueError(
            "Closing prices must be numeric."
        )


    close = candles["close"].to_numpy(

        dtype=np.float64,

        na_value=np.nan,

    )


    if (

        not np.isfinite(close).all()

        or (close <= 0).any()

    ):

        raise ValueError(
            "Invalid closing prices."
        )


    # --------------------------------------------------------
    # Determine prediction horizon in candle units
    # --------------------------------------------------------

    horizon = int(

        PREDICTION_HORIZON

        // CANDLE_INTERVAL

    )


    # --------------------------------------------------------
    # Calculate partition-local reference and future prices
    # --------------------------------------------------------

    reference = close[:-horizon]

    future = close[horizon:]


    returns = (

        future / reference

        - 1.0

    )


    if not np.isfinite(returns).all():

        raise ValueError(
            "Non-finite future returns."
        )


    # --------------------------------------------------------
    # Apply the approved label-v1 threshold convention
    # --------------------------------------------------------

    down = (

        (returns <= -LABEL_THRESHOLD)

        | np.isclose(

            returns,

            -LABEL_THRESHOLD,

            atol=LABEL_ATOL,

            rtol=0,

        )

    )


    up = (

        (returns >= LABEL_THRESHOLD)

        | np.isclose(

            returns,

            LABEL_THRESHOLD,

            atol=LABEL_ATOL,

            rtol=0,

        )

    )


    ids = np.full(

        len(returns),

        1,

        dtype=np.int8,

    )


    ids[down] = 0

    ids[up] = 2


    names = np.array([

        "DOWN",

        "NEUTRAL",

        "UP",

    ])


    # --------------------------------------------------------
    # Calculate exact prediction and target timestamps
    # --------------------------------------------------------

    opens = (

        times.iloc[:-horizon]

        .reset_index(drop=True)

        .dt.as_unit("us")

    )


    prediction = (

        opens

        + CANDLE_INTERVAL

    )


    target = (

        prediction

        + PREDICTION_HORIZON

    )


    # --------------------------------------------------------
    # Construct the original label-v1 schema
    # --------------------------------------------------------

    labels = pd.DataFrame({

        "open_time": opens,

        "prediction_time": prediction,

        "target_time": target,

        "reference_close": reference,

        "future_close": future,

        "future_return": returns,

        "label": names[ids],

        "label_id": ids,

    })


    labels = labels.loc[:, list(LABEL_COLUMNS)]


    if len(labels) != expected["labels"]:

        raise ValueError(
            "Incorrect eligible label count."
        )


    if labels["target_time"].iloc[-1] != partition.end:

        raise ValueError(
            "Incorrect final target completion."
        )


    if (

        labels["target_time"] > partition.end

    ).any():

        raise ValueError(
            "Target crosses partition boundary."
        )


    # Independently audit the new labels using our
    # existing leakage-audit-v1 implementation.
    #
    # Its class-count results are deliberately not printed.

    audit_labels(

        candles,

        labels,

    )


    return labels


# ============================================================
# Global Feature Coverage Verification
# ============================================================


def validate_continuous_features(
    features,
    partition,
):

    require_heldout_partition(partition)


    validate_timeline(features)


    expected_schema = (

        "open_time",

        *FEATURE_COLUMNS,

    )


    if tuple(features.columns) != expected_schema:

        raise ValueError(
            "Incorrect continuous feature schema."
        )


    expected_times = pd.Series(

        pd.date_range(

            FIRST_READY_OPEN,

            partition.end,

            freq="min",

            inclusive="left",

        ).as_unit("us")

    )


    require_same_times(

        features["open_time"],

        expected_times,

        "Continuous feature coverage",

    )


# ============================================================
# Exact Historical Feature Reproducibility
# ============================================================


def require_exact_features(
    actual,
    expected,
    *,
    name,
):

    result = compare_features(

        actual,

        expected,

        FEATURE_COLUMNS,

        name=name,

    )


    # Keep the existing tolerances unchanged.
    # Additionally require zero measured difference
    # for these fixed-runtime historical comparisons.

    if result["maximum_absolute_error"] != 0.0:

        raise ValueError(
            f"{name}: exact reproducibility failed."
        )


    return result


# ============================================================
# Complete Held-Out Dataset Construction
# ============================================================


def build_heldout(
    context,
    partition,
    training_features,
    *,
    seal_test=False,
):

    require_seal_access(

        partition,

        seal_test=seal_test,

    )


    # --------------------------------------------------------
    # Verify the complete historical context
    # --------------------------------------------------------

    validate_context(

        context,

        partition,

    )


    verify_feature_timestamps(

        training_features,

        TRAIN,

    )


    # --------------------------------------------------------
    # Calculate features continuously from DATA_START
    # --------------------------------------------------------

    continuous = build_features(context)


    validate_continuous_features(

        continuous,

        partition,

    )


    # --------------------------------------------------------
    # Verify every existing training feature
    # --------------------------------------------------------

    historical_training = continuous.loc[

        continuous["open_time"] < TRAIN.end

    ].reset_index(drop=True)


    training_check = require_exact_features(

        historical_training,

        training_features,

        name="Permanent training feature reproducibility",

    )


    del historical_training


    evidence = {

        "historical_context_rows": int(len(context)),

        "training_feature_reproducibility": (
            training_check
        ),

    }


    # --------------------------------------------------------
    # Test only:
    # Verify that including test candles does not change
    # earlier validation features.
    # --------------------------------------------------------

    if partition == TEST:

        earlier_context = context.loc[

            context["open_time"] < VALIDATION.end

        ].reset_index(drop=True)


        validate_context(

            earlier_context,

            VALIDATION,

        )


        earlier_features = build_features(
            earlier_context
        )


        validate_continuous_features(

            earlier_features,

            VALIDATION,

        )


        reference_validation = select_partition(

            earlier_features,

            VALIDATION,

        )


        extended_validation = select_partition(

            continuous,

            VALIDATION,

        )


        evidence["validation_feature_reproducibility"] = (

            require_exact_features(

                extended_validation,

                reference_validation,

                name="Validation feature reproducibility",

            )

        )


        del earlier_context

        del earlier_features

        del reference_validation

        del extended_validation


    # --------------------------------------------------------
    # Retain only the requested partition's feature rows
    # --------------------------------------------------------

    features = select_partition(

        continuous,

        partition,

    )


    del continuous


    verify_feature_timestamps(

        features,

        partition,

    )


    # --------------------------------------------------------
    # Select partition-local source candles
    # --------------------------------------------------------

    candles = select_partition(

        context,

        partition,

    )


    # --------------------------------------------------------
    # Construct partition-local labels
    # --------------------------------------------------------

    labels = build_partition_labels(

        candles,

        partition,

    )


    # --------------------------------------------------------
    # Reuse supervised-v1 construction
    # --------------------------------------------------------

    supervised = build_supervised(

        candles,

        features,

        labels,

        partition,

    )


    expected = expected_counts(partition)


    if len(supervised) != expected["supervised"]:

        raise ValueError(
            "Incorrect held-out supervised row count."
        )


    evidence.update({

        "partition": partition.name,

        "partition_candles": int(len(candles)),

        "ready_features": int(len(features)),

        "eligible_labels": int(len(labels)),

        "supervised_rows": int(len(supervised)),

        "additional_warmup_exclusions": (

            len(candles) - len(features)

        ),

        "label_boundary_exclusions": (

            len(candles) - len(labels)

        ),

        "target_boundary_violations": 0,

    })


    return supervised, evidence