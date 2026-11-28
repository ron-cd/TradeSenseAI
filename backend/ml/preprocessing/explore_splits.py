
from time import perf_counter

import pandas as pd


from app.features.feature_pipeline import (
    FEATURE_COLUMNS,
    REQUIRED_CANDLE_COLUMNS,
    validate_ready_features,
)


from ml.preprocessing.partition_config import (
    PARTITION_VERSION,
    DATA_START,
    DATA_END,
    CANDLE_INTERVAL,
    FIRST_READY_OPEN,
    WARMUP_CANDLES,
    PARTITIONS,
    TRAIN,
    expected_counts,
)


from ml.preprocessing.dataset_split import (
    validate_timeline,
    select_partition,
    select_historical_context,
    build_partition_plan,
    verify_feature_timestamps,
)


from ml.preprocessing.explore_labels import (
    load_training_candles,
)


from ml.preprocessing.export_features import (
    load_training_features,
)


# ============================================================
# Display Partition Eligibility Results
# ============================================================


def print_plan_summary(plan, partition):

    feature_rows = plan.loc[
        plan["feature_eligible"]
    ]


    label_rows = plan.loc[
        plan["label_eligible"]
    ]


    supervised_rows = plan.loc[
        plan["supervised_eligible"]
    ]


    feature_count = len(feature_rows)

    label_count = len(label_rows)

    supervised_count = len(supervised_rows)


    print(
        f"\nPartition: {partition.name}"
    )


    print(
        f"Source candles: {len(plan):,}"
    )


    print(
        f"Feature exclusions: "
        f"{len(plan) - feature_count:,}"
    )


    print(
        f"Ready features: {feature_count:,}"
    )


    print(
        f"Label exclusions: "
        f"{len(plan) - label_count:,}"
    )


    print(
        f"Eligible labels: {label_count:,}"
    )


    print(
        f"Supervised observations: "
        f"{supervised_count:,}"
    )


    print(
        f"\nFirst ready feature: "
        f"{feature_rows['open_time'].iloc[0]}"
    )


    print(
        f"Last ready feature: "
        f"{feature_rows['open_time'].iloc[-1]}"
    )


    print(
        f"\nFirst eligible label: "
        f"{label_rows['open_time'].iloc[0]}"
    )


    print(
        f"Last eligible label: "
        f"{label_rows['open_time'].iloc[-1]}"
    )


    print(
        f"Last eligible target time: "
        f"{label_rows['target_time'].iloc[-1]}"
    )


    print(
        f"\nFirst supervised observation: "
        f"{supervised_rows['open_time'].iloc[0]}"
    )


    print(
        f"Last supervised observation: "
        f"{supervised_rows['open_time'].iloc[-1]}"
    )


# ============================================================
# Stage A - Synthetic Chronological Verification
# ============================================================


def verify_synthetic_splits():

    print("\n" + "=" * 65)

    print("STAGE A - SYNTHETIC CHRONOLOGICAL VERIFICATION")

    print("=" * 65)


    # Generate timestamps only.
    # No historical prices are loaded.

    timeline = pd.DataFrame({

        "open_time": pd.date_range(
            DATA_START,
            DATA_END,
            freq="min",
            inclusive="left",
        ),

    })


    validate_timeline(timeline)


    expected_total = sum(
        partition.candle_count
        for partition in PARTITIONS
    )


    if len(timeline) != expected_total:

        raise ValueError(
            "Unexpected synthetic timeline length."
        )


    print(
        f"\nSynthetic timestamps: "
        f"{len(timeline):,}"
    )


    print(
        "Complete chronological timeline: PASSED"
    )


    total_supervised = 0


    # Verify each approved partition.

    for partition in PARTITIONS:

        selected = select_partition(
            timeline,
            partition,
        )


        context = select_historical_context(
            timeline,
            partition,
        )


        plan = build_partition_plan(
            selected,
            partition,
        )


        print_plan_summary(
            plan,
            partition,
        )


        expected_context = (
            (partition.end - DATA_START)
            // CANDLE_INTERVAL
        )


        if len(context) != expected_context:

            raise ValueError(
                "Historical context count mismatch."
            )


        print(
            f"\nContinuous history: "
            f"{len(context):,} candles"
        )


        print(
            f"Context start: "
            f"{context['open_time'].iloc[0]}"
        )


        print(
            f"Context end: "
            f"{context['open_time'].iloc[-1]}"
        )


        # Verify one prediction-specific cutoff.

        cutoff = (
            partition.start
            + 30 * CANDLE_INTERVAL
        )


        prediction_context = (
            select_historical_context(
                timeline,
                partition,
                through_open=cutoff,
            )
        )


        if prediction_context["open_time"].iloc[-1] != cutoff:

            raise ValueError(
                "Prediction-specific context cutoff failed."
            )


        print(
            "Prediction-specific cutoff: PASSED"
        )


        print(
            "Partition eligibility: PASSED"
        )


        total_supervised += int(
            plan["supervised_eligible"].sum()
        )


        print("-" * 65)


    expected_supervised = sum(

        expected_counts(partition)["supervised"]

        for partition in PARTITIONS

    )


    if total_supervised != expected_supervised:

        raise ValueError(
            "Total supervised observation count mismatch."
        )


    print(
        f"\nTotal supervised observations: "
        f"{total_supervised:,}"
    )


    print(
        "All three synthetic partitions: PASSED"
    )


    print(
        "No market prices loaded during Stage A."
    )


# ============================================================
# Stage B - Actual Training Verification
# ============================================================


def verify_actual_training():

    print("\n" + "=" * 65)

    print("STAGE B - ACTUAL TRAINING DATA VERIFICATION")

    print("=" * 65)


    print(
        "\nLoading approved training candles only..."
    )


    candles = load_training_candles(
        columns=list(REQUIRED_CANDLE_COLUMNS)
    )


    validate_timeline(candles)


    expected = expected_counts(TRAIN)


    if len(candles) != expected["candles"]:

        raise ValueError(
            "Unexpected actual training candle count."
        )


    if (
        candles["open_time"].iloc[0]
        != TRAIN.start
    ):

        raise ValueError(
            "Incorrect actual training start."
        )


    if (
        candles["open_time"].iloc[-1]
        != TRAIN.end - CANDLE_INTERVAL
    ):

        raise ValueError(
            "Incorrect actual training end."
        )


    print(
        f"\nActual training candles: "
        f"{len(candles):,}"
    )


    print(
        "Actual training boundaries: PASSED"
    )


    # --------------------------------------------------------
    # Verify complete training partition
    # --------------------------------------------------------

    train = select_partition(
        candles,
        TRAIN,
    )


    pd.testing.assert_frame_equal(
        candles.reset_index(drop=True),
        train,
        check_exact=True,
    )


    print(
        "Complete training partition selection: PASSED"
    )


    # --------------------------------------------------------
    # Build actual training eligibility plan
    # --------------------------------------------------------

    plan = build_partition_plan(
        train,
        TRAIN,
    )


    print_plan_summary(
        plan,
        TRAIN,
    )


    print(
        "\nActual training eligibility plan: PASSED"
    )


    # --------------------------------------------------------
    # Verify prediction-specific historical context
    # --------------------------------------------------------

    context = select_historical_context(
        train,
        TRAIN,
        through_open=FIRST_READY_OPEN,
    )


    if len(context) != WARMUP_CANDLES:

        raise ValueError(
            "Incorrect first-ready historical context."
        )


    pd.testing.assert_frame_equal(

        context,

        candles.iloc[:WARMUP_CANDLES]
        .reset_index(drop=True),

        check_exact=True,

    )


    print(
        "\nFirst-ready historical context: PASSED"
    )


    print(
        f"Context candles: {len(context):,}"
    )


    print(
        f"Context cutoff: "
        f"{context['open_time'].iloc[-1]}"
    )


    # --------------------------------------------------------
    # Load permanent feature-v1 artifact
    # --------------------------------------------------------

    print(
        "\nLoading verified permanent training features..."
    )


    features = load_training_features()


    validate_ready_features(features)


    verify_feature_timestamps(
        features,
        TRAIN,
    )


    expected_shape = (
        expected["features"],
        len(FEATURE_COLUMNS) + 1,
    )


    if features.shape != expected_shape:

        raise ValueError(
            "Permanent feature shape mismatch."
        )


    # --------------------------------------------------------
    # Compare actual feature timestamps against plan
    # --------------------------------------------------------

    expected_times = (

        plan.loc[
            plan["feature_eligible"],
            "open_time",
        ]

        .reset_index(drop=True)

    )


    actual_times = (
        features["open_time"]
        .reset_index(drop=True)
    )


    if (
        len(actual_times) != len(expected_times)
        or not actual_times.eq(expected_times).all()
    ):

        raise ValueError(
            "Permanent feature timestamps "
            "do not match partition plan."
        )


    print(
        f"\nPermanent feature shape: "
        f"{features.shape}"
    )


    print(
        f"ML inputs: {len(FEATURE_COLUMNS)}"
    )


    print(
        "Permanent feature schema: PASSED"
    )


    print(
        "Permanent feature timestamp coverage: PASSED"
    )


    print(
        "Every stored feature timestamp matches plan: PASSED"
    )


    # --------------------------------------------------------
    # Display training boundaries
    # --------------------------------------------------------

    display_columns = [

        "open_time",

        "prediction_time",

        "target_time",

        "feature_eligible",

        "label_eligible",

        "supervised_eligible",

    ]


    print(
        "\nGlobal warm-up transition:"
    )


    print(

        plan[display_columns]

        .iloc[
            WARMUP_CANDLES - 3:
            WARMUP_CANDLES + 2
        ]

        .to_string(index=False)

    )


    print(
        "\nTraining label boundary transition:"
    )


    print(

        plan[display_columns]

        .tail(18)

        .to_string(index=False)

    )


    print(
        "\nACTUAL TRAINING VERIFICATION: PASSED"
    )


# ============================================================
# Main Exploration
# ============================================================


def main():

    started = perf_counter()


    print("=" * 65)

    print("TradeSense AI - Chronological Dataset Splitting")

    print("=" * 65)


    print(
        f"Partition version: {PARTITION_VERSION}"
    )


    print(
        f"Global warm-up: {WARMUP_CANDLES:,} candles"
    )


    print(
        f"ML feature count: {len(FEATURE_COLUMNS)}"
    )


    verify_synthetic_splits()


    verify_actual_training()


    elapsed = perf_counter() - started


    print("\n" + "=" * 65)

    print("CHRONOLOGICAL SPLITTING VERIFICATION COMPLETE")

    print("=" * 65)


    print(
        f"Elapsed: {elapsed:.2f} seconds"
    )


    print()

    print(
        "All three partitions verified using synthetic timestamps."
    )


    print(
        "Actual integration used training data only."
    )


    print(
        "Validation and test prices were not loaded."
    )


    print(
        "Actual prediction labels were not loaded."
    )


    print(
        "No permanent artifacts were modified."
    )


    print(
        "No supervised dataset was exported."
    )


    print(
        "No model was trained."
    )


if __name__ == "__main__":

    main()
