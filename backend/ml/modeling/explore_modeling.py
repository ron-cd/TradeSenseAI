import argparse

import tempfile

from pathlib import Path


import numpy as np

import pandas as pd

import scipy

import sklearn

import xgboost as xgb


from scipy.special import softmax


from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)


from ml.modeling.model_config import (
    MODELING_VERSION,

    RANDOM_SEED,
    NUM_CLASSES,

    CLASS_IDS,
    CLASS_NAMES,

    EXPECTED_DATASET_ID,
    EXPECTED_FEATURE_COUNT,
    EXPECTED_TRAIN_ROWS,
    EXPECTED_VALIDATION_ROWS,

    SYNTHETIC_ROWS,
    SMOKE_TEST_PARAMETERS,
)


from ml.modeling.environment import (
    verify as verify_environment,
)


from ml.preprocessing.supervised_config import (
    MODEL_FEATURE_COLUMNS,
    TIMESTAMP_COLUMNS,
)


# ============================================================
# Generate Synthetic Classification Data
# ============================================================


def make_synthetic_data():

    rng = np.random.default_rng(
        RANDOM_SEED
    )


    y = np.repeat(

        np.asarray(
            CLASS_IDS,
            dtype=np.int8,
        ),

        SYNTHETIC_ROWS // NUM_CLASSES,

    )


    values = rng.normal(

        loc=0.0,

        scale=0.25,

        size=(
            SYNTHETIC_ROWS,
            EXPECTED_FEATURE_COUNT,
        ),

    )


    # Introduce deliberately learnable synthetic patterns.
    #
    # These patterns do not represent actual market behavior.

    values[:, 0] += (

        y.astype(np.float64) - 1.0

    ) * 4.0


    values[:, 1] += (

        y.astype(np.float64) - 1.0

    ) * 2.0


    # Shuffling is permitted here because these are
    # artificial observations without chronological meaning.
    #
    # Actual BTCUSDT datasets must never be randomly split.

    order = rng.permutation(
        SYNTHETIC_ROWS
    )


    X = pd.DataFrame(

        values[order],

        columns=list(MODEL_FEATURE_COLUMNS),

        dtype="float64",

    )


    targets = pd.Series(

        y[order],

        name="label_id",

        dtype="int8",

    )


    return X, targets


# ============================================================
# Classification Probability Verification
# ============================================================


def validate_probabilities(
    probabilities,
    expected_rows,
):

    values = np.asarray(probabilities)


    if values.shape != (
        expected_rows,
        NUM_CLASSES,
    ):

        raise ValueError(
            "Incorrect probability matrix shape."
        )


    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite classification probabilities."
        )


    if (

        (values < 0.0).any()

        or (values > 1.0).any()

    ):

        raise ValueError(
            "Classification probability outside [0, 1]."
        )


    if not np.allclose(

        values.sum(axis=1),

        1.0,

        atol=1e-6,

        rtol=0.0,

    ):

        raise ValueError(
            "Classification probabilities do not sum to one."
        )


# ============================================================
# Class Ordering Verification
# ============================================================


def validate_class_order(model):

    actual = tuple(

        int(value)

        for value in model.classes_

    )


    if actual != CLASS_IDS:

        raise ValueError(
            "Incorrect classifier class ordering."
        )


# ============================================================
# Synthetic Classification Metrics
# ============================================================


def calculate_smoke_metrics(
    y,
    predictions,
    probabilities,
):

    validate_probabilities(

        probabilities,

        len(y),

    )


    return {

        "accuracy": float(

            accuracy_score(
                y,
                predictions,
            )

        ),

        "balanced_accuracy": float(

            balanced_accuracy_score(
                y,
                predictions,
            )

        ),

        "macro_f1": float(

            f1_score(

                y,

                predictions,

                labels=list(CLASS_IDS),

                average="macro",

                zero_division=0,

            )

        ),

        "log_loss": float(

            log_loss(

                y,

                probabilities,

                labels=list(CLASS_IDS),

            )

        ),

    }


# ============================================================
# Synthetic scikit-learn Decision Tree Verification
# ============================================================


def verify_decision_tree(X, y):

    model = DecisionTreeClassifier(

        max_depth=2,

        random_state=RANDOM_SEED,

    )


    model.fit(X, y)


    validate_class_order(model)


    predictions = model.predict(X)

    probabilities = model.predict_proba(X)


    validate_probabilities(

        probabilities,

        len(X),

    )


    np.testing.assert_array_equal(

        predictions,

        np.asarray(CLASS_IDS)[

            probabilities.argmax(axis=1)

        ],

    )


    metrics = calculate_smoke_metrics(

        y,

        predictions,

        probabilities,

    )


    return {

        "probability_shape": tuple(
            probabilities.shape
        ),

        "class_order": tuple(
            model.classes_
        ),

        "metrics": metrics,

    }


# ============================================================
# Synthetic XGBoost Model Construction
# ============================================================


def create_smoke_classifier():

    return xgb.XGBClassifier(

        **dict(SMOKE_TEST_PARAMETERS)

    )


# ============================================================
# Synthetic XGBoost Verification
# ============================================================


def verify_xgboost(X, y):

    model = create_smoke_classifier()


    model.fit(X, y)


    validate_class_order(model)


    predictions = model.predict(X)

    probabilities = model.predict_proba(X)


    validate_probabilities(

        probabilities,

        len(X),

    )


    # --------------------------------------------------------
    # Verify approved feature names and ordering
    # --------------------------------------------------------

    booster = model.get_booster()


    if tuple(booster.feature_names) != tuple(
        MODEL_FEATURE_COLUMNS
    ):

        raise ValueError(
            "Unexpected XGBoost feature ordering."
        )


    # --------------------------------------------------------
    # Verify probability-to-class conversion
    # --------------------------------------------------------

    expected_predictions = np.asarray(

        CLASS_IDS

    )[

        probabilities.argmax(axis=1)

    ]


    np.testing.assert_array_equal(

        predictions,

        expected_predictions,

    )


    # --------------------------------------------------------
    # Independently verify multiclass softmax using SciPy
    # --------------------------------------------------------

    margins = model.predict(

        X,

        output_margin=True,

    )


    if margins.shape != (
        len(X),
        NUM_CLASSES,
    ):

        raise ValueError(
            "Unexpected multiclass margin shape."
        )


    independent_probabilities = softmax(

        margins.astype(np.float64),

        axis=1,

    )


    np.testing.assert_allclose(

        probabilities,

        independent_probabilities,

        atol=1e-6,

        rtol=0.0,

    )


    # --------------------------------------------------------
    # Verify repeatability under the fixed smoke configuration
    # --------------------------------------------------------

    repeated_model = create_smoke_classifier()


    repeated_model.fit(X, y)


    repeated_probabilities = (

        repeated_model.predict_proba(X)

    )


    np.testing.assert_array_equal(

        probabilities,

        repeated_probabilities,

    )


    # --------------------------------------------------------
    # Verify model serialization and restoration
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory() as temporary:

        path = (

            Path(temporary)

            / "synthetic_classifier.ubj"

        )


        model.save_model(path)


        restored = xgb.XGBClassifier()


        restored.load_model(path)


        validate_class_order(restored)


        restored_probabilities = (

            restored.predict_proba(X)

        )


        restored_predictions = restored.predict(X)


        np.testing.assert_array_equal(

            probabilities,

            restored_probabilities,

        )


        np.testing.assert_array_equal(

            predictions,

            restored_predictions,

        )


        if tuple(

            restored.get_booster().feature_names

        ) != tuple(MODEL_FEATURE_COLUMNS):

            raise ValueError(
                "Restored feature ordering mismatch."
            )


    # Temporary model artifacts are automatically removed.


    metrics = calculate_smoke_metrics(

        y,

        predictions,

        probabilities,

    )


    return {

        "probability_shape": tuple(
            probabilities.shape
        ),

        "class_order": tuple(
            model.classes_
        ),

        "metrics": metrics,

        "softmax_verified": True,

        "repeatability_verified": True,

        "serialization_verified": True,

    }


# ============================================================
# Complete Synthetic Compatibility Verification
# ============================================================


def run_synthetic_smoke():

    X, y = make_synthetic_data()


    decision_tree = verify_decision_tree(

        X,

        y,

    )


    xgboost = verify_xgboost(

        X,

        y,

    )


    return {

        "synthetic_rows": len(X),

        "feature_count": X.shape[1],

        "decision_tree": decision_tree,

        "xgboost": xgboost,

    }


# ============================================================
# Print Synthetic Classification Results
# ============================================================


def print_smoke_metrics(name, result):

    print()

    print(name)

    print("-" * 50)


    print(

        "Probability shape:",

        result["probability_shape"],

    )


    print(

        "Class ordering:",

        result["class_order"],

    )


    for metric, value in result["metrics"].items():

        print(

            f"{metric:20s}: {value:.6f}"

        )


# ============================================================
# Validate Actual Development Data Without Model Fitting
# ============================================================


def validate_development_data(data):

    if data.dataset_id != EXPECTED_DATASET_ID:

        raise ValueError(
            "Unexpected development dataset identity."
        )


    partitions = (

        (

            "Training",

            data.X_train,

            data.y_train,

            data.train_timestamps,

            EXPECTED_TRAIN_ROWS,

        ),

        (

            "Validation",

            data.X_val,

            data.y_val,

            data.validation_timestamps,

            EXPECTED_VALIDATION_ROWS,

        ),

    )


    for name, X, y, timestamps, rows in partitions:

        if X.shape != (
            rows,
            EXPECTED_FEATURE_COUNT,
        ):

            raise ValueError(
                f"{name}: incorrect model input shape."
            )


        if y.shape != (rows,):

            raise ValueError(
                f"{name}: incorrect target shape."
            )


        if tuple(X.columns) != tuple(
            MODEL_FEATURE_COLUMNS
        ):

            raise ValueError(
                f"{name}: incorrect feature ordering."
            )


        if not X.dtypes.eq(
            np.dtype("float64")
        ).all():

            raise ValueError(
                f"{name}: incorrect feature data types."
            )


        if y.dtype != np.dtype("int8"):

            raise ValueError(
                f"{name}: incorrect target data type."
            )


        if not y.isin(CLASS_IDS).all():

            raise ValueError(
                f"{name}: invalid target IDs."
            )


        if not np.isfinite(
            X.to_numpy()
        ).all():

            raise ValueError(
                f"{name}: non-finite model inputs."
            )


        if timestamps.shape != (rows, 3):

            raise ValueError(
                f"{name}: incorrect timestamp shape."
            )


        if tuple(timestamps.columns) != tuple(
            TIMESTAMP_COLUMNS
        ):

            raise ValueError(
                f"{name}: incorrect timestamp schema."
            )


        expected_index = pd.RangeIndex(rows)


        if not (

            X.index.equals(expected_index)

            and y.index.equals(expected_index)

            and timestamps.index.equals(expected_index)

        ):

            raise ValueError(
                f"{name}: incorrect observation alignment."
            )


    if (

        hasattr(data, "X_test")

        or hasattr(data, "y_test")

    ):

        raise ValueError(
            "Unexpected test data in development container."
        )


# ============================================================
# Development Dataset Integration
# ============================================================


def verify_development_integration():

    from ml.preprocessing.dataset_loader import (
        load_development_data,
    )


    data = load_development_data()


    validate_development_data(data)


    print()

    print("Dataset ID:")

    print(data.dataset_id)


    print()

    print("Training X:", data.X_train.shape)

    print("Training y:", data.y_train.shape)


    print()

    print("Validation X:", data.X_val.shape)

    print("Validation y:", data.y_val.shape)


    print()

    print("Training timestamps:", data.train_timestamps.shape)

    print("Validation timestamps:", data.validation_timestamps.shape)


    print()

    print("Approved feature ordering: PASSED")

    print("Feature and target data types: PASSED")

    print("Model input numerical validity: PASSED")

    print("Observation index alignment: PASSED")

    print("Development dataset identity: PASSED")

    print("Test data excluded from development: PASSED")


    print()

    print("DEVELOPMENT DATASET INTEGRATION: PASSED")

    print("No market-data model was trained.")

    print("No market-data predictions were generated.")


# ============================================================
# Main Execution
# ============================================================


def main():

    parser = argparse.ArgumentParser(

        description="TradeSense AI modeling environment verification"

    )


    parser.add_argument(

        "--development-only",

        action="store_true",

    )


    args = parser.parse_args()


    print("=" * 65)

    print("TradeSense AI - Modeling Environment Verification")

    print("=" * 65)


    print(f"Modeling version: {MODELING_VERSION}")


    verify_environment()


    print()

    print("Imported numerical libraries:")

    print("NumPy:", np.__version__)

    print("pandas:", pd.__version__)

    print("SciPy:", scipy.__version__)

    print("scikit-learn:", sklearn.__version__)

    print("XGBoost:", xgb.__version__)


    if args.development_only:

        verify_development_integration()

        return


    result = run_synthetic_smoke()


    print()

    print("Synthetic observations:", result["synthetic_rows"])

    print("Synthetic features:", result["feature_count"])

    print("Class names:", CLASS_NAMES)


    print_smoke_metrics(

        "Synthetic decision tree",

        result["decision_tree"],

    )


    print_smoke_metrics(

        "Synthetic XGBoost classifier",

        result["xgboost"],

    )


    print()

    print("Decision tree compatibility: PASSED")

    print("XGBoost multiclass compatibility: PASSED")

    print("Probability matrix validation: PASSED")

    print("Class ordering verification: PASSED")

    print("Independent SciPy softmax: PASSED")

    print("Fixed-seed repeatability: PASSED")

    print("Model serialization and restoration: PASSED")


    print()

    print("SYNTHETIC MACHINE LEARNING VERIFICATION: PASSED")


    print()

    print("Only synthetic observations were used.")

    print("Synthetic metrics are not trading performance metrics.")

    print("No actual BTCUSDT data was loaded.")

    print("No permanent model artifact was created.")


if __name__ == "__main__":

    main()