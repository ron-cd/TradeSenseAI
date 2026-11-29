import numpy as np

import pandas as pd


from ml.modeling.model_config import (
    CLASS_IDS,
    CLASS_NAMES,
    NUM_CLASSES,
)


from ml.preprocessing.supervised_config import (
    MODEL_FEATURE_COLUMNS,
)


from ml.modeling.baseline_metrics import (
    validate_labels,
    validate_probabilities,
    probabilities_to_predictions,
    evaluate_predictions,
)


# ============================================================
# Baseline Configuration
# ============================================================


BASELINE_VERSION = "baselines-v1"


MOMENTUM_FEATURE = "return_15"

MOMENTUM_THRESHOLD = 0.003


BASELINE_NAMES = (

    "majority_class",

    "uniform_probability",

    "training_class_prior",

    "historical_momentum",

)


# ============================================================
# Verify Approved Model Input Schema
# ============================================================


def validate_model_inputs(X):

    if not isinstance(X, pd.DataFrame):

        raise TypeError(
            "Expected a pandas feature DataFrame."
        )


    if X.empty:

        raise ValueError(
            "Empty model input matrix."
        )


    if tuple(X.columns) != tuple(MODEL_FEATURE_COLUMNS):

        raise ValueError(
            "Incorrect model input feature ordering."
        )


    if not X.dtypes.eq(
        np.dtype("float64")
    ).all():

        raise ValueError(
            "Model inputs must use float64."
        )


    if not np.isfinite(
        X.to_numpy()
    ).all():

        raise ValueError(
            "Non-finite model inputs."
        )


# ============================================================
# Training-Only Class Prior Estimation
# ============================================================


def fit_class_prior(y_train):

    labels = validate_labels(
        y_train,
        name="Training labels",
    )


    counts = np.bincount(
        labels,
        minlength=NUM_CLASSES,
    )


    if (counts == 0).any():

        raise ValueError(
            "All three classes must be present "
            "in the training dataset."
        )


    priors = counts.astype(
        np.float64
    ) / len(labels)


    validate_probabilities(
        priors.reshape(1, NUM_CLASSES),
        expected_rows=1,
    )


    majority_class = int(

        probabilities_to_predictions(
            priors.reshape(1, NUM_CLASSES)
        )[0]

    )


    return {

        "fitted_on": "train",

        "training_rows": int(len(labels)),

        "class_counts": {

            name: int(counts[i])

            for i, name in enumerate(CLASS_NAMES)

        },

        "class_probabilities": priors.tolist(),

        "majority_class_id": majority_class,

    }


# ============================================================
# Baseline 1 - Majority Class
# ============================================================


def predict_majority(rows, prior_state):

    majority = prior_state["majority_class_id"]


    if majority not in CLASS_IDS:

        raise ValueError(
            "Invalid majority class."
        )


    return np.full(
        rows,
        majority,
        dtype=np.int8,
    )


# ============================================================
# Baseline 2 - Uniform Probabilities
# ============================================================


def predict_uniform(rows):

    probabilities = np.full(
        (rows, NUM_CLASSES),
        1.0 / NUM_CLASSES,
        dtype=np.float64,
    )


    predictions = probabilities_to_predictions(
        probabilities
    )


    return predictions, probabilities


# ============================================================
# Baseline 3 - Training Class Prior
# ============================================================


def predict_class_prior(rows, prior_state):

    priors = np.asarray(
        prior_state["class_probabilities"],
        dtype=np.float64,
    )


    validate_probabilities(
        priors.reshape(1, NUM_CLASSES),
        expected_rows=1,
    )


    probabilities = np.tile(
        priors,
        (rows, 1),
    )


    predictions = probabilities_to_predictions(
        probabilities
    )


    return predictions, probabilities


# ============================================================
# Baseline 4 - Historical Momentum
# ============================================================


def predict_momentum(X):

    validate_model_inputs(X)


    returns = X[MOMENTUM_FEATURE].to_numpy(
        dtype=np.float64
    )


    predictions = np.full(
        len(X),
        1,
        dtype=np.int8,
    )


    # Fixed, inclusive thresholds.
    #
    # No fitting or validation-based threshold selection.

    predictions[
        returns <= -MOMENTUM_THRESHOLD
    ] = 0


    predictions[
        returns >= MOMENTUM_THRESHOLD
    ] = 2


    return predictions


# ============================================================
# Evaluate One Partition
# ============================================================


def evaluate_partition(X, y, prior_state):

    validate_model_inputs(X)


    validate_labels(
        y,
        name="Partition targets",
    )


    if not isinstance(y, pd.Series):

        raise TypeError(
            "Expected a pandas target Series."
        )


    if len(X) != len(y) or not X.index.equals(y.index):

        raise ValueError(
            "Feature-target alignment mismatch."
        )


    rows = len(X)

    results = {}


    # --------------------------------------------------------
    # Majority-class benchmark
    # --------------------------------------------------------

    predictions = predict_majority(
        rows,
        prior_state,
    )


    results["majority_class"] = evaluate_predictions(
        y,
        predictions,
    )


    # --------------------------------------------------------
    # Uniform probability benchmark
    # --------------------------------------------------------

    predictions, probabilities = predict_uniform(
        rows
    )


    results["uniform_probability"] = (

        evaluate_predictions(
            y,
            predictions,
            probabilities=probabilities,
        )

    )


    del probabilities


    # --------------------------------------------------------
    # Training class-prior benchmark
    # --------------------------------------------------------

    predictions, probabilities = predict_class_prior(
        rows,
        prior_state,
    )


    results["training_class_prior"] = (

        evaluate_predictions(
            y,
            predictions,
            probabilities=probabilities,
        )

    )


    del probabilities


    # --------------------------------------------------------
    # Fixed historical momentum benchmark
    # --------------------------------------------------------

    predictions = predict_momentum(X)


    results["historical_momentum"] = (

        evaluate_predictions(
            y,
            predictions,
        )

    )


    if tuple(results) != BASELINE_NAMES:

        raise ValueError(
            "Unexpected baseline result inventory."
        )


    return results


# ============================================================
# Complete Development Baseline Evaluation
# ============================================================


def evaluate_baselines(
    X_train,
    y_train,
    X_val,
    y_val,
):

    # Estimate class frequencies once, from training only.

    prior_state = fit_class_prior(y_train)


    training_results = evaluate_partition(
        X_train,
        y_train,
        prior_state,
    )


    # Apply the exact same training-derived class prior
    # and fixed benchmark rules to validation.

    validation_results = evaluate_partition(
        X_val,
        y_val,
        prior_state,
    )


    return {

        "training_class_prior": prior_state,

        "training": training_results,

        "validation": validation_results,

    }