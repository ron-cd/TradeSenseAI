import numpy as np


from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    accuracy_score,
    balanced_accuracy_score,
    log_loss,
)


from ml.modeling.model_config import (
    CLASS_IDS,
    CLASS_NAMES,
    NUM_CLASSES,
)


# ============================================================
# Classification Evaluation Configuration
# ============================================================


METRICS_VERSION = "classification-metrics-v1"

PROBABILITY_ATOL = 1e-12

TIE_BREAK_ORDER = (1, 0, 2)


# ============================================================
# Validate Classification Targets and Predictions
# ============================================================


def validate_labels(values, *, name):

    labels = np.asarray(values)


    if labels.ndim != 1 or labels.size == 0:

        raise ValueError(
            f"{name}: expected a non-empty one-dimensional vector."
        )


    if not np.issubdtype(labels.dtype, np.integer):

        raise ValueError(
            f"{name}: expected integer class IDs."
        )


    if not np.isin(labels, CLASS_IDS).all():

        raise ValueError(
            f"{name}: invalid class IDs."
        )


    return labels.astype(
        np.int64,
        copy=False,
    )


# ============================================================
# Validate Multiclass Probabilities
# ============================================================


def validate_probabilities(probabilities, expected_rows):

    raw = np.asarray(probabilities)


    if not (
        np.issubdtype(raw.dtype, np.floating)
        or np.issubdtype(raw.dtype, np.integer)
    ):

        raise ValueError(
            "Probabilities must be real numerical values."
        )


    values = raw.astype(
        np.float64,
        copy=False,
    )


    if values.shape != (
        expected_rows,
        NUM_CLASSES,
    ):

        raise ValueError(
            "Incorrect probability matrix shape."
        )


    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite probabilities."
        )


    if (
        (values < 0.0).any()
        or (values > 1.0).any()
    ):

        raise ValueError(
            "Probabilities outside [0, 1]."
        )


    if not np.allclose(
        values.sum(axis=1),
        1.0,
        atol=PROBABILITY_ATOL,
        rtol=0.0,
    ):

        raise ValueError(
            "Probability rows must sum to one."
        )


    return values


# ============================================================
# Deterministic Probability-to-Class Conversion
# ============================================================


def probabilities_to_predictions(probabilities):

    raw = np.asarray(probabilities)


    if raw.ndim != 2 or len(raw) == 0:

        raise ValueError(
            "Expected a non-empty probability matrix."
        )


    values = validate_probabilities(
        raw,
        len(raw),
    )


    # Priority:
    # NEUTRAL first, DOWN second, UP third.
    #
    # This only affects exact probability ties.

    order = np.asarray(
        TIE_BREAK_ORDER,
        dtype=np.int8,
    )


    positions = np.argmax(
        values[:, order],
        axis=1,
    )


    return order[positions]


# ============================================================
# Multiclass Brier Score
# ============================================================


def multiclass_brier_score(y_true, probabilities):

    labels = validate_labels(
        y_true,
        name="Actual labels",
    )


    values = validate_probabilities(
        probabilities,
        len(labels),
    )


    # Convert class IDs into one-hot encoded outcomes.

    outcomes = np.eye(
        NUM_CLASSES,
        dtype=np.float64,
    )[labels]


    squared_errors = np.square(
        values - outcomes
    )


    return float(
        squared_errors.sum(axis=1).mean()
    )


# ============================================================
# Complete Classification Evaluation
# ============================================================


def evaluate_predictions(
    y_true,
    y_pred,
    *,
    probabilities=None,
):

    actual = validate_labels(
        y_true,
        name="Actual labels",
    )


    predicted = validate_labels(
        y_pred,
        name="Predicted labels",
    )


    if actual.shape != predicted.shape:

        raise ValueError(
            "Actual and predicted label lengths differ."
        )


    # --------------------------------------------------------
    # Fixed three-class confusion matrix
    # --------------------------------------------------------

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(CLASS_IDS),
    )


    if int(matrix.sum()) != len(actual):

        raise ValueError(
            "Confusion matrix observation count mismatch."
        )


    # --------------------------------------------------------
    # Per-class classification metrics
    # --------------------------------------------------------

    precision, recall, f1, support = (

        precision_recall_fscore_support(
            actual,
            predicted,
            labels=list(CLASS_IDS),
            average=None,
            zero_division=0,
        )

    )


    predicted_counts = matrix.sum(axis=0)


    per_class = {}


    for position, name in enumerate(CLASS_NAMES):

        per_class[name] = {

            "class_id": CLASS_IDS[position],

            "precision": float(
                precision[position]
            ),

            "recall": float(
                recall[position]
            ),

            "f1": float(
                f1[position]
            ),

            "support": int(
                support[position]
            ),

            "predicted_count": int(
                predicted_counts[position]
            ),

        }


    # --------------------------------------------------------
    # Aggregate classification metrics
    # --------------------------------------------------------

    result = {

        "observations": int(len(actual)),

        "correct_predictions": int(
            np.trace(matrix)
        ),

        "accuracy": float(
            accuracy_score(actual, predicted)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(actual, predicted)
        ),

        "macro_precision": float(
            precision.mean()
        ),

        "macro_recall": float(
            recall.mean()
        ),

        "macro_f1": float(
            f1.mean()
        ),

        "weighted_f1": float(
            np.average(
                f1,
                weights=support,
            )
        ),

        "directional_macro_f1": float(
            (f1[0] + f1[2]) / 2.0
        ),

        "directional_prediction_rate": float(
            np.mean(predicted != 1)
        ),

        "confusion_matrix": matrix.tolist(),

        "per_class": per_class,

        "probabilities_available": False,

        "log_loss": None,

        "multiclass_brier_score": None,

    }


    # --------------------------------------------------------
    # Optional probability evaluation
    # --------------------------------------------------------

    if probabilities is not None:

        values = validate_probabilities(
            probabilities,
            len(actual),
        )


        expected_predictions = (

            probabilities_to_predictions(values)

        )


        if not np.array_equal(
            predicted,
            expected_predictions,
        ):

            raise ValueError(
                "Predictions do not match probability "
                "argmax and tie-breaking policy."
            )


        result["probabilities_available"] = True


        result["log_loss"] = float(

            log_loss(
                actual,
                values,
                labels=list(CLASS_IDS),
            )

        )


        result["multiclass_brier_score"] = (

            multiclass_brier_score(
                actual,
                values,
            )

        )


    return result