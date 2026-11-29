"""Deterministic diagnostics for an already fitted three-class model."""

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, precision_recall_curve

from ml.modeling.baseline_metrics import (
    probabilities_to_predictions,
    validate_labels,
    validate_probabilities,
)
from ml.modeling.model_config import CLASS_NAMES


TIMESTAMP_COLUMNS = (
    "open_time",
    "prediction_time",
    "target_time",
)

QUANTILES = (
    0.0,
    0.01,
    0.05,
    0.25,
    0.5,
    0.75,
    0.95,
    0.99,
    1.0,
)

PROBABILITY_EDGES = tuple(np.linspace(0.0, 1.0, 11))

MARGIN_EDGES = (
    -1.0,
    -0.5,
    -0.25,
    -0.1,
    0.0,
    0.1,
    0.25,
    0.5,
    1.0,
)

PR_MAX_POINTS = 201
PROXIMITY_MINUTES = 15
LOSS_ATOL = 1e-12


def require_close(actual, expected, name):
    if not np.isclose(actual, expected, atol=LOSS_ATOL, rtol=0.0):
        raise ValueError(
            f"Numerical reconciliation failed: {name}."
        )


def validate_analysis_inputs(y, probabilities, timestamps):
    if not isinstance(y, pd.Series) or str(y.dtype) != "int8":
        raise ValueError("Targets must be an int8 Series.")

    labels = validate_labels(y, name="analysis targets")
    values = validate_probabilities(probabilities, len(labels))

    if not isinstance(timestamps, pd.DataFrame):
        raise ValueError("Timestamps must be a DataFrame.")

    if tuple(timestamps.columns) != TIMESTAMP_COLUMNS:
        raise ValueError(
            "Unexpected timestamp columns or column order."
        )

    expected_index = pd.RangeIndex(len(labels))

    if (
        not y.index.equals(expected_index)
        or not timestamps.index.equals(y.index)
    ):
        raise ValueError(
            "Targets and timestamps must share the approved index."
        )

    if any(
        str(dtype) != "datetime64[us, UTC]"
        for dtype in timestamps.dtypes
    ):
        raise ValueError(
            "Timestamps must use datetime64[us, UTC]."
        )

    if timestamps.isna().any().any():
        raise ValueError("Timestamps cannot contain NaT.")

    minute = pd.Timedelta(minutes=1)

    if not timestamps.open_time.diff().iloc[1:].eq(minute).all():
        raise ValueError(
            "Candle timestamps must be ordered and one minute apart."
        )

    if not timestamps.prediction_time.eq(
        timestamps.open_time + minute
    ).all():
        raise ValueError(
            "Prediction time must follow candle open by one minute."
        )

    horizon = pd.Timedelta(minutes=15)

    if not timestamps.target_time.eq(
        timestamps.prediction_time + horizon
    ).all():
        raise ValueError(
            "Target completion must follow prediction by 15 minutes."
        )

    return labels, values


def distribution(values, edges=None):
    values = np.asarray(values, dtype=np.float64)

    result = {
        "count": int(values.size),
        "mean": float(values.mean()) if values.size else None,
        "standard_deviation": (
            float(values.std(ddof=0))
            if values.size
            else None
        ),
        "quantiles": (
            {
                str(q): float(value)
                for q, value in zip(
                    QUANTILES,
                    np.quantile(
                        values,
                        QUANTILES,
                        method="linear",
                    ),
                )
            }
            if values.size
            else None
        ),
    }

    if edges is not None:
        counts, _ = np.histogram(values, bins=edges)

        if int(counts.sum()) != values.size:
            raise ValueError(
                "Histogram does not cover all observations."
            )

        result["histogram"] = {
            "edges": [float(value) for value in edges],
            "counts": counts.tolist(),
        }

    return result


def classification_summary(labels, predictions):
    labels = validate_labels(
        labels,
        name="actual labels",
    )

    predictions = validate_labels(
        predictions,
        name="predicted labels",
    )

    if labels.shape != predictions.shape:
        raise ValueError(
            "Actual and predicted labels must have equal lengths."
        )

    matrix = np.bincount(
        3 * labels + predictions,
        minlength=9,
    ).reshape(3, 3)

    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    correct = np.diag(matrix)

    precision = np.divide(
        correct,
        predicted,
        out=np.zeros(3),
        where=predicted > 0,
    )

    recall = np.divide(
        correct,
        support,
        out=np.zeros(3),
        where=support > 0,
    )

    f1 = np.divide(
        2.0 * correct,
        support + predicted,
        out=np.zeros(3),
        where=(support + predicted) > 0,
    )

    return {
        "observations": int(len(labels)),
        "correct_predictions": int(correct.sum()),
        "accuracy": float(correct.sum() / len(labels)),
        "balanced_accuracy": float(
            recall[support > 0].mean()
        ),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(
            np.average(f1, weights=support)
        ),
        "directional_macro_f1": float(f1[[0, 2]].mean()),
        "directional_prediction_rate": float(
            np.mean(predictions != 1)
        ),
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            name: {
                "class_id": i,
                "support": int(support[i]),
                "predicted_count": int(predicted[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
    }


def row_losses(labels, probabilities):
    labels = validate_labels(
        labels,
        name="loss labels",
    )

    values = validate_probabilities(
        probabilities,
        len(labels),
    )

    actual_probability = values[
        np.arange(len(labels)),
        labels,
    ]

    epsilon = np.finfo(np.float64).eps

    return {
        "log_loss": -np.log(
            np.clip(
                actual_probability,
                epsilon,
                1.0 - epsilon,
            )
        ),
        "multiclass_brier_score": np.sum(
            (
                values
                - np.eye(3, dtype=np.float64)[labels]
            ) ** 2,
            axis=1,
        ),
    }


def loss_breakdown(model_losses, prior_losses, mask):
    count = int(np.count_nonzero(mask))
    weight = count / len(mask)

    result = {
        "observations": count,
        "proportion": weight,
    }

    for name in model_losses:
        model_mean = (
            float(model_losses[name][mask].mean())
            if count
            else None
        )

        prior_mean = (
            float(prior_losses[name][mask].mean())
            if count
            else None
        )

        result[name] = {
            "model_mean": model_mean,
            "training_prior_mean": prior_mean,
            "model_minus_prior": (
                model_mean - prior_mean
                if count
                else None
            ),
            "weighted_model_contribution": (
                weight * model_mean
                if count
                else 0.0
            ),
            "weighted_prior_contribution": (
                weight * prior_mean
                if count
                else 0.0
            ),
        }

    return result


def precision_recall_analysis(labels, probabilities):
    results = {}

    for class_id, name in enumerate(CLASS_NAMES):
        truth = labels == class_id
        positives = int(truth.sum())
        prevalence = float(truth.mean())

        result = {
            "positives": positives,
            "negatives": int(len(labels) - positives),
            "prevalence": prevalence,
            "average_precision": None,
            "constant_score_reference_ap": (
                prevalence
                if positives
                else None
            ),
            "ap_over_reference": None,
            "full_curve_points": 0,
            "exported_curve_points": 0,
            "sampled_curve": [],
            "status": "no_positive_observations",
        }

        if positives:
            scores = probabilities[:, class_id]

            ap = float(
                average_precision_score(truth, scores)
            )

            precision, recall, thresholds = precision_recall_curve(
                truth,
                scores,
                drop_intermediate=False,
            )

            indices = np.unique(
                np.linspace(
                    0,
                    len(precision) - 1,
                    min(PR_MAX_POINTS, len(precision)),
                    dtype=np.int64,
                )
            )

            result.update(
                average_precision=ap,
                ap_over_reference=ap / prevalence,
                full_curve_points=int(len(precision)),
                exported_curve_points=int(len(indices)),
                status=(
                    "no_negative_observations"
                    if truth.all()
                    else "available"
                ),
                sampled_curve=[
                    {
                        "precision": float(precision[j]),
                        "recall": float(recall[j]),
                        "threshold": (
                            float(thresholds[j])
                            if j < len(thresholds)
                            else None
                        ),
                    }
                    for j in indices
                ],
            )

        results[name] = result

    return results


def directional_analysis(
    labels,
    predictions,
    probabilities,
    timestamps,
    include_rows,
):
    indices = np.flatnonzero(predictions != 1)
    selected = timestamps.iloc[indices]

    gaps = selected.prediction_time.diff().gt(
        pd.Timedelta(minutes=PROXIMITY_MINUTES)
    )

    group_ids = gaps.cumsum().to_numpy(dtype=np.int64) + 1

    outcomes = np.where(
        labels[indices] == predictions[indices],
        "correct_direction",
        np.where(
            labels[indices] == 1,
            "actual_neutral",
            "opposite_direction",
        ),
    )

    names = (
        "correct_direction",
        "opposite_direction",
        "actual_neutral",
    )

    sizes = (
        np.bincount(group_ids)[1:]
        if len(indices)
        else np.array([], dtype=int)
    )

    result = {
        "count": int(len(indices)),
        "outcomes": {
            name: int(np.count_nonzero(outcomes == name))
            for name in names
        },
        "group_count": int(len(sizes)),
        "group_sizes": distribution(sizes),
        "first_prediction_time": (
            selected.iloc[0].prediction_time.isoformat()
            if len(indices)
            else None
        ),
        "last_prediction_time": (
            selected.iloc[-1].prediction_time.isoformat()
            if len(indices)
            else None
        ),
        "details_exported": bool(include_rows),
        "groups": [],
        "records": [],
    }

    if include_rows:
        for group_id, size in enumerate(sizes, start=1):
            positions = np.flatnonzero(
                group_ids == group_id
            )

            first = positions[0]
            last = positions[-1]

            result["groups"].append({
                "group_id": group_id,
                "observations": int(size),
                "first_prediction_time": (
                    selected.iloc[first]
                    .prediction_time
                    .isoformat()
                ),
                "last_prediction_time": (
                    selected.iloc[last]
                    .prediction_time
                    .isoformat()
                ),
                "last_target_time": (
                    selected.iloc[last]
                    .target_time
                    .isoformat()
                ),
                "outcomes": {
                    name: int(
                        np.count_nonzero(
                            outcomes[positions] == name
                        )
                    )
                    for name in names
                },
            })

        for position, i in enumerate(indices):
            result["records"].append({
                **{
                    name: timestamps.iloc[i][name].isoformat()
                    for name in TIMESTAMP_COLUMNS
                },
                "actual_class": CLASS_NAMES[labels[i]],
                "predicted_class": CLASS_NAMES[predictions[i]],
                "probabilities": probabilities[i].tolist(),
                "neutral_margin": float(
                    probabilities[i, 1]
                    - max(
                        probabilities[i, 0],
                        probabilities[i, 2],
                    )
                ),
                "group_id": int(group_ids[position]),
                "outcome": str(outcomes[position]),
            })

    if (
        int(sizes.sum()) != len(indices)
        or sum(result["outcomes"].values()) != len(indices)
    ):
        raise ValueError(
            "Directional forecast reconciliation failed."
        )

    return result


def analyze_partition(
    y,
    probabilities,
    timestamps,
    training_prior,
    *,
    include_directional_rows=False,
):
    labels, values = validate_analysis_inputs(
        y,
        probabilities,
        timestamps,
    )

    prior = validate_probabilities(
        np.asarray(training_prior).reshape(1, 3),
        1,
    )[0]

    predictions = probabilities_to_predictions(values)

    model_losses = row_losses(labels, values)

    prior_losses = row_losses(
        labels,
        np.broadcast_to(prior, values.shape),
    )

    all_rows = np.ones(len(labels), dtype=bool)

    summary = classification_summary(
        labels,
        predictions,
    )

    summary.update({
        name: float(loss.mean())
        for name, loss in model_losses.items()
    })

    overall = loss_breakdown(
        model_losses,
        prior_losses,
        all_rows,
    )

    by_class = {
        name: loss_breakdown(
            model_losses,
            prior_losses,
            labels == i,
        )
        for i, name in enumerate(CLASS_NAMES)
    }

    months = (
        timestamps.open_time
        .dt.strftime("%Y-%m")
        .to_numpy()
    )

    monthly = []

    for month in np.unique(months):
        mask = months == month

        monthly.append({
            "anchor_month": str(month),
            "classification": classification_summary(
                labels[mask],
                predictions[mask],
            ),
            "losses": loss_breakdown(
                model_losses,
                prior_losses,
                mask,
            ),
        })

    for name in model_losses:
        for source, key in (
            ("model", "model_mean"),
            ("prior", "training_prior_mean"),
        ):
            contribution = f"weighted_{source}_contribution"
            expected = overall[name][key]

            require_close(
                sum(
                    item[name][contribution]
                    for item in by_class.values()
                ),
                expected,
                name,
            )

            require_close(
                sum(
                    item["losses"][name][contribution]
                    for item in monthly
                ),
                expected,
                name,
            )

    monthly_matrix = np.sum(
        [
            item["classification"]["confusion_matrix"]
            for item in monthly
        ],
        axis=0,
    )

    if not np.array_equal(
        monthly_matrix,
        summary["confusion_matrix"],
    ):
        raise ValueError(
            "Monthly confusion matrices do not reconstruct the total."
        )

    margin = (
        values[:, 1]
        - np.max(values[:, [0, 2]], axis=1)
    )

    if not np.array_equal(
        margin >= 0.0,
        predictions == 1,
    ):
        raise ValueError(
            "Neutral margin disagrees with the approved decision rule."
        )

    return {
        "summary": summary,
        "overall_losses": overall,
        "losses_by_actual_class": by_class,
        "probabilities_by_actual_class": {
            name: {
                probability_name: distribution(
                    values[labels == i, j],
                    PROBABILITY_EDGES,
                )
                for j, probability_name in enumerate(CLASS_NAMES)
            }
            for i, name in enumerate(CLASS_NAMES)
        },
        "one_vs_rest": precision_recall_analysis(
            labels,
            values,
        ),
        "neutral_margin": {
            "overall": distribution(
                margin,
                MARGIN_EDGES,
            ),
            "by_actual_class": {
                name: distribution(
                    margin[labels == i],
                    MARGIN_EDGES,
                )
                for i, name in enumerate(CLASS_NAMES)
            },
            "negative": int(
                np.count_nonzero(margin < 0.0)
            ),
            "zero": int(
                np.count_nonzero(margin == 0.0)
            ),
            "positive": int(
                np.count_nonzero(margin > 0.0)
            ),
        },
        "months": monthly,
        "directional_forecasts": directional_analysis(
            labels,
            predictions,
            values,
            timestamps,
            include_directional_rows,
        ),
        "reconciliation_checks": {
            "class_weighted_losses": "PASSED",
            "month_weighted_losses": "PASSED",
            "monthly_confusion_matrices": "PASSED",
            "margin_decision_identity": "PASSED",
            "directional_groups_and_outcomes": "PASSED",
        },
    }