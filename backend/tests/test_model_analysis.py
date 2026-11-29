"""Synthetic diagnostics and immutable analysis-workflow tests."""

import io
import json
import tempfile
import unittest

from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, log_loss

from ml.modeling import explore_model_analysis as runner
from ml.modeling import model_analysis as analysis
from ml.modeling import xgboost_initial as initial

from ml.modeling.baseline_metrics import (
    evaluate_predictions,
    probabilities_to_predictions,
)

from ml.preprocessing.dataset_registry import canonical_sha256
from ml.preprocessing.supervised_config import MODEL_FEATURE_COLUMNS


def timestamps(rows, start="2026-04-30 23:58"):
    opens = pd.date_range(
        start,
        periods=rows,
        freq="min",
        tz="UTC",
    )

    return pd.DataFrame({
        "open_time": opens,
        "prediction_time": opens + pd.Timedelta(minutes=1),
        "target_time": opens + pd.Timedelta(minutes=16),
    }).astype("datetime64[us, UTC]")


PROBABILITIES = np.array([
    [0.6, 0.3, 0.1],
    [0.1, 0.8, 0.1],
    [0.2, 0.3, 0.5],
    [0.4, 0.4, 0.2],
    [0.25, 0.5, 0.25],
    [0.45, 0.1, 0.45],
])


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.y = pd.Series(
            [0, 1, 2, 1, 0, 2],
            dtype="int8",
        )

        self.p = PROBABILITIES.copy()
        self.times = timestamps(len(self.y))
        self.prior = np.array([0.2, 0.6, 0.2])

    def analyze(self, **kwargs):
        return analysis.analyze_partition(
            self.y,
            self.p,
            self.times,
            self.prior,
            **kwargs,
        )

    def test_classification_matches_existing_metrics(self):
        predictions = probabilities_to_predictions(self.p)

        result = analysis.classification_summary(
            self.y,
            predictions,
        )

        runner.require_metrics_match(
            result,
            evaluate_predictions(self.y, predictions),
        )

    def test_missing_classes_use_fixed_three_class_macro(self):
        result = analysis.classification_summary(
            np.array([1, 1]),
            np.array([1, 1]),
        )

        self.assertEqual(result["balanced_accuracy"], 1.0)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        self.assertEqual(result["directional_macro_f1"], 0.0)

        self.assertEqual(
            np.asarray(result["confusion_matrix"]).shape,
            (3, 3),
        )

    def test_row_losses_match_sklearn_at_zero_and_one(self):
        labels = np.array([0, 1, 2])

        examples = (
            np.eye(3),
            np.roll(np.eye(3), 1, axis=1),
            self.p[:3],
        )

        for values in examples:
            with self.subTest(values=values.tolist()):
                losses = analysis.row_losses(
                    labels,
                    values,
                )

                self.assertAlmostEqual(
                    losses["log_loss"].mean(),
                    log_loss(
                        labels,
                        values,
                        labels=[0, 1, 2],
                    ),
                )

                expected = np.mean(
                    np.sum(
                        (values - np.eye(3)) ** 2,
                        axis=1,
                    )
                )

                self.assertAlmostEqual(
                    losses["multiclass_brier_score"].mean(),
                    expected,
                )

    def test_class_contributions_reconstruct_both_losses(self):
        result = self.analyze()

        for metric in ("log_loss", "multiclass_brier_score"):
            for source, key in (
                ("model", "model_mean"),
                ("prior", "training_prior_mean"),
            ):
                total = sum(
                    item[metric][f"weighted_{source}_contribution"]
                    for item in result["losses_by_actual_class"].values()
                )

                self.assertAlmostEqual(
                    total,
                    result["overall_losses"][metric][key],
                )

    def test_prior_is_not_refitted_to_evaluation_labels(self):
        self.y[:] = 2

        result = self.analyze()

        self.assertAlmostEqual(
            result["overall_losses"]["log_loss"]["training_prior_mean"],
            -np.log(0.2),
        )

        down = result["losses_by_actual_class"]["DOWN"]["log_loss"]

        self.assertIsNone(down["model_mean"])
        self.assertEqual(down["weighted_model_contribution"], 0.0)

        json.dumps(result, allow_nan=False)

    def test_perfect_ranking_has_average_precision_one(self):
        result = analysis.precision_recall_analysis(
            np.arange(3),
            np.eye(3),
        )

        self.assertTrue(
            all(
                item["average_precision"] == 1.0
                for item in result.values()
            )
        )

    def test_tied_scores_have_prevalence_reference(self):
        p = np.tile(
            self.prior,
            (len(self.y), 1),
        )

        result = analysis.precision_recall_analysis(
            self.y.to_numpy(),
            p,
        )

        for item in result.values():
            self.assertAlmostEqual(
                item["average_precision"],
                item["prevalence"],
            )

            self.assertAlmostEqual(
                item["ap_over_reference"],
                1.0,
            )

    def test_absent_and_all_positive_ranking_are_explicit(self):
        result = analysis.precision_recall_analysis(
            np.ones(6, dtype=int),
            self.p,
        )

        self.assertEqual(
            result["DOWN"]["status"],
            "no_positive_observations",
        )

        self.assertIsNone(
            result["DOWN"]["average_precision"]
        )

        self.assertEqual(
            result["DOWN"]["sampled_curve"],
            [],
        )

        self.assertEqual(
            result["NEUTRAL"]["status"],
            "no_negative_observations",
        )

        self.assertEqual(
            result["NEUTRAL"]["average_precision"],
            1.0,
        )

    def test_curve_sampling_keeps_endpoints_and_exact_ap(self):
        scores = np.linspace(
            0.001,
            0.999,
            600,
        )

        p = np.column_stack((
            scores,
            (1 - scores) / 2,
            (1 - scores) / 2,
        ))

        labels = np.arange(600) % 3

        result = analysis.precision_recall_analysis(
            labels,
            p,
        )["DOWN"]

        self.assertEqual(
            len(result["sampled_curve"]),
            analysis.PR_MAX_POINTS,
        )

        self.assertEqual(
            result["full_curve_points"],
            601,
        )

        self.assertEqual(
            result["sampled_curve"][0]["recall"],
            1.0,
        )

        self.assertEqual(
            result["sampled_curve"][-1],
            {
                "precision": 1.0,
                "recall": 0.0,
                "threshold": None,
            },
        )

        self.assertEqual(
            result["average_precision"],
            average_precision_score(labels == 0, scores),
        )

    def test_histograms_include_zero_one_and_empty_groups(self):
        result = analysis.distribution(
            [0.0, 0.5, 1.0],
            analysis.PROBABILITY_EDGES,
        )

        self.assertEqual(
            sum(result["histogram"]["counts"]),
            3,
        )

        self.assertEqual(
            result["histogram"]["counts"][-1],
            1,
        )

        self.assertIsNone(
            analysis.distribution(
                [],
                analysis.PROBABILITY_EDGES,
            )["mean"]
        )

        with self.assertRaises(ValueError):
            analysis.distribution(
                [1.1],
                analysis.PROBABILITY_EDGES,
            )

    def test_months_use_anchor_time_without_extra_exclusions(self):
        months = self.analyze()["months"]

        self.assertEqual(
            [item["anchor_month"] for item in months],
            ["2026-04", "2026-05"],
        )

        self.assertEqual(
            [
                item["classification"]["observations"]
                for item in months
            ],
            [2, 4],
        )

        self.assertEqual(
            self.times.prediction_time.iloc[1].month,
            5,
        )

    def test_monthly_counts_matrices_and_losses_reconcile(self):
        result = self.analyze()

        matrix = np.sum(
            [
                month["classification"]["confusion_matrix"]
                for month in result["months"]
            ],
            axis=0,
        )

        np.testing.assert_array_equal(
            matrix,
            result["summary"]["confusion_matrix"],
        )

        for name in ("log_loss", "multiclass_brier_score"):
            total = sum(
                month["losses"][name]["weighted_model_contribution"]
                for month in result["months"]
            )

            self.assertAlmostEqual(
                total,
                result["summary"][name],
            )

    def test_margin_ties_follow_neutral_then_down_priority(self):
        result = self.analyze()

        predictions = probabilities_to_predictions(self.p)

        self.assertEqual(predictions[3], 1)
        self.assertEqual(predictions[5], 0)

        margin = result["neutral_margin"]

        self.assertEqual(
            margin["zero"] + margin["positive"],
            int(np.sum(predictions == 1)),
        )

        self.assertEqual(
            margin["negative"],
            result["directional_forecasts"]["count"],
        )

    def test_timestamp_contract_failures_are_rejected(self):
        variants = []

        changed = self.times.copy()
        changed.index += 1
        variants.append(changed)

        variants.append(
            self.times.iloc[:, ::-1]
        )

        variants.append(
            self.times.astype("datetime64[ns, UTC]")
        )

        changes = (
            ("open_time", pd.NaT),
            ("open_time", self.times.open_time.iloc[0]),
            ("prediction_time", self.times.open_time.iloc[1]),
            (
                "target_time",
                self.times.target_time.iloc[1]
                + pd.Timedelta(minutes=1),
            ),
        )

        for column, value in changes:
            changed = self.times.copy()
            changed.loc[1, column] = value
            variants.append(changed)

        for changed in variants:
            with self.subTest(timestamps=changed):
                with self.assertRaises(ValueError):
                    analysis.validate_analysis_inputs(
                        self.y,
                        self.p,
                        changed,
                    )

    def test_invalid_targets_and_probabilities_are_rejected(self):
        targets = (
            self.y.astype("int64"),
            self.y.rename(index=lambda i: i + 1),
            self.y.replace(2, 3),
        )

        for y in targets:
            with self.subTest(target=y):
                with self.assertRaises(ValueError):
                    analysis.validate_analysis_inputs(
                        y,
                        self.p,
                        self.times,
                    )

        invalid_rows = (
            [np.nan, 0.5, 0.5],
            [-0.1, 0.6, 0.5],
            [0.2, 0.2, 0.2],
        )

        for row in invalid_rows:
            p = self.p.copy()
            p[0] = row

            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    analysis.validate_analysis_inputs(
                        self.y,
                        p,
                        self.times,
                    )

    def test_proximity_groups_include_fifteen_and_split_sixteen(self):
        rows = 47

        p = np.tile(
            [0.1, 0.8, 0.1],
            (rows, 1),
        )

        p[[0, 15, 30, 46]] = [0.8, 0.1, 0.1]

        result = analysis.analyze_partition(
            pd.Series(
                np.arange(rows) % 3,
                dtype="int8",
            ),
            p,
            timestamps(rows),
            self.prior,
            include_directional_rows=True,
        )

        groups = result["directional_forecasts"]

        self.assertEqual(
            [
                group["observations"]
                for group in groups["groups"]
            ],
            [3, 1],
        )

        self.assertEqual(
            [
                record["group_id"]
                for record in groups["records"]
            ],
            [1, 1, 1, 2],
        )

    def test_directional_records_cover_all_three_outcomes(self):
        self.y.iloc[[0, 2, 5]] = np.array(
            [0, 1, 2],
            dtype=np.int8,
        )

        result = self.analyze(
            include_directional_rows=True
        )["directional_forecasts"]

        self.assertEqual(
            result["outcomes"],
            {
                "correct_direction": 1,
                "opposite_direction": 1,
                "actual_neutral": 1,
            },
        )

        self.assertEqual(
            len(result["records"]),
            3,
        )

        self.assertEqual(
            result["records"][0]["prediction_time"],
            self.times.prediction_time.iloc[0].isoformat(),
        )

    def test_no_directional_predictions_has_empty_groups(self):
        self.p[:] = self.prior

        result = self.analyze(
            include_directional_rows=True
        )["directional_forecasts"]

        self.assertEqual(result["count"], 0)
        self.assertEqual(result["group_count"], 0)
        self.assertEqual(result["records"], [])


class LoadedModel:
    def fit(self, *args, **kwargs):
        raise AssertionError(
            "Analysis must never fit a model."
        )

    def load_model(self, path):
        self.loaded_path = path

    def predict_proba(self, X, **kwargs):
        return np.resize(
            PROBABILITIES,
            (len(X), 3),
        ).astype(np.float32)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

        self.path = (
            Path(self.directory.name)
            / "model_analysis.json"
        )

        X = pd.DataFrame(
            np.zeros((6, 28)),
            columns=MODEL_FEATURE_COLUMNS,
        )

        y = pd.Series(
            [0, 1, 2, 0, 1, 2],
            dtype="int8",
        )

        self.data = SimpleNamespace(
            dataset_id=runner.EXPECTED_DATASET_ID,
            X_train=X,
            y_train=y,
            X_val=X.copy(),
            y_val=y.copy(),
            train_timestamps=timestamps(6),
            validation_timestamps=timestamps(
                6,
                "2026-05-01",
            ),
        )

        self.model = LoadedModel()

        self.snapshot = {
            "artifacts": {
                "model": {"sha256": "m"},
                "baseline_report": {"sha256": "b"},
            },
            "implementation": {},
        }

        self.source = {
            "evaluation_id": runner.EXPECTED_XGBOOST_EVALUATION_ID,
            "context": {
                "dataset_id": runner.EXPECTED_DATASET_ID,
                "environment": {},
                "baseline_evaluation_id": "baseline",
                "baseline_report_fingerprint": {
                    "sha256": "b",
                },
            },
            "model_artifact": {
                "fingerprint": {"sha256": "m"},
            },
            "feature_columns": list(MODEL_FEATURE_COLUMNS),
            "class_ids": [0, 1, 2],
            "class_names": list(initial.CLASS_NAMES),
        }

        self.baseline = {
            "evaluation_id": "baseline",
            "results": {
                "training_class_prior": {
                    "fitted_on": "train",
                    "training_rows": 6,
                    "class_counts": dict.fromkeys(
                        initial.CLASS_NAMES,
                        2,
                    ),
                    "class_probabilities": [1 / 3] * 3,
                },
            },
        }

        with patch.object(
            initial,
            "validate_fitted_model",
            return_value={"synthetic": True},
        ):
            self.source["evaluation"] = initial.evaluate_model(
                self.model,
                self.data,
            )

        prior_p = np.tile(
            [1 / 3] * 3,
            (6, 1),
        )

        metrics = evaluate_predictions(
            y,
            probabilities_to_predictions(prior_p),
            probabilities=prior_p,
        )

        for partition in ("training", "validation"):
            self.baseline["results"][partition] = {
                "training_class_prior": metrics,
            }

        self.enterContext(
            patch.object(
                runner,
                "REPORT_PATH",
                self.path,
            )
        )

        self.original_loader = runner.load_frozen_inputs

        self.frozen = self.enterContext(
            patch.object(
                runner,
                "load_frozen_inputs",
                return_value=(
                    self.source,
                    self.baseline,
                    np.array([2, 2, 2]),
                    self.snapshot,
                ),
            )
        )

        self.end_snapshot = self.enterContext(
            patch.object(
                runner,
                "source_snapshot",
                return_value=self.snapshot,
            )
        )

        self.enterContext(
            patch.object(
                initial,
                "load_development_data",
                return_value=self.data,
            )
        )

        self.enterContext(
            patch.object(
                initial,
                "validate_development_data",
            )
        )

        self.enterContext(
            patch.object(
                initial,
                "make_model",
                return_value=self.model,
            )
        )

        self.enterContext(
            patch.object(
                initial,
                "validate_fitted_model",
                return_value={"synthetic": True},
            )
        )

        self.context_check = self.enterContext(
            patch.object(
                initial,
                "require_same_context",
            )
        )

    def test_create_reuse_verify_preserve_file_and_identity(self):
        report, status = runner.run_model_analysis()

        self.assertEqual(status, "CREATED")

        before = (
            self.path.read_bytes(),
            self.path.stat().st_mtime_ns,
        )

        for verify_only, expected in (
            (False, "REUSED"),
            (True, "VERIFIED"),
        ):
            result, status = runner.run_model_analysis(
                verify_only=verify_only
            )

            self.assertEqual(status, expected)
            self.assertEqual(result, report)

            self.assertEqual(
                (
                    self.path.read_bytes(),
                    self.path.stat().st_mtime_ns,
                ),
                before,
            )

        payload = dict(report)
        identity = payload.pop("analysis_id")

        self.assertEqual(
            canonical_sha256(payload),
            identity,
        )

    def test_missing_verify_only_stops_before_loading(self):
        with self.assertRaises(FileNotFoundError):
            runner.run_model_analysis(
                verify_only=True
            )

        self.frozen.assert_not_called()

    def test_existing_changed_report_is_not_overwritten(self):
        runner.run_model_analysis()

        self.path.write_text(
            '{"changed": true}',
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            runner.run_model_analysis()

        self.assertEqual(
            self.path.read_text(encoding="utf-8"),
            '{"changed": true}',
        )

    def test_changed_prediction_hash_prevents_publication(self):
        self.source["evaluation"]["prediction_fingerprints"][
            "training"
        ]["predictions_sha256"] = "changed"

        with self.assertRaisesRegex(
            ValueError,
            "fingerprints",
        ):
            runner.run_model_analysis()

        self.assertFalse(self.path.exists())

    def test_changed_metrics_prevent_publication(self):
        self.source["evaluation"]["results"][
            "training"
        ]["log_loss"] += 0.1

        with self.assertRaises(ValueError):
            runner.run_model_analysis()

        self.assertFalse(self.path.exists())

    def test_changed_source_prevents_publication(self):
        self.end_snapshot.return_value = {
            "changed": True,
        }

        with self.assertRaisesRegex(
            ValueError,
            "changed",
        ):
            runner.run_model_analysis()

        self.assertFalse(self.path.exists())

    def test_changed_prior_counts_prevent_publication(self):
        self.data.y_train.iloc[0] = 1

        with self.assertRaisesRegex(
            ValueError,
            "frozen prior",
        ):
            runner.run_model_analysis()

        self.assertFalse(self.path.exists())

    def test_workflow_never_fits_or_exports_training_rows(self):
        with patch.object(
            initial,
            "fit_training_model",
            side_effect=AssertionError("No training"),
        ):
            report, _ = runner.run_model_analysis()

        self.context_check.assert_called_once_with(
            self.source["context"]
        )

        self.assertEqual(
            report["results"]["training"][
                "directional_forecasts"
            ]["records"],
            [],
        )

        self.assertFalse(
            report["policy"]["model_fitted"]
        )

    def test_source_loader_reads_the_verified_frozen_prior(self):
        with patch.object(
            initial,
            "run_initial_xgboost",
            return_value=(self.source, "VERIFIED"),
        ):
            with patch.object(
                initial,
                "read_report",
                side_effect=[
                    self.source,
                    self.baseline,
                ],
            ):
                source, baseline, counts, snapshot = (
                    self.original_loader()
                )

        self.assertEqual(source, self.source)
        self.assertEqual(baseline, self.baseline)

        np.testing.assert_array_equal(
            counts,
            [2, 2, 2],
        )

        self.assertEqual(snapshot, self.snapshot)


class SourceGuardTests(unittest.TestCase):
    def test_unapproved_source_identity_is_rejected_before_snapshot(self):
        with patch.object(
            initial,
            "run_initial_xgboost",
            return_value=(
                {"evaluation_id": "changed"},
                "VERIFIED",
            ),
        ) as verify:
            with patch.object(
                runner,
                "source_snapshot",
            ) as snapshot:
                with self.assertRaises(ValueError):
                    runner.load_frozen_inputs()

        verify.assert_called_once_with(
            verify_only=True
        )

        snapshot.assert_not_called()

    def test_changed_model_fingerprint_is_rejected(self):
        source = {
            "evaluation_id": runner.EXPECTED_XGBOOST_EVALUATION_ID,
            "context": {
                "dataset_id": runner.EXPECTED_DATASET_ID,
            },
            "model_artifact": {
                "fingerprint": {
                    "sha256": "approved",
                },
            },
        }

        with patch.object(
            initial,
            "run_initial_xgboost",
            return_value=(source, "VERIFIED"),
        ):
            with patch.object(
                runner,
                "source_snapshot",
                return_value={
                    "artifacts": {
                        "model": {
                            "sha256": "changed",
                        },
                    },
                },
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "model changed",
                ):
                    runner.load_frozen_inputs()

    def test_cli_rejects_test_partition_before_execution(self):
        with patch.object(
            runner,
            "run_model_analysis",
        ) as run:
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    runner.main([
                        "--partition",
                        "test",
                    ])

        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()