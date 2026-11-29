"""Synthetic tests for the fixed XGBoost experiment and artifact lifecycle."""

import importlib.util
import json
import tempfile
import unittest

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml.modeling import xgboost_initial as xi

from ml.modeling.baseline_metrics import (
    probabilities_to_predictions,
)

from ml.preprocessing.dataset_registry import (
    canonical_sha256,
)

from ml.preprocessing.supervised_config import (
    MODEL_FEATURE_COLUMNS,
)


def synthetic_data():
    def partition(rows, seed):
        values = np.random.default_rng(seed).normal(
            size=(rows, 28)
        )

        X = pd.DataFrame(
            values,
            columns=MODEL_FEATURE_COLUMNS,
            dtype="float64",
        )

        y = pd.Series(
            np.arange(rows) % 3,
            dtype="int8",
        )

        return X, y

    X_train, y_train = partition(
        18,
        42,
    )

    X_val, y_val = partition(
        9,
        43,
    )

    return SimpleNamespace(
        dataset_id=xi.EXPECTED_DATASET_ID,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )


class FakeModel:
    """Deterministic estimator double; no real market data or native training."""

    def __init__(self, probabilities=(0.2, 0.6, 0.2)):
        self.classes_ = np.array(
            [0, 1, 2]
        )

        self.feature_names = list(
            MODEL_FEATURE_COLUMNS
        )

        self.features = 28

        self.rounds = xi.MODEL_PARAMETERS[
            "n_estimators"
        ]

        self.tree_count = self.rounds * 3

        self.objective = "multi:softprob"

        self.class_count = 3

        self.probabilities = probabilities

        self.fit_calls = []

        self.predict_calls = []

    def fit(self, *args, **kwargs):
        self.fit_calls.append(
            (args, kwargs)
        )

        return self

    def get_booster(self):
        return self

    def num_boosted_rounds(self):
        return self.rounds

    def num_features(self):
        return self.features

    def get_dump(self):
        return ["{}"] * self.tree_count

    def save_config(self):
        return json.dumps(
            {
                "learner": {
                    "objective": {
                        "name": self.objective,
                    },
                    "learner_model_param": {
                        "num_class": str(self.class_count),
                    },
                },
            }
        )

    def predict_proba(self, X, **kwargs):
        self.predict_calls.append(
            (X, kwargs)
        )

        return np.tile(
            np.asarray(
                self.probabilities,
                dtype=np.float32,
            ),
            (len(X), 1),
        )

    def save_model(self, path):
        Path(path).write_bytes(
            b"synthetic-xgboost-model-v1"
        )

    def load_model(self, path):
        if Path(path).read_bytes() != b"synthetic-xgboost-model-v1":
            raise ValueError(
                "Corrupt fake model."
            )


class ProbabilityTests(unittest.TestCase):
    def test_float32_normalization_preserves_input(self):
        raw = np.array(
            [[0.1, 0.2, 0.7]],
            dtype=np.float32,
        )

        before = raw.copy()

        values, diagnostics = xi.prepare_probabilities(
            raw,
            1,
        )

        self.assertEqual(
            values.dtype,
            np.dtype("float64"),
        )

        np.testing.assert_array_equal(
            raw,
            before,
        )

        np.testing.assert_allclose(
            values.sum(axis=1),
            1.0,
            atol=1e-12,
            rtol=0,
        )

        self.assertEqual(
            diagnostics["raw_dtype"],
            "float32",
        )

        self.assertLessEqual(
            diagnostics["maximum_raw_row_sum_error"],
            1e-6,
        )

    def test_ties_keep_approved_priority(self):
        raw = np.array(
            [
                [1 / 3] * 3,
                [0.5, 0.0, 0.5],
            ],
            dtype=np.float32,
        )

        values, _ = xi.prepare_probabilities(
            raw,
            2,
        )

        np.testing.assert_array_equal(
            probabilities_to_predictions(values),
            [1, 0],
        )

    def test_wrong_shapes_and_empty_rows_rejected(self):
        cases = (
            (np.zeros((2, 2)), 2),
            (np.zeros(3), 1),
            (np.empty((0, 3)), 0),
            (np.zeros((1, 3)), 2),
        )

        for raw, rows in cases:
            with self.subTest(
                shape=raw.shape,
                rows=rows,
            ):
                with self.assertRaises(ValueError):
                    xi.prepare_probabilities(
                        raw,
                        rows,
                    )

    def test_nonfloating_dtypes_rejected(self):
        for dtype in (
            np.int64,
            bool,
            str,
            object,
            np.complex128,
        ):
            with self.subTest(dtype=dtype):
                with self.assertRaises(ValueError):
                    xi.prepare_probabilities(
                        np.array(
                            [[0, 1, 0]],
                            dtype=dtype,
                        ),
                        1,
                    )

    def test_nonfinite_and_out_of_range_values_rejected(self):
        cases = (
            [np.nan, 0.5, 0.5],
            [np.inf, 0, 0],
            [-0.01, 0.51, 0.5],
            [1.01, 0, 0],
        )

        for row in cases:
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    xi.prepare_probabilities(
                        np.array(
                            [row],
                            dtype=float,
                        ),
                        1,
                    )

    def test_bad_row_sums_rejected_without_repair(self):
        cases = (
            [0, 0, 0],
            [0.2, 0.2, 0.2],
            [0.5, 0.5, 0.0001],
        )

        for row in cases:
            with self.subTest(row=row):
                with self.assertRaisesRegex(
                    ValueError,
                    "row sums",
                ):
                    xi.prepare_probabilities(
                        np.array(
                            [row],
                            dtype=float,
                        ),
                        1,
                    )


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.data = synthetic_data()

    def test_fit_receives_training_objects_only(self):
        model = FakeModel()

        with patch.object(
            xi,
            "make_model",
            return_value=model,
        ):
            fitted = xi.fit_training_model(
                self.data.X_train,
                self.data.y_train,
            )

        self.assertIs(
            fitted,
            model,
        )

        self.assertEqual(
            len(model.fit_calls),
            1,
        )

        args, kwargs = model.fit_calls[0]

        self.assertEqual(
            len(args),
            2,
        )

        self.assertIs(
            args[0],
            self.data.X_train,
        )

        self.assertIs(
            args[1],
            self.data.y_train,
        )

        self.assertEqual(
            kwargs,
            {},
        )

    def test_missing_training_class_rejected_before_fit(self):
        with patch.object(
            xi,
            "make_model",
        ) as factory:
            with self.assertRaises(ValueError):
                xi.fit_training_model(
                    self.data.X_train,
                    self.data.y_train.clip(upper=1),
                )

        factory.assert_not_called()

    def test_wrong_target_dtype_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "int8",
        ):
            xi.fit_training_model(
                self.data.X_train,
                self.data.y_train.astype("int64"),
            )

    def test_training_index_mismatch_rejected(self):
        y = self.data.y_train.copy()

        y.index = y.index + 1

        with self.assertRaisesRegex(
            ValueError,
            "aligned",
        ):
            xi.fit_training_model(
                self.data.X_train,
                y,
            )

    def test_feature_allowlist_rejected(self):
        cases = (
            self.data.X_train.assign(
                future_return=0.0
            ),
            self.data.X_train.iloc[:, ::-1],
        )

        for X in cases:
            with self.subTest(
                columns=list(X.columns)
            ):
                with self.assertRaises(ValueError):
                    xi.fit_training_model(
                        X,
                        self.data.y_train,
                    )

    def test_fitted_metadata_checked(self):
        self.assertEqual(
            xi.validate_fitted_model(FakeModel()),
            {
                "objective": "multi:softprob",
                "classes": [0, 1, 2],
                "feature_count": 28,
                "boosting_rounds": 200,
                "tree_count": 600,
            },
        )

    def test_bad_fitted_structure_rejected(self):
        cases = (
            ("classes_", [1, 0, 2]),
            ("features", 27),
            ("class_count", 2),
            ("rounds", 199),
            ("tree_count", 599),
            ("objective", "multi:softmax"),
            (
                "feature_names",
                list(reversed(MODEL_FEATURE_COLUMNS)),
            ),
        )

        for name, value in cases:
            model = FakeModel()

            setattr(
                model,
                name,
                value,
            )

            with self.subTest(field=name):
                with self.assertRaises(ValueError):
                    xi.validate_fitted_model(model)

    def test_evaluation_checks_alignment(self):
        self.data.y_val.index = (
            self.data.y_val.index + 1
        )

        with self.assertRaisesRegex(
            ValueError,
            "misaligned",
        ):
            xi.evaluate_model(
                FakeModel(),
                self.data,
            )

    def test_evaluation_uses_all_rounds_and_preserves_inputs(self):
        model = FakeModel()

        before = self.data.X_train.copy(
            deep=True
        )

        result = xi.evaluate_model(
            model,
            self.data,
        )

        self.assertEqual(
            set(result["results"]),
            {
                "training",
                "validation",
            },
        )

        self.assertEqual(
            len(model.predict_calls),
            2,
        )

        for _, kwargs in model.predict_calls:
            self.assertEqual(
                kwargs,
                {
                    "validate_features": True,
                    "iteration_range": (0, 200),
                },
            )

        pd.testing.assert_frame_equal(
            self.data.X_train,
            before,
        )


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()

        self.addCleanup(
            self.temporary.cleanup
        )

        self.directory = (
            Path(self.temporary.name)
            / "experiment"
        )

        self.data = synthetic_data()

        self.context = {
            "dataset_id": xi.EXPECTED_DATASET_ID,
            "baseline_evaluation_id": xi.EXPECTED_BASELINE_EVALUATION_ID,
            "baseline_validation": {},
            "environment": {
                "synthetic": True,
            },
        }

        self.models = []

        def factory():
            model = FakeModel()

            self.models.append(model)

            return model

        self.factory = self._patch(
            "make_model",
            side_effect=factory,
        )

        self.capture = self._patch(
            "capture_context",
            return_value=self.context,
        )

        self.loader = self._patch(
            "load_development_data",
            return_value=self.data,
        )

        self._patch(
            "validate_development_data",
            return_value=None,
        )

        self._patch(
            "RUN_DIRECTORY",
            new=self.directory,
        )

    def _patch(self, name, **kwargs):
        patcher = patch.object(
            xi,
            name,
            **kwargs,
        )

        value = patcher.start()

        self.addCleanup(
            patcher.stop
        )

        return value

    def snapshot(self):
        return {
            path.name: (
                path.read_bytes(),
                path.stat().st_mtime_ns,
            )
            for path in self.directory.iterdir()
        }

    def rewrite_report(
        self,
        change,
        rehash=False,
    ):
        path = (
            self.directory
            / xi.REPORT_FILENAME
        )

        report = json.loads(
            path.read_text()
        )

        change(report)

        if rehash:
            report.pop("evaluation_id")

            report["evaluation_id"] = canonical_sha256(
                report
            )

        path.write_text(
            json.dumps(report),
            encoding="utf-8",
        )

    def test_create_reuse_verify_and_retrain_lifecycle(self):
        report, status = xi.run_initial_xgboost()

        self.assertEqual(
            status,
            "CREATED",
        )

        original = self.snapshot()

        cases = (
            (
                {},
                "REUSED",
            ),
            (
                {
                    "verify_only": True,
                },
                "VERIFIED",
            ),
            (
                {
                    "verify_only": True,
                    "retrain_check": True,
                },
                "VERIFIED",
            ),
        )

        for options, expected in cases:
            repeated, status = xi.run_initial_xgboost(
                **options
            )

            self.assertEqual(
                status,
                expected,
            )

            self.assertEqual(
                repeated,
                report,
            )

            self.assertEqual(
                self.snapshot(),
                original,
            )

        self.assertEqual(
            sum(
                len(model.fit_calls)
                for model in self.models
            ),
            2,
        )

    def test_reuse_never_refits(self):
        xi.run_initial_xgboost()

        with patch.object(
            xi,
            "fit_training_model",
            side_effect=AssertionError(
                "Unexpected fit"
            ),
        ):
            self.assertEqual(
                xi.run_initial_xgboost()[1],
                "REUSED",
            )

            self.assertEqual(
                xi.run_initial_xgboost(
                    verify_only=True
                )[1],
                "VERIFIED",
            )

    def test_missing_verify_only_stops_before_loading(self):
        with self.assertRaises(FileNotFoundError):
            xi.run_initial_xgboost(
                verify_only=True
            )

        self.capture.assert_not_called()

        self.loader.assert_not_called()

        self.assertFalse(
            self.directory.exists()
        )

    def test_retrain_requires_verify_only(self):
        with self.assertRaises(ValueError):
            xi.run_initial_xgboost(
                retrain_check=True
            )

        self.capture.assert_not_called()

    def test_partial_directory_refused(self):
        self.directory.mkdir()

        (
            self.directory
            / xi.MODEL_FILENAME
        ).write_bytes(
            b"partial"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Incomplete",
        ):
            xi.run_initial_xgboost()

        self.capture.assert_not_called()

    def test_report_tampering_rejected_before_model_load(self):
        xi.run_initial_xgboost()

        self.factory.reset_mock()

        self.rewrite_report(
            lambda report: report.update(
                status="CHANGED"
            )
        )

        with self.assertRaisesRegex(
            ValueError,
            "identity",
        ):
            xi.run_initial_xgboost(
                verify_only=True
            )

        self.factory.assert_not_called()

    def test_malformed_reports_rejected(self):
        path = (
            Path(self.temporary.name)
            / "malformed.json"
        )

        cases = (
            '{"a":1,"a":2}',
            "[]",
            '{"score":NaN}',
        )

        for content in cases:
            path.write_text(
                content,
                encoding="utf-8",
            )

            with self.subTest(
                content=content
            ):
                with self.assertRaises(ValueError):
                    xi.read_report(path)

    def test_model_tampering_rejected_before_model_load(self):
        xi.run_initial_xgboost()

        self.factory.reset_mock()

        (
            self.directory
            / xi.MODEL_FILENAME
        ).write_bytes(
            b"changed"
        )

        with self.assertRaisesRegex(
            ValueError,
            "checksum",
        ):
            xi.run_initial_xgboost(
                verify_only=True
            )

        self.factory.assert_not_called()

    def test_rehashed_context_mismatch_rejected(self):
        xi.run_initial_xgboost()

        self.rewrite_report(
            lambda report: report["context"].update(
                dataset_id="changed"
            ),
            True,
        )

        with self.assertRaisesRegex(
            ValueError,
            "provenance",
        ):
            xi.run_initial_xgboost(
                verify_only=True
            )

    def test_rehashed_configuration_mismatch_rejected(self):
        xi.run_initial_xgboost()

        self.rewrite_report(
            lambda report: report["model_parameters"].update(
                n_estimators=199
            ),
            True,
        )

        with self.assertRaisesRegex(
            ValueError,
            "configuration",
        ):
            xi.run_initial_xgboost(
                verify_only=True
            )

    def test_changed_provenance_prevents_publication(self):
        changed = deepcopy(
            self.context
        )

        changed["environment"] = {
            "changed": True,
        }

        self.capture.side_effect = [
            self.context,
            changed,
        ]

        with self.assertRaisesRegex(
            ValueError,
            "changed",
        ):
            xi.run_initial_xgboost()

        self.assertFalse(
            self.directory.exists()
        )

    def test_roundtrip_corruption_prevents_publication(self):
        self.factory.side_effect = [
            FakeModel(),
            FakeModel(
                (0.7, 0.2, 0.1)
            ),
        ]

        with self.assertRaisesRegex(
            ValueError,
            "save/load",
        ):
            xi.run_initial_xgboost()

        self.assertFalse(
            self.directory.exists()
        )

    def test_wrong_dataset_rejected_before_fit(self):
        self.data.dataset_id = "unapproved"

        with self.assertRaisesRegex(
            ValueError,
            "dataset ID",
        ):
            xi.run_initial_xgboost()

        self.factory.assert_not_called()

        self.assertFalse(
            self.directory.exists()
        )


class NativeXGBoostTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("xgboost"),
        "XGBoost is not installed",
    )
    def test_real_synthetic_training_save_load_and_repeatability(self):
        from xgboost import XGBClassifier

        data = synthetic_data()

        parameters = dict(
            xi.MODEL_PARAMETERS
        )

        parameters.update(
            n_estimators=3,
            max_depth=2,
        )

        with patch.object(
            xi,
            "MODEL_PARAMETERS",
            parameters,
        ):
            model = xi.fit_training_model(
                data.X_train,
                data.y_train,
            )

            expected = xi.evaluate_model(
                model,
                data,
            )

            repeated = xi.fit_training_model(
                data.X_train,
                data.y_train,
            )

            self.assertEqual(
                xi.evaluate_model(
                    repeated,
                    data,
                ),
                expected,
            )

            with tempfile.TemporaryDirectory() as directory:
                path = (
                    Path(directory)
                    / "model.ubj"
                )

                model.save_model(path)

                restored = XGBClassifier(
                    **parameters
                )

                restored.load_model(path)

                self.assertEqual(
                    xi.evaluate_model(
                        restored,
                        data,
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()