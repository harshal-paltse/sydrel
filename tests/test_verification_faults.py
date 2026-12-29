"""Synthetic fault generation and real reliability gate tests."""

import json
import unittest

import pandas as pd

from sydrel import Monitor, ReliabilityPolicy
from sydrel.verification.faults import (
    FaultKind,
    inject_missing_values,
    remove_feature,
)
from sydrel.verification.tabular import evaluate_tabular_gate
from sydrel.verification.types import VerificationOutcome


class SyntheticFaultTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "income": [10, 20, 30, 40],
            "age": [25, 26, 27, 28],
        })

    def test_complete_missing_value_injection(self):
        fault = inject_missing_values(
            self.data,
            "income",
        )

        self.assertEqual(
            fault.kind,
            FaultKind.MISSING_VALUES,
        )

        self.assertEqual(fault.affected_rows, 4)
        self.assertTrue(
            fault.candidate["income"].isna().all()
        )

    def test_partial_missing_value_injection(self):
        fault = inject_missing_values(
            self.data,
            "income",
            fraction=0.5,
        )

        self.assertEqual(fault.affected_rows, 2)

        self.assertEqual(
            fault.candidate["income"].isna().sum(),
            2,
        )

    def test_original_dataset_is_unchanged(self):
        original = self.data.copy(deep=True)

        inject_missing_values(self.data, "income")
        remove_feature(self.data, "age")

        pd.testing.assert_frame_equal(
            self.data,
            original,
        )

    def test_unselected_features_are_unchanged(self):
        fault = inject_missing_values(
            self.data,
            "income",
        )

        pd.testing.assert_series_equal(
            fault.candidate["age"],
            self.data["age"],
        )

    def test_generation_is_deterministic(self):
        first = inject_missing_values(
            self.data,
            "income",
            fraction=0.5,
        )

        second = inject_missing_values(
            self.data,
            "income",
            fraction=0.5,
        )

        pd.testing.assert_frame_equal(
            first.candidate,
            second.candidate,
        )

        self.assertEqual(
            first.to_dict(),
            second.to_dict(),
        )

    def test_duplicate_index_is_safe(self):
        data = self.data.copy()

        data.index = [1, 1, 2, 2]

        fault = inject_missing_values(
            data,
            "income",
            fraction=0.25,
        )

        self.assertEqual(
            fault.candidate["income"].isna().sum(),
            1,
        )

        self.assertEqual(
            list(fault.candidate.index),
            list(data.index),
        )

    def test_existing_missing_values_are_not_counted_as_new(self):
        data = pd.DataFrame({
            "income": [None, 20, 30, 40],
            "age": [25, 26, 27, 28],
        })

        fault = inject_missing_values(
            data,
            "income",
            fraction=0.5,
        )

        self.assertEqual(fault.affected_rows, 2)

        self.assertEqual(
            fault.candidate["income"].isna().sum(),
            3,
        )

    def test_already_missing_feature_rejects_noop(self):
        data = pd.DataFrame({
            "income": [None, None],
            "age": [25, 26],
        })

        with self.assertRaises(ValueError):
            inject_missing_values(data, "income")

    def test_feature_removal(self):
        fault = remove_feature(
            self.data,
            "income",
        )

        self.assertEqual(
            fault.kind,
            FaultKind.MISSING_FEATURE,
        )

        self.assertNotIn(
            "income",
            fault.candidate.columns,
        )

        self.assertIn(
            "income",
            self.data.columns,
        )

        self.assertEqual(
            len(fault.candidate),
            len(self.data),
        )

    def test_final_remaining_feature_cannot_be_removed(self):
        with self.assertRaises(ValueError):
            remove_feature(
                self.data[["income"]],
                "income",
            )

    def test_invalid_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            inject_missing_values(
                self.data,
                "unknown",
            )

    def test_invalid_fraction_is_rejected(self):
        for fraction in (
            0,
            -0.1,
            1.1,
            float("nan"),
            float("inf"),
        ):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    inject_missing_values(
                        self.data,
                        "income",
                        fraction=fraction,
                    )

    def test_boolean_fraction_is_rejected(self):
        with self.assertRaises(TypeError):
            inject_missing_values(
                self.data,
                "income",
                fraction=True,
            )

    def test_duplicate_columns_are_rejected(self):
        data = pd.DataFrame(
            [[1, 2]],
            columns=["income", "income"],
        )

        with self.assertRaises(ValueError):
            inject_missing_values(
                data,
                "income",
            )

    def test_empty_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            inject_missing_values(
                pd.DataFrame(columns=["income"]),
                "income",
            )

    def test_metadata_does_not_include_raw_dataset(self):
        fault = inject_missing_values(
            self.data,
            "income",
        )

        metadata = json.loads(
            json.dumps(fault.to_dict())
        )

        self.assertTrue(metadata["synthetic"])
        self.assertEqual(
            metadata["kind"],
            "missing_values",
        )

        self.assertNotIn("candidate", metadata)
        self.assertNotIn("accepted", metadata)


class SyntheticFaultIntegrationTests(unittest.TestCase):
    def test_existing_engine_detects_generated_missing_values(self):
        reference_data = pd.DataFrame({
            "income": [
                50000 + (i % 10) * 1000
                for i in range(200)
            ],
            "age": [
                25 + (i % 20)
                for i in range(200)
            ],
        })

        candidate = pd.DataFrame({
            "income": [
                50000 + (i % 10) * 1000
                for i in range(120)
            ],
            "age": [
                25 + (i % 20)
                for i in range(120)
            ],
        })

        original = candidate.copy(deep=True)

        reference = Monitor(
            reference_data,
            model_name="synthetic-fault-test",
            model_version="v1",
        ).reference

        policy = ReliabilityPolicy(
            model_name="synthetic-fault-test",
        )

        # Fixed synthetic telemetry isolates the data-quality
        # change. It does not represent new model predictions
        # produced from the mutated dataset.
        labels = [i % 2 for i in range(len(candidate))]
        confidences = [0.91] * len(candidate)

        control = evaluate_tabular_gate(
            reference,
            candidate,
            policy=policy,
            y_pred=labels,
            y_true=labels,
            confidences=confidences,
        )

        self.assertEqual(
            control.result.outcome,
            VerificationOutcome.PASS,
        )

        fault = inject_missing_values(
            candidate,
            "income",
            fraction=1.0,
        )

        observed = evaluate_tabular_gate(
            reference,
            fault.candidate,
            policy=policy,
            y_pred=labels,
            y_true=labels,
            confidences=confidences,
        )

        self.assertEqual(
            observed.result.outcome,
            VerificationOutcome.FAIL,
        )

        self.assertIsNotNone(observed.bundle)

        self.assertTrue(
            any(
                issue.feature == "income"
                and getattr(
                    issue.issue_type,
                    "value",
                    issue.issue_type,
                ) == "high_null_rate"
                for issue in observed.bundle.report.quality.issues
            )
        )

        pd.testing.assert_frame_equal(
            candidate,
            original,
        )

        print(
            "PASS: Automatically generated missing-value fault "
            "detected by existing Sydrel quality engine."
        )


if __name__ == "__main__":
    unittest.main()
