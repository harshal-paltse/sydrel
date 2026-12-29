"""Exercise the tabular adapter against Sydrel's existing engine."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from sydrel import Monitor, ReliabilityPolicy
from sydrel.verification.tabular import (
    TABULAR_GATE_CHECK_ID,
    _translate_gate,
    evaluate_tabular_gate,
)
from sydrel.verification.types import VerificationOutcome


class TabularVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = pd.DataFrame({
            "income": [
                50000 + (i % 10) * 1000
                for i in range(200)
            ],
            "age": [
                25 + (i % 20)
                for i in range(200)
            ],
        })

        cls.reference = Monitor(
            data,
            model_name="verification-test",
            model_version="v1",
        ).reference

        cls.policy = ReliabilityPolicy(
            model_name="verification-test",
        )

    def healthy_data(self):
        return pd.DataFrame({
            "income": [
                50000 + (i % 10) * 1000
                for i in range(120)
            ],
            "age": [
                25 + (i % 20)
                for i in range(120)
            ],
        })

    def test_healthy_candidate_passes(self):
        data = self.healthy_data()
        labels = [i % 2 for i in range(len(data))]

        evidence = evaluate_tabular_gate(
            self.reference,
            data,
            policy=self.policy,
            y_pred=labels,
            y_true=labels,
            confidences=[0.91] * len(data),
        )

        self.assertIsNotNone(evidence.bundle)
        self.assertEqual(
            evidence.result.outcome,
            VerificationOutcome.PASS,
        )
        self.assertTrue(evidence.bundle.gate.passed)
        self.assertEqual(evidence.bundle.gate.exit_code, 0)

    def test_degraded_candidate_fails(self):
        data = pd.DataFrame({
            "income": [float("nan")] * 120,
            "age": [1000 + i for i in range(120)],
        })

        evidence = evaluate_tabular_gate(
            self.reference,
            data,
            policy=self.policy,
            y_pred=[1] * len(data),
            y_true=[0] * len(data),
            confidences=[0.3] * len(data),
        )

        self.assertIsNotNone(evidence.bundle)
        self.assertEqual(
            evidence.result.outcome,
            VerificationOutcome.FAIL,
        )
        self.assertFalse(evidence.bundle.gate.passed)
        self.assertEqual(evidence.bundle.gate.exit_code, 1)

        self.assertTrue(
            evidence.bundle.diagnosis.is_incident
        )

    def test_candidate_source_data_is_not_modified(self):
        data = self.healthy_data()
        original = data.copy(deep=True)

        evaluate_tabular_gate(
            self.reference,
            data,
            policy=self.policy,
        )

        pd.testing.assert_frame_equal(data, original)

    def test_empty_candidate_is_inconclusive(self):
        evidence = evaluate_tabular_gate(
            self.reference,
            pd.DataFrame(columns=["income", "age"]),
            policy=self.policy,
        )

        self.assertEqual(
            evidence.result.outcome,
            VerificationOutcome.INCONCLUSIVE,
        )
        self.assertIsNone(evidence.bundle)

    def test_file_path_input_is_rejected(self):
        with self.assertRaises(TypeError):
            evaluate_tabular_gate(
                self.reference,
                "dataset.csv",
                policy=self.policy,
            )

    def test_explicit_reference_is_required(self):
        with self.assertRaises(TypeError):
            evaluate_tabular_gate(
                self.healthy_data(),
                self.healthy_data(),
                policy=self.policy,
            )

    def test_explicit_policy_is_required(self):
        with self.assertRaises(TypeError):
            evaluate_tabular_gate(
                self.reference,
                self.healthy_data(),
                policy=None,
            )

    def test_mismatched_policy_model_is_rejected(self):
        policy = ReliabilityPolicy(
            model_name="unrelated-model",
        )

        with self.assertRaises(ValueError):
            evaluate_tabular_gate(
                self.reference,
                self.healthy_data(),
                policy=policy,
            )

    def test_engine_error_is_not_a_success(self):
        with patch(
            "sydrel.verification.tabular.Monitor.check",
            side_effect=RuntimeError("private dataset value"),
        ):
            evidence = evaluate_tabular_gate(
                self.reference,
                self.healthy_data(),
                policy=self.policy,
            )

        self.assertEqual(
            evidence.result.outcome,
            VerificationOutcome.ERROR,
        )
        self.assertIsNone(evidence.bundle)

        serialized = json.dumps(evidence.to_dict())

        self.assertNotIn(
            "private dataset value",
            serialized,
        )

    def test_unknown_gate_status_is_error(self):
        bundle = SimpleNamespace(
            gate=SimpleNamespace(
                status="unknown",
                passed=True,
                exit_code=0,
            )
        )

        result = _translate_gate(bundle)

        self.assertEqual(
            result.outcome,
            VerificationOutcome.ERROR,
        )

    def test_inconsistent_pass_is_error(self):
        bundle = SimpleNamespace(
            gate=SimpleNamespace(
                status="pass",
                passed=False,
                exit_code=1,
            )
        )

        result = _translate_gate(bundle)

        self.assertEqual(
            result.outcome,
            VerificationOutcome.ERROR,
        )

    def test_warning_is_not_translated_to_pass(self):
        bundle = SimpleNamespace(
            gate=SimpleNamespace(
                status="warn",
                passed=True,
                exit_code=0,
            )
        )

        result = _translate_gate(bundle)

        self.assertEqual(
            result.outcome,
            VerificationOutcome.WARN,
        )

    def test_serialization_does_not_claim_project_acceptance(self):
        evidence = evaluate_tabular_gate(
            self.reference,
            pd.DataFrame(),
            policy=self.policy,
        )

        document = json.loads(
            json.dumps(evidence.to_dict())
        )

        self.assertEqual(
            document["check_id"],
            TABULAR_GATE_CHECK_ID,
        )

        self.assertNotIn("accepted", document)
        self.assertFalse(
            document["engine_evidence_available"]
        )


if __name__ == "__main__":
    unittest.main()
