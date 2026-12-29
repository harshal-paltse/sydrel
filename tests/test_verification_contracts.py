"""Regression tests for the additive verification result contracts."""

import json
import unittest
from dataclasses import FrozenInstanceError

from sydrel.verification import (
    CheckResult,
    VerificationOutcome,
    VerificationPlan,
    VerificationReport,
)


class VerificationContractTests(unittest.TestCase):
    def setUp(self):
        self.plan = VerificationPlan(("data.quality", "model.metrics"))

    def result(self, check_id, outcome=VerificationOutcome.PASS):
        return CheckResult(check_id, outcome)

    def test_complete_pass_is_accepted(self):
        report = VerificationReport(
            self.plan,
            (
                self.result("data.quality"),
                self.result("model.metrics"),
            ),
        )

        self.assertEqual(report.outcome, VerificationOutcome.PASS)
        self.assertTrue(report.accepted)

    def test_empty_plan_is_inconclusive(self):
        report = VerificationReport(VerificationPlan(()), ())

        self.assertFalse(report.accepted)
        self.assertEqual(
            report.outcome,
            VerificationOutcome.INCONCLUSIVE,
        )

    def test_missing_result_cannot_pass(self):
        report = VerificationReport(
            self.plan,
            (self.result("data.quality"),),
        )

        self.assertFalse(report.accepted)
        self.assertEqual(report.missing_check_ids, ("model.metrics",))
        self.assertEqual(
            report.outcome,
            VerificationOutcome.INCONCLUSIVE,
        )

    def test_failure_is_rejected(self):
        report = VerificationReport(
            self.plan,
            (
                self.result("data.quality", VerificationOutcome.FAIL),
                self.result("model.metrics"),
            ),
        )

        self.assertFalse(report.accepted)
        self.assertEqual(report.outcome, VerificationOutcome.FAIL)

    def test_execution_error_is_rejected(self):
        report = VerificationReport(
            self.plan,
            (
                self.result("data.quality", VerificationOutcome.ERROR),
                self.result("model.metrics"),
            ),
        )

        self.assertFalse(report.accepted)
        self.assertEqual(report.outcome, VerificationOutcome.ERROR)

    def test_warning_requires_review(self):
        report = VerificationReport(
            self.plan,
            (
                self.result("data.quality", VerificationOutcome.WARN),
                self.result("model.metrics"),
            ),
        )

        self.assertFalse(report.accepted)
        self.assertEqual(report.outcome, VerificationOutcome.WARN)

    def test_inconclusive_result_is_rejected(self):
        report = VerificationReport(
            self.plan,
            (
                self.result(
                    "data.quality",
                    VerificationOutcome.INCONCLUSIVE,
                ),
                self.result("model.metrics"),
            ),
        )

        self.assertFalse(report.accepted)
        self.assertEqual(
            report.outcome,
            VerificationOutcome.INCONCLUSIVE,
        )

    def test_duplicate_plan_check_is_rejected(self):
        with self.assertRaises(ValueError):
            VerificationPlan(("data.quality", "data.quality"))

    def test_duplicate_result_is_rejected(self):
        with self.assertRaises(ValueError):
            VerificationReport(
                self.plan,
                (
                    self.result("data.quality"),
                    self.result("data.quality"),
                ),
            )

    def test_unplanned_result_is_rejected(self):
        with self.assertRaises(ValueError):
            VerificationReport(
                self.plan,
                (self.result("unexpected.check"),),
            )

    def test_invalid_check_id_is_rejected(self):
        for check_id in ("", "Data Quality", "../data", "a" * 97):
            with self.subTest(check_id=check_id):
                with self.assertRaises(ValueError):
                    VerificationPlan((check_id,))

    def test_non_enum_outcome_is_rejected(self):
        with self.assertRaises(TypeError):
            CheckResult("data.quality", "pass")

    def test_plan_is_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            self.plan.check_ids = ()

    def test_mutable_plan_input_is_rejected(self):
        with self.assertRaises(TypeError):
            VerificationPlan(["data.quality"])

    def test_oversized_summary_is_rejected(self):
        with self.assertRaises(ValueError):
            CheckResult(
                "data.quality",
                VerificationOutcome.PASS,
                "x" * 513,
            )

    def test_error_precedes_failure(self):
        report = VerificationReport(
            self.plan,
            (
                self.result("data.quality", VerificationOutcome.FAIL),
                self.result("model.metrics", VerificationOutcome.ERROR),
            ),
        )

        self.assertEqual(report.outcome, VerificationOutcome.ERROR)
        self.assertFalse(report.accepted)

    def test_failure_with_missing_evidence_is_rejected(self):
        report = VerificationReport(
            self.plan,
            (
                self.result("data.quality", VerificationOutcome.FAIL),
            ),
        )

        self.assertEqual(report.outcome, VerificationOutcome.FAIL)
        self.assertFalse(report.accepted)

    def test_json_evidence_is_deterministic(self):
        report = VerificationReport(
            self.plan,
            (
                self.result("model.metrics"),
                self.result("data.quality"),
            ),
        )

        evidence = json.loads(json.dumps(report.to_dict()))

        self.assertEqual(evidence["schema_version"], 1)
        self.assertTrue(evidence["accepted"])
        self.assertEqual(evidence["outcome"], "pass")

        self.assertEqual(
            [result["check_id"] for result in evidence["results"]],
            ["data.quality", "model.metrics"],
        )


if __name__ == "__main__":
    unittest.main()
