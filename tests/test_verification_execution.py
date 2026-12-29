"""Controlled scenario tests against Sydrel and fail-closed evidence."""

import json
import unittest
from unittest.mock import patch

import pandas as pd

from sydrel import Monitor, ReliabilityPolicy
from sydrel.verification.execution import (
    HEALTHY_CONTROL,
    MISSING_FEATURE,
    MISSING_VALUES,
    SCENARIO_PLAN,
    ScenarioReport,
    execute_tabular_scenarios,
)
from sydrel.verification.faults import FaultKind
from sydrel.verification.tabular import (
    TABULAR_GATE_CHECK_ID,
    TabularGateEvidence,
    evaluate_tabular_gate,
)
from sydrel.verification.types import CheckResult, VerificationOutcome

PASS = VerificationOutcome.PASS
FAIL = VerificationOutcome.FAIL
WARN = VerificationOutcome.WARN
ERROR = VerificationOutcome.ERROR
INCONCLUSIVE = VerificationOutcome.INCONCLUSIVE
ADAPTER = "sydrel.verification.execution.evaluate_tabular_gate"


class ScenarioExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = cls.data(200)
        cls.reference = Monitor(
            data, model_name="scenario-test", model_version="v1"
        ).reference
        cls.policy = ReliabilityPolicy(model_name="scenario-test")
        source = cls.data(120)
        cls.labels = [i % 2 for i in range(len(source))]
        cls.confidences = [0.91] * len(source)

        def gate(candidate):
            return evaluate_tabular_gate(
                cls.reference,
                candidate,
                policy=cls.policy,
                y_pred=cls.labels,
                y_true=cls.labels,
                confidences=cls.confidences,
            )

        cls.healthy = gate(source)
        cls.null_fault = gate(source.assign(income=float("nan")))
        cls.schema_fault = gate(source.drop(columns=["income"]))
        for evidence, expected in (
            (cls.healthy, PASS),
            (cls.null_fault, FAIL),
            (cls.schema_fault, FAIL),
        ):
            if evidence.result.outcome is not expected or evidence.bundle is None:
                raise AssertionError(
                    f"Integration fixture: expected {expected.value}, "
                    f"observed {evidence.result.outcome.value}."
                )

    @staticmethod
    def data(rows):
        return pd.DataFrame(
            {
                "income": [50000 + (i % 10) * 1000 for i in range(rows)],
                "age": [25 + (i % 20) for i in range(rows)],
            }
        )

    def run_scenarios(self, source=None, **kwargs):
        options = {
            "policy": self.policy,
            "feature": "income",
            "y_pred": self.labels,
            "y_true": self.labels,
            "confidences": self.confidences,
        }
        options.update(kwargs)
        return execute_tabular_scenarios(
            self.reference,
            self.data(120) if source is None else source,
            **options,
        )

    def assert_outcomes(self, report, expected):
        self.assertEqual(
            tuple(item.result.outcome for item in report.scenarios), expected
        )
        self.assertEqual(
            tuple(item.result.check_id for item in report.scenarios),
            SCENARIO_PLAN.check_ids,
        )

    def test_three_real_scenarios(self):
        report = self.run_scenarios()
        self.assert_outcomes(report, (PASS, PASS, PASS))
        self.assertTrue(report.passed)
        self.assertEqual(report.outcome, PASS)

        healthy, nulls, schema = report.scenarios
        self.assertEqual(healthy.observed_gate, PASS)
        self.assertEqual(nulls.expected_gate, FAIL)
        self.assertEqual(schema.expected_gate, FAIL)
        self.assertEqual(nulls.observed_gate, FAIL)
        self.assertEqual(schema.observed_gate, FAIL)
        self.assertEqual(nulls.fault_kind, FaultKind.MISSING_VALUES)
        self.assertEqual(nulls.feature, "income")
        self.assertEqual(nulls.affected_rows, 120)
        self.assertEqual(nulls.matched_issue_type, "high_null_rate")
        self.assertTrue(
            set(nulls.matched_rule_ids)
            & {"quality.max_failure_fail", "quality.no_critical_issues"}
        )
        self.assertEqual(schema.fault_kind, FaultKind.MISSING_FEATURE)
        self.assertEqual(schema.feature, "income")
        self.assertEqual(schema.affected_rows, 120)
        self.assertEqual(schema.matched_issue_type, "missing_column")
        self.assertIn("quality.schema_valid", schema.matched_rule_ids)

    def test_source_and_prediction_sequences_remain_unchanged(self):
        source = self.data(120)
        original = source.copy(deep=True)
        labels = self.labels.copy()
        confidences = self.confidences.copy()
        self.run_scenarios(
            source, y_pred=labels, y_true=labels, confidences=confidences
        )
        pd.testing.assert_frame_equal(source, original)
        self.assertEqual(labels, self.labels)
        self.assertEqual(confidences, self.confidences)

    def test_faults_are_independent_copies(self):
        source = self.data(120)
        observed = []

        def adapter(reference, frame, **kwargs):
            observed.append(frame.copy(deep=True))
            frame.iloc[:, :] = 0
            return self.healthy

        with patch(ADAPTER, side_effect=adapter):
            self.run_scenarios(source)

        pd.testing.assert_frame_equal(observed[0], self.data(120))
        self.assertTrue(observed[1]["income"].isna().all())
        pd.testing.assert_series_equal(observed[1]["age"], source["age"])
        self.assertNotIn("income", observed[2])
        pd.testing.assert_series_equal(observed[2]["age"], source["age"])
        pd.testing.assert_frame_equal(source, self.data(120))

    def test_healthy_rejection_fails_the_suite(self):
        with patch(
            ADAPTER, side_effect=(self.null_fault, self.null_fault, self.schema_fault)
        ):
            report = self.run_scenarios()
        self.assert_outcomes(report, (FAIL, PASS, PASS))
        self.assertEqual(report.outcome, FAIL)
        self.assertFalse(report.passed)

    def test_fault_unexpected_pass_is_failure(self):
        with patch(ADAPTER, return_value=self.healthy):
            report = self.run_scenarios()
        self.assert_outcomes(report, (PASS, FAIL, FAIL))
        self.assertFalse(report.passed)

    def test_other_feature_or_other_issue_is_not_targeted_evidence(self):
        def change_feature(evidence, issue_type):
            bundle = evidence.bundle
            quality = bundle.report.quality
            wrong_quality = quality.model_copy(
                update={
                    "issues": [
                        issue.model_copy(update={"feature": "age"})
                        if issue.issue_type == issue_type
                        else issue
                        for issue in quality.issues
                    ]
                }
            )
            return bundle.model_copy(
                update={"report": bundle.report.model_copy(
                    update={"quality": wrong_quality}
                )}
            )

        wrong_null = change_feature(self.null_fault, "high_null_rate")
        wrong_schema = change_feature(self.schema_fault, "missing_column")

        with patch(
            ADAPTER,
            side_effect=(
                self.healthy,
                TabularGateEvidence(self.null_fault.result, wrong_null),
                TabularGateEvidence(self.schema_fault.result, wrong_schema),
            ),
        ):
            report = self.run_scenarios()
        self.assert_outcomes(report, (PASS, INCONCLUSIVE, INCONCLUSIVE))
        self.assertFalse(report.passed)

        with patch(
            ADAPTER, side_effect=(self.healthy, self.schema_fault, self.null_fault)
        ):
            report = self.run_scenarios()
        self.assert_outcomes(report, (PASS, INCONCLUSIVE, INCONCLUSIVE))

    def test_target_issue_without_blocking_rule_is_inconclusive(self):
        def remove_quality_rules(evidence):
            bundle = evidence.bundle
            # Retain the failed aggregate gate, but remove all failed
            # quality rules; unrelated gate failure is not enough.
            unrelated = bundle.gate.evaluations[0].model_copy(update={
                "rule_id": "drift.max_psi_fail",
                "metric": "drift.max_psi",
                "passed": False,
                "action": "fail",
            })
            gate = bundle.gate.model_copy(update={
                "evaluations": [
                    item
                    for item in bundle.gate.evaluations
                    if item.passed or not item.metric.startswith("quality.")
                ] + [unrelated]
            })
            return bundle.model_copy(update={"gate": gate})

        null_bundle = remove_quality_rules(self.null_fault)
        schema_bundle = remove_quality_rules(self.schema_fault)

        with patch(
            ADAPTER,
            side_effect=(
                self.healthy,
                TabularGateEvidence(self.null_fault.result, null_bundle),
                TabularGateEvidence(self.schema_fault.result, schema_bundle),
            ),
        ):
            report = self.run_scenarios()

        self.assert_outcomes(report, (PASS, INCONCLUSIVE, INCONCLUSIVE))
        self.assertEqual(report.scenarios[1].matched_issue_type, "high_null_rate")
        self.assertEqual(report.scenarios[2].matched_issue_type, "missing_column")
        self.assertEqual(report.scenarios[1].matched_rule_ids, ())
        self.assertEqual(report.scenarios[2].matched_rule_ids, ())

    def test_missing_engine_evidence_is_inconclusive(self):
        missing = TabularGateEvidence(CheckResult(TABULAR_GATE_CHECK_ID, FAIL))
        with patch(ADAPTER, side_effect=(self.healthy, missing, missing)):
            report = self.run_scenarios()
        self.assert_outcomes(report, (PASS, INCONCLUSIVE, INCONCLUSIVE))
        self.assertFalse(report.scenarios[1].engine_evidence_available)

    def test_a_pass_without_engine_evidence_is_not_accepted(self):
        missing = TabularGateEvidence(CheckResult(TABULAR_GATE_CHECK_ID, PASS))
        with patch(ADAPTER, return_value=missing):
            report = self.run_scenarios()
        self.assert_outcomes(
            report, (INCONCLUSIVE, INCONCLUSIVE, INCONCLUSIVE)
        )
        self.assertFalse(report.passed)

    def test_inconsistent_gate_evidence_is_error(self):
        wrong = TabularGateEvidence(self.null_fault.result, self.healthy.bundle)
        with patch(ADAPTER, side_effect=(self.healthy, wrong, self.schema_fault)):
            report = self.run_scenarios()
        self.assert_outcomes(report, (PASS, ERROR, PASS))
        self.assertFalse(report.passed)

    def test_error_evidence_is_error_and_does_not_expose_details(self):
        error = TabularGateEvidence(
            CheckResult(TABULAR_GATE_CHECK_ID, ERROR, "PRIVATE_DATA_SENTINEL")
        )
        with patch(ADAPTER, side_effect=(self.healthy, error, self.schema_fault)):
            report = self.run_scenarios()
        self.assert_outcomes(report, (PASS, ERROR, PASS))
        self.assertEqual(report.outcome, ERROR)
        self.assertNotIn("PRIVATE_DATA_SENTINEL", json.dumps(report.to_dict()))

    def test_adapter_exception_is_error_and_does_not_expose_details(self):
        with patch(ADAPTER, side_effect=RuntimeError("PRIVATE_PATH_SENTINEL")):
            report = self.run_scenarios()
        self.assert_outcomes(report, (ERROR, ERROR, ERROR))
        self.assertNotIn("PRIVATE_PATH_SENTINEL", json.dumps(report.to_dict()))

    def test_warn_is_not_a_fault_rejection(self):
        original = self.healthy.bundle
        bundle = original.model_copy(update={
            "gate": original.gate.model_copy(update={"status": "warn"})
        })
        warn = TabularGateEvidence(CheckResult(TABULAR_GATE_CHECK_ID, WARN), bundle)
        with patch(ADAPTER, return_value=warn):
            report = self.run_scenarios()
        self.assert_outcomes(report, (WARN, INCONCLUSIVE, INCONCLUSIVE))
        self.assertFalse(report.passed)

    def test_empty_candidate_cannot_pass(self):
        report = self.run_scenarios(
            self.data(0), y_pred=None, y_true=None, confidences=None
        )
        self.assert_outcomes(
            report, (INCONCLUSIVE, INCONCLUSIVE, INCONCLUSIVE)
        )
        self.assertFalse(report.passed)

    def test_explicit_valid_inputs_required(self):
        with self.assertRaises(TypeError):
            self.run_scenarios(policy=None)
        with self.assertRaises(TypeError):
            self.run_scenarios("dataset.csv")
        with self.assertRaises(TypeError):
            execute_tabular_scenarios(
                self.data(120), self.data(120),
                policy=self.policy, feature="income"
            )
        with self.assertRaises(ValueError):
            self.run_scenarios(
                policy=ReliabilityPolicy(model_name="other-model")
            )
        with self.assertRaises(ValueError):
            self.run_scenarios(feature="unknown")
        with self.assertRaises(ValueError):
            self.run_scenarios(missing_fraction=0.0)
        with self.assertRaises(TypeError):
            self.run_scenarios(missing_fraction=True)

    def test_report_is_deterministic_metadata_only(self):
        first = self.run_scenarios().to_dict()
        second = self.run_scenarios().to_dict()
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertFalse(first["project_acceptance_assessed"])
        self.assertEqual(first["scope"], "controlled_tabular_scenarios")
        serialized = json.dumps(first)
        for text in ("50000", "51000", "remediation_plan", "data.schema", "data.drift"):
            self.assertNotIn(text, serialized)

    def test_incomplete_report_cannot_pass(self):
        report = self.run_scenarios()
        partial = ScenarioReport((report.scenarios[0],))
        self.assertFalse(partial.passed)
        self.assertEqual(partial.outcome, INCONCLUSIVE)
        self.assertEqual(
            partial.to_dict()["missing_scenario_ids"],
            [MISSING_VALUES, MISSING_FEATURE],
        )
        self.assertEqual(report.scenarios[0].result.check_id, HEALTHY_CONTROL)
        with self.assertRaises(ValueError):
            ScenarioReport((report.scenarios[0], report.scenarios[0]))


if __name__ == "__main__":
    unittest.main()
