"""Planner-to-scenario orchestration and authorization regression tests."""

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import pandas as pd

from sydrel import Monitor, ReliabilityPolicy
from sydrel.verification.discovery import DiscoveryReport, SourceDiscovery
from sydrel.verification.execution import ScenarioReport
from sydrel.verification.orchestration import (
    ScenarioExecutionAuthorization,
    execute_approved_tabular_scenarios,
    prepare_tabular_scenario_execution,
)
from sydrel.verification.planning import propose_verification
from sydrel.verification.types import CheckResult, VerificationOutcome

EXECUTOR = "sydrel.verification.orchestration.execute_tabular_scenarios"

PASS = VerificationOutcome.PASS
INCONCLUSIVE = VerificationOutcome.INCONCLUSIVE
ERROR = VerificationOutcome.ERROR


class ScenarioOrchestrationTests(unittest.TestCase):

    @staticmethod
    def data(rows):
        return pd.DataFrame({
            "income": [50000 + (i % 10) * 1000 for i in range(rows)],
            "age": [25 + (i % 20) for i in range(rows)],
        })

    @staticmethod
    def plan(frameworks=("pandas", "scikit-learn")):
        discovery = DiscoveryReport(
            sources=(SourceDiscovery(
                "train.py",
                frameworks,
                ("data/train.csv",),
                True,
            ),),
            issues=(),
            skipped_links=0,
        )

        return propose_verification(discovery)

    @classmethod
    def setUpClass(cls):
        cls.reference = Monitor(
            cls.data(200),
            model_name="orchestration-test",
            model_version="v1",
        ).reference

        cls.policy = ReliabilityPolicy(
            model_name="orchestration-test"
        )

        cls.labels = [i % 2 for i in range(120)]

    def prepare(self, *, planning=None, candidate=None, **kwargs):
        options = {
            "policy": self.policy,
            "feature": "income",
            "y_pred": self.labels,
            "y_true": self.labels,
            "confidences": [0.91] * 120,
        }

        options.update(kwargs)

        return prepare_tabular_scenario_execution(
            self.plan() if planning is None else planning,
            self.reference,
            self.data(120) if candidate is None else candidate,
            **options,
        )

    @staticmethod
    def approve(request):
        return ScenarioExecutionAuthorization(
            request,
            approved=True,
        )

    def assert_blocked(self, report, reason):
        self.assertFalse(report.execution_started)
        self.assertEqual(report.reason_code, reason)
        self.assertEqual(report.outcome, INCONCLUSIVE)
        self.assertIsNone(report.scenario_report)
        self.assertFalse(
            report.to_dict()["project_acceptance_assessed"]
        )

    def test_prepare_never_executes_the_engine(self):
        with patch(EXECUTOR) as runner:
            request = self.prepare()
            runner.assert_not_called()

        self.assertEqual(request.scope.feature, "income")
        self.assertEqual(request.scope.rows, 120)
        self.assertEqual(len(request.scope.plan_sha256), 64)

    def test_missing_denied_and_nonboolean_authorizations_block(self):
        request = self.prepare()

        with patch(EXECUTOR) as runner:
            self.assert_blocked(
                execute_approved_tabular_scenarios(request),
                "authorization_required",
            )

            for denied in (False, 1):
                report = execute_approved_tabular_scenarios(
                    request,
                    authorization=ScenarioExecutionAuthorization(
                        request,
                        denied,
                    ),
                )

                self.assert_blocked(
                    report,
                    "authorization_not_granted",
                )

            runner.assert_not_called()

    def test_authorization_cannot_be_reused_for_different_plan_or_request(self):
        first = self.prepare()
        other_plan = self.prepare(
            planning=self.plan(("pandas",))
        )

        same_plan_other_request = self.prepare()
        other_feature = self.prepare(feature="age")

        other_candidate = self.prepare(
            candidate=self.data(120).assign(age=90)
        )

        approval = self.approve(first)

        with patch(EXECUTOR) as runner:
            for request in (
                other_plan,
                same_plan_other_request,
                other_feature,
                other_candidate,
            ):
                self.assert_blocked(
                    execute_approved_tabular_scenarios(
                        request,
                        authorization=approval,
                    ),
                    "authorization_scope_mismatch",
                )

            runner.assert_not_called()

    def test_plan_fingerprint_mismatch_blocks(self):
        request = self.prepare()

        changed = replace(
            request,
            scope=replace(
                request.scope,
                plan_sha256="0" * 64,
            ),
        )

        with patch(EXECUTOR) as runner:
            self.assert_blocked(
                execute_approved_tabular_scenarios(
                    changed,
                    authorization=self.approve(changed),
                ),
                "plan_scope_mismatch",
            )

            runner.assert_not_called()

    def test_coverage_blockers_cannot_be_overridden_by_authorization(self):
        planning = self.plan(("pandas", "pytorch"))
        self.assertTrue(planning.coverage_blockers)

        request = self.prepare(planning=planning)

        with patch(EXECUTOR) as runner:
            self.assert_blocked(
                execute_approved_tabular_scenarios(
                    request,
                    authorization=self.approve(request),
                ),
                "planning_coverage_blocked",
            )

            runner.assert_not_called()

    def test_unsupported_framework_is_rejected_even_without_blocker(self):
        planning = replace(
            self.plan(),
            frameworks=("pandas", "pytorch"),
            coverage_blockers=(),
        )

        request = self.prepare(planning=planning)

        with patch(EXECUTOR) as runner:
            self.assert_blocked(
                execute_approved_tabular_scenarios(
                    request,
                    authorization=self.approve(request),
                ),
                "unsupported_planning_framework",
            )

            runner.assert_not_called()

    def test_missing_tabular_plan_check_blocks(self):
        planning = self.plan()

        incomplete = replace(
            planning,
            checks=tuple(
                check
                for check in planning.checks
                if check.check_id != "data.quality"
            ),
        )

        request = self.prepare(planning=incomplete)

        with patch(EXECUTOR) as runner:
            self.assert_blocked(
                execute_approved_tabular_scenarios(
                    request,
                    authorization=self.approve(request),
                ),
                "required_plan_checks_missing",
            )

            runner.assert_not_called()

    def test_real_approved_execution_keeps_project_checks_unresolved(self):
        planning = self.plan()
        source = self.data(120)
        original = source.copy(deep=True)

        request = self.prepare(
            planning=planning,
            candidate=source,
        )

        report = execute_approved_tabular_scenarios(
            request,
            authorization=self.approve(request),
        )

        self.assertTrue(report.execution_started)
        self.assertEqual(report.outcome, PASS)
        self.assertIsNotNone(report.scenario_report)
        self.assertTrue(report.scenario_report.passed)

        pd.testing.assert_frame_equal(source, original)

        portable = report.to_dict()

        self.assertEqual(
            portable["unresolved_project_check_ids"],
            list(planning.plan.check_ids),
        )

        self.assertEqual(
            portable["pending_requirements"],
            list(planning.pending_requirements),
        )

        self.assertIn(
            "model.performance_regression",
            portable["unresolved_project_check_ids"],
        )

        self.assertFalse(portable["project_acceptance_assessed"])
        self.assertNotIn("accepted", portable)

    def test_preparation_snapshots_source_and_row_evidence(self):
        source = self.data(120)
        labels = self.labels.copy()

        request = self.prepare(
            candidate=source,
            y_pred=labels,
        )

        source.loc[:, "income"] = -1
        labels[0] = 999

        with patch(EXECUTOR, return_value=ScenarioReport(())) as runner:

            execute_approved_tabular_scenarios(
                request,
                authorization=self.approve(request),
            )

            runner.assert_called_once()

            pd.testing.assert_frame_equal(
                runner.call_args.args[1],
                self.data(120),
            )

            self.assertEqual(
                runner.call_args.kwargs["y_pred"],
                tuple(self.labels),
            )

            self.assertEqual(
                runner.call_args.kwargs["feature"],
                "income",
            )

    def test_executor_receives_copies_of_reference_policy_and_candidate(self):
        source = self.data(120)
        request = self.prepare(candidate=source)

        with patch(EXECUTOR, return_value=ScenarioReport(())) as runner:

            execute_approved_tabular_scenarios(
                request,
                authorization=self.approve(request),
            )

        self.assertIsNot(
            runner.call_args.args[0],
            self.reference,
        )

        self.assertIsNot(
            runner.call_args.args[1],
            source,
        )

        self.assertIsNot(
            runner.call_args.kwargs["policy"],
            self.policy,
        )

        self.assertEqual(
            runner.call_args.args[0].model_name,
            self.reference.model_name,
        )

        self.assertEqual(
            runner.call_args.kwargs["policy"].model_name,
            self.policy.model_name,
        )

    def test_invalid_inputs_rejected_without_execution(self):
        with patch(EXECUTOR) as runner:

            with self.assertRaises(TypeError):
                self.prepare(candidate="dataset.csv")

            with self.assertRaises(TypeError):
                self.prepare(policy=None)

            with self.assertRaises(TypeError):
                prepare_tabular_scenario_execution(
                    self.plan(),
                    None,
                    self.data(120),
                    policy=self.policy,
                    feature="income",
                )

            with self.assertRaises(TypeError):
                self.prepare(planning={})

            with self.assertRaises(ValueError):
                self.prepare(feature="unknown")

            with self.assertRaises(ValueError):
                self.prepare(
                    policy=ReliabilityPolicy(model_name="wrong")
                )

            with self.assertRaises(ValueError):
                self.prepare(missing_fraction=0)

            with self.assertRaises(ValueError):
                self.prepare(y_pred=[0])

            with self.assertRaises(ValueError):
                self.prepare(candidate=self.data(0))

            nested = self.data(120).assign(extra=[[1]] * 120)

            with self.assertRaises(ValueError):
                self.prepare(candidate=nested)

            runner.assert_not_called()

    def test_missing_coverage_is_not_project_acceptance(self):
        request = self.prepare()

        with patch(EXECUTOR, return_value=ScenarioReport(())):
            report = execute_approved_tabular_scenarios(
                request,
                authorization=self.approve(request),
            )

        self.assertTrue(report.execution_started)
        self.assertEqual(report.outcome, INCONCLUSIVE)

        self.assertFalse(
            report.to_dict()["project_acceptance_assessed"]
        )

    def test_invalid_result_and_exception_fail_closed(self):
        request = self.prepare()

        for options, reason in (
            (
                {"return_value": None},
                "invalid_scenario_report",
            ),
            (
                {"side_effect": RuntimeError("PRIVATE_SENTINEL")},
                "scenario_execution_error",
            ),
        ):
            with patch(EXECUTOR, **options):
                report = execute_approved_tabular_scenarios(
                    request,
                    authorization=self.approve(request),
                )

            self.assertTrue(report.execution_started)
            self.assertEqual(report.outcome, ERROR)
            self.assertEqual(report.reason_code, reason)

            self.assertNotIn(
                "PRIVATE_SENTINEL",
                json.dumps(report.to_dict()),
            )

    def test_scenario_failure_warning_error_and_inconclusive_are_preserved(self):
        request = self.prepare()

        real = execute_approved_tabular_scenarios(
            request,
            authorization=self.approve(request),
        )

        for outcome in (
            VerificationOutcome.FAIL,
            VerificationOutcome.WARN,
            ERROR,
            INCONCLUSIVE,
        ):
            scenario_report = real.scenario_report
            first = scenario_report.scenarios[0]

            changed = replace(
                first,
                result=CheckResult(
                    first.result.check_id,
                    outcome,
                    "Test outcome",
                ),
            )

            modified = ScenarioReport(
                (changed,) + scenario_report.scenarios[1:]
            )

            with patch(EXECUTOR, return_value=modified):
                report = execute_approved_tabular_scenarios(
                    request,
                    authorization=self.approve(request),
                )

            self.assertEqual(report.outcome, outcome)

            self.assertFalse(
                report.to_dict()["project_acceptance_assessed"]
            )

    def test_serialization_is_metadata_only_and_deterministic(self):
        request = self.prepare()

        first = execute_approved_tabular_scenarios(
            request
        ).to_dict()

        second = execute_approved_tabular_scenarios(
            request
        ).to_dict()

        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)

        text = json.dumps(first)

        for private in (
            "50000",
            "51000",
            "data/train.csv",
        ):
            self.assertNotIn(private, text)

        self.assertNotIn("50000", repr(request))


if __name__ == "__main__":
    unittest.main()
