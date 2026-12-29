"""Independent actual-candidate evidence and authorization tests."""

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import pandas as pd

from sydrel import Monitor, ReliabilityPolicy
from sydrel.policy.schema import PolicyRule
from sydrel.verification.discovery import DiscoveryReport, SourceDiscovery
from sydrel.verification.evidence import (
    DRIFT_CHECK,
    QUALITY_CHECK,
    SCHEMA_CHECK,
    EvidenceCollectionAuthorization,
    collect_approved_tabular_evidence,
    prepare_tabular_evidence_collection,
)
from sydrel.verification.orchestration import ScenarioExecutionAuthorization
from sydrel.verification.planning import propose_verification
from sydrel.verification.tabular import (
    TABULAR_GATE_CHECK_ID,
    TabularGateEvidence,
    evaluate_tabular_gate,
)
from sydrel.verification.types import CheckResult, VerificationOutcome

RUNNER = "sydrel.verification.evidence.evaluate_tabular_gate"

PASS = VerificationOutcome.PASS
FAIL = VerificationOutcome.FAIL
WARN = VerificationOutcome.WARN
ERROR = VerificationOutcome.ERROR
INCONCLUSIVE = VerificationOutcome.INCONCLUSIVE


class TabularEvidenceTests(unittest.TestCase):

    @staticmethod
    def data(rows):

        return pd.DataFrame({
            "income": [50000 + (i % 10) * 1000 for i in range(rows)],
            "age": [25 + (i % 20) for i in range(rows)],
        })

    @staticmethod
    def plan(frameworks=("pandas", "scikit-learn")):

        return propose_verification(
            DiscoveryReport(
                sources=(
                    SourceDiscovery(
                        "train.py",
                        frameworks,
                        ("data/train.csv",),
                        True,
                    ),
                ),
                issues=(),
                skipped_links=0,
            )
        )

    @classmethod
    def setUpClass(cls):

        cls.reference = Monitor(
            cls.data(200),
            model_name="evidence-test",
            model_version="v1",
        ).reference

        cls.policy = ReliabilityPolicy(
            model_name="evidence-test"
        )

        cls.healthy = cls.gate(
            cls.data(120),
            cls.policy,
        )

        if (
            cls.healthy.bundle is None
            or cls.healthy.result.outcome is not PASS
        ):
            raise AssertionError(
                "Expected healthy integration fixture to pass."
            )

    @classmethod
    def gate(cls, data, policy):

        labels = [i % 2 for i in range(len(data))]

        return evaluate_tabular_gate(
            cls.reference,
            data,
            policy=policy,
            y_pred=labels,
            y_true=labels,
            confidences=[0.91] * len(data),
        )

    def prepare(
        self,
        candidate=None,
        planning=None,
        policy=None,
        **kwargs,
    ):

        data = (
            self.data(120)
            if candidate is None
            else candidate
        )

        labels = [i % 2 for i in range(len(data))]

        options = {
            "policy": self.policy if policy is None else policy,
            "y_pred": labels,
            "y_true": labels,
            "confidences": [0.91] * len(data),
        }

        options.update(kwargs)

        return prepare_tabular_evidence_collection(
            self.plan() if planning is None else planning,
            self.reference,
            data,
            **options,
        )

    @staticmethod
    def run_approved(request):

        return collect_approved_tabular_evidence(
            request,
            authorization=EvidenceCollectionAuthorization(
                request,
                True,
            ),
        )

    def outcomes(self, report, expected):

        self.assertTrue(report.execution_started)

        self.assertEqual(
            [item.result.check_id for item in report.checks],
            [SCHEMA_CHECK, QUALITY_CHECK, DRIFT_CHECK],
        )

        self.assertEqual(
            tuple(item.result.outcome for item in report.checks),
            expected,
        )

        self.assertFalse(report.verification_report.accepted)

        self.assertFalse(
            report.to_dict()["project_acceptance_assessed"]
        )

    def blocked(self, report, reason):

        self.assertFalse(report.execution_started)
        self.assertEqual(report.reason_code, reason)
        self.assertEqual(report.tabular_outcome, INCONCLUSIVE)
        self.assertEqual(report.checks, ())
        self.assertFalse(report.verification_report.accepted)

    def changed_gate(self, evaluations, evidence=None):

        original = self.healthy if evidence is None else evidence
        bundle = original.bundle

        gate = bundle.gate.model_copy(
            update={"evaluations": evaluations}
        )

        return TabularGateEvidence(
            original.result,
            bundle.model_copy(update={"gate": gate}),
        )

    def test_prepare_and_wrong_authorizations_never_invoke_engine(self):

        with patch(RUNNER) as runner:

            request = self.prepare()

            self.blocked(
                collect_approved_tabular_evidence(request),
                "authorization_required",
            )

            for denied in (False, 1):

                self.blocked(
                    collect_approved_tabular_evidence(
                        request,
                        authorization=EvidenceCollectionAuthorization(
                            request,
                            denied,
                        ),
                    ),
                    "authorization_not_granted",
                )

            self.blocked(
                collect_approved_tabular_evidence(
                    request,
                    authorization=ScenarioExecutionAuthorization(
                        request,
                        True,
                    ),
                ),
                "authorization_required",
            )

            runner.assert_not_called()

    def test_approval_is_bound_to_exact_request(self):

        request = self.prepare()

        approval = EvidenceCollectionAuthorization(
            request,
            True,
        )

        with patch(RUNNER) as runner:

            for other in (
                self.prepare(),
                self.prepare(
                    candidate=self.data(120).assign(age=100)
                ),
                self.prepare(
                    planning=self.plan(("pandas",))
                ),
            ):

                self.blocked(
                    collect_approved_tabular_evidence(
                        other,
                        authorization=approval,
                    ),
                    "authorization_scope_mismatch",
                )

            changed = replace(
                request,
                scope=replace(
                    request.scope,
                    plan_sha256="0" * 64,
                ),
            )

            self.blocked(
                self.run_approved(changed),
                "plan_scope_mismatch",
            )

            runner.assert_not_called()

    def test_blocked_and_incomplete_plans_cannot_execute(self):

        blocked = self.plan(("pandas", "pytorch"))
        plan = self.plan()

        incomplete = replace(
            plan,
            checks=tuple(
                item
                for item in plan.checks
                if item.check_id != DRIFT_CHECK
            ),
        )

        with patch(RUNNER) as runner:

            self.blocked(
                self.run_approved(
                    self.prepare(planning=blocked)
                ),
                "planning_coverage_blocked",
            )

            self.blocked(
                self.run_approved(
                    self.prepare(planning=incomplete)
                ),
                "unsupported_or_incomplete_plan",
            )

            runner.assert_not_called()

    def test_real_healthy_tabular_pass_does_not_accept_project(self):

        planning = self.plan()
        data = self.data(120)
        original = data.copy(deep=True)

        report = self.run_approved(
            self.prepare(
                planning=planning,
                candidate=data,
            )
        )

        self.outcomes(report, (PASS, PASS, PASS))

        self.assertEqual(
            report.tabular_outcome,
            PASS,
        )

        self.assertEqual(
            report.verification_report.outcome,
            INCONCLUSIVE,
        )

        self.assertEqual(
            report.verification_report.missing_check_ids,
            tuple(
                check_id
                for check_id in planning.plan.check_ids
                if check_id not in (
                    SCHEMA_CHECK,
                    QUALITY_CHECK,
                    DRIFT_CHECK,
                )
            ),
        )

        self.assertEqual(
            report.pending_requirements,
            planning.pending_requirements,
        )

        self.assertEqual(
            tuple(
                len(item.verified_rule_ids)
                for item in report.checks
            ),
            (1, 3, 4),
        )

        pd.testing.assert_frame_equal(data, original)

    def test_real_missing_feature_fails_schema_and_quality_not_drift_pass(self):

        report = self.run_approved(
            self.prepare(
                candidate=self.data(120).drop(
                    columns=["income"]
                )
            )
        )

        self.outcomes(
            report,
            (FAIL, FAIL, INCONCLUSIVE),
        )

    def test_real_null_feature_fails_quality_without_failing_schema(self):

        report = self.run_approved(
            self.prepare(
                candidate=self.data(120).assign(
                    income=float("nan")
                )
            )
        )

        self.outcomes(
            report,
            (PASS, FAIL, INCONCLUSIVE),
        )

    def test_real_shifted_distribution_fails_drift(self):

        data = self.data(120)
        data["income"] += 100000

        report = self.run_approved(
            self.prepare(candidate=data)
        )

        self.assertEqual(
            report.checks[2].result.outcome,
            FAIL,
        )

        self.assertIn(
            "drift.max_psi_fail",
            report.checks[2].verified_rule_ids,
        )

        self.assertFalse(report.verification_report.accepted)

    def test_real_insufficient_samples_do_not_pass_drift(self):

        report = self.run_approved(
            self.prepare(candidate=self.data(10))
        )

        self.assertEqual(
            report.checks[2].result.outcome,
            INCONCLUSIVE,
        )

    def test_real_warning_only_quality_remains_warning(self):

        data = self.data(120)

        data.loc[:59, "income"] = float("nan")

        policy = self.policy.model_copy(
            update={
                "quality": self.policy.quality.model_copy(
                    update={
                        "max_failure_score_fail": 0.9,
                    }
                ),
            }
        )

        report = self.run_approved(
            self.prepare(
                candidate=data,
                policy=policy,
            )
        )

        self.assertEqual(
            report.checks[0].result.outcome,
            PASS,
        )

        self.assertEqual(
            report.checks[1].result.outcome,
            WARN,
        )

    def test_real_disabled_schema_and_critical_rules_cannot_pass(self):

        policy = self.policy.model_copy(
            update={
                "quality": self.policy.quality.model_copy(
                    update={
                        "require_valid_schema": False,
                        "fail_on_critical": False,
                    }
                ),
            }
        )

        report = self.run_approved(
            self.prepare(policy=policy)
        )

        self.outcomes(
            report,
            (INCONCLUSIVE, INCONCLUSIVE, PASS),
        )

        self.assertIn(
            "quality.schema_valid",
            report.checks[0].missing_rule_ids,
        )

        self.assertIn(
            "quality.no_critical_issues",
            report.checks[1].missing_rule_ids,
        )

    def test_real_unrelated_health_gate_failure_does_not_fail_independent_checks(self):

        policy = self.policy.model_copy(
            update={
                "health": self.policy.health.model_copy(
                    update={
                        "min_score_fail": 100.0,
                        "min_score_warn": 100.0,
                    }
                ),
            }
        )

        self.assertEqual(
            self.gate(
                self.data(120),
                policy,
            ).result.outcome,
            FAIL,
        )

        report = self.run_approved(
            self.prepare(policy=policy)
        )

        self.outcomes(
            report,
            (PASS, PASS, PASS),
        )

    def test_missing_rules_in_passing_gate_never_confer_pass(self):

        evaluations = self.healthy.bundle.gate.evaluations

        without_schema = [
            item
            for item in evaluations
            if item.rule_id != "quality.schema_valid"
        ]

        with patch(
            RUNNER,
            return_value=self.changed_gate(without_schema),
        ):
            report = self.run_approved(self.prepare())

        self.outcomes(
            report,
            (INCONCLUSIVE, PASS, PASS),
        )

        with patch(
            RUNNER,
            return_value=self.changed_gate([]),
        ):
            report = self.run_approved(self.prepare())

        self.outcomes(
            report,
            (
                INCONCLUSIVE,
                INCONCLUSIVE,
                INCONCLUSIVE,
            ),
        )

    def test_duplicate_or_inconsistent_rule_evidence_is_error(self):

        evaluations = self.healthy.bundle.gate.evaluations

        rule = next(
            item
            for item in evaluations
            if item.rule_id == "quality.max_failure_fail"
        )

        cases = [evaluations + [rule]]

        for update in (
            {"metric": "drift.score"},
            {"actual_value": 0.9},
            {"threshold": 99.0},
            {"operator": "gte"},
            {"action": "warn"},
        ):

            cases.append([
                item.model_copy(update=update)
                if item.rule_id == rule.rule_id
                else item
                for item in evaluations
            ])

        for case in cases:

            with patch(
                RUNNER,
                return_value=self.changed_gate(case),
            ):
                result = self.run_approved(self.prepare())

            self.assertEqual(
                result.checks[1].result.outcome,
                ERROR,
            )

    def test_inconsistent_pass_or_policy_identity_is_error(self):

        original = self.healthy.bundle

        evaluations = [
            item.model_copy(update={"passed": False})
            if item.rule_id == "quality.max_failure_fail"
            else item
            for item in original.gate.evaluations
        ]

        with patch(
            RUNNER,
            return_value=self.changed_gate(evaluations),
        ):

            self.outcomes(
                self.run_approved(self.prepare()),
                (ERROR, ERROR, ERROR),
            )

        changed = original.model_copy(
            update={
                "gate": original.gate.model_copy(
                    update={
                        "policy_name": "different-policy",
                    }
                )
            }
        )

        with patch(
            RUNNER,
            return_value=TabularGateEvidence(
                self.healthy.result,
                changed,
            ),
        ):

            self.outcomes(
                self.run_approved(self.prepare()),
                (ERROR, ERROR, ERROR),
            )

    def test_custom_data_rule_is_never_silently_ignored(self):

        policy = self.policy.model_copy(
            update={
                "custom_rules": [
                    PolicyRule(
                        id="custom_quality_rule",
                        metric="quality.failure_score",
                        operator="lte",
                        threshold=0.2,
                        action="fail",
                    ),
                ]
            }
        )

        report = self.run_approved(
            self.prepare(policy=policy)
        )

        self.outcomes(
            report,
            (PASS, INCONCLUSIVE, PASS),
        )

    def test_skipped_drift_feature_in_passing_gate_remains_inconclusive(self):

        bundle = self.healthy.bundle
        drift = bundle.report.drift

        features = list(drift.features)

        features[0] = features[0].model_copy(
            update={
                "details": {
                    "skipped_reason": "insufficient_samples",
                }
            }
        )

        changed = bundle.model_copy(
            update={
                "report": bundle.report.model_copy(
                    update={
                        "drift": drift.model_copy(
                            update={"features": features}
                        )
                    }
                )
            }
        )

        with patch(
            RUNNER,
            return_value=TabularGateEvidence(
                self.healthy.result,
                changed,
            ),
        ):
            report = self.run_approved(self.prepare())

        self.outcomes(
            report,
            (PASS, PASS, INCONCLUSIVE),
        )

    def test_unavailable_invalid_or_error_evidence_fails_closed(self):

        request = self.prepare()

        cases = (
            (
                TabularGateEvidence(
                    CheckResult(TABULAR_GATE_CHECK_ID, PASS)
                ),
                INCONCLUSIVE,
            ),
            (
                TabularGateEvidence(
                    CheckResult(
                        TABULAR_GATE_CHECK_ID,
                        ERROR,
                        "PRIVATE",
                    )
                ),
                ERROR,
            ),
            (None, ERROR),
        )

        for evidence, expected in cases:

            with patch(RUNNER, return_value=evidence):
                result = self.run_approved(request)

            self.outcomes(
                result,
                (expected, expected, expected),
            )

            self.assertNotIn(
                "PRIVATE",
                json.dumps(result.to_dict()),
            )

        with patch(
            RUNNER,
            side_effect=RuntimeError("PRIVATE_VALUE"),
        ):
            result = self.run_approved(request)

        self.outcomes(
            result,
            (ERROR, ERROR, ERROR),
        )

        self.assertNotIn(
            "PRIVATE_VALUE",
            json.dumps(result.to_dict()),
        )

    def test_source_and_sequence_snapshot_and_metadata_only_report(self):

        candidate = self.data(120)
        labels = [i % 2 for i in range(120)]

        request = self.prepare(
            candidate=candidate,
            y_pred=labels,
        )

        candidate.loc[:, "income"] = -1
        labels[0] = 999

        with patch(
            RUNNER,
            return_value=self.healthy,
        ) as runner:

            first = self.run_approved(request).to_dict()

            pd.testing.assert_frame_equal(
                runner.call_args.args[1],
                self.data(120),
            )

            self.assertEqual(
                runner.call_args.kwargs["y_pred"][0],
                0,
            )

            self.assertIsNot(
                runner.call_args.args[0],
                self.reference,
            )

            self.assertIsNot(
                runner.call_args.kwargs["policy"],
                self.policy,
            )

            second = self.run_approved(request).to_dict()

        self.assertEqual(first, second)

        self.assertEqual(
            json.loads(json.dumps(first)),
            first,
        )

        for private in (
            "50000",
            "51000",
            "data/train.csv",
        ):
            self.assertNotIn(
                private,
                json.dumps(first),
            )

        self.assertNotIn("50000", repr(request))

    def test_invalid_inputs_reject_before_engine(self):

        with patch(RUNNER) as runner:

            with self.assertRaises(TypeError):
                prepare_tabular_evidence_collection(
                    self.plan(),
                    None,
                    self.data(120),
                    policy=self.policy,
                )

            with self.assertRaises(TypeError):
                prepare_tabular_evidence_collection(
                    self.plan(),
                    self.reference,
                    "dataset.csv",
                    policy=self.policy,
                )

            with self.assertRaises(ValueError):
                self.prepare(candidate=self.data(0))

            with self.assertRaises(ValueError):
                self.prepare(
                    policy=ReliabilityPolicy(
                        model_name="wrong"
                    )
                )

            with self.assertRaises(ValueError):
                self.prepare(y_pred=[0])

            with self.assertRaises(ValueError):
                self.prepare(
                    candidate=self.data(120).assign(
                        extra=[[1]] * 120
                    )
                )

            runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
