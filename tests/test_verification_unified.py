"""Unified acceptance integration and fail-closed regression tests."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from sydrel import Monitor, ReliabilityPolicy
from sydrel.verification import unified
from sydrel.verification.discovery import discover_project
from sydrel.verification.model_evidence import (
    LabeledEvaluation,
    MetricThreshold,
    PerformanceEvidence,
    PredictionEvidence,
    RowIdentityContract,
    SplitEvidence,
)
from sydrel.verification.planning import propose_verification
from sydrel.verification.project_evidence import DatasetSelection
from sydrel.verification.types import VerificationOutcome as O
from sydrel.verification.unified import (
    UnifiedVerificationAuthorization,
    prepare_unified_verification,
    verify_approved_project,
)

MODULE = "sydrel.verification.unified"


class UnifiedVerificationTests(unittest.TestCase):
    @staticmethod
    def data(rows):
        return pd.DataFrame(
            {
                "income": [50000 + i % 10 * 1000 for i in range(rows)],
                "age": [25 + i % 20 for i in range(rows)],
            }
        )

    @classmethod
    def setUpClass(cls):
        cls.reference = Monitor(
            cls.data(200),
            model_name="unified",
            model_version="v1",
        ).reference

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "private-pipeline.py"
        self.write_source()
        self.policy = ReliabilityPolicy(model_name="unified")
        self.selection = DatasetSelection(
            "private-reference",
            "private-candidate",
            "reference_profile",
            "candidate_dataset",
            "in_memory",
        )
        self.rows = tuple(range(120))
        self.labels = tuple(i % 2 for i in self.rows)
        self.confidences = (0.91,) * len(self.rows)
        self.identity = RowIdentityContract("private-row-key", "integer")
        self.split = SplitEvidence(self.identity, tuple(range(1000, 1200)), self.rows)
        self.evaluation = LabeledEvaluation(
            self.identity,
            "private-protocol",
            "binary_classification",
            self.rows,
            self.labels,
        )
        self.baseline = PredictionEvidence("v0", "private-protocol", self.rows, self.labels)
        self.candidate = PredictionEvidence("v1", "private-protocol", self.rows, self.labels)
        self.performance = PerformanceEvidence(
            self.evaluation,
            self.baseline,
            self.candidate,
            (MetricThreshold("accuracy", 0), MetricThreshold("f1", 0)),
        )

    def write_source(self, model=True, hint=True, extra=""):
        self.source.write_text(
            "import pandas as pd\n"
            + ("import sklearn\n" if model else "")
            + extra
            + ("pd.read_csv('private-file.csv')\n" if hint else "")
            + "raise RuntimeError('must never execute')\n",
            encoding="utf-8",
        )

    def prepare(self, **overrides):
        discovery = discover_project(self.root)
        planning = propose_verification(discovery)
        inputs = dict(
            confirmed_frameworks=discovery.frameworks,
            policy=self.policy,
            reference=self.reference,
            candidate=self.data(120),
            selection=self.selection,
            confidences=self.confidences,
        )
        if "scikit-learn" in discovery.frameworks:
            inputs.update(
                split=self.split, performance=self.performance, candidate_identity=self.identity
            )
        else:
            inputs.update(tabular_labels=self.labels, tabular_predictions=self.labels)
        inputs.update(overrides)
        return prepare_unified_verification(self.root, discovery, planning, **inputs)

    @staticmethod
    def approval(request, **overrides):
        flags = dict(
            approved=True,
            discovery_confirmed=True,
            scope_approved=True,
            policy_approved=True,
            datasets_approved=True,
            schema_approved=True,
            reference_approved=True,
            tabular_approved=True,
            row_binding_approved=True,
            split_approved=True,
            performance_approved=True,
        )
        flags.update(overrides)
        return UnifiedVerificationAuthorization(request, **flags)

    def verify(self, request=None, **flags):
        if request is None:
            request = self.prepare()
        return verify_approved_project(request, authorization=self.approval(request, **flags))

    @staticmethod
    def outcomes(report):
        return {x.check_id: x.outcome for x in report.checks}

    def test_real_pandas_only_seven_checks_accept(self):
        self.write_source(model=False)
        report = self.verify()
        self.assertEqual(report.outcome, O.PASS)
        self.assertTrue(report.accepted)
        self.assertEqual(len(report.checks), 7)
        self.assertEqual(report.unresolved_requirements, ())
        self.assertEqual(report.aggregate_gate_outcome, O.PASS)
        self.assertIsNone(report.model_report)

    def test_real_sklearn_all_nine_checks_accept(self):
        report = self.verify()
        self.assertTrue(report.accepted)
        self.assertEqual(len(report.checks), 9)
        self.assertEqual(set(self.outcomes(report).values()), {O.PASS})
        self.assertEqual(report.component_coverage, O.INCONCLUSIVE)
        self.assertEqual(self.outcomes(report)["project.coverage"], O.PASS)
        self.assertEqual(report.unresolved_requirements, ())
        self.assertEqual(report.model_report.model_outcome, O.PASS)
        self.assertEqual(report.aggregate_gate_outcome, O.PASS)
        self.assertFalse((self.root / "private-file.csv").exists())

    def test_preparation_and_invalid_general_authorization_do_not_collect(self):
        with (
            patch(MODULE + ".project.collect_approved_project_evidence") as p,
            patch(MODULE + ".evaluate_tabular_gate") as t,
            patch(MODULE + ".model.collect_approved_model_evidence") as m,
        ):
            request = self.prepare()
            self.assertFalse(verify_approved_project(request).collection_started)
            for val in (False, None, 1, "true"):
                self.assertFalse(self.verify(request, approved=val).collection_started)
            self.assertFalse(
                verify_approved_project(
                    self.prepare(),
                    authorization=self.approval(request),
                ).collection_started
            )
            p.assert_not_called()
            t.assert_not_called()
            m.assert_not_called()

    def test_specific_policy_or_dataset_approval_blocks_execution(self):
        request = self.prepare()
        with (
            patch(MODULE + ".evaluate_tabular_gate") as t,
            patch(MODULE + ".model.collect_approved_model_evidence") as m,
        ):
            for flag in (
                "scope_approved",
                "policy_approved",
                "datasets_approved",
                "discovery_confirmed",
            ):
                report = self.verify(request, **{flag: False})
                self.assertFalse(report.accepted)
            t.assert_not_called()
            m.assert_not_called()

    def test_schema_reference_and_tabular_approval_are_required(self):
        request = self.prepare()
        with patch(MODULE + ".evaluate_tabular_gate") as t:
            for flag in ("schema_approved", "reference_approved", "tabular_approved"):
                report = self.verify(request, **{flag: 1})
                self.assertFalse(report.accepted)
                self.assertIsNone(report.aggregate_gate_outcome)
                self.assertIn("data.schema", report.mandatory_report.missing_check_ids)
            t.assert_not_called()

    def test_model_approvals_cannot_be_inferred(self):
        request = self.prepare()
        for flag in ("row_binding_approved", "split_approved", "performance_approved"):
            report = self.verify(request, **{flag: False})
            self.assertFalse(report.accepted)

    def test_changed_discovery_blocks_gate_and_model_execution(self):
        request = self.prepare()
        self.write_source(extra="import torch\n")
        with (
            patch(MODULE + ".evaluate_tabular_gate") as t,
            patch(MODULE + ".model.collect_approved_model_evidence") as m,
        ):
            report = self.verify(request)
            self.assertFalse(report.accepted)
            self.assertEqual(self.outcomes(report)["project.discovery"], O.INCONCLUSIVE)
            t.assert_not_called()
            m.assert_not_called()

    def test_unsupported_framework_and_mismatched_confirmation(self):
        request = self.prepare(confirmed_frameworks=("pandas",))
        with patch(MODULE + ".evaluate_tabular_gate") as t:
            self.assertFalse(self.verify(request).accepted)
            self.write_source(extra="import torch\n")
            report = self.verify(self.prepare())
            self.assertFalse(report.collection_started)
            self.assertIn("unsupported_framework:pytorch", report.coverage_blockers)
            t.assert_not_called()

    def test_cross_evidence_row_and_model_mismatch_blocks_all_collection(self):
        changed_version = replace(
            self.performance, candidate=replace(self.candidate, model_id="v2")
        )
        for request in (
            self.prepare(candidate=self.data(120).set_axis(tuple(range(1, 121)))),
            self.prepare(split=replace(self.split, evaluation_ids=self.rows[::-1])),
            self.prepare(performance=changed_version),
            self.prepare(candidate_identity=None),
        ):
            with patch(MODULE + ".project.collect_approved_project_evidence") as p:
                report = self.verify(request)
                self.assertEqual(report.reason_code, "cross_evidence_scope_mismatch")
                self.assertFalse(report.collection_started)
                p.assert_not_called()

    def test_duplicate_candidate_index_cannot_bind_model_evidence(self):
        candidate = self.data(120)
        candidate.index = [0] * 120
        report = self.verify(self.prepare(candidate=candidate))
        self.assertEqual(report.reason_code, "cross_evidence_scope_mismatch")
        self.assertFalse(report.accepted)

    def test_caller_snapshot_isolation_and_private_mutation_block(self):
        candidate = self.data(120)
        request = self.prepare(candidate=candidate)
        candidate.iloc[0, 0] = -7
        self.assertTrue(self.verify(request).accepted)
        request._project._candidate.iloc[0, 0] = -8
        with patch(MODULE + ".project.collect_approved_project_evidence") as p:
            report = self.verify(request)
            self.assertEqual(report.reason_code, "prepared_request_changed")
            self.assertFalse(report.collection_started)
            p.assert_not_called()

    def test_real_overlap_and_performance_regression_preserve_fail(self):
        overlap = replace(self.split, training_ids=(0, 1001))
        report = self.verify(self.prepare(split=overlap))
        self.assertEqual(self.outcomes(report)["model.split_overlap"], O.FAIL)
        self.assertEqual(report.outcome, O.FAIL)
        self.assertFalse(report.accepted)
        degraded = replace(
            self.performance,
            candidate=replace(
                self.candidate,
                predictions=(0,) * len(self.rows),
            ),
        )
        report = self.verify(self.prepare(performance=degraded))
        self.assertEqual(self.outcomes(report)["model.performance_regression"], O.FAIL)
        self.assertFalse(report.accepted)

    def test_real_aggregate_failure_blocks_even_when_all_nine_checks_pass(self):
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
        report = self.verify(self.prepare(policy=policy))
        self.assertEqual(report.aggregate_gate_outcome, O.FAIL)
        self.assertTrue(report.mandatory_report.accepted)
        self.assertEqual(report.outcome, O.FAIL)
        self.assertFalse(report.accepted)
        serialized = report.to_dict()
        self.assertFalse(serialized["accepted"])
        self.assertNotIn("accepted", serialized["mandatory_checks"])

    def test_missing_dataset_reference_requirement_is_unresolved(self):
        self.write_source(hint=False)
        report = self.verify()
        self.assertTrue(report.mandatory_report.accepted)
        self.assertIn("provide_missing_dataset_reference", report.unresolved_requirements)
        self.assertEqual(report.outcome, O.INCONCLUSIVE)
        self.assertFalse(report.accepted)

    def test_missing_model_evidence_is_not_acceptance(self):
        report = self.verify(self.prepare(split=None, performance=None))
        self.assertEqual(self.outcomes(report)["model.split_overlap"], O.INCONCLUSIVE)
        self.assertEqual(self.outcomes(report)["model.performance_regression"], O.INCONCLUSIVE)
        self.assertFalse(report.accepted)

    def test_same_approved_binary_predictions_go_to_single_real_gate(self):
        with patch(MODULE + ".evaluate_tabular_gate", wraps=unified.evaluate_tabular_gate) as t:
            self.assertTrue(self.verify().accepted)
            t.assert_called_once()
            self.assertEqual(t.call_args.kwargs["y_true"], self.labels)
            self.assertEqual(t.call_args.kwargs["y_pred"], self.labels)
            self.assertEqual(t.call_args.kwargs["confidences"], self.confidences)
        with self.assertRaises(ValueError):
            self.prepare(tabular_labels=self.labels, tabular_predictions=self.labels)

    def test_regression_predictions_not_sent_as_binary_signals(self):
        ev = replace(self.evaluation, task="regression", labels=tuple(float(x) for x in self.rows))
        base = replace(self.baseline, predictions=ev.labels)
        pred = replace(self.candidate, predictions=ev.labels)
        perf = PerformanceEvidence(ev, base, pred, (MetricThreshold("mae", 0),))
        with patch(MODULE + ".evaluate_tabular_gate", wraps=unified.evaluate_tabular_gate) as t:
            report = self.verify(self.prepare(performance=perf, confidences=None))
            t.assert_called_once()
            self.assertIsNone(t.call_args.kwargs["y_true"])
            self.assertIsNone(t.call_args.kwargs["y_pred"])
            self.assertEqual(self.outcomes(report)["model.performance_regression"], O.PASS)
            if report.aggregate_gate_outcome is not O.PASS:
                self.assertFalse(report.accepted)

    def test_gate_and_component_errors_cannot_accept(self):
        with patch(MODULE + ".evaluate_tabular_gate", side_effect=RuntimeError("private-error")):
            report = self.verify()
            self.assertEqual(report.outcome, O.ERROR)
            self.assertEqual(self.outcomes(report)["model.performance_regression"], O.PASS)
            self.assertNotIn("private-error", json.dumps(report.to_dict()))
        with patch(MODULE + ".model.collect_approved_model_evidence", return_value=object()):
            report = self.verify()
            self.assertEqual(report.outcome, O.ERROR)
            self.assertFalse(report.accepted)

    def test_discovery_changed_during_gate_prevents_acceptance(self):
        actual = unified.evaluate_tabular_gate

        def changed(*args, **kwargs):
            result = actual(*args, **kwargs)
            self.write_source(extra="import torch\n")
            return result

        with patch(MODULE + ".evaluate_tabular_gate", side_effect=changed):
            result = self.verify()
        self.assertEqual(result.reason_code, "discovery_changed_during_collection")
        self.assertEqual(self.outcomes(result)["project.discovery"], O.INCONCLUSIVE)
        self.assertFalse(result.accepted)

    def test_warn_is_not_acceptance(self):
        report = self.verify()
        warning = replace(report, aggregate_gate_outcome=O.WARN)
        self.assertEqual(warning.outcome, O.WARN)
        self.assertFalse(warning.accepted)

    def test_metadata_only_and_deterministic(self):
        request = self.prepare()
        first = self.verify(request).to_dict()
        second = self.verify(request).to_dict()
        self.assertEqual(first, second)
        serialized = json.dumps(first, allow_nan=False, sort_keys=True)
        for secret in (
            "private-row-key",
            "private-protocol",
            "private-file.csv",
            "private-pipeline.py",
            "private-reference",
            "private-candidate",
            str(self.root),
        ):
            self.assertNotIn(secret, serialized)


if __name__ == "__main__":
    unittest.main()
