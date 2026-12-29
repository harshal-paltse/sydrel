"""Independent model evidence tests; no estimator or artifact execution."""

import json
import unittest
from dataclasses import replace
from decimal import Decimal, localcontext
from unittest.mock import patch

from sydrel.verification.discovery import DiscoveryReport, SourceDiscovery
from sydrel.verification.model_evidence import (
    LabeledEvaluation,
    MetricThreshold,
    ModelEvidenceAuthorization,
    PerformanceEvidence,
    PredictionEvidence,
    RowIdentityContract,
    SplitEvidence,
    collect_approved_model_evidence,
    prepare_model_evidence,
)
from sydrel.verification.planning import propose_verification
from sydrel.verification.types import VerificationOutcome as O

MODULE = "sydrel.verification.model_evidence"
SPLIT = "model.split_overlap"
PERFORMANCE = "model.performance_regression"


class ModelEvidenceTests(unittest.TestCase):
    @staticmethod
    def plan(frameworks=("pandas", "scikit-learn")):
        return propose_verification(
            DiscoveryReport(
                (SourceDiscovery("pipeline.py", frameworks, ("input.csv",), True),),
                (),
                0,
            )
        )

    def setUp(self):
        self.identity = RowIdentityContract("private-row-key", "string")
        self.rows = ("private-e1", "private-e2", "private-e3", "private-e4")
        self.split = SplitEvidence(
            self.identity,
            ("private-t1", "private-t2"),
            self.rows,
        )
        self.evaluation = LabeledEvaluation(
            self.identity,
            "private-protocol",
            "binary_classification",
            self.rows,
            (0, 1, 0, 1),
        )
        self.base = PredictionEvidence(
            "private-baseline",
            "private-protocol",
            self.rows,
            (0, 1, 0, 1),
        )
        self.candidate = PredictionEvidence(
            "private-candidate",
            "private-protocol",
            self.rows,
            (0, 1, 0, 1),
        )
        self.performance = PerformanceEvidence(
            self.evaluation,
            self.base,
            self.candidate,
            (MetricThreshold("accuracy", 0), MetricThreshold("f1", 0)),
        )

    def prepare(self, **overrides):
        inputs = dict(split=self.split, performance=self.performance)
        planning = overrides.pop("planning", self.plan())
        inputs.update(overrides)
        return prepare_model_evidence(planning, **inputs)

    @staticmethod
    def approval(request, **overrides):
        flags = dict(approved=True, split_approved=True, performance_approved=True)
        flags.update(overrides)
        return ModelEvidenceAuthorization(request, **flags)

    def collect(self, request=None, **flags):
        if request is None:
            request = self.prepare()
        return collect_approved_model_evidence(
            request,
            authorization=self.approval(request, **flags),
        )

    @staticmethod
    def outcomes(report):
        return {x.check_id: x.outcome for x in report.checks}

    def metrics(self, report):
        return {x.metric: x for x in report.metrics}

    def test_healthy_independent_model_checks_not_project_acceptance(self):
        request = self.prepare()
        report = self.collect(request)
        self.assertEqual(report.model_outcome, O.PASS)
        self.assertEqual(report.split_counts, (2, 4, 0))
        self.assertEqual(len(report.metrics), 2)
        self.assertEqual(report.verification_report.outcome, O.INCONCLUSIVE)
        self.assertEqual(len(report.verification_report.missing_check_ids), 7)
        self.assertFalse(report.verification_report.accepted)
        self.assertEqual(report.pending_requirements, self.plan().pending_requirements)
        self.assertFalse(report.to_dict()["project_acceptance_assessed"])

    def test_prepare_and_invalid_authorization_never_calculate(self):
        with (
            patch(MODULE + "._check_split") as split,
            patch(MODULE + "._check_performance") as performance,
        ):
            request = self.prepare()
            self.assertFalse(collect_approved_model_evidence(request).collection_started)
            for denied in (False, None, 1, "true"):
                self.assertFalse(self.collect(request, approved=denied).collection_started)
            second = self.prepare()
            self.assertFalse(
                collect_approved_model_evidence(
                    second,
                    authorization=self.approval(request),
                ).collection_started
            )
            split.assert_not_called()
            performance.assert_not_called()

    def test_specific_authorization_is_independent_and_strict(self):
        request = self.prepare()
        for denied in (False, None, 1, "true"):
            with patch(MODULE + "._check_split") as runner:
                result = self.collect(request, split_approved=denied)
                self.assertEqual(self.outcomes(result)[SPLIT], O.INCONCLUSIVE)
                self.assertEqual(self.outcomes(result)[PERFORMANCE], O.PASS)
                self.assertIsNone(result.split_counts)
                runner.assert_not_called()
            with patch(MODULE + "._check_performance") as runner:
                result = self.collect(request, performance_approved=denied)
                self.assertEqual(self.outcomes(result)[PERFORMANCE], O.INCONCLUSIVE)
                self.assertEqual(self.outcomes(result)[SPLIT], O.PASS)
                self.assertEqual(result.metrics, ())
                runner.assert_not_called()

    def test_missing_evidence_preserves_other_result(self):
        for absent, other in ((SPLIT, PERFORMANCE), (PERFORMANCE, SPLIT)):
            request = self.prepare(
                **({"split": None} if absent == SPLIT else {"performance": None})
            )
            result = self.collect(request)
            self.assertEqual(self.outcomes(result)[absent], O.INCONCLUSIVE)
            self.assertEqual(self.outcomes(result)[other], O.PASS)

    def test_exact_overlap_detected_independently(self):
        split = replace(self.split, training_ids=("private-t1", self.rows[1]))
        result = self.collect(self.prepare(split=split))
        self.assertEqual(result.split_counts, (2, 4, 1))
        self.assertEqual(self.outcomes(result), {SPLIT: O.FAIL, PERFORMANCE: O.PASS})
        self.assertEqual(result.model_outcome, O.FAIL)

    def test_duplicate_nonoverlapping_identity_is_inconclusive(self):
        result = self.collect(
            self.prepare(
                split=replace(self.split, training_ids=("duplicate", "duplicate")),
            )
        )
        self.assertEqual(self.outcomes(result)[SPLIT], O.INCONCLUSIVE)

    def test_duplicate_with_confirmed_overlap_still_fails(self):
        result = self.collect(
            self.prepare(
                split=replace(self.split, training_ids=(self.rows[0], self.rows[0])),
            )
        )
        self.assertEqual(self.outcomes(result)[SPLIT], O.FAIL)
        self.assertEqual(result.split_counts, (2, 4, 1))

    def test_empty_missing_and_mixed_identities_cannot_pass(self):
        for values in ((), ("",), (" ",), (None,), (1,), (True,), (" padded",)):
            with self.subTest(values=values):
                result = self.collect(
                    self.prepare(
                        split=replace(self.split, training_ids=values),
                    )
                )
                self.assertEqual(self.outcomes(result)[SPLIT], O.INCONCLUSIVE)
                self.assertIsNone(result.split_counts)

    def test_integer_identity_uses_exact_type(self):
        contract = RowIdentityContract("id", "integer")
        split = SplitEvidence(contract, (1, 2), (3, 4))
        report = self.collect(self.prepare(split=split, performance=None))
        self.assertEqual(self.outcomes(report)[SPLIT], O.PASS)
        report = self.collect(
            self.prepare(
                split=replace(split, evaluation_ids=(2, 4)),
                performance=None,
            )
        )
        self.assertEqual(self.outcomes(report)[SPLIT], O.FAIL)
        report = self.collect(
            self.prepare(
                split=replace(split, training_ids=(True, 2)),
                performance=None,
            )
        )
        self.assertEqual(self.outcomes(report)[SPLIT], O.INCONCLUSIVE)

    def test_protocol_and_ordered_evaluation_rows_must_match(self):
        for candidate in (
            replace(self.candidate, protocol_id="different"),
            replace(self.candidate, model_id=self.base.model_id),
            replace(self.candidate, row_ids=self.rows[::-1]),
            replace(self.candidate, row_ids=self.rows[:-1]),
            replace(self.candidate, row_ids=("other",) + self.rows[1:]),
            replace(self.candidate, row_ids=(None,) + self.rows[1:]),
        ):
            report = self.collect(
                self.prepare(
                    performance=replace(self.performance, candidate=candidate),
                )
            )
            self.assertEqual(self.outcomes(report)[PERFORMANCE], O.INCONCLUSIVE)
            self.assertEqual(report.metrics, ())

    def test_split_and_evaluation_must_agree_when_both_approved(self):
        split = replace(self.split, evaluation_ids=self.rows[::-1])
        report = self.collect(self.prepare(split=split))
        self.assertEqual(self.outcomes(report)[SPLIT], O.PASS)
        self.assertEqual(self.outcomes(report)[PERFORMANCE], O.INCONCLUSIVE)
        self.assertEqual(report.checks[1].summary, "split_evaluation_mismatch")

    def test_binary_accuracy_f1_degradation_and_boundary(self):
        degraded = replace(self.candidate, predictions=(0, 0, 0, 1))
        perf = replace(self.performance, candidate=degraded)
        report = self.collect(self.prepare(performance=perf))
        self.assertEqual(self.outcomes(report)[PERFORMANCE], O.FAIL)
        metrics = self.metrics(report)
        self.assertEqual(Decimal(metrics["accuracy"].candidate), Decimal("0.75"))
        self.assertEqual(metrics["accuracy"].direction, "higher")
        self.assertEqual(metrics["f1"].outcome, O.FAIL)
        at_limit = replace(perf, thresholds=(MetricThreshold("accuracy", 0.25, 0.75),))
        self.assertEqual(self.collect(self.prepare(performance=at_limit)).model_outcome, O.PASS)

    def test_absolute_bound_can_reject_an_improvement(self):
        perf = replace(
            self.performance,
            baseline=replace(self.base, predictions=(0, 0, 0, 0)),
            candidate=replace(self.candidate, predictions=(0, 0, 0, 1)),
            thresholds=(MetricThreshold("accuracy", 0, 0.9),),
        )
        report = self.collect(self.prepare(performance=perf))
        self.assertEqual(self.outcomes(report)[PERFORMANCE], O.FAIL)
        self.assertEqual(Decimal(report.metrics[0].degradation), 0)

    def regression(self, candidate_values=(2, 3, 4, 5), thresholds=None):
        return PerformanceEvidence(
            replace(self.evaluation, task="regression", labels=(0, 1, 2, 3)),
            replace(self.base, predictions=(1, 2, 3, 4)),
            replace(self.candidate, predictions=candidate_values),
            thresholds
            if thresholds is not None
            else (
                MetricThreshold("mae", 0.5),
                MetricThreshold("rmse", 0.5),
            ),
        )

    def test_regression_mae_rmse_lower_is_better(self):
        report = self.collect(self.prepare(performance=self.regression()))
        self.assertEqual(self.outcomes(report)[PERFORMANCE], O.FAIL)
        for metric in report.metrics:
            self.assertEqual(metric.direction, "lower")
            self.assertEqual(Decimal(metric.baseline), 1)
            self.assertEqual(Decimal(metric.candidate), 2)
            self.assertEqual(Decimal(metric.degradation), 1)
        improved = self.regression((0, 1, 2, 3))
        self.assertEqual(self.collect(self.prepare(performance=improved)).model_outcome, O.PASS)
        at_limit = self.regression(thresholds=(MetricThreshold("rmse", 1, 2),))
        self.assertEqual(self.collect(self.prepare(performance=at_limit)).model_outcome, O.PASS)

    def test_invalid_labels_predictions_or_thresholds(self):
        for bad in (
            replace(self.performance, evaluation=replace(self.evaluation, labels=(0, 0, 0, 0))),
            replace(self.performance, candidate=replace(self.candidate, predictions=(0, 1))),
            replace(self.performance, candidate=replace(self.candidate, predictions=(0, 1, 2, 1))),
            self.regression((0, 1, float("nan"), 3)),
            self.regression((0, 1, float("inf"), 3)),
            replace(self.performance, thresholds=()),
            replace(self.performance, thresholds=(MetricThreshold("unknown", 0),)),
            replace(self.performance, thresholds=(MetricThreshold("mae", 0),)),
            replace(self.performance, thresholds=(MetricThreshold("accuracy", -1),)),
            replace(self.performance, thresholds=(MetricThreshold("accuracy", float("nan")),)),
            replace(self.performance, thresholds=(MetricThreshold("accuracy", True),)),
            replace(self.performance, thresholds=(MetricThreshold("f1", 2),)),
            replace(self.performance, thresholds=(MetricThreshold("f1", 0, -1),)),
            replace(self.performance, thresholds=(MetricThreshold("accuracy", 0),) * 2),
        ):
            with self.subTest(evidence=type(bad).__name__):
                result = self.collect(self.prepare(performance=bad))
                self.assertEqual(self.outcomes(result)[PERFORMANCE], O.INCONCLUSIVE)
                self.assertEqual(result.metrics, ())

    def test_unsupported_or_incomplete_planning(self):
        with self.assertRaises(ValueError):
            self.prepare(planning=self.plan(("pandas",)))
        request = self.prepare(planning=self.plan(("pandas", "scikit-learn", "pytorch")))
        with patch(MODULE + "._check_split") as split:
            result = self.collect(request)
            self.assertFalse(result.collection_started)
            self.assertIn("unsupported_framework:pytorch", result.coverage_blockers)
            split.assert_not_called()

    def test_snapshot_isolation_and_prepared_mutation_detection(self):
        split = replace(self.split)
        request = self.prepare(split=split)
        object.__setattr__(split, "training_ids", self.rows)
        self.assertEqual(self.collect(request).model_outcome, O.PASS)
        object.__setattr__(request._split, "training_ids", self.rows)
        with patch(MODULE + "._check_split") as runner:
            report = self.collect(request)
            self.assertEqual(report.reason_code, "prepared_request_changed")
            self.assertFalse(report.collection_started)
            runner.assert_not_called()

    def test_threshold_substitution_and_mutable_values_are_blocked(self):
        request = self.prepare()
        changed = replace(
            request,
            _performance=replace(
                self.performance,
                thresholds=(MetricThreshold("accuracy", 1),),
            ),
        )
        self.assertEqual(self.collect(changed).reason_code, "prepared_request_changed")
        with self.assertRaises(TypeError):
            self.prepare(split=replace(self.split, training_ids=["mutable"]))
        with self.assertRaises(TypeError):
            self.prepare(
                performance=replace(
                    self.performance,
                    candidate=replace(self.candidate, predictions=([0],)),
                )
            )

    def test_independent_errors_are_sanitized(self):
        request = self.prepare()
        with patch(MODULE + "._check_split", side_effect=RuntimeError("secret-row")):
            result = self.collect(request)
            self.assertEqual(self.outcomes(result)[SPLIT], O.ERROR)
            self.assertEqual(self.outcomes(result)[PERFORMANCE], O.PASS)
            self.assertNotIn("secret-row", json.dumps(result.to_dict()))
        with patch(MODULE + "._score", side_effect=RuntimeError("secret-prediction")):
            result = self.collect(request)
            self.assertEqual(self.outcomes(result)[SPLIT], O.PASS)
            self.assertEqual(self.outcomes(result)[PERFORMANCE], O.ERROR)
            self.assertNotIn("secret-prediction", json.dumps(result.to_dict()))

    def test_serialization_is_metadata_only_and_context_independent(self):
        request = self.prepare(performance=self.regression((0, 1, 3, 3)))
        first = self.collect(request).to_dict()
        with localcontext() as ctx:
            ctx.prec = 2
            second = self.collect(request).to_dict()
        self.assertEqual(first, second)
        serialized = json.dumps(first, allow_nan=False, sort_keys=True)
        for secret in (
            "private-e1",
            "private-t1",
            "private-protocol",
            "private-baseline",
            "private-candidate",
            "private-row-key",
        ):
            self.assertNotIn(secret, serialized)


if __name__ == "__main__":
    unittest.main()
