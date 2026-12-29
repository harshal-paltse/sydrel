"""Tests for non-executing ML verification plan generation."""

import json
import unittest

from sydrel.verification.discovery import (
    DiscoveryIssue,
    DiscoveryReport,
    SourceDiscovery,
)
from sydrel.verification.planning import propose_verification
from sydrel.verification.types import (
    VerificationOutcome,
    VerificationReport,
)


class VerificationPlanningTests(unittest.TestCase):
    def discovery(
        self,
        frameworks=(),
        datasets=(),
        issues=(),
        skipped_links=0,
    ):
        source = SourceDiscovery(
            path="train.py",
            frameworks=tuple(frameworks),
            dataset_references=tuple(datasets),
            entrypoint_candidate=True,
        )

        return DiscoveryReport(
            sources=(source,),
            issues=tuple(issues),
            skipped_links=skipped_links,
        )

    def test_pandas_data_checks_are_proposed(self):
        report = propose_verification(
            self.discovery(("pandas",), ("data/train.csv",))
        )

        self.assertIn("data.schema", report.plan.check_ids)
        self.assertIn("data.quality", report.plan.check_ids)
        self.assertIn("data.drift", report.plan.check_ids)
        self.assertNotIn(
            "model.performance_regression",
            report.plan.check_ids,
        )

    def test_sklearn_model_checks_are_proposed(self):
        report = propose_verification(
            self.discovery(("scikit-learn",))
        )

        self.assertIn(
            "model.split_overlap",
            report.plan.check_ids,
        )
        self.assertIn(
            "model.performance_regression",
            report.plan.check_ids,
        )
        self.assertIn("data.quality", report.plan.check_ids)

    def test_combined_frameworks_do_not_duplicate_checks(self):
        report = propose_verification(
            self.discovery(("pandas", "scikit-learn"))
        )

        self.assertEqual(
            len(report.plan.check_ids),
            len(set(report.plan.check_ids)),
        )
        self.assertEqual(len(report.plan.check_ids), 9)

    def test_dynamic_dataset_remains_pending(self):
        report = propose_verification(
            self.discovery(("pandas",))
        )

        self.assertIn(
            "provide_missing_dataset_reference",
            report.pending_requirements,
        )

    def test_dataset_candidates_are_not_auto_approved(self):
        report = propose_verification(
            self.discovery(("pandas",), ("data/train.csv",))
        )

        self.assertEqual(
            report.dataset_candidates,
            ("data/train.csv",),
        )
        self.assertIn(
            "select_candidate_dataset_and_roles",
            report.pending_requirements,
        )

    def test_incomplete_discovery_blocks_coverage(self):
        report = propose_verification(
            self.discovery(
                ("pandas",),
                issues=(
                    DiscoveryIssue("broken.py", "source_parse_error"),
                ),
            )
        )

        self.assertIn(
            "discovery_incomplete",
            report.coverage_blockers,
        )

    def test_unsupported_framework_is_not_silently_ignored(self):
        report = propose_verification(
            self.discovery(("pandas", "pytorch"))
        )

        self.assertIn(
            "unsupported_framework:pytorch",
            report.coverage_blockers,
        )

    def test_numpy_alone_is_not_supported_ml_coverage(self):
        report = propose_verification(
            self.discovery(("numpy",))
        )

        self.assertIn(
            "no_supported_planning_framework_detected",
            report.coverage_blockers,
        )

    def test_excluded_links_require_review(self):
        report = propose_verification(
            self.discovery(("pandas",), skipped_links=1)
        )

        self.assertIn(
            "excluded_link_coverage_requires_review",
            report.coverage_blockers,
        )

    def test_policy_approval_is_mandatory(self):
        report = propose_verification(
            self.discovery(("scikit-learn",))
        )

        self.assertIn("policy.approval", report.plan.check_ids)
        self.assertIn(
            "approve_reliability_policy",
            report.pending_requirements,
        )

    def test_proposal_does_not_authorize_execution(self):
        report = propose_verification(
            self.discovery(("pandas",))
        )

        evidence = report.to_dict()

        self.assertEqual(evidence["stage"], "proposal")
        self.assertFalse(evidence["execution_authorized"])
        self.assertNotIn("accepted", evidence)

    def test_plan_without_results_is_inconclusive(self):
        proposal = propose_verification(
            self.discovery(("pandas",))
        )

        result = VerificationReport(proposal.plan, ())

        self.assertFalse(result.accepted)
        self.assertEqual(
            result.outcome,
            VerificationOutcome.INCONCLUSIVE,
        )

    def test_invalid_discovery_type_is_rejected(self):
        with self.assertRaises(TypeError):
            propose_verification({})

    def test_plan_serialization_is_deterministic(self):
        discovery = self.discovery(
            ("pandas", "scikit-learn"),
            ("data/train.csv",),
        )

        first = propose_verification(discovery).to_dict()
        second = propose_verification(discovery).to_dict()

        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)


if __name__ == "__main__":
    unittest.main()
