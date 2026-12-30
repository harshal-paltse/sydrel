"""Project evidence regressions with real static discovery and local inputs."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from sydrel import Monitor, ReliabilityPolicy
from sydrel.verification.discovery import discover_project
from sydrel.verification.planning import propose_verification
from sydrel.verification.project_evidence import (
    DatasetSelection,
    ProjectEvidenceAuthorization,
    collect_approved_project_evidence,
    prepare_project_evidence,
)
from sydrel.verification.types import VerificationOutcome as O

SCAN = "sydrel.verification.project_evidence.discover_project"


class ProjectEvidenceTests(unittest.TestCase):
    @staticmethod
    def data(rows):
        return pd.DataFrame(
            {
                "income": [50000 + (i % 10) * 1000 for i in range(rows)],
                "age": [25 + i % 20 for i in range(rows)],
            }
        )

    @classmethod
    def setUpClass(cls):
        cls.reference = Monitor(
            cls.data(200),
            model_name="project-evidence",
            model_version="v1",
        ).reference

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.write_source()
        self.policy = ReliabilityPolicy(model_name="project-evidence")
        self.selection = DatasetSelection(
            "private-ref",
            "private-candidate",
            "reference_profile",
            "candidate_dataset",
            "in_memory",
        )

    def write_source(self, extra=""):
        (self.root / "pipeline.py").write_text(
            "import pandas as pd\n"
            + extra
            + "pd.read_csv('private-dataset.csv')\n"
            + "raise RuntimeError('must never execute')\n",
            encoding="utf-8",
        )

    def prepare(self, **overrides):
        discovery = overrides.pop("discovery", None)
        if discovery is None:
            discovery = discover_project(self.root)
        planning = overrides.pop("planning", None)
        if planning is None:
            planning = propose_verification(discovery)
        inputs = dict(
            confirmed_frameworks=discovery.frameworks,
            policy=self.policy,
            reference=self.reference,
            candidate=self.data(120),
            selection=self.selection,
        )
        inputs.update(overrides)
        return prepare_project_evidence(self.root, discovery, planning, **inputs)

    @staticmethod
    def approval(request, **overrides):
        flags = dict(
            approved=True,
            discovery_confirmed=True,
            scope_approved=True,
            policy_approved=True,
            datasets_approved=True,
        )
        flags.update(overrides)
        return ProjectEvidenceAuthorization(request, **flags)

    def collect(self, request, **flags):
        return collect_approved_project_evidence(
            request,
            authorization=self.approval(request, **flags),
        )

    @staticmethod
    def outcomes(report):
        return {result.check_id: result.outcome for result in report.checks}

    def test_real_static_discovery_and_four_independent_checks(self):
        request = self.prepare()
        report = self.collect(request)
        self.assertTrue(report.collection_started)
        self.assertEqual(report.project_checks_outcome, O.PASS)
        self.assertEqual(len(report.checks), 4)
        self.assertEqual(
            report.verification_report.missing_check_ids,
            ("data.schema", "data.quality", "data.drift"),
        )
        self.assertEqual(report.verification_report.outcome, O.INCONCLUSIVE)
        self.assertFalse(report.verification_report.accepted)
        self.assertEqual(report.pending_requirements, request._planning.pending_requirements)
        self.assertFalse(report.to_dict()["project_acceptance_assessed"])
        self.assertFalse((self.root / "private-dataset.csv").exists())

    def test_prepare_and_missing_or_denied_auth_do_not_rescan(self):
        discovery = discover_project(self.root)
        planning = propose_verification(discovery)
        with patch(SCAN) as scan:
            request = self.prepare(discovery=discovery, planning=planning)
            self.assertFalse(collect_approved_project_evidence(request).collection_started)
            for denied in (False, None, 1, "yes"):
                report = self.collect(request, approved=denied)
                self.assertFalse(report.collection_started)
                self.assertFalse(report.verification_report.accepted)
            scan.assert_not_called()

    def test_approval_cannot_be_reused_for_another_request(self):
        first, second = self.prepare(), self.prepare()
        with patch(SCAN) as scan:
            report = collect_approved_project_evidence(
                second,
                authorization=self.approval(first),
            )
            self.assertFalse(report.collection_started)
            scan.assert_not_called()

    def test_general_approval_is_not_specific_approval(self):
        request = self.prepare()
        report = collect_approved_project_evidence(
            request,
            authorization=ProjectEvidenceAuthorization(request, True),
        )
        self.assertTrue(report.collection_started)
        self.assertEqual(set(self.outcomes(report).values()), {O.INCONCLUSIVE})

    def test_specific_approvals_are_independent_and_strict(self):
        request = self.prepare()
        for flag, check_id in (
            ("discovery_confirmed", "project.discovery"),
            ("scope_approved", "project.coverage"),
            ("policy_approved", "policy.approval"),
            ("datasets_approved", "data.selection"),
        ):
            for value in (False, 1, "true", None):
                with self.subTest(flag=flag, value=value):
                    report = self.collect(request, **{flag: value})
                    self.assertEqual(self.outcomes(report)[check_id], O.INCONCLUSIVE)
                    self.assertFalse(report.verification_report.accepted)
        self.assertEqual(
            self.outcomes(self.collect(request, policy_approved=False))["data.selection"], O.PASS
        )

    def test_discovery_change_prevents_stale_approval(self):
        request = self.prepare()
        self.write_source("import torch\n")
        report = self.collect(request)
        self.assertEqual(report.reason_code, "discovery_changed")
        self.assertEqual(self.outcomes(report), {"project.discovery": O.INCONCLUSIVE})
        self.assertFalse(report.verification_report.accepted)

    def test_scan_error_is_sanitized(self):
        request = self.prepare()
        with patch(SCAN, side_effect=OSError("private-error")):
            report = self.collect(request)
        self.assertEqual(report.verification_report.outcome, O.ERROR)
        self.assertNotIn("private-error", json.dumps(report.to_dict()))

    def test_incomplete_discovery_blocks_discovery_and_coverage(self):
        (self.root / "invalid.py").write_text("def broken(\n", encoding="utf-8")
        request = self.prepare()
        report = self.collect(request)
        outcomes = self.outcomes(report)
        self.assertEqual(outcomes["project.discovery"], O.INCONCLUSIVE)
        self.assertEqual(outcomes["project.coverage"], O.INCONCLUSIVE)
        self.assertIn("discovery_incomplete", report.coverage_blockers)

    def test_skipped_links_cannot_be_approved_away(self):
        report = replace(discover_project(self.root), skipped_links=1)
        request = self.prepare(discovery=report)
        with patch(SCAN, return_value=report):
            result = self.collect(request)
        self.assertEqual(self.outcomes(result)["project.discovery"], O.INCONCLUSIVE)
        self.assertEqual(self.outcomes(result)["project.coverage"], O.INCONCLUSIVE)
        self.assertIn("excluded_link_coverage_requires_review", result.coverage_blockers)

    def test_unsupported_framework_and_unimplemented_model_checks(self):
        for import_line, expected in (
            ("import torch\n", "unsupported_framework:pytorch"),
            ("import sklearn\n", "model.split_overlap"),
        ):
            with self.subTest(import_line=import_line):
                self.write_source(import_line)
                result = self.collect(self.prepare())
                self.assertEqual(self.outcomes(result)["project.coverage"], O.INCONCLUSIVE)
                self.assertIn(expected, result.coverage_blockers + result.unavailable_check_ids)
                self.assertFalse(result.verification_report.accepted)
        self.assertIn("model.performance_regression", result.unavailable_check_ids)

    def test_utility_framework_and_mismatched_confirmation(self):
        self.write_source("import numpy as np\n")
        self.assertEqual(self.collect(self.prepare()).project_checks_outcome, O.PASS)
        report = self.collect(self.prepare(confirmed_frameworks=("pandas",)))
        self.assertEqual(self.outcomes(report)["project.coverage"], O.INCONCLUSIVE)

    def test_empty_project_cannot_establish_coverage(self):
        (self.root / "pipeline.py").unlink()
        result = self.collect(self.prepare())
        self.assertEqual(self.outcomes(result)["project.discovery"], O.INCONCLUSIVE)
        self.assertEqual(self.outcomes(result)["project.coverage"], O.INCONCLUSIVE)
        self.assertNotIn("data.selection", self.outcomes(result))
        self.assertFalse(result.verification_report.accepted)

    def test_modified_planning_contract_is_rejected(self):
        discovery = discover_project(self.root)
        plan = propose_verification(discovery)
        with self.assertRaises(ValueError):
            self.prepare(discovery=discovery, planning=replace(plan, checks=plan.checks[:-1]))

    def test_dataset_roles_and_explicit_inputs_are_validated(self):
        for selection in (
            ("same", "same", "reference_profile", "candidate_dataset", "in_memory"),
            ("r", "c", "candidate_dataset", "reference_profile", "in_memory"),
            ("r", "c", "reference_profile", "candidate_dataset", "file"),
            ("../r", "c", "reference_profile", "candidate_dataset", "in_memory"),
        ):
            with self.assertRaises(ValueError):
                DatasetSelection(*selection)
        for params in (
            dict(policy=None),
            dict(reference=None),
            dict(selection=None),
            dict(candidate="private-dataset.csv"),
        ):
            with self.assertRaises(TypeError):
                self.prepare(**params)
        for params in (
            dict(candidate=self.data(0)),
            dict(candidate=self.data(120).assign(nested=[[1]] * 120)),
            dict(policy=ReliabilityPolicy(model_name="wrong")),
        ):
            with self.assertRaises(ValueError):
                self.prepare(**params)

    def test_snapshot_isolation_and_prepared_mutation_detection(self):
        candidate = self.data(120)
        original = candidate.copy(deep=True)
        request = self.prepare(candidate=candidate)
        self.assertIsNot(request._policy, self.policy)
        self.assertIsNot(request._reference, self.reference)
        candidate.iloc[0, 0] = -1
        pd.testing.assert_frame_equal(request._candidate, original)
        self.assertEqual(self.collect(request).project_checks_outcome, O.PASS)
        request._candidate.iloc[0, 0] = -2
        with patch(SCAN) as scan:
            report = self.collect(request)
            self.assertEqual(report.reason_code, "prepared_request_changed")
            self.assertFalse(report.collection_started)
            scan.assert_not_called()

    def test_policy_or_role_substitution_invalidates_prepared_seal(self):
        request = self.prepare()
        for changed in (
            replace(request, _policy=self.policy.model_copy(update={"name": "other-policy"})),
            replace(request, _selection=replace(self.selection, candidate_id="other")),
        ):
            with patch(SCAN) as scan:
                self.assertEqual(self.collect(changed).reason_code, "prepared_request_changed")
                scan.assert_not_called()

    def test_metadata_only_and_deterministic(self):
        first = self.collect(self.prepare()).to_dict()
        second = self.collect(self.prepare()).to_dict()
        self.assertEqual(first, second)
        serialized = json.dumps(first, sort_keys=True)
        for value in (
            "private-ref",
            "private-candidate",
            "private-dataset.csv",
            "pipeline.py",
            "50000",
            str(self.root),
        ):
            self.assertNotIn(value, serialized)


if __name__ == "__main__":
    unittest.main()
