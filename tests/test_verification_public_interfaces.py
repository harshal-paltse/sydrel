"""Backward-compatible public exports and non-executing CLI commands."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from typer.testing import CliRunner

from sydrel import verification as sdk
from sydrel.cli import verification as commands
from sydrel.cli.app import app as root_app
from sydrel.verification import discovery, model_evidence, planning, project_evidence, unified
from sydrel.verification import types as contracts


class PublicVerificationInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "workflow.py"
        self.runner = CliRunner()
        self.write_source()

    def write_source(self, imports="import pandas as pd\n", hint=True):
        self.source.write_text(
            imports
            + ("pd.read_csv('sample.csv')\n" if hint else "")
            + "from pathlib import Path\n"
            + "Path(__file__).with_name('should-not-exist.txt').write_text('unsafe')\n"
            + "raise RuntimeError('never execute')\n",
            encoding="utf-8",
        )

    def invoke(self, command, project_path=None):
        return self.runner.invoke(
            root_app,
            [
                "verify",
                command,
                "--project",
                str(self.root if project_path is None else project_path),
            ],
        )

    def payload(self, result, expected_code):
        self.assertEqual(result.exit_code, expected_code, result.output)
        payload = json.loads(result.output)
        self.assertIs(payload["execution_authorized"], False)
        self.assertIs(payload["project_acceptance_assessed"], False)
        return payload

    def test_existing_contract_exports_keep_identity(self):
        for name in (
            "CheckResult",
            "VerificationOutcome",
            "VerificationPlan",
            "VerificationReport",
        ):
            self.assertIs(getattr(sdk, name), getattr(contracts, name))
            self.assertIn(name, sdk.__all__)

    def test_public_sdk_exports_match_original_implementations(self):
        for module, names in (
            (
                discovery,
                ("DiscoveryIssue", "DiscoveryReport", "SourceDiscovery", "discover_project"),
            ),
            (
                planning,
                ("CheckProposal", "PlanningReport", "propose_verification"),
            ),
            (project_evidence, ("DatasetSelection",)),
            (
                model_evidence,
                (
                    "RowIdentityContract",
                    "SplitEvidence",
                    "LabeledEvaluation",
                    "PredictionEvidence",
                    "MetricThreshold",
                    "PerformanceEvidence",
                ),
            ),
            (
                unified,
                (
                    "PreparedUnifiedVerification",
                    "UnifiedVerificationAuthorization",
                    "UnifiedVerificationReport",
                    "prepare_unified_verification",
                    "verify_approved_project",
                ),
            ),
        ):
            for name in names:
                self.assertIn(name, sdk.__all__)
                self.assertIn(name, dir(sdk))
                self.assertIs(getattr(sdk, name), getattr(module, name))

        self.assertEqual(len(sdk.__all__), len(set(sdk.__all__)))

    def test_unknown_export_raises_attribute_error(self):
        with self.assertRaises(AttributeError):
            _ = sdk.unknown_verification_interface

    def test_public_discovery_and_planning_are_callable(self):
        report = sdk.discover_project(self.root)
        proposal = sdk.propose_verification(report)
        self.assertIsInstance(proposal, sdk.PlanningReport)
        self.assertFalse(proposal.to_dict()["execution_authorized"])
        self.assertIn("data.schema", proposal.plan.check_ids)

    def test_root_and_verify_help(self):
        root = self.runner.invoke(root_app, ["--help"])
        self.assertEqual(root.exit_code, 0, root.output)
        self.assertIn("verify", root.output)

        result = self.runner.invoke(root_app, ["verify", "--help"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("discover", result.output)
        self.assertIn("plan", result.output)

    def test_discover_supported_project_json(self):
        data = self.payload(self.invoke("discover"), 0)
        self.assertEqual(data["status"], "discovery_complete")
        self.assertEqual(data["discovery"]["frameworks"], ["pandas"])
        self.assertIn("sample.csv", data["discovery"]["dataset_references"])
        self.assertEqual(data["coverage_blockers"], [])
        self.assertNotIn("planning", data)

    def test_plan_sklearn_nine_mandatory_checks_but_not_acceptance(self):
        self.write_source(imports="import pandas as pd\nimport sklearn\n")

        data = self.payload(self.invoke("plan"), 0)
        self.assertEqual(data["status"], "proposal_ready")

        plan = data["planning"]

        self.assertEqual(plan["stage"], "proposal")
        self.assertFalse(plan["execution_authorized"])
        self.assertEqual(len(plan["mandatory_check_ids"]), 9)
        self.assertIn("model.performance_regression", plan["mandatory_check_ids"])
        self.assertIn("model.split_overlap", plan["mandatory_check_ids"])
        self.assertTrue(plan["pending_requirements"])

    def test_unsupported_framework_is_inconclusive_for_both_commands(self):
        self.write_source(imports="import pandas as pd\nimport torch\n")

        for name in ("discover", "plan"):
            data = self.payload(self.invoke(name), 1)
            self.assertEqual(data["status"], "inconclusive")
            self.assertIn(
                "unsupported_framework:pytorch",
                data["coverage_blockers"],
            )

    def test_incomplete_discovery_cannot_produce_exit_zero(self):
        (self.root / "broken.py").write_text("def bad(\n", encoding="utf-8")

        for name in ("discover", "plan"):
            data = self.payload(self.invoke(name), 1)
            self.assertFalse(data["discovery"]["complete"])
            self.assertIn("discovery_incomplete", data["coverage_blockers"])

    def test_empty_project_is_inconclusive(self):
        self.source.unlink()

        data = self.payload(self.invoke("plan"), 1)

        self.assertEqual(data["discovery"]["python_files_scanned"], 0)
        self.assertIn(
            "no_supported_planning_framework_detected",
            data["coverage_blockers"],
        )

    def test_skipped_link_evidence_is_inconclusive(self):
        observed = replace(
            sdk.discover_project(self.root),
            skipped_links=1,
        )

        with patch.object(commands, "discover_project", return_value=observed):
            data = self.payload(self.invoke("discover"), 1)
            self.assertEqual(data["discovery"]["skipped_links"], 1)
            self.assertIn(
                "excluded_link_coverage_requires_review",
                data["coverage_blockers"],
            )

    def test_explicit_project_option_required(self):
        for name in ("discover", "plan"):
            result = self.runner.invoke(root_app, ["verify", name])
            self.assertEqual(result.exit_code, 2)

    def test_invalid_directory_and_operational_errors_are_sanitized(self):
        data = self.payload(
            self.invoke("plan", self.root / "missing-private"),
            2,
        )

        self.assertEqual(data["status"], "error")
        self.assertNotIn("missing-private", json.dumps(data))

        with patch.object(
            commands,
            "discover_project",
            side_effect=OSError("private-error"),
        ):
            result = self.invoke("discover")

        data = self.payload(result, 2)

        self.assertEqual(data["reason_code"], "project_inspection_failed")
        self.assertNotIn("private-error", result.output)

    def test_cli_never_calls_unified_execution_or_loads_discovered_dataset(self):
        with (
            patch.object(
                unified,
                "prepare_unified_verification",
            ) as prepare,
            patch.object(
                unified,
                "verify_approved_project",
            ) as execute,
        ):
            self.payload(self.invoke("discover"), 0)
            self.payload(self.invoke("plan"), 0)
            prepare.assert_not_called()
            execute.assert_not_called()

        self.assertFalse((self.root / "sample.csv").exists())
        self.assertFalse((self.root / "should-not-exist.txt").exists())

    def test_json_is_deterministic_and_contains_no_absolute_project_path(self):
        first = self.invoke("plan")
        second = self.invoke("plan")

        self.payload(first, 0)
        self.payload(second, 0)

        self.assertEqual(first.output, second.output)
        self.assertNotIn(str(self.root), first.output)

    def test_numpy_only_is_not_supported_model_coverage(self):
        self.write_source(imports="import numpy as np\n", hint=False)

        data = self.payload(self.invoke("plan"), 1)

        self.assertIn(
            "no_supported_planning_framework_detected",
            data["coverage_blockers"],
        )


if __name__ == "__main__":
    unittest.main()
