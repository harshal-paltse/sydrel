"""Consumer integration through the public SDK and reproducible example."""

import importlib.util
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sydrel.verification import (
    discover_project,
    propose_verification,
    verify_approved_project,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/automatic-verification/run_demo.py"
GUIDE = ROOT / "docs/automatic-ml-verification.md"

spec = importlib.util.spec_from_file_location(
    "verification_consumer_demo",
    DEMO,
)

demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)
SKLEARN_CAPABILITY = demo.sklearn_capability()


class ConsumerVerificationTests(unittest.TestCase):
    def checked(self, mode, scenario="healthy", approved=True, code=0):
        payload, actual = demo.run_demo(
            mode,
            scenario,
            approve=approved,
        )

        self.assertEqual(actual, code, payload)
        self.assertIs(payload["accepted"], code == 0)

        self.assertNotIn(
            "synthetic-input.csv",
            json.dumps(payload.get("report")),
        )

        return payload

    def outcomes(self, payload):
        return {
            check["check_id"]: check["outcome"]
            for check in payload["report"]["mandatory_checks"]["results"]
        }

    def test_documentation_and_readme_link_reachable(self):
        guide = GUIDE.read_text(encoding="utf-8")

        self.assertIn("sydrel verify discover --project .", guide)
        self.assertIn("sydrel verify plan --project .", guide)
        self.assertIn("--approve", guide)

        self.assertIn(
            "docs/automatic-ml-verification.md",
            (ROOT / "README.md").read_text(encoding="utf-8"),
        )

        self.assertTrue(DEMO.is_file())

    def test_plan_only_does_not_prepare_train_or_collect(self):

        with (
            patch.object(
                demo,
                "prepare_request",
            ) as prepare,
            patch.object(
                demo,
                "verify_approved_project",
            ) as execute,
        ):
            for mode in demo.SCENARIOS:
                result = self.checked(
                    mode,
                    approved=False,
                    code=1,
                )

                self.assertEqual(
                    result["status"],
                    "approval_required",
                )

                self.assertFalse(result["execution_authorized"])
                self.assertFalse(result["training_performed"])

                self.assertFalse(result["planning"]["execution_authorized"])

            prepare.assert_not_called()
            execute.assert_not_called()

    def test_request_without_authorization_is_blocked(self):

        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            demo._write_fixture(root, "pandas")

            discovery = discover_project(root)
            proposal = propose_verification(discovery)

            request = demo.prepare_request(
                root,
                discovery,
                proposal,
                "pandas",
                "healthy",
            )

            report = verify_approved_project(request)

            self.assertEqual(
                report.reason_code,
                "authorization_required",
            )

            self.assertFalse(report.collection_started)
            self.assertFalse(report.accepted)

    def test_healthy_pandas_consumer_accepts_seven_checks(self):
        result = self.checked("pandas")

        self.assertEqual(len(self.outcomes(result)), 7)
        self.assertEqual(set(self.outcomes(result).values()), {"pass"})

        self.assertEqual(
            result["report"]["unresolved_requirements"],
            [],
        )

        self.assertEqual(
            result["report"]["aggregate_gate_outcome"],
            "pass",
        )

    def test_missing_values_fail_targeted_quality_check(self):
        result = self.checked(
            "pandas",
            "missing-values",
            code=1,
        )

        self.assertEqual(result["outcome"], "fail")
        self.assertEqual(self.outcomes(result)["data.quality"], "fail")

    def test_model_evidence_accepts_nine_checks_without_training(self):
        result = self.checked("model")

        self.assertFalse(result["training_performed"])
        self.assertEqual(len(self.outcomes(result)), 9)
        self.assertEqual(set(self.outcomes(result).values()), {"pass"})

    def test_overlap_rejects_exact_split(self):
        result = self.checked(
            "model",
            "overlap",
            code=1,
        )

        self.assertEqual(result["outcome"], "fail")

        self.assertEqual(
            self.outcomes(result)["model.split_overlap"],
            "fail",
        )

    def test_regression_rejects_degraded_predictions(self):
        result = self.checked(
            "model",
            "regression",
            code=1,
        )

        self.assertEqual(result["outcome"], "fail")

        self.assertEqual(
            self.outcomes(result)["model.performance_regression"],
            "fail",
        )

    def test_metadata_report_is_deterministic_and_no_raw_sequences(self):
        first = self.checked("model")
        second = self.checked("model")

        self.assertEqual(first, second)

        text = json.dumps(
            first["report"],
            sort_keys=True,
            allow_nan=False,
        )

        for raw_key in (
            "row_ids",
            "training_ids",
            "evaluation_ids",
            "predictions",
            "labels",
        ):
            self.assertNotIn(f'"{raw_key}":', text)

    def test_main_exit_code_and_json(self):
        out = io.StringIO()

        with redirect_stdout(out):
            code = demo.main(["--mode", "pandas", "--approve"])

        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out.getvalue())["accepted"])

    def test_invalid_scenario_and_nonboolean_approval_rejected(self):

        with self.assertRaises(ValueError):
            demo.run_demo("pandas", "regression", approve=True)

        with self.assertRaises(TypeError):
            demo.run_demo("pandas", approve="true")

    def test_optional_unavailable_returns_error_without_fallback(self):
        out = io.StringIO()

        with (
            patch.object(
                demo,
                "sklearn_capability",
                return_value="IMPORT_UNAVAILABLE",
            ),
            patch.object(
                demo,
                "prepare_request",
            ) as prepare,
            patch.object(
                demo,
                "verify_approved_project",
            ) as execute,
            redirect_stdout(out),
        ):
            code = demo.main(["--mode", "sklearn", "--approve"])

        payload = json.loads(out.getvalue())

        self.assertEqual(code, 2)

        self.assertEqual(
            payload["reason_code"],
            "optional_sklearn_runtime_unavailable",
        )

        self.assertEqual(
            payload["optional_sklearn"],
            "IMPORT_UNAVAILABLE",
        )

        self.assertFalse(payload["accepted"])
        self.assertFalse(payload["training_performed"])
        self.assertFalse(payload["execution_authorized"])

        prepare.assert_not_called()
        execute.assert_not_called()

    @unittest.skipUnless(
        SKLEARN_CAPABILITY == "AVAILABLE",
        f"Optional real scikit-learn not tested: {SKLEARN_CAPABILITY}",
    )
    def test_optional_real_sklearn_healthy_and_degraded_model(self):
        healthy = self.checked("sklearn")

        self.assertTrue(healthy["training_performed"])
        self.assertEqual(len(self.outcomes(healthy)), 9)

        degraded = self.checked(
            "sklearn",
            "regression",
            code=1,
        )

        self.assertEqual(
            self.outcomes(degraded)["model.performance_regression"],
            "fail",
        )


if __name__ == "__main__":
    unittest.main()
