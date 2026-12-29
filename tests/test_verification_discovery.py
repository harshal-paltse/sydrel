"""Tests for bounded, non-executing ML project discovery."""

import json
import tempfile
import unittest
from pathlib import Path

from sydrel.verification.discovery import discover_project


class ProjectDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_detect_frameworks_and_dataset(self):
        self.write(
            "train.py",
            "import pandas as pd\n"
            "from sklearn.ensemble import RandomForestClassifier\n"
            'data = pd.read_csv("data/train.csv")\n',
        )

        report = discover_project(self.root)

        self.assertTrue(report.complete)
        self.assertEqual(
            report.frameworks, ("pandas", "scikit-learn")
        )
        self.assertEqual(
            report.dataset_references, ("data/train.csv",)
        )

    def test_detect_entrypoint(self):
        self.write(
            "train.py",
            'if __name__ == "__main__":\n'
            "    pass\n",
        )

        report = discover_project(self.root)

        self.assertEqual(
            report.entrypoint_candidates, ("train.py",)
        )

    def test_direct_reader_alias(self):
        self.write(
            "load.py",
            "from pandas import read_parquet as load\n"
            'data = load("data/batch.parquet")\n',
        )

        report = discover_project(self.root)

        self.assertEqual(
            report.dataset_references, ("data/batch.parquet",)
        )

    def test_project_code_is_not_executed(self):
        self.write(
            "train.py",
            'raise RuntimeError("Project must not execute")\n'
            "import pandas\n",
        )

        report = discover_project(self.root)

        self.assertTrue(report.complete)
        self.assertEqual(report.frameworks, ("pandas",))

    def test_dataset_does_not_need_to_exist(self):
        self.write(
            "load.py",
            "import pandas as pd\n"
            'pd.read_csv("missing.csv")\n',
        )

        report = discover_project(self.root)

        self.assertTrue(report.complete)
        self.assertEqual(
            report.dataset_references, ("missing.csv",)
        )

    def test_unsafe_dataset_references_are_omitted(self):
        self.write(
            "load.py",
            "import pandas as pd\n"
            'pd.read_csv("../secret.csv")\n'
            'pd.read_csv("/private/data.csv")\n'
            'pd.read_csv("https://example.com/data.csv?token=x")\n'
            'pd.read_csv("C:/private/data.csv")\n',
        )

        report = discover_project(self.root)

        self.assertEqual(report.dataset_references, ())

    def test_dynamic_dataset_path_is_not_invented(self):
        self.write(
            "load.py",
            "import pandas as pd\n"
            "pd.read_csv(dataset_path)\n",
        )

        report = discover_project(self.root)

        self.assertEqual(report.dataset_references, ())

    def test_excluded_directories_are_not_scanned(self):
        self.write("main.py", "import pandas\n")
        self.write(".venv/lib.py", "import torch\n")
        self.write("tests/helper.py", "import tensorflow\n")
        self.write(".git/private.py", "import transformers\n")

        report = discover_project(self.root)

        self.assertEqual(report.frameworks, ("pandas",))
        self.assertEqual(len(report.sources), 1)

    def test_syntax_error_is_incomplete(self):
        self.write("broken.py", "def invalid(\n")

        report = discover_project(self.root)

        self.assertFalse(report.complete)
        self.assertEqual(
            report.issues[0].code, "source_parse_error"
        )

    def test_size_limit_is_reported(self):
        self.write("large.py", "a = 1\n" * 100)

        report = discover_project(
            self.root, max_file_bytes=20
        )

        self.assertFalse(report.complete)
        self.assertEqual(
            report.issues[0].code, "file_size_limit"
        )

    def test_file_limit_is_reported(self):
        self.write("one.py", "import pandas\n")
        self.write("two.py", "import sklearn\n")

        report = discover_project(self.root, max_files=1)

        self.assertFalse(report.complete)
        self.assertEqual(len(report.sources), 1)
        self.assertIn(
            "file_limit_reached",
            {issue.code for issue in report.issues},
        )

    def test_entry_limit_is_reported(self):
        self.write("one.py", "import pandas\n")
        self.write("two.py", "import sklearn\n")

        report = discover_project(self.root, max_entries=1)

        self.assertFalse(report.complete)
        self.assertIn(
            "entry_limit_reached",
            {issue.code for issue in report.issues},
        )

    def test_link_is_not_followed(self):
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside) / "external.py"
            target.write_text("import torch\n", encoding="utf-8")

            link = self.root / "linked.py"

            try:
                link.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Symbolic links unavailable.")

            report = discover_project(self.root)

            self.assertEqual(report.frameworks, ())
            self.assertEqual(report.skipped_links, 1)

    def test_invalid_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            discover_project(self.root, max_files=0)

    def test_empty_project_has_no_reliability_verdict(self):
        report = discover_project(self.root)
        evidence = report.to_dict()

        self.assertTrue(report.complete)
        self.assertEqual(evidence["python_files_scanned"], 0)
        self.assertNotIn("accepted", evidence)
        self.assertNotIn("outcome", evidence)

    def test_json_report_is_deterministic(self):
        self.write("z.py", "import pandas\n")
        self.write("a.py", "import sklearn\n")

        first = discover_project(self.root).to_dict()
        second = discover_project(self.root).to_dict()

        self.assertEqual(first, second)
        self.assertEqual(
            json.loads(json.dumps(first)),
            first,
        )


if __name__ == "__main__":
    unittest.main()
