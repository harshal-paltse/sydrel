"""Bounded, non-executing discovery of Python ML workflow hints."""

from __future__ import annotations

import ast
import io
import os
import stat
import tokenize
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

DISCOVERY_SCHEMA_VERSION = 1

_FRAMEWORKS = {
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "numpy": "numpy",
    "torch": "pytorch",
    "tensorflow": "tensorflow",
    "xgboost": "xgboost",
    "ultralytics": "ultralytics",
    "transformers": "transformers",
    "rasterio": "rasterio",
    "torchgeo": "torchgeo",
}

_EXCLUDED_DIRECTORIES = frozenset({
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    "site-packages",
    "build",
    "dist",
    "tests",
})

_DATA_EXTENSIONS = frozenset({
    ".csv",
    ".tsv",
    ".parquet",
    ".json",
    ".xlsx",
    ".feather",
})

_PANDAS_READERS = frozenset({
    "read_csv",
    "read_table",
    "read_parquet",
    "read_json",
    "read_excel",
    "read_feather",
})


@dataclass(frozen=True, slots=True)
class DiscoveryIssue:
    """A bounded static discovery limitation."""

    path: str
    code: str


@dataclass(frozen=True, slots=True)
class SourceDiscovery:
    """Static hints identified in one Python source file."""

    path: str
    frameworks: tuple[str, ...]
    dataset_references: tuple[str, ...]
    entrypoint_candidate: bool


@dataclass(frozen=True, slots=True)
class DiscoveryReport:
    """Discovery evidence, not a model reliability verdict."""

    sources: tuple[SourceDiscovery, ...]
    issues: tuple[DiscoveryIssue, ...]
    skipped_links: int

    @property
    def complete(self) -> bool:
        return not self.issues

    @property
    def frameworks(self) -> tuple[str, ...]:
        return tuple(sorted({
            framework
            for source in self.sources
            for framework in source.frameworks
        }))

    @property
    def dataset_references(self) -> tuple[str, ...]:
        return tuple(sorted({
            reference
            for source in self.sources
            for reference in source.dataset_references
        }))

    @property
    def entrypoint_candidates(self) -> tuple[str, ...]:
        return tuple(
            source.path
            for source in self.sources
            if source.entrypoint_candidate
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": DISCOVERY_SCHEMA_VERSION,
            "complete": self.complete,
            "python_files_scanned": len(self.sources),
            "frameworks": list(self.frameworks),
            "dataset_references": list(self.dataset_references),
            "entrypoint_candidates": list(self.entrypoint_candidates),
            "skipped_links": self.skipped_links,
            "sources": [
                {
                    "path": source.path,
                    "frameworks": list(source.frameworks),
                    "dataset_references": list(
                        source.dataset_references
                    ),
                    "entrypoint_candidate": source.entrypoint_candidate,
                }
                for source in self.sources
            ],
            "issues": [
                {"path": issue.path, "code": issue.code}
                for issue in self.issues
            ],
        }


def _is_link(metadata: os.stat_result) -> bool:
    if stat.S_ISLNK(metadata.st_mode):
        return True

    attributes = getattr(metadata, "st_file_attributes", 0)
    reparse_point = getattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400
    )

    return bool(attributes & reparse_point)


def _safe_dataset_reference(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None

    if len(value) > 240:
        return None

    if any(
        ord(character) < 32 or ord(character) == 127
        for character in value
    ):
        return None

    normalized = value.replace(chr(92), "/")

    if any(character in normalized for character in ":?#"):
        return None

    path = PurePosixPath(normalized)

    if path.is_absolute() or ".." in path.parts:
        return None

    if path.suffix.lower() not in _DATA_EXTENSIONS:
        return None

    if any(part.startswith(".") for part in path.parts):
        return None

    return path.as_posix()


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False

    test = node.test

    if not isinstance(test, ast.Compare):
        return False

    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False

    if len(test.comparators) != 1:
        return False

    left = test.left
    right = test.comparators[0]

    for name, literal in ((left, right), (right, left)):
        if (
            isinstance(name, ast.Name)
            and name.id == "__name__"
            and isinstance(literal, ast.Constant)
            and literal.value == "__main__"
        ):
            return True

    return False


def _inspect_python(
    raw: bytes,
    relative_path: str,
) -> SourceDiscovery:
    encoding, _ = tokenize.detect_encoding(
        io.BytesIO(raw).readline
    )

    tree = ast.parse(
        raw.decode(encoding),
        filename=relative_path,
    )

    frameworks: set[str] = set()
    pandas_aliases: set[str] = set()
    reader_aliases: set[str] = set()
    datasets: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for imported in node.names:
                root = imported.name.split(".")[0]

                if root in _FRAMEWORKS:
                    frameworks.add(_FRAMEWORKS[root])

                if imported.name == "pandas":
                    pandas_aliases.add(
                        imported.asname or imported.name
                    )

        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.level != 0:
                continue

            root = node.module.split(".")[0]

            if root in _FRAMEWORKS:
                frameworks.add(_FRAMEWORKS[root])

            if node.module == "pandas":
                for imported in node.names:
                    if imported.name in _PANDAS_READERS:
                        reader_aliases.add(
                            imported.asname or imported.name
                        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        function = node.func

        known_reader = (
            isinstance(function, ast.Name)
            and function.id in reader_aliases
        ) or (
            isinstance(function, ast.Attribute)
            and function.attr in _PANDAS_READERS
            and isinstance(function.value, ast.Name)
            and function.value.id in pandas_aliases
        )

        if not known_reader or not node.args:
            continue

        first_argument = node.args[0]

        if not isinstance(first_argument, ast.Constant):
            continue

        reference = _safe_dataset_reference(
            first_argument.value
        )

        if reference is not None:
            datasets.add(reference)

    return SourceDiscovery(
        path=relative_path,
        frameworks=tuple(sorted(frameworks)),
        dataset_references=tuple(sorted(datasets)),
        entrypoint_candidate=any(
            _is_main_guard(node) for node in tree.body
        ),
    )


def discover_project(
    project: str | Path,
    *,
    max_files: int = 200,
    max_file_bytes: int = 262_144,
    max_entries: int = 5_000,
    max_depth: int = 12,
) -> DiscoveryReport:
    """Inspect a selected local directory without importing its code."""

    limits = (
        ("max_files", max_files, 1_000),
        ("max_file_bytes", max_file_bytes, 1_048_576),
        ("max_entries", max_entries, 50_000),
        ("max_depth", max_depth, 32),
    )

    for name, value, maximum in limits:
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"Invalid discovery limit: {name}")

    root = Path(project).resolve(strict=True)

    if not root.is_dir():
        raise ValueError("Discovery requires a project directory.")

    sources: list[SourceDiscovery] = []
    issues: list[DiscoveryIssue] = []
    pending = [(root, 0)]
    skipped_links = 0
    entries_seen = 0
    candidates_seen = 0
    stopped = False

    while pending and not stopped:
        directory, depth = pending.pop()

        relative_directory = directory.relative_to(
            root
        ).as_posix()

        try:
            entries = []

            with os.scandir(directory) as iterator:
                for entry in iterator:
                    entries_seen += 1

                    if entries_seen > max_entries:
                        issues.append(DiscoveryIssue(
                            relative_directory,
                            "entry_limit_reached",
                        ))
                        stopped = True
                        break

                    entries.append(entry)

        except OSError:
            issues.append(DiscoveryIssue(
                relative_directory,
                "directory_unreadable",
            ))
            continue

        for entry in sorted(entries, key=lambda item: item.name):
            path = Path(entry.path)
            relative = path.relative_to(root).as_posix()

            if entry.name.startswith("."):
                continue

            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError:
                issues.append(DiscoveryIssue(
                    relative, "entry_unreadable"
                ))
                continue

            if _is_link(metadata):
                skipped_links += 1
                continue

            if stat.S_ISDIR(metadata.st_mode):
                if entry.name.lower() in _EXCLUDED_DIRECTORIES:
                    continue

                if depth >= max_depth:
                    issues.append(DiscoveryIssue(
                        relative, "depth_limit_reached"
                    ))
                    continue

                pending.append((path, depth + 1))
                continue

            if not stat.S_ISREG(metadata.st_mode):
                continue

            if path.suffix.lower() != ".py":
                continue

            if (
                entry.name.startswith("test_")
                or entry.name.endswith("_test.py")
            ):
                continue

            candidates_seen += 1

            if candidates_seen > max_files:
                issues.append(DiscoveryIssue(
                    relative, "file_limit_reached"
                ))
                stopped = True
                break

            if metadata.st_size > max_file_bytes:
                issues.append(DiscoveryIssue(
                    relative, "file_size_limit"
                ))
                continue

            try:
                with path.open("rb") as handle:
                    raw = handle.read(max_file_bytes + 1)

                if len(raw) > max_file_bytes:
                    issues.append(DiscoveryIssue(
                        relative, "file_size_limit"
                    ))
                    continue

                sources.append(_inspect_python(raw, relative))

            except OSError:
                issues.append(DiscoveryIssue(
                    relative, "source_unreadable"
                ))
            except (
                SyntaxError,
                UnicodeError,
                LookupError,
                ValueError,
                RecursionError,
            ):
                issues.append(DiscoveryIssue(
                    relative, "source_parse_error"
                ))

    return DiscoveryReport(
        sources=tuple(sorted(
            sources, key=lambda item: item.path
        )),
        issues=tuple(sorted(
            issues, key=lambda item: (item.path, item.code)
        )),
        skipped_links=skipped_links,
    )
