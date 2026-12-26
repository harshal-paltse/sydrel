"""Independent dependency and native-runtime checks for Sydrel."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main() -> None:
    require(len(sys.argv) == 2, "Usage: check.py LOCK_FILE")
    require(sys.version_info[:2] == (3, 12), "Unexpected Python version.")
    require(os.getuid() == 10001, "Unexpected runtime UID.")
    require(os.getgid() == 10001, "Unexpected runtime GID.")
    require(Path.cwd() == Path("/workspace"), "Unexpected working directory.")

    lock = Path(sys.argv[1])

    expected: dict[str, str] = {}

    for line in lock.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(
            r"([a-z0-9-]+)(?:\[cli\])?==([a-zA-Z0-9.+-]+)"
            r" --hash=sha256:[a-f0-9]{64}",
            line,
        )
        require(match is not None, f"Invalid lock entry: {line}")

        name = normalize(match.group(1))
        require(name not in expected, f"Duplicate dependency: {name}")
        expected[name] = match.group(2)

    require(len(expected) == 20, "Unexpected lock package count.")
    require(expected.get("sydrel") == "0.2.2", "Unexpected Sydrel version.")

    installed: dict[str, str] = {}

    for dist in importlib.metadata.distributions(
        path=["/opt/sydrel/site-packages"]
    ):
        name = normalize(dist.metadata["Name"])
        require(name not in installed, f"Duplicate installed package: {name}")
        installed[name] = dist.version

    require(
        installed == expected,
        f"Dependency inventory mismatch: {installed}",
    )

    for module in (
        "sydrel",
        "numpy",
        "pandas",
        "scipy",
        "scipy.stats",
        "pyarrow",
        "pyarrow.parquet",
        "pydantic",
        "pydantic_core",
        "yaml",
        "typer",
        "rich",
    ):
        importlib.import_module(module)
        print(f"PASS: Import {module}")

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    from scipy import stats

    values = np.array([1.0, 2.0, 3.0])

    require(float(values.mean()) == 2.0, "NumPy execution failed.")
    require(float(pd.Series(values).mean()) == 2.0, "Pandas execution failed.")
    require(pa.array([1, 2, 3]).to_pylist() == [1, 2, 3], "PyArrow execution failed.")
    require(float(stats.norm.cdf(0)) == 0.5, "SciPy execution failed.")

    require(
        importlib.metadata.version("sydrel") == "0.2.2",
        "Sydrel runtime version mismatch.",
    )

    print(json.dumps({
        "python": sys.version,
        "uid": os.getuid(),
        "gid": os.getgid(),
        "dependencies": installed,
    }, indent=2, sort_keys=True))

    print("ALL HARDENED RUNTIME CHECKS PASSED")


if __name__ == "__main__":
    main()
