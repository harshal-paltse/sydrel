"""Independent runtime smoke tests for the published Sydrel CLI image."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


EXPECTED_VERSION = "0.2.2"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def execute(args: list[str], expected: int = 0) -> str:
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    if result.returncode != expected:
        raise RuntimeError(
            f"Command: {args}\n"
            f"Expected exit: {expected}\n"
            f"Actual exit: {result.returncode}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    return result.stdout.strip()


def write_csv(
    path: Path,
    fields: list[str],
    rows: list[list],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)

    path.chmod(0o644)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python smoke_test.py IMAGE")

    image = sys.argv[1]

    config = json.loads(
        execute(["docker", "image", "inspect", image])
    )[0]

    require(
        config["Config"]["User"] == "10001:10001",
        "Image does not declare the expected non-root user.",
    )

    require(
        config["Config"]["Entrypoint"] == ["sydrel"],
        "Image does not declare the expected CLI entrypoint.",
    )

    print("PASS: Image runtime configuration.")

    runtime = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
    ]

    version = execute(runtime + [image, "version"])

    require(
        version == f"sydrel {EXPECTED_VERSION}",
        f"Unexpected Sydrel version: {version}",
    )

    print(f"PASS: {version}")

    help_output = execute(runtime + [image, "--help"])

    for command in ("profile", "check", "diagnose", "policy-validate"):
        require(
            command in help_output,
            f"Missing CLI command: {command}",
        )

    print("PASS: CLI command availability.")

    uid = execute(
        runtime
        + ["--entrypoint", "python", image, "-c",
           "import os; print(os.getuid())"]
    )

    require(uid == "10001", f"Unexpected runtime UID: {uid}")

    print("PASS: Actual non-root execution.")

    execute(
        runtime
        + ["--entrypoint", "python", image, "-m", "pip", "check"]
    )

    print("PASS: Installed dependency consistency.")

    with tempfile.TemporaryDirectory(
        prefix="sydrel-container-test-"
    ) as temp:

        workspace = Path(temp).resolve()

        # Only this temporary synthetic-data directory is writable
        # by the image's fixed non-root UID on Linux.
        os.chmod(workspace, 0o777)

        reference = [
            [50000 + (i % 10) * 1000, 680 + (i % 5) * 10]
            for i in range(100)
        ]

        healthy = [
            [
                50000 + (i % 10) * 1000,
                680 + (i % 5) * 10,
                i % 2,
                i % 2,
                0.9,
            ]
            for i in range(100)
        ]

        degraded = [
            ["", 1200 + i, 1, 0, 0.3]
            for i in range(100)
        ]

        feature_fields = ["income", "credit_score"]

        batch_fields = [
            "income",
            "credit_score",
            "prediction",
            "target",
            "confidence",
        ]

        write_csv(
            workspace / "reference.csv",
            feature_fields,
            reference,
        )

        write_csv(
            workspace / "healthy.csv",
            batch_fields,
            healthy,
        )

        write_csv(
            workspace / "degraded.csv",
            batch_fields,
            degraded,
        )

        def cli(
            *arguments: str,
            expected: int = 0,
        ) -> str:
            return execute(
                runtime
                + [
                    "--mount",
                    f"type=bind,source={workspace},target=/workspace",
                    image,
                    *arguments,
                ],
                expected,
            )

        cli(
            "init",
            "--model-name",
            "container-test",
            "--out",
            "policy.yaml",
        )

        cli("policy-validate", "policy.yaml")

        print("PASS: Policy initialization and validation.")

        cli(
            "profile",
            "reference.csv",
            "--model-name",
            "container-test",
            "--model-version",
            "v1",
            "--out",
            "profile.json",
        )

        require(
            (workspace / "profile.json").is_file(),
            "Reference profile not written to host workspace.",
        )

        print("PASS: Reference profile generation.")

        common = [
            "--reference",
            "profile.json",
            "--policy",
            "policy.yaml",
            "--pred-col",
            "prediction",
            "--target-col",
            "target",
            "--conf-col",
            "confidence",
            "--format",
            "json",
        ]

        cli(
            "check",
            "healthy.csv",
            *common,
            "--out-file",
            "healthy-report.json",
            expected=0,
        )

        healthy_report = json.loads(
            (workspace / "healthy-report.json").read_text(
                encoding="utf-8"
            )
        )

        require(
            healthy_report["gate"]["status"] == "pass",
            "Healthy input did not receive PASS.",
        )

        print("PASS: Healthy reliability gate; exit code 0.")

        cli(
            "check",
            "degraded.csv",
            *common,
            "--out-file",
            "degraded-report.json",
            expected=1,
        )

        degraded_report = json.loads(
            (workspace / "degraded-report.json").read_text(
                encoding="utf-8"
            )
        )

        require(
            degraded_report["gate"]["status"] == "fail",
            "Degraded input did not receive FAIL.",
        )

        print("PASS: Degraded reliability gate; exit code 1.")

        require(
            healthy_report["report"]["health_score"]
            > degraded_report["report"]["health_score"],
            "Degraded health score did not decrease.",
        )

        print("PASS: Health score degradation verified.")

        diagnosis = json.loads(
            cli("diagnose", "degraded.csv", *common)
        )

        require(
            diagnosis["is_incident"] is True,
            "Degraded input did not produce an incident diagnosis.",
        )

        print("PASS: Incident diagnosis.")
        print("PASS: Reports persisted outside the container.")

    print("ALL CONTAINER SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
