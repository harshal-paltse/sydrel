"""Read-only CLI discovery and planning; never execute discovered code."""

import json
from pathlib import Path

import typer

from sydrel.verification import discover_project, propose_verification

app = typer.Typer(
    help="Inspect and plan ML project verification without executing project code.",
    no_args_is_help=True,
)


def _inspect(project_path: Path, command: str) -> tuple[dict[str, object], int]:
    payload: dict[str, object] = {
        "schema_version": 1,
        "command": command,
        "execution_authorized": False,
        "project_acceptance_assessed": False,
    }
    try:
        discovery = discover_project(project_path)
        planning = propose_verification(discovery)
        blocked = (
            not discovery.complete
            or bool(discovery.skipped_links)
            or not discovery.sources
            or bool(planning.coverage_blockers)
        )
        payload["discovery"] = discovery.to_dict()
        payload["coverage_blockers"] = list(planning.coverage_blockers)
        if command == "plan":
            payload["planning"] = planning.to_dict()
        payload["status"] = (
            "inconclusive"
            if blocked
            else ("proposal_ready" if command == "plan" else "discovery_complete")
        )
        return payload, 1 if blocked else 0
    except Exception:
        # Filesystem and parsing exceptions may include private local paths.
        return {
            "schema_version": 1,
            "command": command,
            "status": "error",
            "reason_code": "project_inspection_failed",
            "execution_authorized": False,
            "project_acceptance_assessed": False,
        }, 2


def _emit(project_path: Path, command: str) -> None:
    payload, code = _inspect(project_path, command)
    typer.echo(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2))
    if code:
        raise typer.Exit(code=code)


@app.command("discover")
def discover_command(
    project_path: Path = typer.Option(
        ..., "--project", help="Explicit directory to inspect statically."
    ),
) -> None:
    """Report bounded source hints and discovered framework coverage."""
    _emit(project_path, "discover")


@app.command("plan")
def plan_command(
    project_path: Path = typer.Option(
        ..., "--project", help="Explicit directory for a non-executing plan."
    ),
) -> None:
    """Generate mandatory checks and pending evidence requirements."""
    _emit(project_path, "plan")
