"""Explicitly authorized orchestration of controlled tabular scenarios."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field

import pandas as pd

from sydrel.core.types import ReferenceProfile
from sydrel.policy import ReliabilityPolicy
from sydrel.verification.execution import (
    ScenarioReport,
    execute_tabular_scenarios,
)
from sydrel.verification.planning import PlanningReport
from sydrel.verification.types import VerificationOutcome

ORCHESTRATION_SCHEMA_VERSION = 1
EXECUTION_SCOPE = "controlled_tabular_scenarios"

_SUPPORTED_FRAMEWORKS = frozenset({"pandas", "scikit-learn"})
_UTILITY_FRAMEWORKS = frozenset({"numpy"})

_REQUIRED_PLAN_CHECKS = frozenset({
    "project.discovery",
    "project.coverage",
    "policy.approval",
    "data.selection",
    "data.schema",
    "data.quality",
    "data.drift",
})


def _plan_fingerprint(planning: PlanningReport) -> str:
    payload = json.dumps(
        planning.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ScenarioExecutionScope:
    """Metadata describing a prepared, bounded operation."""

    plan_sha256: str
    model_name: str
    model_version: str
    feature: str
    missing_fraction: float
    rows: int
    columns: int

    def to_dict(self) -> dict[str, object]:
        return {
            "scope": EXECUTION_SCOPE,
            "plan_sha256": self.plan_sha256,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "feature": self.feature,
            "missing_fraction": self.missing_fraction,
            "rows": self.rows,
            "columns": self.columns,
        }


@dataclass(frozen=True, slots=True, eq=False)
class PreparedScenarioExecution:
    """Prepared in-memory inputs, not permission to execute.

    Approval is bound to this request instance, not just its metadata.
    Snapshots are private implementation data, not portable artifacts.
    """

    scope: ScenarioExecutionScope
    _planning: PlanningReport = field(repr=False)
    _reference: ReferenceProfile = field(repr=False)
    _candidate: pd.DataFrame = field(repr=False)
    _policy: ReliabilityPolicy = field(repr=False)
    _y_pred: tuple | None = field(repr=False)
    _y_true: tuple | None = field(repr=False)
    _confidences: tuple | None = field(repr=False)


@dataclass(frozen=True, slots=True)
class ScenarioExecutionAuthorization:
    """Explicit local caller approval of this exact prepared request.

    This is an in-process scope guard, not a signature, authentication
    mechanism, persistent approval or production authorization.
    """

    request: PreparedScenarioExecution = field(repr=False)
    approved: bool


@dataclass(frozen=True, slots=True)
class OrchestrationReport:
    """Controlled execution evidence, never a project acceptance verdict."""

    scope: ScenarioExecutionScope
    planned_check_ids: tuple[str, ...]
    pending_requirements: tuple[str, ...]
    coverage_blockers: tuple[str, ...]
    execution_started: bool
    reason_code: str
    scenario_report: ScenarioReport | None = None

    @property
    def outcome(self) -> VerificationOutcome:
        if self.scenario_report is not None and self.execution_started:
            return self.scenario_report.outcome

        if self.execution_started:
            return VerificationOutcome.ERROR

        return VerificationOutcome.INCONCLUSIVE

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": ORCHESTRATION_SCHEMA_VERSION,
            "stage": "scenario_orchestration",
            "scope": self.scope.to_dict(),
            "execution_started": self.execution_started,
            "reason_code": self.reason_code,
            "outcome": self.outcome.value,
            "project_acceptance_assessed": False,
            "planned_check_ids": list(self.planned_check_ids),
            "unresolved_project_check_ids": list(self.planned_check_ids),
            "pending_requirements": list(self.pending_requirements),
            "coverage_blockers": list(self.coverage_blockers),
            "scenario_report": (
                self.scenario_report.to_dict()
                if self.scenario_report is not None
                else None
            ),
        }


def _validate_inputs(
    reference: ReferenceProfile,
    candidate: pd.DataFrame,
    policy: ReliabilityPolicy,
    feature: str,
    missing_fraction: float,
) -> None:

    if not isinstance(reference, ReferenceProfile):
        raise TypeError("Expected an explicit ReferenceProfile.")

    if not isinstance(candidate, pd.DataFrame):
        raise TypeError("Expected an in-memory pandas DataFrame.")

    if not isinstance(policy, ReliabilityPolicy):
        raise TypeError("Expected an explicit ReliabilityPolicy.")

    if reference.model_name != policy.model_name:
        raise ValueError("Reference and policy model names do not match.")

    if candidate.empty or not candidate.columns.is_unique:
        raise ValueError("Candidate must be nonempty with unique columns.")

    if not isinstance(feature, str) or not feature:
        raise ValueError("An explicit feature name is required.")

    if feature not in reference.features or feature not in candidate.columns:
        raise ValueError("Select a feature present in reference and candidate.")

    if (
        isinstance(missing_fraction, bool)
        or not isinstance(missing_fraction, (int, float))
    ):
        raise TypeError("Missing fraction must be a real number.")

    if not math.isfinite(missing_fraction) or not 0 < missing_fraction <= 1:
        raise ValueError("Missing fraction must be greater than 0 and at most 1.")


def _snapshot_sequence(
    values: Sequence | None,
    rows: int,
) -> tuple | None:

    if values is None:
        return None

    if isinstance(values, (str, bytes)):
        raise TypeError("Expected row-aligned sequence evidence.")

    result = tuple(values)

    if len(result) != rows:
        raise ValueError("Sequence evidence must align with candidate rows.")

    return deepcopy(result)


def _snapshot_candidate(candidate: pd.DataFrame) -> pd.DataFrame:
    # Pandas deep copies do not recursively copy nested Python objects.
    # Restrict object-valued cells to tabular scalars in this adapter.

    for column in candidate.select_dtypes(include=["object"]).columns:
        if any(not pd.api.types.is_scalar(v) for v in candidate[column]):
            raise ValueError("Nested object-valued cells are unsupported.")

    return candidate.copy(deep=True)


def prepare_tabular_scenario_execution(
    planning: PlanningReport,
    reference: ReferenceProfile,
    candidate: pd.DataFrame,
    *,
    policy: ReliabilityPolicy,
    feature: str,
    missing_fraction: float = 1.0,
    y_pred: Sequence | None = None,
    y_true: Sequence | None = None,
    confidences: Sequence[float] | None = None,
) -> PreparedScenarioExecution:
    """Prepare explicit inputs without invoking the reliability engine."""

    if not isinstance(planning, PlanningReport):
        raise TypeError("Expected a PlanningReport.")

    _validate_inputs(
        reference, candidate, policy, feature, missing_fraction
    )

    plan_snapshot = deepcopy(planning)
    reference_snapshot = reference.model_copy(deep=True)
    policy_snapshot = policy.model_copy(deep=True)
    data_snapshot = _snapshot_candidate(candidate)

    rows, columns = data_snapshot.shape

    return PreparedScenarioExecution(
        scope=ScenarioExecutionScope(
            plan_sha256=_plan_fingerprint(plan_snapshot),
            model_name=reference_snapshot.model_name,
            model_version=reference_snapshot.model_version,
            feature=feature,
            missing_fraction=float(missing_fraction),
            rows=rows,
            columns=columns,
        ),
        _planning=plan_snapshot,
        _reference=reference_snapshot,
        _policy=policy_snapshot,
        _candidate=data_snapshot,
        _y_pred=_snapshot_sequence(y_pred, rows),
        _y_true=_snapshot_sequence(y_true, rows),
        _confidences=_snapshot_sequence(confidences, rows),
    )


def execute_approved_tabular_scenarios(
    request: PreparedScenarioExecution,
    *,
    authorization: ScenarioExecutionAuthorization | None = None,
) -> OrchestrationReport:
    """Execute only the approved scenario request; block ambiguous scope."""

    if not isinstance(request, PreparedScenarioExecution):
        raise TypeError("Expected a prepared scenario execution request.")

    planning = request._planning
    scope = request.scope
    planned = planning.plan.check_ids

    def report(
        reason: str,
        *,
        started: bool = False,
        scenarios: ScenarioReport | None = None,
    ) -> OrchestrationReport:

        return OrchestrationReport(
            scope=scope,
            planned_check_ids=planned,
            pending_requirements=planning.pending_requirements,
            coverage_blockers=planning.coverage_blockers,
            execution_started=started,
            reason_code=reason,
            scenario_report=scenarios,
        )

    if not isinstance(authorization, ScenarioExecutionAuthorization):
        return report("authorization_required")

    if authorization.approved is not True:
        return report("authorization_not_granted")

    if authorization.request is not request:
        return report("authorization_scope_mismatch")

    if _plan_fingerprint(planning) != scope.plan_sha256:
        return report("plan_scope_mismatch")

    if planning.coverage_blockers:
        return report("planning_coverage_blocked")

    frameworks = frozenset(planning.frameworks)

    if (
        not frameworks & _SUPPORTED_FRAMEWORKS
        or frameworks - _SUPPORTED_FRAMEWORKS - _UTILITY_FRAMEWORKS
    ):
        return report("unsupported_planning_framework")

    if not _REQUIRED_PLAN_CHECKS.issubset(planned):
        return report("required_plan_checks_missing")

    if (
        request._reference.model_name != scope.model_name
        or request._reference.model_version != scope.model_version
        or request._candidate.shape != (scope.rows, scope.columns)
    ):
        return report("input_scope_mismatch")

    try:
        _validate_inputs(
            request._reference,
            request._candidate,
            request._policy,
            scope.feature,
            scope.missing_fraction,
        )
    except (TypeError, ValueError):
        return report("invalid_prepared_inputs")

    # Pending project requirements are intentionally not cleared.
    # Their evidence is outside the authority of this scenario run.

    try:
        scenarios = execute_tabular_scenarios(
            request._reference.model_copy(deep=True),
            _snapshot_candidate(request._candidate),
            policy=request._policy.model_copy(deep=True),
            feature=scope.feature,
            missing_fraction=scope.missing_fraction,
            y_pred=deepcopy(request._y_pred),
            y_true=deepcopy(request._y_true),
            confidences=deepcopy(request._confidences),
        )

        if not isinstance(scenarios, ScenarioReport):
            return report("invalid_scenario_report", started=True)

        if not isinstance(scenarios.outcome, VerificationOutcome):
            return report("invalid_scenario_outcome", started=True)

        return report(
            "scenario_execution_completed",
            started=True,
            scenarios=scenarios,
        )

    except Exception:
        return report("scenario_execution_error", started=True)
