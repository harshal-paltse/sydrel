"""Authorized, bounded project evidence; no project or model execution."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from sydrel.core.types import ReferenceProfile
from sydrel.policy import ReliabilityPolicy
from sydrel.verification.discovery import DiscoveryReport, discover_project
from sydrel.verification.planning import PlanningReport, propose_verification
from sydrel.verification.types import (
    CheckResult,
    VerificationOutcome,
    VerificationPlan,
    VerificationReport,
)

PROJECT_IDS = (
    "project.discovery",
    "project.coverage",
    "policy.approval",
    "data.selection",
)
PROJECT_EVIDENCE_PLAN = VerificationPlan(PROJECT_IDS)
AVAILABLE_CHECKS = frozenset((*PROJECT_IDS, "data.schema", "data.quality", "data.drift"))
SUPPORTED_FRAMEWORKS = frozenset({"pandas", "scikit-learn"})
UTILITY_FRAMEWORKS = frozenset({"numpy"})
PASS = VerificationOutcome.PASS
ERROR = VerificationOutcome.ERROR
INCONCLUSIVE = VerificationOutcome.INCONCLUSIVE


@dataclass(frozen=True, slots=True)
class DatasetSelection:
    """Caller-declared roles for in-memory inputs, not provenance proof."""

    reference_id: str
    candidate_id: str
    reference_role: str
    candidate_role: str
    input_scope: str

    def __post_init__(self) -> None:
        for label in (self.reference_id, self.candidate_id):
            if type(label) is not str or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", label
            ):
                raise ValueError("Dataset IDs must be opaque local labels.")
        if self.reference_id.casefold() == self.candidate_id.casefold():
            raise ValueError("Reference and candidate IDs must differ.")
        if (
            self.reference_role != "reference_profile"
            or self.candidate_role != "candidate_dataset"
            or self.input_scope != "in_memory"
        ):
            raise ValueError("Explicit, supported dataset roles are required.")


@dataclass(frozen=True, slots=True, eq=False)
class PreparedProjectEvidence:
    """Private snapshots; preparation is not approval."""

    _project: Path = field(repr=False)
    _discovery: DiscoveryReport = field(repr=False)
    _planning: PlanningReport = field(repr=False)
    _confirmed_frameworks: tuple[str, ...] = field(repr=False)
    _policy: ReliabilityPolicy = field(repr=False)
    _reference: ReferenceProfile = field(repr=False)
    _candidate: pd.DataFrame = field(repr=False)
    _selection: DatasetSelection = field(repr=False)
    _seal: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class ProjectEvidenceAuthorization:
    """Local caller approval of this instance, not a security credential."""

    request: PreparedProjectEvidence = field(repr=False)
    approved: bool
    discovery_confirmed: bool = False
    scope_approved: bool = False
    policy_approved: bool = False
    datasets_approved: bool = False


@dataclass(frozen=True, slots=True)
class ProjectEvidenceReport:
    plan: VerificationPlan
    pending_requirements: tuple[str, ...]
    coverage_blockers: tuple[str, ...]
    unavailable_check_ids: tuple[str, ...]
    collection_started: bool
    reason_code: str
    checks: tuple[CheckResult, ...] = ()

    @property
    def project_checks_outcome(self) -> VerificationOutcome:
        return VerificationReport(PROJECT_EVIDENCE_PLAN, self.checks).outcome

    @property
    def verification_report(self) -> VerificationReport:
        return VerificationReport(self.plan, self.checks)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "collection_started": self.collection_started,
            "reason_code": self.reason_code,
            "project_checks_outcome": self.project_checks_outcome.value,
            "project_acceptance_assessed": False,
            "pending_requirements": list(self.pending_requirements),
            "coverage_blockers": list(self.coverage_blockers),
            "unavailable_check_ids": list(self.unavailable_check_ids),
            "verification_report": self.verification_report.to_dict(),
        }


def _encoded(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _scalar(value: object) -> object:
    """Typed scalar encoding; reject nested and arbitrary object values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return ["missing", str(value)]
    if isinstance(value, np.generic):
        return [str(value.dtype), _numpy_value(value)]
    if type(value) in (bool, int, str):
        return [type(value).__name__, value]
    if type(value) is float:
        return ["float", value.hex()]
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return [type(value).__name__, value.isoformat()]
    raise ValueError("Unsupported scalar in selected candidate.")


def _numpy_value(value: np.generic) -> object:
    result = value.item()
    if isinstance(result, np.generic):
        raise ValueError("Unsupported numpy scalar in selected candidate.")
    return _scalar(result)


def _dtype(dtype: object) -> object:
    if isinstance(dtype, pd.CategoricalDtype):
        return ["category", dtype.ordered, [_scalar(x) for x in dtype.categories]]
    return str(dtype)


def _seal(request: PreparedProjectEvidence) -> str:
    """Private change detector, never a portable authorization token."""
    data = request._candidate
    digest = hashlib.sha256()

    def add(value: object) -> None:
        digest.update(_encoded(value))
        digest.update(b"\n")

    selection = request._selection
    add(
        [
            str(request._project),
            request._discovery.to_dict(),
            request._planning.to_dict(),
            request._confirmed_frameworks,
            request._policy.model_dump(mode="json"),
            request._reference.model_dump(mode="json"),
            [
                selection.reference_id,
                selection.candidate_id,
                selection.reference_role,
                selection.candidate_role,
                selection.input_scope,
            ],
        ]
    )
    add(
        [
            list(data.columns),
            [_dtype(x) for x in data.dtypes],
            _scalar(data.columns.name),
            type(data.index).__name__,
            _dtype(data.index.dtype),
            _scalar(data.index.name),
            data.shape,
        ]
    )
    for index, row in zip(data.index, data.itertuples(index=False, name=None), strict=True):
        add([_scalar(index), [_scalar(value) for value in row]])
    return digest.hexdigest()


def prepare_project_evidence(
    project: str | Path,
    discovery: DiscoveryReport,
    planning: PlanningReport,
    *,
    confirmed_frameworks: tuple[str, ...],
    policy: ReliabilityPolicy,
    reference: ReferenceProfile,
    candidate: pd.DataFrame,
    selection: DatasetSelection,
) -> PreparedProjectEvidence:
    """Select existing inputs without rescanning or executing project code."""
    if not isinstance(discovery, DiscoveryReport):
        raise TypeError("Expected a DiscoveryReport.")
    if not isinstance(planning, PlanningReport):
        raise TypeError("Expected a PlanningReport.")
    if planning != propose_verification(discovery):
        raise ValueError("Plan does not match the supplied discovery evidence.")
    if (
        type(confirmed_frameworks) is not tuple
        or any(type(x) is not str or not x for x in confirmed_frameworks)
        or len(set(confirmed_frameworks)) != len(confirmed_frameworks)
    ):
        raise ValueError("Expected explicit unique framework confirmations.")
    if not isinstance(policy, ReliabilityPolicy):
        raise TypeError("Expected an explicit ReliabilityPolicy.")
    if not isinstance(reference, ReferenceProfile):
        raise TypeError("Expected an explicit ReferenceProfile.")
    if not isinstance(selection, DatasetSelection):
        raise TypeError("Expected an explicit DatasetSelection.")
    if not isinstance(candidate, pd.DataFrame):
        raise TypeError("Expected an in-memory pandas DataFrame.")
    if (
        candidate.empty
        or not candidate.columns.is_unique
        or not all(type(x) is str for x in candidate.columns)
        or isinstance(candidate.index, pd.MultiIndex)
    ):
        raise ValueError("Expected a nonempty scalar tabular candidate.")
    if not reference.features or policy.model_name != reference.model_name:
        raise ValueError("Reference and policy must identify the same model.")
    root = Path(project).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a local project directory.")
    policy_snapshot = ReliabilityPolicy.model_validate(policy.model_dump(mode="python")).model_copy(
        deep=True
    )
    reference_snapshot = reference.model_copy(deep=True)
    data = candidate.copy(deep=True)
    data.index = candidate.index.copy(deep=True)
    data.columns = candidate.columns.copy(deep=True)
    request = PreparedProjectEvidence(
        root,
        deepcopy(discovery),
        deepcopy(planning),
        tuple(sorted(confirmed_frameworks)),
        policy_snapshot,
        reference_snapshot,
        data,
        deepcopy(selection),
        "",
    )
    return replace(request, _seal=_seal(request))


def _report(
    request: PreparedProjectEvidence,
    started: bool,
    reason: str,
    checks: tuple[CheckResult, ...] = (),
) -> ProjectEvidenceReport:
    planning = request._planning
    return ProjectEvidenceReport(
        planning.plan,
        planning.pending_requirements,
        planning.coverage_blockers,
        tuple(x for x in planning.plan.check_ids if x not in AVAILABLE_CHECKS),
        started,
        reason,
        checks,
    )


def collect_approved_project_evidence(
    request: PreparedProjectEvidence,
    *,
    authorization: ProjectEvidenceAuthorization | None = None,
) -> ProjectEvidenceReport:
    """Recheck bounded static hints and separately assess four checks."""
    if not isinstance(request, PreparedProjectEvidence):
        raise TypeError("Expected a prepared project evidence request.")
    if authorization is None:
        return _report(request, False, "authorization_required")
    if (
        type(authorization) is not ProjectEvidenceAuthorization
        or authorization.request is not request
        or authorization.approved is not True
    ):
        return _report(request, False, "authorization_mismatch_or_denied")
    try:
        intact = _seal(request) == request._seal
    except Exception:
        intact = False
    if not intact:
        return _report(request, False, "prepared_request_changed")

    discovery_id, coverage_id, policy_id, selection_id = PROJECT_IDS
    try:
        if request._project.resolve(strict=True) != request._project:
            raise ValueError("Project root changed.")
        fresh = discover_project(request._project)
        matches = fresh == request._discovery and propose_verification(fresh) == request._planning
    except Exception:
        return _report(
            request,
            True,
            "discovery_error",
            (CheckResult(discovery_id, ERROR, "static_discovery_error"),),
        )
    if not matches:
        return _report(
            request,
            True,
            "discovery_changed",
            (CheckResult(discovery_id, INCONCLUSIVE, "discovery_changed"),),
        )

    adequate = bool(fresh.sources) and fresh.complete and fresh.skipped_links == 0
    discovery_ok = adequate and authorization.discovery_confirmed is True
    discovery_result = CheckResult(
        discovery_id,
        PASS if discovery_ok else INCONCLUSIVE,
        "bounded_discovery_confirmed" if discovery_ok else "discovery_incomplete_or_unconfirmed",
    )

    frameworks = frozenset(fresh.frameworks)
    unavailable = set(request._planning.plan.check_ids) - AVAILABLE_CHECKS
    coverage_ok = (
        discovery_ok
        and authorization.scope_approved is True
        and tuple(fresh.frameworks) == request._confirmed_frameworks
        and bool(frameworks & SUPPORTED_FRAMEWORKS)
        and frameworks <= (SUPPORTED_FRAMEWORKS | UTILITY_FRAMEWORKS)
        and not request._planning.coverage_blockers
        and not unavailable
    )
    coverage_result = CheckResult(
        coverage_id,
        PASS if coverage_ok else INCONCLUSIVE,
        "supported_check_scope_confirmed"
        if coverage_ok
        else "coverage_limits_or_unconfirmed_scope",
    )

    policy_ok = authorization.scope_approved is True and authorization.policy_approved is True
    policy_result = CheckResult(
        policy_id,
        PASS if policy_ok else INCONCLUSIVE,
        "exact_policy_and_scope_approved" if policy_ok else "policy_or_scope_approval_required",
    )

    results = [discovery_result, coverage_result, policy_result]
    if selection_id in request._planning.plan.check_ids:
        selection_ok = (
            authorization.scope_approved is True and authorization.datasets_approved is True
        )
        results.append(
            CheckResult(
                selection_id,
                PASS if selection_ok else INCONCLUSIVE,
                "exact_in_memory_roles_approved"
                if selection_ok
                else "dataset_or_scope_approval_required",
            )
        )
    return _report(request, True, "project_evidence_collected", tuple(results))
