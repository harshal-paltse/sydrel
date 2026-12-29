"""Independently collect authorized evidence for actual tabular candidates."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field

import pandas as pd

from sydrel.core.types import ReferenceProfile, Severity
from sydrel.drift import DriftConfig
from sydrel.policy import ReliabilityPolicy
from sydrel.sdk import CheckBundle
from sydrel.verification.planning import PlanningReport
from sydrel.verification.tabular import (
    TABULAR_GATE_CHECK_ID,
    TabularGateEvidence,
    evaluate_tabular_gate,
)
from sydrel.verification.types import (
    CheckResult,
    VerificationOutcome,
    VerificationPlan,
    VerificationReport,
)

SCHEMA_CHECK = "data.schema"
QUALITY_CHECK = "data.quality"
DRIFT_CHECK = "data.drift"

TABULAR_EVIDENCE_PLAN = VerificationPlan(
    (SCHEMA_CHECK, QUALITY_CHECK, DRIFT_CHECK)
)

REQUIRED_PLAN_IDS = frozenset({
    "project.discovery",
    "project.coverage",
    "policy.approval",
    "data.selection",
    *TABULAR_EVIDENCE_PLAN.check_ids,
})

SUPPORTED_FRAMEWORKS = frozenset({"pandas", "scikit-learn"})

SCOPE = "actual_candidate_tabular_evidence"
VERSION = 1

PASS = VerificationOutcome.PASS
FAIL = VerificationOutcome.FAIL
WARN = VerificationOutcome.WARN
ERROR = VerificationOutcome.ERROR
INCONCLUSIVE = VerificationOutcome.INCONCLUSIVE


def _fingerprint(planning: PlanningReport) -> str:

    value = json.dumps(
        planning.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class EvidenceScope:

    plan_sha256: str
    model_name: str
    model_version: str
    rows: int
    columns: int
    reference_features: int

    def to_dict(self) -> dict[str, object]:

        return {
            "scope": SCOPE,
            "plan_sha256": self.plan_sha256,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "rows": self.rows,
            "columns": self.columns,
            "reference_features": self.reference_features,
        }


@dataclass(frozen=True, slots=True, eq=False)
class PreparedEvidenceCollection:
    """Isolated inputs, not execution permission."""

    scope: EvidenceScope

    _planning: PlanningReport = field(repr=False)
    _reference: ReferenceProfile = field(repr=False)
    _candidate: pd.DataFrame = field(repr=False)
    _policy: ReliabilityPolicy = field(repr=False)
    _y_pred: tuple | None = field(repr=False)
    _y_true: tuple | None = field(repr=False)
    _confidences: tuple | None = field(repr=False)


@dataclass(frozen=True, slots=True)
class EvidenceCollectionAuthorization:
    """Local explicit approval of the exact prepared evidence request.

    Not a signature, persistent credential or production authorization.
    Scenario-execution approval is not sufficient for this operation.
    """

    request: PreparedEvidenceCollection = field(repr=False)
    approved: bool


@dataclass(frozen=True, slots=True)
class IndependentCheckEvidence:

    result: CheckResult
    reason_code: str

    verified_rule_ids: tuple[str, ...] = ()
    missing_rule_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:

        return {
            "check_id": self.result.check_id,
            "outcome": self.result.outcome.value,
            "reason_code": self.reason_code,
            "verified_rule_ids": list(self.verified_rule_ids),
            "missing_rule_ids": list(self.missing_rule_ids),
        }


@dataclass(frozen=True, slots=True)
class EvidenceCollectionReport:

    scope: EvidenceScope
    plan: VerificationPlan
    pending_requirements: tuple[str, ...]
    coverage_blockers: tuple[str, ...]

    execution_started: bool
    reason_code: str

    checks: tuple[IndependentCheckEvidence, ...] = ()

    @property
    def tabular_outcome(self) -> VerificationOutcome:

        return VerificationReport(
            TABULAR_EVIDENCE_PLAN,
            tuple(item.result for item in self.checks),
        ).outcome

    @property
    def verification_report(self) -> VerificationReport:

        return VerificationReport(
            self.plan,
            tuple(item.result for item in self.checks),
        )

    def to_dict(self) -> dict[str, object]:

        return {
            "schema_version": VERSION,
            "scope": self.scope.to_dict(),
            "execution_started": self.execution_started,
            "reason_code": self.reason_code,
            "tabular_outcome": self.tabular_outcome.value,
            "project_acceptance_assessed": False,
            "pending_requirements": list(self.pending_requirements),
            "coverage_blockers": list(self.coverage_blockers),
            "checks": [item.to_dict() for item in self.checks],
            "verification_report": self.verification_report.to_dict(),
        }


def _check(
    check_id: str,
    outcome: VerificationOutcome,
    reason: str,
    verified: tuple[str, ...] = (),
    missing: tuple[str, ...] = (),
) -> IndependentCheckEvidence:

    return IndependentCheckEvidence(
        CheckResult(check_id, outcome, reason),
        reason,
        verified,
        missing,
    )


def _snapshot(data: pd.DataFrame) -> pd.DataFrame:

    for column in data.select_dtypes(include=["object"]).columns:

        if any(
            not pd.api.types.is_scalar(value)
            for value in data[column]
        ):
            raise ValueError(
                "Nested object-valued cells are not supported."
            )

    return data.copy(deep=True)


def _sequence(
    values: Sequence | None,
    rows: int,
) -> tuple | None:

    if values is None:
        return None

    if isinstance(values, (str, bytes)):
        raise TypeError("Expected row-aligned sequence evidence.")

    result = tuple(values)

    if len(result) != rows:
        raise ValueError("Sequence evidence is not row-aligned.")

    return deepcopy(result)


def _validate_inputs(
    reference: ReferenceProfile,
    candidate: pd.DataFrame,
    policy: ReliabilityPolicy,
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
        raise ValueError(
            "Expected a nonempty candidate with unique columns."
        )

    if not reference.features:
        raise ValueError("Reference has no feature contract.")

    if not all(
        isinstance(column, str)
        for column in candidate.columns
    ):
        raise ValueError("Expected string column names.")


def prepare_tabular_evidence_collection(
    planning: PlanningReport,
    reference: ReferenceProfile,
    candidate: pd.DataFrame,
    *,
    policy: ReliabilityPolicy,
    y_pred: Sequence | None = None,
    y_true: Sequence | None = None,
    confidences: Sequence[float] | None = None,
) -> PreparedEvidenceCollection:
    """Prepare an actual candidate snapshot without calling the engine."""

    if not isinstance(planning, PlanningReport):
        raise TypeError("Expected a PlanningReport.")

    _validate_inputs(reference, candidate, policy)

    plan_snapshot = deepcopy(planning)
    data = _snapshot(candidate)
    ref = reference.model_copy(deep=True)

    rows, columns = data.shape

    return PreparedEvidenceCollection(
        EvidenceScope(
            _fingerprint(plan_snapshot),
            ref.model_name,
            ref.model_version,
            rows,
            columns,
            len(ref.features),
        ),
        plan_snapshot,
        ref,
        data,
        policy.model_copy(deep=True),
        _sequence(y_pred, rows),
        _sequence(y_true, rows),
        _sequence(confidences, rows),
    )


@dataclass(frozen=True, slots=True)
class _Rule:

    rule_id: str
    metric: str
    operator: str
    action: str
    threshold: float | bool
    actual: float | bool
    enabled: bool = True


def _number(
    value: object,
    minimum: float,
    maximum: float = math.inf,
) -> bool:

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and minimum <= value <= maximum
    )


def _same(value: object, expected: float | bool) -> bool:

    if isinstance(expected, bool):
        return value is expected

    return _number(value, -math.inf) and value == expected


def _domain(metric: str, check_id: str) -> bool:

    if check_id == SCHEMA_CHECK:
        return metric == "quality.schema_valid"

    if check_id == QUALITY_CHECK:
        return (
            metric.startswith("quality.")
            and metric != "quality.schema_valid"
        )

    return metric.startswith(("drift.", "feature."))


def _rules_result(
    check_id: str,
    specs: tuple[_Rule, ...],
    bundle: CheckBundle,
    policy: ReliabilityPolicy,
) -> IndependentCheckEvidence:
    """Validate existing engine rule contracts and recorded outcomes."""

    verified: list[str] = []
    missing: list[str] = []

    failed = False
    warned = False

    known = {spec.rule_id for spec in specs}

    for spec in specs:

        matches = [
            item for item in bundle.gate.evaluations
            if item.rule_id == spec.rule_id
        ]

        if not spec.enabled:

            if matches:
                return _check(
                    check_id,
                    ERROR,
                    "disabled_rule_present",
                )

            missing.append(spec.rule_id)
            continue

        if not matches:
            missing.append(spec.rule_id)
            continue

        if len(matches) != 1:
            return _check(
                check_id,
                ERROR,
                "duplicate_rule_evidence",
            )

        item = matches[0]

        if (
            item.metric != spec.metric
            or item.operator != spec.operator
            or item.action != spec.action
            or not _same(item.actual_value, spec.actual)
            or not _same(item.threshold, spec.threshold)
        ):
            return _check(
                check_id,
                ERROR,
                "inconsistent_rule_evidence",
            )

        # Verify the recorded evaluation using the existing policy's
        # configured threshold. Do not introduce new reliability SLOs.

        expected = (
            spec.actual == spec.threshold
            if spec.operator == "eq"
            else spec.actual <= spec.threshold
        )

        if item.passed is not expected:
            return _check(
                check_id,
                ERROR,
                "inconsistent_rule_outcome",
            )

        verified.append(spec.rule_id)

        if item.passed is False:
            failed |= spec.action == "fail"
            warned |= spec.action == "warn"

    # Unknown or custom data rules are not silently ignored.

    unknown = any(
        _domain(item.metric, check_id)
        and item.rule_id not in known
        for item in bundle.gate.evaluations
    ) or any(
        rule.enabled and _domain(rule.metric, check_id)
        for rule in policy.custom_rules
    )

    ids = tuple(verified)
    absent = tuple(missing)

    if failed:
        return _check(
            check_id,
            FAIL,
            "blocking_rule_failed",
            ids,
            absent,
        )

    if missing or unknown:
        return _check(
            check_id,
            INCONCLUSIVE,
            "required_or_custom_evidence_unresolved",
            ids,
            absent,
        )

    if warned:
        return _check(
            check_id,
            WARN,
            "warning_rule_failed",
            ids,
        )

    return _check(
        check_id,
        PASS,
        "required_rules_passed",
        ids,
    )


def _quality_coverage(
    bundle: CheckBundle,
    features: set[str],
    rows: int,
) -> bool:

    quality = bundle.report.quality

    return (
        quality.row_count == rows
        and set(quality.feature_failures) == features
        and set(quality.null_rates) == features
        and all(
            type(value) is bool
            for value in quality.feature_failures.values()
        )
        and all(
            _number(value, 0, 1)
            for value in quality.null_rates.values()
        )
        and all(
            issue.feature in features
            for issue in quality.issues
        )
    )


def _schema_result(
    bundle: CheckBundle,
    policy: ReliabilityPolicy,
    features: set[str],
    candidate: pd.DataFrame,
) -> IndependentCheckEvidence:

    quality = bundle.report.quality

    if not _quality_coverage(
        bundle,
        features,
        len(candidate),
    ):
        return _check(
            SCHEMA_CHECK,
            INCONCLUSIVE,
            "schema_coverage_incomplete",
        )

    if type(quality.schema_valid) is not bool:
        return _check(
            SCHEMA_CHECK,
            ERROR,
            "invalid_schema_metric",
        )

    schema_issue = any(
        issue.issue_type in {
            "missing_column",
            "dtype_mismatch",
        }
        for issue in quality.issues
    )

    if quality.schema_valid is True and (
        schema_issue
        or not features.issubset(candidate.columns)
    ):
        return _check(
            SCHEMA_CHECK,
            ERROR,
            "inconsistent_schema_evidence",
        )

    if quality.schema_valid is False and not schema_issue:
        return _check(
            SCHEMA_CHECK,
            INCONCLUSIVE,
            "schema_issue_evidence_missing",
        )

    return _rules_result(
        SCHEMA_CHECK,
        (
            _Rule(
                "quality.schema_valid",
                "quality.schema_valid",
                "eq",
                "fail",
                True,
                quality.schema_valid,
                policy.quality.require_valid_schema,
            ),
        ),
        bundle,
        policy,
    )


def _quality_result(
    bundle: CheckBundle,
    policy: ReliabilityPolicy,
    features: set[str],
    rows: int,
) -> IndependentCheckEvidence:

    quality = bundle.report.quality

    if not _quality_coverage(bundle, features, rows):
        return _check(
            QUALITY_CHECK,
            INCONCLUSIVE,
            "quality_coverage_incomplete",
        )

    if not _number(quality.failure_score, 0, 1):
        return _check(
            QUALITY_CHECK,
            ERROR,
            "invalid_quality_metric",
        )

    critical = float(sum(
        issue.severity == Severity.CRITICAL
        for issue in quality.issues
    ))

    return _rules_result(
        QUALITY_CHECK,
        (
            _Rule(
                "quality.no_critical_issues",
                "quality.critical_issue_count",
                "eq",
                "fail",
                0.0,
                critical,
                policy.quality.fail_on_critical,
            ),
            _Rule(
                "quality.max_failure_fail",
                "quality.failure_score",
                "lte",
                "fail",
                policy.quality.max_failure_score_fail,
                quality.failure_score,
            ),
            _Rule(
                "quality.max_failure_warn",
                "quality.failure_score",
                "lte",
                "warn",
                policy.quality.max_failure_score_warn,
                quality.failure_score,
            ),
        ),
        bundle,
        policy,
    )


def _drift_result(
    bundle: CheckBundle,
    policy: ReliabilityPolicy,
    reference: ReferenceProfile,
    rows: int,
) -> IndependentCheckEvidence:

    drift = bundle.report.drift
    features = reference.features

    names = [item.feature for item in drift.features]

    if (
        len(names) != len(set(names))
        or drift.total_features != len(names)
    ):
        return _check(
            DRIFT_CHECK,
            ERROR,
            "inconsistent_drift_coverage",
        )

    if (
        set(names) != set(features)
        or drift.sample_count != rows
        or drift.warnings
    ):
        return _check(
            DRIFT_CHECK,
            INCONCLUSIVE,
            "drift_coverage_incomplete",
        )

    # Reuse the existing drift engine's default sample requirement.

    minimum = DriftConfig().min_samples

    for item in drift.features:

        ref = features[item.feature]

        if (
            item.details.get("skipped_reason") is not None
            or item.sample_count < minimum
            or item.sample_count > rows
            or ref.count < minimum
            or item.dtype != ref.dtype
        ):
            return _check(
                DRIFT_CHECK,
                INCONCLUSIVE,
                "drift_samples_inadequate",
            )

        if ref.dtype == "numeric" and (
            len(ref.sample_values) < minimum
            or len(ref.bin_edges) < 2
            or len(ref.bin_proportions) != len(ref.bin_edges) - 1
        ):
            return _check(
                DRIFT_CHECK,
                INCONCLUSIVE,
                "reference_drift_evidence_missing",
            )

        if (
            ref.dtype == "categorical"
            and not ref.category_proportions
        ):
            return _check(
                DRIFT_CHECK,
                INCONCLUSIVE,
                "reference_drift_evidence_missing",
            )

        if (
            not _number(item.psi, 0)
            or not _number(item.p_value, 0, 1)
            or not _number(item.statistic, 0)
            or not _number(item.effect_size, 0)
        ):
            return _check(
                DRIFT_CHECK,
                ERROR,
                "invalid_feature_drift_metric",
            )

    if (
        not _number(drift.drift_score, 0, 1)
        or set(drift.drifted_features) != {
            item.feature
            for item in drift.features
            if item.is_drifted
        }
    ):
        return _check(
            DRIFT_CHECK,
            ERROR,
            "inconsistent_drift_metrics",
        )

    max_psi = max(item.psi for item in drift.features)

    return _rules_result(
        DRIFT_CHECK,
        (
            _Rule(
                "drift.max_score_fail",
                "drift.score",
                "lte",
                "fail",
                policy.drift.max_drift_score_fail,
                drift.drift_score,
            ),
            _Rule(
                "drift.max_score_warn",
                "drift.score",
                "lte",
                "warn",
                policy.drift.max_drift_score_warn,
                drift.drift_score,
            ),
            _Rule(
                "drift.max_psi_fail",
                "drift.max_psi",
                "lte",
                "fail",
                policy.drift.max_feature_psi_fail,
                max_psi,
            ),
            _Rule(
                "drift.max_psi_warn",
                "drift.max_psi",
                "lte",
                "warn",
                policy.drift.max_feature_psi_warn,
                max_psi,
            ),
        ),
        bundle,
        policy,
    )


def _collect_checks(
    evidence: TabularGateEvidence,
    request: PreparedEvidenceCollection,
) -> tuple[IndependentCheckEvidence, ...]:

    def all_checks(outcome, reason):

        return tuple(
            _check(check_id, outcome, reason)
            for check_id in TABULAR_EVIDENCE_PLAN.check_ids
        )

    if not isinstance(evidence, TabularGateEvidence):
        return all_checks(ERROR, "invalid_adapter_evidence")

    if evidence.result.check_id != TABULAR_GATE_CHECK_ID:
        return all_checks(ERROR, "unexpected_adapter_check")

    observed = evidence.result.outcome

    if observed is ERROR:
        return all_checks(ERROR, "reliability_engine_error")

    if (
        observed is INCONCLUSIVE
        or not isinstance(evidence.bundle, CheckBundle)
    ):
        return all_checks(
            INCONCLUSIVE,
            "engine_evidence_unavailable",
        )

    bundle = evidence.bundle
    gate = bundle.gate

    status = getattr(gate.status, "value", gate.status)

    if (
        status != observed.value
        or gate.passed is not (observed in (PASS, WARN))
        or gate.exit_code != (1 if observed is FAIL else 0)
        or gate.policy_name != request._policy.name
        or bundle.report.model_name != request.scope.model_name
        or bundle.report.model_version != request.scope.model_version
    ):
        return all_checks(
            ERROR,
            "inconsistent_gate_identity",
        )

    if observed is PASS and any(
        item.passed is False
        for item in gate.evaluations
        if item.action in ("fail", "warn")
    ):
        return all_checks(
            ERROR,
            "inconsistent_aggregate_evidence",
        )

    features = set(request._reference.features)

    checks = (
        (
            SCHEMA_CHECK,
            lambda: _schema_result(
                bundle,
                request._policy,
                features,
                request._candidate,
            ),
        ),
        (
            QUALITY_CHECK,
            lambda: _quality_result(
                bundle,
                request._policy,
                features,
                request.scope.rows,
            ),
        ),
        (
            DRIFT_CHECK,
            lambda: _drift_result(
                bundle,
                request._policy,
                request._reference,
                request.scope.rows,
            ),
        ),
    )

    results = []

    for check_id, assess in checks:

        try:
            results.append(assess())

        except Exception:
            results.append(
                _check(
                    check_id,
                    ERROR,
                    "individual_evidence_error",
                )
            )

    return tuple(results)


def collect_approved_tabular_evidence(
    request: PreparedEvidenceCollection,
    *,
    authorization: EvidenceCollectionAuthorization | None = None,
) -> EvidenceCollectionReport:
    """Collect only separately approved actual-candidate evidence."""

    if not isinstance(request, PreparedEvidenceCollection):
        raise TypeError("Expected a prepared evidence collection request.")

    planning = request._planning

    def report(reason, *, started=False, checks=()):

        return EvidenceCollectionReport(
            request.scope,
            planning.plan,
            planning.pending_requirements,
            planning.coverage_blockers,
            started,
            reason,
            checks,
        )

    if not isinstance(
        authorization,
        EvidenceCollectionAuthorization,
    ):
        return report("authorization_required")

    if authorization.approved is not True:
        return report("authorization_not_granted")

    if authorization.request is not request:
        return report("authorization_scope_mismatch")

    if _fingerprint(planning) != request.scope.plan_sha256:
        return report("plan_scope_mismatch")

    if planning.coverage_blockers:
        return report("planning_coverage_blocked")

    frameworks = frozenset(planning.frameworks)

    if (
        not frameworks & SUPPORTED_FRAMEWORKS
        or frameworks - SUPPORTED_FRAMEWORKS - {"numpy"}
        or not REQUIRED_PLAN_IDS.issubset(
            planning.plan.check_ids
        )
    ):
        return report("unsupported_or_incomplete_plan")

    if (
        request._reference.model_name != request.scope.model_name
        or request._reference.model_version != request.scope.model_version
        or len(request._reference.features) != request.scope.reference_features
        or request._candidate.shape != (
            request.scope.rows,
            request.scope.columns,
        )
    ):
        return report("input_scope_mismatch")

    try:
        _validate_inputs(
            request._reference,
            request._candidate,
            request._policy,
        )

    except (TypeError, ValueError):
        return report("invalid_prepared_inputs")

    try:
        evidence = evaluate_tabular_gate(
            request._reference.model_copy(deep=True),
            _snapshot(request._candidate),
            policy=request._policy.model_copy(deep=True),
            y_pred=deepcopy(request._y_pred),
            y_true=deepcopy(request._y_true),
            confidences=deepcopy(request._confidences),
        )

        checks = _collect_checks(evidence, request)

        return report(
            "evidence_collection_completed",
            started=True,
            checks=checks,
        )

    except Exception:

        checks = tuple(
            _check(
                check_id,
                ERROR,
                "evidence_collection_error",
            )
            for check_id in TABULAR_EVIDENCE_PLAN.check_ids
        )

        return report(
            "evidence_collection_error",
            started=True,
            checks=checks,
        )
