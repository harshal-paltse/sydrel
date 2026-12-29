"""Authorized model evidence from explicit in-memory identities and predictions."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

from sydrel.verification.planning import PlanningReport
from sydrel.verification.types import (
    CheckResult,
    VerificationOutcome,
    VerificationPlan,
    VerificationReport,
)

SPLIT_ID = "model.split_overlap"
PERFORMANCE_ID = "model.performance_regression"
MODEL_PLAN = VerificationPlan((SPLIT_ID, PERFORMANCE_ID))
REQUIRED_IDS = frozenset(
    {
        "project.discovery",
        "project.coverage",
        "policy.approval",
        "data.selection",
        "data.schema",
        "data.quality",
        "data.drift",
        SPLIT_ID,
        PERFORMANCE_ID,
    }
)
PASS = VerificationOutcome.PASS
FAIL = VerificationOutcome.FAIL
ERROR = VerificationOutcome.ERROR
INCONCLUSIVE = VerificationOutcome.INCONCLUSIVE
METRICS = {
    "accuracy": ("binary_classification", "higher"),
    "f1": ("binary_classification", "higher"),
    "mae": ("regression", "lower"),
    "rmse": ("regression", "lower"),
}
RowID = str | int
Value = int | float


@dataclass(frozen=True, slots=True)
class RowIdentityContract:
    """Caller-defined exact identity; no equivalence or provenance inference."""

    definition: str
    kind: str


@dataclass(frozen=True, slots=True)
class SplitEvidence:
    identity: RowIdentityContract
    training_ids: tuple[RowID, ...]
    evaluation_ids: tuple[RowID, ...]


@dataclass(frozen=True, slots=True)
class LabeledEvaluation:
    identity: RowIdentityContract
    protocol_id: str
    task: str
    row_ids: tuple[RowID, ...]
    labels: tuple[Value, ...]


@dataclass(frozen=True, slots=True)
class PredictionEvidence:
    model_id: str
    protocol_id: str
    row_ids: tuple[RowID, ...]
    predictions: tuple[Value, ...]


@dataclass(frozen=True, slots=True)
class MetricThreshold:
    """Nonnegative absolute degradation; optional directional absolute bound."""

    metric: str
    max_degradation: Value
    absolute_bound: Value | None = None


@dataclass(frozen=True, slots=True)
class PerformanceEvidence:
    evaluation: LabeledEvaluation
    baseline: PredictionEvidence
    candidate: PredictionEvidence
    thresholds: tuple[MetricThreshold, ...]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedModelEvidence:
    _planning: PlanningReport = field(repr=False)
    _split: SplitEvidence | None = field(repr=False)
    _performance: PerformanceEvidence | None = field(repr=False)
    _seal: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class ModelEvidenceAuthorization:
    """Local approval of this exact request; not a signature or credential."""

    request: PreparedModelEvidence = field(repr=False)
    approved: bool
    split_approved: bool = False
    performance_approved: bool = False


@dataclass(frozen=True, slots=True)
class MetricMeasurement:
    metric: str
    direction: str
    baseline: str
    candidate: str
    degradation: str
    max_degradation: str
    absolute_bound: str | None
    outcome: VerificationOutcome

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "outcome": self.outcome.value}


@dataclass(frozen=True, slots=True)
class ModelEvidenceReport:
    plan: VerificationPlan
    pending_requirements: tuple[str, ...]
    coverage_blockers: tuple[str, ...]
    collection_started: bool
    reason_code: str
    checks: tuple[CheckResult, ...] = ()
    split_counts: tuple[int, int, int] | None = None
    metrics: tuple[MetricMeasurement, ...] = ()

    @property
    def model_outcome(self) -> VerificationOutcome:
        return VerificationReport(MODEL_PLAN, self.checks).outcome

    @property
    def verification_report(self) -> VerificationReport:
        return VerificationReport(self.plan, self.checks)

    def to_dict(self) -> dict[str, object]:
        counts = self.split_counts
        return {
            "schema_version": 1,
            "collection_started": self.collection_started,
            "reason_code": self.reason_code,
            "model_outcome": self.model_outcome.value,
            "project_acceptance_assessed": False,
            "pending_requirements": list(self.pending_requirements),
            "coverage_blockers": list(self.coverage_blockers),
            "split_counts": None
            if counts is None
            else {
                "training_rows": counts[0],
                "evaluation_rows": counts[1],
                "overlap_identities": counts[2],
            },
            "metrics": [metric.to_dict() for metric in self.metrics],
            "verification_report": self.verification_report.to_dict(),
        }


_INPUT_TYPES = (
    RowIdentityContract,
    SplitEvidence,
    LabeledEvaluation,
    PredictionEvidence,
    MetricThreshold,
    PerformanceEvidence,
)


def _plain(value: object) -> object:
    """Snapshot contract: only frozen input records, tuples, plain scalars."""
    if type(value) in _INPUT_TYPES:
        return [
            "record",
            type(value).__name__,
            [_plain(getattr(value, name)) for name in value.__dataclass_fields__],
        ]
    if type(value) is tuple:
        return ["tuple", [_plain(x) for x in value]]
    if type(value) is float:
        return ["float", value.hex()]
    if type(value) is int:
        if value.bit_length() > 1024:
            raise ValueError("Integer input exceeds the supported range.")
        return ["int", str(value)]
    if type(value) in (str, bool) or value is None:
        return [type(value).__name__, value]
    raise TypeError("Expected immutable model evidence using plain scalars.")


def _seal(request: PreparedModelEvidence) -> str:
    value = [
        request._planning.to_dict(),
        _plain(request._split),
        _plain(request._performance),
    ]
    raw = json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def prepare_model_evidence(
    planning: PlanningReport,
    *,
    split: SplitEvidence | None = None,
    performance: PerformanceEvidence | None = None,
) -> PreparedModelEvidence:
    """Prepare only; no metric calculation or model execution."""
    if not isinstance(planning, PlanningReport):
        raise TypeError("Expected a PlanningReport.")
    if not REQUIRED_IDS <= set(planning.plan.check_ids):
        raise ValueError("Expected the complete model-verification plan.")
    if split is not None and type(split) is not SplitEvidence:
        raise TypeError("Expected SplitEvidence.")
    if performance is not None and type(performance) is not PerformanceEvidence:
        raise TypeError("Expected PerformanceEvidence.")
    _plain(split)
    _plain(performance)
    request = PreparedModelEvidence(
        deepcopy(planning),
        deepcopy(split),
        deepcopy(performance),
        "",
    )
    return replace(request, _seal=_seal(request))


def _label(value: object) -> bool:
    return type(value) is str and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value))


def _ids_valid(contract: object, ids: object) -> bool:
    if (
        type(contract) is not RowIdentityContract
        or not _label(contract.definition)
        or contract.kind not in ("string", "integer")
        or type(ids) is not tuple
        or not ids
    ):
        return False
    if contract.kind == "integer":
        return all(type(x) is int and -(2**63) <= x < 2**63 for x in ids)
    return all(
        type(x) is str
        and 0 < len(x) <= 512
        and x == x.strip()
        and all(ord(c) >= 32 and ord(c) != 127 for c in x)
        for x in ids
    )


def _check_split(
    split: SplitEvidence | None,
) -> tuple[CheckResult, tuple[int, int, int] | None]:
    if split is None:
        return CheckResult(SPLIT_ID, INCONCLUSIVE, "split_evidence_missing"), None
    if not (
        _ids_valid(split.identity, split.training_ids)
        and _ids_valid(split.identity, split.evaluation_ids)
    ):
        return CheckResult(SPLIT_ID, INCONCLUSIVE, "invalid_or_empty_identity"), None
    train, evaluation = set(split.training_ids), set(split.evaluation_ids)
    overlap = len(train & evaluation)
    counts = (len(split.training_ids), len(split.evaluation_ids), overlap)
    if overlap:
        return CheckResult(SPLIT_ID, FAIL, "exact_identity_overlap_detected"), counts
    if len(train) != counts[0] or len(evaluation) != counts[1]:
        return CheckResult(SPLIT_ID, INCONCLUSIVE, "nonunique_identity"), counts
    return CheckResult(SPLIT_ID, PASS, "no_exact_identity_overlap"), counts


def _numeric(value: object) -> bool:
    return type(value) in (int, float) and Decimal(str(value)).is_finite()


def _values_valid(task: str, values: object, rows: int) -> bool:
    if type(values) is not tuple or len(values) != rows:
        return False
    if task == "binary_classification":
        return all(type(x) is int and x in (0, 1) for x in values)
    return task == "regression" and all(_numeric(x) for x in values)


def _score(metric: str, labels: tuple, predictions: tuple) -> Decimal:
    n = Decimal(len(labels))
    pairs = tuple(zip(labels, predictions, strict=True))
    if metric == "accuracy":
        return Decimal(sum(a == b for a, b in pairs)) / n
    if metric == "f1":
        tp = sum(a == b == 1 for a, b in pairs)
        fp = sum(a == 0 and b == 1 for a, b in pairs)
        fn = sum(a == 1 and b == 0 for a, b in pairs)
        return Decimal(2 * tp) / Decimal(2 * tp + fp + fn)
    errors = tuple(abs(Decimal(str(a)) - Decimal(str(b))) for a, b in pairs)
    if metric == "mae":
        return sum(errors, Decimal(0)) / n
    if metric == "rmse":
        return (sum((x * x for x in errors), Decimal(0)) / n).sqrt()
    raise ValueError("Unsupported metric.")


def _measure(
    limit: MetricThreshold, task: str, labels: tuple, baseline: tuple, candidate: tuple
) -> MetricMeasurement:
    expected_task, direction = METRICS[limit.metric]
    if expected_task != task:
        raise ValueError("Incompatible metric.")
    with localcontext(Context(prec=50, rounding=ROUND_HALF_EVEN)):
        allowed = Decimal(str(limit.max_degradation))
        bound = None if limit.absolute_bound is None else Decimal(str(limit.absolute_bound))
        base = _score(limit.metric, labels, baseline)
        new = _score(limit.metric, labels, candidate)
        loss = max(Decimal(0), base - new if direction == "higher" else new - base)
        bound_ok = bound is None or (new >= bound if direction == "higher" else new <= bound)
        passed = loss <= allowed and bound_ok
        return MetricMeasurement(
            limit.metric,
            direction,
            str(base),
            str(new),
            str(loss),
            str(allowed),
            None if bound is None else str(bound),
            PASS if passed else FAIL,
        )


def _performance_issue(evidence: PerformanceEvidence, split: SplitEvidence | None) -> str | None:
    ev, base, new = evidence.evaluation, evidence.baseline, evidence.candidate
    if (
        type(ev) is not LabeledEvaluation
        or type(base) is not PredictionEvidence
        or type(new) is not PredictionEvidence
    ):
        return "evaluation_evidence_incomplete"
    if not (
        _label(ev.protocol_id)
        and _label(base.model_id)
        and _label(new.model_id)
        and base.model_id != new.model_id
        and base.protocol_id == new.protocol_id == ev.protocol_id
    ):
        return "evaluation_protocol_or_model_mismatch"
    if (
        not _ids_valid(ev.identity, ev.row_ids)
        or len(set(ev.row_ids)) != len(ev.row_ids)
        or not _ids_valid(ev.identity, base.row_ids)
        or not _ids_valid(ev.identity, new.row_ids)
        or base.row_ids != ev.row_ids
        or new.row_ids != ev.row_ids
    ):
        return "evaluation_rows_mismatch"
    if split is not None and (split.identity != ev.identity or split.evaluation_ids != ev.row_ids):
        return "split_evaluation_mismatch"
    if not all(
        _values_valid(ev.task, values, len(ev.row_ids))
        for values in (
            ev.labels,
            base.predictions,
            new.predictions,
        )
    ):
        return "invalid_labels_or_predictions"
    if ev.task == "binary_classification" and set(ev.labels) != {0, 1}:
        return "binary_label_coverage_incomplete"
    limits = evidence.thresholds
    if (
        type(limits) is not tuple
        or not limits
        or any(type(x) is not MetricThreshold or type(x.metric) is not str for x in limits)
    ):
        return "metric_contract_incomplete"
    if len({x.metric for x in limits}) != len(limits):
        return "duplicate_metric"
    for limit in limits:
        if limit.metric not in METRICS or METRICS[limit.metric][0] != ev.task:
            return "unsupported_or_incompatible_metric"
        values = (
            (limit.max_degradation,)
            if limit.absolute_bound is None
            else (
                limit.max_degradation,
                limit.absolute_bound,
            )
        )
        if not all(_numeric(x) and x >= 0 for x in values):
            return "invalid_metric_threshold"
        if ev.task == "binary_classification" and any(x > 1 for x in values):
            return "invalid_metric_threshold"
    return None


def _check_performance(
    evidence: PerformanceEvidence | None,
    split: SplitEvidence | None,
) -> tuple[CheckResult, tuple[MetricMeasurement, ...]]:
    if evidence is None:
        return CheckResult(PERFORMANCE_ID, INCONCLUSIVE, "performance_evidence_missing"), ()
    issue = _performance_issue(evidence, split)
    if issue:
        return CheckResult(PERFORMANCE_ID, INCONCLUSIVE, issue), ()
    ev = evidence.evaluation
    measurements = tuple(
        _measure(
            limit, ev.task, ev.labels, evidence.baseline.predictions, evidence.candidate.predictions
        )
        for limit in sorted(evidence.thresholds, key=lambda x: x.metric)
    )
    failed = any(x.outcome is FAIL for x in measurements)
    return CheckResult(
        PERFORMANCE_ID,
        FAIL if failed else PASS,
        "performance_threshold_exceeded" if failed else "performance_within_limits",
    ), measurements


def _report(
    request: PreparedModelEvidence,
    started: bool,
    reason: str,
    checks: tuple[CheckResult, ...] = (),
    counts: tuple[int, int, int] | None = None,
    metrics: tuple[MetricMeasurement, ...] = (),
) -> ModelEvidenceReport:
    plan = request._planning
    return ModelEvidenceReport(
        plan.plan,
        plan.pending_requirements,
        plan.coverage_blockers,
        started,
        reason,
        checks,
        counts,
        metrics,
    )


def collect_approved_model_evidence(
    request: PreparedModelEvidence,
    *,
    authorization: ModelEvidenceAuthorization | None = None,
) -> ModelEvidenceReport:
    if type(request) is not PreparedModelEvidence:
        raise TypeError("Expected a PreparedModelEvidence.")
    if authorization is None:
        return _report(request, False, "authorization_required")
    if (
        type(authorization) is not ModelEvidenceAuthorization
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
    planning = request._planning
    if (
        planning.coverage_blockers
        or "scikit-learn" not in planning.frameworks
        or not set(planning.frameworks) <= {"pandas", "numpy", "scikit-learn"}
    ):
        return _report(request, False, "planning_coverage_blocked")

    counts = None
    metrics = ()
    if authorization.split_approved is True:
        try:
            split_result, counts = _check_split(request._split)
        except Exception:
            split_result = CheckResult(SPLIT_ID, ERROR, "split_evidence_error")
    else:
        split_result = CheckResult(SPLIT_ID, INCONCLUSIVE, "split_approval_required")
    if authorization.performance_approved is True:
        try:
            approved_split = request._split if authorization.split_approved is True else None
            performance_result, metrics = _check_performance(request._performance, approved_split)
        except Exception:
            performance_result = CheckResult(PERFORMANCE_ID, ERROR, "performance_evidence_error")
    else:
        performance_result = CheckResult(
            PERFORMANCE_ID,
            INCONCLUSIVE,
            "performance_approval_required",
        )
    return _report(
        request,
        True,
        "model_evidence_collected",
        (split_result, performance_result),
        counts,
        metrics,
    )
