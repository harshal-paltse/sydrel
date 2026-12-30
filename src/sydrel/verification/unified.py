"""Unified verification of one explicitly approved, bounded project scope."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

from sydrel.core.types import ReferenceProfile
from sydrel.policy import ReliabilityPolicy
from sydrel.verification import evidence as tab
from sydrel.verification import model_evidence as model
from sydrel.verification import project_evidence as project
from sydrel.verification.discovery import DiscoveryReport, discover_project
from sydrel.verification.planning import PlanningReport, propose_verification
from sydrel.verification.tabular import (
    TABULAR_GATE_CHECK_ID,
    TabularGateEvidence,
    evaluate_tabular_gate,
)
from sydrel.verification.types import (
    CheckResult,
    VerificationPlan,
    VerificationReport,
)
from sydrel.verification.types import VerificationOutcome as O

PROJECT_IDS = tuple(project.PROJECT_IDS)
DATA_IDS = tuple(tab.TABULAR_EVIDENCE_PLAN.check_ids)
MODEL_IDS = tuple(model.MODEL_PLAN.check_ids)
SUPPORTED = frozenset({"pandas", "scikit-learn", "numpy"})


@dataclass(frozen=True, slots=True, eq=False)
class PreparedUnifiedVerification:
    _project: project.PreparedProjectEvidence = field(repr=False)
    _model: model.PreparedModelEvidence | None = field(repr=False)
    _identity: model.RowIdentityContract | None = field(repr=False)
    _labels: tuple[int, ...] | None = field(repr=False)
    _predictions: tuple[int, ...] | None = field(repr=False)
    _confidences: tuple[float, ...] | None = field(repr=False)
    _seal: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class UnifiedVerificationAuthorization:
    """Local, request-bound approval, not a production credential."""

    request: PreparedUnifiedVerification = field(repr=False)
    approved: bool
    discovery_confirmed: bool = False
    scope_approved: bool = False
    policy_approved: bool = False
    datasets_approved: bool = False
    schema_approved: bool = False
    reference_approved: bool = False
    tabular_approved: bool = False
    row_binding_approved: bool = False
    split_approved: bool = False
    performance_approved: bool = False


@dataclass(frozen=True, slots=True)
class UnifiedVerificationReport:
    plan: VerificationPlan
    pending_requirements: tuple[str, ...]
    coverage_blockers: tuple[str, ...]
    collection_started: bool
    reason_code: str
    checks: tuple[CheckResult, ...] = ()
    resolved_requirements: tuple[str, ...] = ()
    component_coverage: O | None = None
    aggregate_gate_outcome: O | None = None
    tabular_evidence: tuple[tab.IndependentCheckEvidence, ...] = ()
    model_report: model.ModelEvidenceReport | None = None
    integrity_error: bool = False

    @property
    def mandatory_report(self) -> VerificationReport:
        """Check-only report; not the authoritative acceptance verdict."""
        return VerificationReport(self.plan, self.checks)

    @property
    def unresolved_requirements(self) -> tuple[str, ...]:
        return tuple(x for x in self.pending_requirements if x not in self.resolved_requirements)

    @property
    def outcome(self) -> O:
        observed = self.mandatory_report.outcome
        gate = self.aggregate_gate_outcome
        if self.integrity_error or observed is O.ERROR or gate is O.ERROR:
            return O.ERROR
        if observed is O.FAIL or gate is O.FAIL:
            return O.FAIL
        if (
            not self.collection_started
            or self.coverage_blockers
            or self.unresolved_requirements
            or gate is None
            or gate is O.INCONCLUSIVE
            or observed is O.INCONCLUSIVE
        ):
            return O.INCONCLUSIVE
        if observed is O.WARN or gate is O.WARN:
            return O.WARN
        return O.PASS if observed is O.PASS and gate is O.PASS else O.INCONCLUSIVE

    @property
    def accepted(self) -> bool:
        return self.outcome is O.PASS

    def to_dict(self) -> dict[str, object]:
        check_report = self.mandatory_report.to_dict()
        check_report["all_mandatory_checks_passed"] = check_report.pop("accepted")
        return {
            "schema_version": 1,
            "scope": "bounded_local_project_verification",
            "collection_started": self.collection_started,
            "reason_code": self.reason_code,
            "outcome": self.outcome.value,
            "accepted": self.accepted,
            "pending_requirements": list(self.pending_requirements),
            "resolved_requirements": list(self.resolved_requirements),
            "unresolved_requirements": list(self.unresolved_requirements),
            "coverage_blockers": list(self.coverage_blockers),
            "component_coverage": None
            if self.component_coverage is None
            else self.component_coverage.value,
            "aggregate_gate_outcome": None
            if self.aggregate_gate_outcome is None
            else self.aggregate_gate_outcome.value,
            "mandatory_checks": check_report,
            "tabular_evidence": [x.to_dict() for x in self.tabular_evidence],
            "model_evidence": None if self.model_report is None else self.model_report.to_dict(),
        }


def _seal(request: PreparedUnifiedVerification) -> str:
    p, m = request._project, request._model
    value = [
        project._seal(p),
        None if m is None else model._seal(m),
        model._plain(request._identity),
        model._plain(request._labels),
        model._plain(request._predictions),
        model._plain(request._confidences),
    ]
    raw = json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _signals_valid(labels, predictions, confidences, rows: int) -> None:
    if (labels is None) != (predictions is None):
        raise ValueError("Explicit binary labels and predictions must be paired.")
    for seq in (labels, predictions):
        if seq is not None and (
            type(seq) is not tuple
            or len(seq) != rows
            or any(type(x) is not int or x not in (0, 1) for x in seq)
        ):
            raise ValueError("Expected row-aligned binary signals.")
    if confidences is not None and (
        type(confidences) is not tuple
        or len(confidences) != rows
        or not all(
            type(x) in (int, float) and 0 <= x <= 1 and math.isfinite(x) for x in confidences
        )
    ):
        raise ValueError("Expected row-aligned finite confidences in [0, 1].")


def prepare_unified_verification(
    project_path: str | Path,
    discovery: DiscoveryReport,
    planning: PlanningReport,
    *,
    confirmed_frameworks: tuple[str, ...],
    policy: ReliabilityPolicy,
    reference: ReferenceProfile,
    candidate: pd.DataFrame,
    selection: project.DatasetSelection,
    split: model.SplitEvidence | None = None,
    performance: model.PerformanceEvidence | None = None,
    candidate_identity: model.RowIdentityContract | None = None,
    tabular_labels: tuple[int, ...] | None = None,
    tabular_predictions: tuple[int, ...] | None = None,
    confidences: tuple[float, ...] | None = None,
) -> PreparedUnifiedVerification:
    """Snapshot once; no discovery rescan, SDK check or metric execution."""
    p = project.prepare_project_evidence(
        project_path,
        discovery,
        planning,
        confirmed_frameworks=confirmed_frameworks,
        policy=policy,
        reference=reference,
        candidate=candidate,
        selection=selection,
    )
    needs_model = "scikit-learn" in planning.frameworks
    if candidate_identity is not None and type(candidate_identity) is not model.RowIdentityContract:
        raise TypeError("Expected an explicit RowIdentityContract.")
    if needs_model and (tabular_labels is not None or tabular_predictions is not None):
        raise ValueError("Model plans derive binary signals from approved model evidence.")
    if not needs_model and any(x is not None for x in (split, performance, candidate_identity)):
        raise ValueError("Unplanned model evidence is not permitted.")
    _signals_valid(tabular_labels, tabular_predictions, confidences, len(p._candidate))
    m = (
        model.prepare_model_evidence(p._planning, split=split, performance=performance)
        if needs_model
        else None
    )
    request = PreparedUnifiedVerification(
        p,
        m,
        deepcopy(candidate_identity),
        tabular_labels,
        tabular_predictions,
        confidences,
        "",
    )
    return replace(request, _seal=_seal(request))


def _intact(request: PreparedUnifiedVerification) -> bool:
    try:
        p, m = request._project, request._model
        return (
            project._seal(p) == p._seal
            and (m is None or (model._seal(m) == m._seal and m._planning == p._planning))
            and _seal(request) == request._seal
        )
    except Exception:
        return False


def _supported(request: PreparedUnifiedVerification) -> bool:
    p = request._project._planning
    frameworks = set(p.frameworks)
    expected = {*PROJECT_IDS, *DATA_IDS}
    if request._model is not None:
        expected.update(MODEL_IDS)
    return (
        bool(frameworks & {"pandas", "scikit-learn"})
        and frameworks <= SUPPORTED
        and not p.coverage_blockers
        and set(p.plan.check_ids) == expected
        and (("scikit-learn" in frameworks) == (request._model is not None))
    )


def _binding_ok(request: PreparedUnifiedVerification) -> bool:
    """A caller-approved candidate index is the exact evaluation row identity."""
    m = request._model
    if m is None:
        return True
    try:
        identity = request._identity
        rows = tuple(request._project._candidate.index.tolist())
        if not model._ids_valid(identity, rows) or len(set(rows)) != len(rows):
            return False
        if m._split is not None and (
            m._split.identity != identity or m._split.evaluation_ids != rows
        ):
            return False
        if m._performance is not None:
            ev, candidate = m._performance.evaluation, m._performance.candidate
            if (
                ev.identity != identity
                or ev.row_ids != rows
                or candidate.model_id != request._project._reference.model_version
            ):
                return False
        return True
    except Exception:
        return False


def _extract(report, expected_type, planning, allowed: tuple[str, ...]):
    """Only internally collected, plan-matched, unique expected check results."""
    if (
        type(report) is not expected_type
        or report.plan != planning.plan
        or report.pending_requirements != planning.pending_requirements
        or report.coverage_blockers != planning.coverage_blockers
    ):
        raise ValueError("Component report scope mismatch.")
    checks = report.checks
    if (
        type(checks) is not tuple
        or any(type(x) is not CheckResult for x in checks)
        or (checks and report.collection_started is not True)
    ):
        raise ValueError("Invalid component results.")
    VerificationReport(VerificationPlan(allowed), checks)
    return checks


def _integrated_coverage(request, authorization, original, checks):
    """Re-establish availability, not performance, of the integrated adapters."""
    p = request._project
    prior = checks.get("project.coverage")
    discovery = checks.get("project.discovery")
    if prior is None or discovery is None:
        return prior
    if prior.outcome in (O.ERROR, O.FAIL, O.WARN):
        return prior
    model_ids = MODEL_IDS if request._model is not None else ()
    prior_expected = (
        prior.outcome is O.INCONCLUSIVE and prior.summary == "coverage_limits_or_unconfirmed_scope"
        if model_ids
        else prior.outcome is O.PASS
    )
    available = (
        discovery.outcome is O.PASS
        and authorization.scope_approved is True
        and _supported(request)
        and prior_expected
        and p._confirmed_frameworks == tuple(p._planning.frameworks)
        and set(original.unavailable_check_ids) == set(model_ids)
    )
    return CheckResult(
        "project.coverage",
        O.PASS if available else O.INCONCLUSIVE,
        "integrated_check_availability_confirmed"
        if available
        else "integrated_coverage_unresolved",
    )


def _tabular_run(request, authorization):
    """One approved gate; reuse 6B's independent validators on that same bundle."""
    p, m = request._project, request._model
    labels, predictions = request._labels, request._predictions
    if (
        m is not None
        and m._performance is not None
        and authorization.row_binding_approved is True
        and authorization.performance_approved is True
    ):
        perf = m._performance
        split = m._split if authorization.split_approved is True else None
        if (
            model._performance_issue(perf, split) is None
            and perf.evaluation.task == "binary_classification"
        ):
            labels = perf.evaluation.labels
            predictions = perf.candidate.predictions
    prepared = tab.prepare_tabular_evidence_collection(
        p._planning,
        p._reference,
        p._candidate,
        policy=p._policy,
        y_pred=predictions,
        y_true=labels,
        confidences=request._confidences,
    )
    if (
        type(prepared) is not tab.PreparedEvidenceCollection
        or prepared._planning != p._planning
        or prepared.scope.plan_sha256 != tab._fingerprint(p._planning)
        or prepared.scope.model_name != p._reference.model_name
        or prepared.scope.model_version != p._reference.model_version
        or prepared.scope.reference_features != len(p._reference.features)
        or (prepared.scope.rows, prepared.scope.columns) != p._candidate.shape
        or prepared._reference.model_dump(mode="json") != p._reference.model_dump(mode="json")
        or prepared._policy.model_dump(mode="json") != p._policy.model_dump(mode="json")
        or prepared._y_true != labels
        or prepared._y_pred != predictions
        or prepared._confidences != request._confidences
    ):
        raise ValueError("Prepared tabular scope mismatch.")
    pd.testing.assert_frame_equal(prepared._candidate, p._candidate, check_exact=True)
    raw = evaluate_tabular_gate(
        prepared._reference.model_copy(deep=True),
        prepared._candidate.copy(deep=True),
        policy=prepared._policy.model_copy(deep=True),
        y_pred=predictions,
        y_true=labels,
        confidences=request._confidences,
    )
    if (
        type(raw) is not TabularGateEvidence
        or type(raw.result) is not CheckResult
        or raw.result.check_id != TABULAR_GATE_CHECK_ID
    ):
        raise ValueError("Unexpected aggregate gate evidence.")
    items = tab._collect_checks(raw, prepared)
    if type(items) is not tuple or any(type(x) is not tab.IndependentCheckEvidence for x in items):
        raise ValueError("Unexpected tabular check evidence.")
    checks = tuple(x.result for x in items)
    report = VerificationReport(VerificationPlan(DATA_IDS), checks)
    if report.missing_check_ids or any(type(x) is not CheckResult for x in checks):
        raise ValueError("Incomplete tabular check evidence.")
    return raw.result.outcome, items


def _resolved(planning, checks, authorization, model_report):
    outcomes = {x.check_id: x.outcome for x in checks}

    def passed(name: str) -> bool:
        return outcomes.get(name) is O.PASS

    selection = passed("data.selection") and authorization.scope_approved is True
    split_measured = (
        model_report is not None
        and model_report.split_counts is not None
        and outcomes.get(model.SPLIT_ID) in (O.PASS, O.FAIL)
    )
    performance_measured = (
        model_report is not None
        and bool(model_report.metrics)
        and outcomes.get(model.PERFORMANCE_ID) in (O.PASS, O.FAIL)
    )
    fulfilled = {
        "confirm_discovery_hints": passed("project.discovery"),
        "approve_verification_scope": passed("project.discovery")
        and authorization.scope_approved is True,
        "approve_reliability_policy": passed("policy.approval"),
        "establish_execution_adapter_availability": passed("project.coverage"),
        "select_candidate_dataset_and_roles": selection,
        "approve_dataset_schema": selection and authorization.schema_approved is True,
        "approve_reference_profile": selection and authorization.reference_approved is True,
        "provide_evaluation_split_evidence": split_measured,
        "define_overlap_identity": split_measured and authorization.row_binding_approved is True,
        "approve_baseline_model_metrics": performance_measured
        and authorization.performance_approved is True,
    }
    return tuple(x for x in planning.pending_requirements if fulfilled.get(x, False))


def verify_approved_project(
    request: PreparedUnifiedVerification,
    *,
    authorization: UnifiedVerificationAuthorization | None = None,
) -> UnifiedVerificationReport:
    """Collect only authorized actual evidence and derive bounded acceptance."""
    if type(request) is not PreparedUnifiedVerification:
        raise TypeError("Expected a PreparedUnifiedVerification.")
    planning = request._project._planning
    checks: dict[str, CheckResult] = {}
    started = False
    coverage = None
    gate = None
    items = ()
    model_report = None

    def finish(reason, error=False):
        ordered = tuple(checks[x] for x in planning.plan.check_ids if x in checks)
        resolved = (
            _resolved(planning, ordered, authorization, model_report)
            if (
                type(authorization) is UnifiedVerificationAuthorization
                and authorization.request is request
                and authorization.approved is True
            )
            else ()
        )
        return UnifiedVerificationReport(
            planning.plan,
            planning.pending_requirements,
            planning.coverage_blockers,
            started,
            reason,
            ordered,
            resolved,
            coverage,
            gate,
            items,
            model_report,
            error,
        )

    if authorization is None:
        return finish("authorization_required")
    if (
        type(authorization) is not UnifiedVerificationAuthorization
        or authorization.request is not request
        or authorization.approved is not True
    ):
        return finish("authorization_mismatch_or_denied")
    if not _intact(request):
        return finish("prepared_request_changed")
    if not _supported(request):
        return finish("unsupported_or_incomplete_scope")
    if (
        request._model is not None
        and authorization.row_binding_approved is True
        and not _binding_ok(request)
    ):
        return finish("cross_evidence_scope_mismatch")

    try:
        p = request._project
        started = True
        original = project.collect_approved_project_evidence(
            p,
            authorization=project.ProjectEvidenceAuthorization(
                p,
                approved=True,
                discovery_confirmed=authorization.discovery_confirmed,
                scope_approved=authorization.scope_approved,
                policy_approved=authorization.policy_approved,
                datasets_approved=authorization.datasets_approved,
            ),
        )
        checks.update(
            (x.check_id, x)
            for x in _extract(
                original,
                project.ProjectEvidenceReport,
                planning,
                PROJECT_IDS,
            )
        )
        prior = checks.get("project.coverage")
        coverage = None if prior is None else prior.outcome
        integrated = _integrated_coverage(request, authorization, original, checks)
        if integrated is not None:
            checks[integrated.check_id] = integrated

        if not all(x in checks and checks[x].outcome is O.PASS for x in PROJECT_IDS):
            return finish("project_requirements_blocked")
        if not _intact(request):
            return finish("prepared_request_changed", True)

        if (
            authorization.tabular_approved is True
            and authorization.schema_approved is True
            and authorization.reference_approved is True
        ):
            try:
                gate, items = _tabular_run(request, authorization)
                checks.update((x.result.check_id, x.result) for x in items)
            except Exception:
                gate = O.ERROR
                items = ()
                checks.update(
                    (x, CheckResult(x, O.ERROR, "tabular_evidence_error")) for x in DATA_IDS
                )

        if not _intact(request):
            return finish("prepared_request_changed", True)

        m = request._model
        if m is not None and authorization.row_binding_approved is True:
            collected_model = model.collect_approved_model_evidence(
                m,
                authorization=model.ModelEvidenceAuthorization(
                    m,
                    approved=True,
                    split_approved=authorization.split_approved,
                    performance_approved=authorization.performance_approved,
                ),
            )
            model_checks = _extract(collected_model, model.ModelEvidenceReport, planning, MODEL_IDS)
            model_report = collected_model
            checks.update((x.check_id, x) for x in model_checks)
        if not _intact(request):
            return finish("prepared_request_changed", True)
        # Confirm bounded discovery again after authorized evidence collection.
        try:
            if p._project.resolve(strict=True) != p._project:
                raise ValueError("Project scope changed.")
            fresh = discover_project(p._project)
            unchanged = fresh == p._discovery and propose_verification(fresh) == planning
        except Exception:
            checks["project.discovery"] = CheckResult(
                "project.discovery",
                O.ERROR,
                "final_discovery_error",
            )
            return finish("final_discovery_error", True)
        if not unchanged:
            checks["project.discovery"] = CheckResult(
                "project.discovery",
                O.INCONCLUSIVE,
                "discovery_changed_during_collection",
            )
            checks["project.coverage"] = CheckResult(
                "project.coverage",
                O.INCONCLUSIVE,
                "integrated_coverage_unresolved",
            )
            return finish("discovery_changed_during_collection")
        return finish("unified_evidence_collected")
    except Exception:
        return finish("component_evidence_error", True)
