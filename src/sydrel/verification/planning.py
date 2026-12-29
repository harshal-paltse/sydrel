"""Generate non-executing ML reliability verification proposals."""

from __future__ import annotations

from dataclasses import dataclass

from sydrel.verification.discovery import DiscoveryReport
from sydrel.verification.types import VerificationPlan

PLANNING_SCHEMA_VERSION = 1

_SUPPORTED_PLANNING_FRAMEWORKS = frozenset({
    "pandas",
    "scikit-learn",
})

_UTILITY_FRAMEWORKS = frozenset({"numpy"})


@dataclass(frozen=True, slots=True)
class CheckProposal:
    """A proposed mandatory check and its evidence requirements."""

    check_id: str
    description: str
    evidence_required: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "check_id": self.check_id,
            "description": self.description,
            "evidence_required": list(self.evidence_required),
        }


@dataclass(frozen=True, slots=True)
class PlanningReport:
    """A proposed plan, without execution or acceptance authority."""

    frameworks: tuple[str, ...]
    dataset_candidates: tuple[str, ...]
    entrypoint_candidates: tuple[str, ...]
    checks: tuple[CheckProposal, ...]
    coverage_blockers: tuple[str, ...]
    pending_requirements: tuple[str, ...]

    @property
    def plan(self) -> VerificationPlan:
        """Return the mandatory check IDs, not execution permission."""

        return VerificationPlan(tuple(
            check.check_id for check in self.checks
        ))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": PLANNING_SCHEMA_VERSION,
            "stage": "proposal",
            "execution_authorized": False,
            "frameworks": list(self.frameworks),
            "dataset_candidates": list(self.dataset_candidates),
            "entrypoint_candidates": list(
                self.entrypoint_candidates
            ),
            "coverage_blockers": list(self.coverage_blockers),
            "pending_requirements": list(
                self.pending_requirements
            ),
            "mandatory_check_ids": list(self.plan.check_ids),
            "checks": [
                check.to_dict() for check in self.checks
            ],
        }


_PROJECT_CHECKS = (
    CheckProposal(
        check_id="project.discovery",
        description="Establish adequate project discovery evidence.",
        evidence_required=("discovery_report",),
    ),
    CheckProposal(
        check_id="project.coverage",
        description=(
            "Establish supported framework and verification coverage."
        ),
        evidence_required=(
            "confirmed_frameworks",
            "supported_checks",
            "coverage_limitations",
        ),
    ),
    CheckProposal(
        check_id="policy.approval",
        description="Approve the verification acceptance contract.",
        evidence_required=(
            "approved_reliability_policy",
            "approved_verification_scope",
        ),
    ),
)

_DATA_CHECKS = (
    CheckProposal(
        check_id="data.selection",
        description=(
            "Confirm dataset paths, roles and permitted input scope."
        ),
        evidence_required=(
            "approved_candidate_dataset",
            "dataset_roles",
        ),
    ),
    CheckProposal(
        check_id="data.schema",
        description="Validate candidate data against its schema.",
        evidence_required=(
            "candidate_dataset",
            "approved_schema_contract",
        ),
    ),
    CheckProposal(
        check_id="data.quality",
        description=(
            "Evaluate data integrity against the approved policy."
        ),
        evidence_required=(
            "candidate_dataset",
            "approved_quality_policy",
        ),
    ),
    CheckProposal(
        check_id="data.drift",
        description=(
            "Compare candidate data with an approved reference."
        ),
        evidence_required=(
            "approved_reference_profile",
            "candidate_dataset",
            "approved_drift_policy",
        ),
    ),
)

_MODEL_CHECKS = (
    CheckProposal(
        check_id="model.split_overlap",
        description=(
            "Check for detectable overlap between approved data splits."
        ),
        evidence_required=(
            "training_split",
            "evaluation_split",
            "approved_identity_definition",
        ),
    ),
    CheckProposal(
        check_id="model.performance_regression",
        description=(
            "Compare candidate model metrics with an approved baseline."
        ),
        evidence_required=(
            "candidate_evaluation",
            "approved_baseline_metrics",
            "approved_metric_thresholds",
            "comparable_evaluation_protocol",
        ),
    ),
)


def propose_verification(
    discovery: DiscoveryReport,
) -> PlanningReport:
    """Derive relevant check proposals from static discovery hints."""

    if not isinstance(discovery, DiscoveryReport):
        raise TypeError("Expected a DiscoveryReport.")

    frameworks = frozenset(discovery.frameworks)

    supported = frameworks & _SUPPORTED_PLANNING_FRAMEWORKS

    unsupported = (
        frameworks
        - _SUPPORTED_PLANNING_FRAMEWORKS
        - _UTILITY_FRAMEWORKS
    )

    blockers: list[str] = []

    if not discovery.complete:
        blockers.append("discovery_incomplete")

    if discovery.skipped_links:
        blockers.append("excluded_link_coverage_requires_review")

    if not supported:
        blockers.append("no_supported_planning_framework_detected")

    for framework in sorted(unsupported):
        blockers.append(f"unsupported_framework:{framework}")

    checks = list(_PROJECT_CHECKS)

    requirements = [
        "confirm_discovery_hints",
        "approve_verification_scope",
        "approve_reliability_policy",
        "establish_execution_adapter_availability",
    ]

    if supported:
        checks.extend(_DATA_CHECKS)

        requirements.extend((
            "select_candidate_dataset_and_roles",
            "approve_dataset_schema",
            "approve_reference_profile",
        ))

        if not discovery.dataset_references:
            requirements.append("provide_missing_dataset_reference")

    if "scikit-learn" in supported:
        checks.extend(_MODEL_CHECKS)

        requirements.extend((
            "provide_evaluation_split_evidence",
            "define_overlap_identity",
            "approve_baseline_model_metrics",
        ))

    return PlanningReport(
        frameworks=discovery.frameworks,
        dataset_candidates=discovery.dataset_references,
        entrypoint_candidates=discovery.entrypoint_candidates,
        checks=tuple(checks),
        coverage_blockers=tuple(blockers),
        pending_requirements=tuple(requirements),
    )
