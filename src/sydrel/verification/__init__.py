"""Public, additive ML workflow verification interfaces for Sydrel."""

from importlib import import_module

from sydrel.verification.types import (
    CheckResult,
    VerificationOutcome,
    VerificationPlan,
    VerificationReport,
)

_LAZY_EXPORTS = {
    "DiscoveryIssue": "discovery",
    "DiscoveryReport": "discovery",
    "SourceDiscovery": "discovery",
    "discover_project": "discovery",
    "CheckProposal": "planning",
    "PlanningReport": "planning",
    "propose_verification": "planning",
    "DatasetSelection": "project_evidence",
    "RowIdentityContract": "model_evidence",
    "SplitEvidence": "model_evidence",
    "LabeledEvaluation": "model_evidence",
    "PredictionEvidence": "model_evidence",
    "MetricThreshold": "model_evidence",
    "PerformanceEvidence": "model_evidence",
    "PreparedUnifiedVerification": "unified",
    "UnifiedVerificationAuthorization": "unified",
    "UnifiedVerificationReport": "unified",
    "prepare_unified_verification": "unified",
    "verify_approved_project": "unified",
}

__all__ = [
    "CheckResult",
    "VerificationOutcome",
    "VerificationPlan",
    "VerificationReport",
    *_LAZY_EXPORTS,
]


def __getattr__(name: str):
    """Load only the requested public verification interface."""
    submodule = _LAZY_EXPORTS.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{submodule}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
