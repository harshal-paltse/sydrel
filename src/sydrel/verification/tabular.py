"""Execute existing Sydrel reliability gates for tabular candidates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from sydrel.core.types import ReferenceProfile
from sydrel.policy import ReliabilityPolicy
from sydrel.sdk import CheckBundle, Monitor
from sydrel.verification.types import (
    CheckResult,
    VerificationOutcome,
)

TABULAR_GATE_CHECK_ID = "data.reliability_gate"


@dataclass(frozen=True, slots=True)
class TabularGateEvidence:
    """Result of one aggregate gate, not whole-project acceptance."""

    result: CheckResult

    bundle: CheckBundle | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "check_id": self.result.check_id,
            "outcome": self.result.outcome.value,
            "summary": self.result.summary,
            "engine_evidence_available": self.bundle is not None,
        }


def _result(
    outcome: VerificationOutcome,
    summary: str,
) -> CheckResult:
    return CheckResult(
        check_id=TABULAR_GATE_CHECK_ID,
        outcome=outcome,
        summary=summary,
    )


def _translate_gate(bundle: CheckBundle) -> CheckResult:
    """Translate the existing gate without redefining thresholds."""

    gate = bundle.gate

    status = getattr(gate.status, "value", gate.status)

    if not isinstance(status, str):
        return _result(
            VerificationOutcome.ERROR,
            "The reliability engine returned an invalid gate status.",
        )

    if status == "pass":

        if gate.passed is True and gate.exit_code == 0:
            return _result(
                VerificationOutcome.PASS,
                "Existing Sydrel reliability policy passed.",
            )

        return _result(
            VerificationOutcome.ERROR,
            "Inconsistent PASS gate evidence.",
        )

    if status == "fail":

        if gate.passed is False and gate.exit_code == 1:
            return _result(
                VerificationOutcome.FAIL,
                "Existing Sydrel reliability policy failed.",
            )

        return _result(
            VerificationOutcome.ERROR,
            "Inconsistent FAIL gate evidence.",
        )

    if status == "warn":
        return _result(
            VerificationOutcome.WARN,
            "Existing Sydrel policy reported reliability warnings.",
        )

    return _result(
        VerificationOutcome.ERROR,
        "The reliability engine returned an unsupported gate status.",
    )


def evaluate_tabular_gate(
    reference: ReferenceProfile,
    candidate: pd.DataFrame,
    *,
    policy: ReliabilityPolicy,
    y_pred: Sequence | None = None,
    y_true: Sequence | None = None,
    confidences: Sequence[float] | None = None,
) -> TabularGateEvidence:
    """Evaluate explicit in-memory inputs using the existing SDK.

    The caller supplies the reference and policy. This function does
    not approve those inputs, execute project scripts, load model
    artifacts or promote the evaluated candidate.
    """

    if not isinstance(reference, ReferenceProfile):
        raise TypeError("Expected an explicit ReferenceProfile.")

    if not isinstance(candidate, pd.DataFrame):
        raise TypeError("Expected an in-memory pandas DataFrame.")

    if not isinstance(policy, ReliabilityPolicy):
        raise TypeError("Expected an explicit ReliabilityPolicy.")

    if policy.model_name != reference.model_name:
        raise ValueError(
            "Policy model name does not match the reference."
        )

    if candidate.empty:
        return TabularGateEvidence(
            result=_result(
                VerificationOutcome.INCONCLUSIVE,
                "Candidate dataset has no rows or columns.",
            ),
        )

    try:
        monitor = Monitor(
            reference=reference,
            policy=policy,
        )

        bundle = monitor.check(
            candidate.copy(deep=True),
            y_pred=y_pred,
            y_true=y_true,
            confidences=confidences,
            strict_warnings=True,
        )

        if not isinstance(bundle, CheckBundle):
            return TabularGateEvidence(
                result=_result(
                    VerificationOutcome.ERROR,
                    "Unexpected reliability engine result type.",
                ),
            )

        return TabularGateEvidence(
            result=_translate_gate(bundle),
            bundle=bundle,
        )

    except Exception:
        # Keep exception details out of portable evidence because
        # upstream errors may include dataset values or file paths.
        return TabularGateEvidence(
            result=_result(
                VerificationOutcome.ERROR,
                "Existing Sydrel reliability evaluation could not complete.",
            ),
        )
