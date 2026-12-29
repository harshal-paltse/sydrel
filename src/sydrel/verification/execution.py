"""Controlled, in-memory tabular scenarios using Sydrel's existing gate."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from sydrel.core.types import ReferenceProfile, Severity
from sydrel.policy import ReliabilityPolicy
from sydrel.sdk import CheckBundle
from sydrel.verification.faults import (
    FaultKind,
    SyntheticFault,
    inject_missing_values,
    remove_feature,
)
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

EXECUTION_SCHEMA_VERSION = 1
HEALTHY_CONTROL = "scenario.healthy_control"
MISSING_VALUES = "scenario.missing_values"
MISSING_FEATURE = "scenario.missing_feature"
SCENARIO_PLAN = VerificationPlan(
    (HEALTHY_CONTROL, MISSING_VALUES, MISSING_FEATURE)
)


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    """Result of a scenario assertion, separate from the observed gate."""

    result: CheckResult
    expected_gate: VerificationOutcome
    observed_gate: VerificationOutcome | None
    engine_evidence_available: bool = False
    fault_kind: FaultKind | None = None
    feature: str | None = None
    affected_rows: int | None = None
    original_rows: int | None = None
    matched_issue_type: str | None = None
    matched_rule_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        fault: dict[str, object] | None = None
        if self.fault_kind is not None:
            fault = {
                "kind": self.fault_kind.value,
                "feature": self.feature,
                "affected_rows": self.affected_rows,
                "original_rows": self.original_rows,
                "synthetic": True,
            }

        return {
            "scenario_id": self.result.check_id,
            "outcome": self.result.outcome.value,
            "summary": self.result.summary,
            "expected_gate": self.expected_gate.value,
            "observed_gate": (
                self.observed_gate.value
                if self.observed_gate is not None
                else None
            ),
            "engine_evidence_available": self.engine_evidence_available,
            "fault": fault,
            "matched_issue_type": self.matched_issue_type,
            "matched_rule_ids": list(self.matched_rule_ids),
        }


@dataclass(frozen=True, slots=True)
class ScenarioReport:
    """Evidence of the three scenario assertions, not project acceptance."""

    scenarios: tuple[ScenarioResult, ...]

    def __post_init__(self) -> None:
        # Reuse the fail-closed contract to reject duplicate/unknown results.
        if not isinstance(self.scenarios, tuple):
            raise TypeError("Scenarios must be a tuple.")
        if not all(isinstance(item, ScenarioResult) for item in self.scenarios):
            raise TypeError("Invalid scenario result.")
        self._verification()

    def _verification(self) -> VerificationReport:
        return VerificationReport(
            SCENARIO_PLAN,
            tuple(item.result for item in self.scenarios),
        )

    @property
    def outcome(self) -> VerificationOutcome:
        return self._verification().outcome

    @property
    def passed(self) -> bool:
        """Only the controlled scenario suite, never project acceptance."""
        return self.outcome is VerificationOutcome.PASS

    def to_dict(self) -> dict[str, object]:
        by_id = {item.result.check_id: item for item in self.scenarios}
        return {
            "schema_version": EXECUTION_SCHEMA_VERSION,
            "scope": "controlled_tabular_scenarios",
            "outcome": self.outcome.value,
            "scenario_suite_passed": self.passed,
            "project_acceptance_assessed": False,
            "planned_scenario_ids": list(SCENARIO_PLAN.check_ids),
            "missing_scenario_ids": list(
                self._verification().missing_check_ids
            ),
            "scenarios": [
                by_id[scenario_id].to_dict()
                for scenario_id in SCENARIO_PLAN.check_ids
                if scenario_id in by_id
            ],
        }


def _scenario_result(
    scenario_id: str,
    outcome: VerificationOutcome,
    summary: str,
    *,
    observed: VerificationOutcome | None = None,
    evidence_available: bool = False,
    fault: SyntheticFault | None = None,
    issue_type: str | None = None,
    rule_ids: tuple[str, ...] = (),
) -> ScenarioResult:
    expected = (
        VerificationOutcome.PASS
        if scenario_id == HEALTHY_CONTROL
        else VerificationOutcome.FAIL
    )
    return ScenarioResult(
        result=CheckResult(scenario_id, outcome, summary),
        expected_gate=expected,
        observed_gate=observed,
        engine_evidence_available=evidence_available,
        fault_kind=fault.kind if fault is not None else None,
        feature=fault.feature if fault is not None else None,
        affected_rows=fault.affected_rows if fault is not None else None,
        original_rows=fault.original_rows if fault is not None else None,
        matched_issue_type=issue_type,
        matched_rule_ids=rule_ids,
    )


def _targeted_evidence(
    bundle: CheckBundle,
    fault: SyntheticFault,
) -> tuple[str | None, tuple[str, ...]]:
    """Use structured issue and blocking-rule evidence, not message text.

    Only known existing quality/schema rules are recognized. No policy
    thresholds are reimplemented. Other failed rules cannot establish that
    this specific synthetic fault was detected by the relevant gate.
    """
    quality = bundle.report.quality
    issue_type = (
        "high_null_rate"
        if fault.kind is FaultKind.MISSING_VALUES
        else "missing_column"
    )
    matching = tuple(
        issue
        for issue in quality.issues
        if issue.feature == fault.feature and issue.issue_type == issue_type
    )
    if not matching:
        return None, ()

    if fault.kind is FaultKind.MISSING_FEATURE:
        if quality.schema_valid is not False:
            return issue_type, ()
        allowed = {("quality.schema_valid", "quality.schema_valid")}
    else:
        # The failure-score rule is usable only if the target is marked
        # failed. A critical-count rule requires a critical target issue.
        allowed = set()
        if quality.feature_failures.get(fault.feature) is True:
            allowed.add(("quality.max_failure_fail", "quality.failure_score"))
        if any(issue.severity == Severity.CRITICAL for issue in matching):
            allowed.add(
                ("quality.no_critical_issues", "quality.critical_issue_count")
            )

    rule_ids = tuple(
        sorted(
            {
                evaluation.rule_id
                for evaluation in bundle.gate.evaluations
                if evaluation.passed is False
                and evaluation.action == "fail"
                and (evaluation.rule_id, evaluation.metric) in allowed
            }
        )
    )
    return issue_type, rule_ids


def _assess(
    scenario_id: str,
    evidence: TabularGateEvidence,
    fault: SyntheticFault | None = None,
) -> ScenarioResult:
    if not isinstance(evidence, TabularGateEvidence):
        return _scenario_result(
            scenario_id,
            VerificationOutcome.ERROR,
            "Invalid tabular adapter evidence.",
            fault=fault,
        )

    observed = evidence.result.outcome
    bundle = evidence.bundle

    if evidence.result.check_id != TABULAR_GATE_CHECK_ID:
        return _scenario_result(
            scenario_id,
            VerificationOutcome.ERROR,
            "Unexpected tabular adapter check ID.",
            observed=observed,
            fault=fault,
        )

    def result(
        outcome: VerificationOutcome,
        summary: str,
        issue_type: str | None = None,
        rule_ids: tuple[str, ...] = (),
    ) -> ScenarioResult:
        return _scenario_result(
            scenario_id,
            outcome,
            summary,
            observed=observed,
            evidence_available=isinstance(bundle, CheckBundle),
            fault=fault,
            issue_type=issue_type,
            rule_ids=rule_ids,
        )

    if observed is VerificationOutcome.ERROR:
        return result(
            VerificationOutcome.ERROR,
            "The existing reliability engine could not complete.",
        )
    if observed is VerificationOutcome.INCONCLUSIVE:
        return result(
            VerificationOutcome.INCONCLUSIVE,
            "The existing reliability gate was inconclusive.",
        )

    if not isinstance(bundle, CheckBundle):
        return result(
            VerificationOutcome.INCONCLUSIVE,
            "Required engine evidence is unavailable.",
        )

    gate = bundle.gate
    status = getattr(gate.status, "value", gate.status)
    if observed is VerificationOutcome.WARN:
        if status != "warn":
            return result(
                VerificationOutcome.ERROR, "Inconsistent warning evidence."
            )
        if scenario_id == HEALTHY_CONTROL:
            return result(
                VerificationOutcome.WARN, "Healthy control returned warnings."
            )
        return result(
            VerificationOutcome.INCONCLUSIVE,
            "Warning-only evidence does not establish fault rejection.",
        )

    if observed is VerificationOutcome.PASS:
        consistent = (
            status == "pass" and gate.passed is True and gate.exit_code == 0
        )
    else:
        consistent = (
            observed is VerificationOutcome.FAIL
            and status == "fail"
            and gate.passed is False
            and gate.exit_code == 1
        )
    if not consistent:
        return result(
            VerificationOutcome.ERROR,
            "Inconsistent reliability gate evidence.",
        )

    if scenario_id == HEALTHY_CONTROL:
        if observed is VerificationOutcome.PASS:
            return result(
                VerificationOutcome.PASS, "Healthy control passed."
            )
        return result(
            VerificationOutcome.FAIL, "Healthy control was rejected."
        )

    if observed is VerificationOutcome.PASS:
        return result(
            VerificationOutcome.FAIL,
            "The synthetic fault unexpectedly passed the reliability gate.",
        )

    if fault is None:
        return result(
            VerificationOutcome.INCONCLUSIVE,
            "The scenario has no synthetic fault metadata.",
        )

    issue_type, rules = _targeted_evidence(bundle, fault)
    if issue_type is None or not rules:
        return result(
            VerificationOutcome.INCONCLUSIVE,
            "Gate failed without matching target issue and blocking rule.",
            issue_type,
        )

    return result(
        VerificationOutcome.PASS,
        "Gate rejected the synthetic fault with targeted evidence.",
        issue_type,
        rules,
    )


def execute_tabular_scenarios(
    reference: ReferenceProfile,
    candidate: pd.DataFrame,
    *,
    policy: ReliabilityPolicy,
    feature: str,
    missing_fraction: float = 1.0,
    y_pred: Sequence | None = None,
    y_true: Sequence | None = None,
    confidences: Sequence[float] | None = None,
) -> ScenarioReport:
    """Run a fixed, explicitly selected set of three controlled scenarios.

    No discovery execution, artifact loading, policy changes, model training
    or deployment. The source and fault candidates stay in memory. Supplied
    predictions/labels are reused unchanged because the faults retain rows.
    No model predictions are synthesized by this layer.
    """
    if not isinstance(reference, ReferenceProfile):
        raise TypeError("Expected an explicit ReferenceProfile.")
    if not isinstance(policy, ReliabilityPolicy):
        raise TypeError("Expected an explicit ReliabilityPolicy.")
    if not isinstance(candidate, pd.DataFrame):
        raise TypeError("Expected an in-memory pandas DataFrame.")
    if policy.model_name != reference.model_name:
        raise ValueError("Policy model name does not match the reference.")
    if not candidate.columns.is_unique:
        raise ValueError("Duplicate dataset columns are unsupported.")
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

    source = candidate.copy(deep=True)
    # Snapshot row-aligned evidence once; do not mutate caller sequences.
    predictions = tuple(y_pred) if y_pred is not None else None
    labels = tuple(y_true) if y_true is not None else None
    scores = tuple(confidences) if confidences is not None else None

    def evaluate(
        scenario_id: str,
        data: pd.DataFrame,
        fault: SyntheticFault | None = None,
    ) -> ScenarioResult:
        try:
            evidence = evaluate_tabular_gate(
                reference,
                data.copy(deep=True),
                policy=policy,
                y_pred=predictions,
                y_true=labels,
                confidences=scores,
            )
            return _assess(scenario_id, evidence, fault)
        except Exception:
            # Do not expose raw exception messages or data in portable output.
            return _scenario_result(
                scenario_id,
                VerificationOutcome.ERROR,
                "Scenario execution or evidence validation could not complete.",
                fault=fault,
            )

    results = [evaluate(HEALTHY_CONTROL, source)]

    for scenario_id in (MISSING_VALUES, MISSING_FEATURE):
        try:
            fault = (
                inject_missing_values(source, feature, fraction=missing_fraction)
                if scenario_id == MISSING_VALUES
                else remove_feature(source, feature)
            )
        except ValueError:
            results.append(
                _scenario_result(
                    scenario_id,
                    VerificationOutcome.INCONCLUSIVE,
                    "A valid synthetic fault could not be generated.",
                )
            )
            continue
        except Exception:
            results.append(
                _scenario_result(
                    scenario_id,
                    VerificationOutcome.ERROR,
                    "Synthetic fault generation could not complete.",
                )
            )
            continue

        results.append(evaluate(scenario_id, fault.candidate, fault))

    return ScenarioReport(tuple(results))
