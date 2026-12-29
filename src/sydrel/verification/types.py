"""Fail-closed contracts for independent ML workflow verification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

SCHEMA_VERSION = 1

_CHECK_ID_PATTERN = re.compile(r"[a-z][a-z0-9_.-]{0,95}")


class VerificationOutcome(StrEnum):
    """Explicit outcomes for workflow verification."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    ERROR = "error"
    INCONCLUSIVE = "inconclusive"


def _validate_check_id(check_id: str) -> None:
    if not isinstance(check_id, str):
        raise TypeError("Check ID must be a string.")

    if _CHECK_ID_PATTERN.fullmatch(check_id) is None:
        raise ValueError("Invalid verification check ID.")


@dataclass(frozen=True, slots=True)
class VerificationPlan:
    """The complete set of mandatory checks for a verification run."""

    check_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.check_ids, tuple):
            raise TypeError("Check IDs must be supplied as a tuple.")

        for check_id in self.check_ids:
            _validate_check_id(check_id)

        if len(set(self.check_ids)) != len(self.check_ids):
            raise ValueError("Duplicate check IDs in verification plan.")


@dataclass(frozen=True, slots=True)
class CheckResult:
    """A structured outcome for one planned check."""

    check_id: str
    outcome: VerificationOutcome
    summary: str = ""

    def __post_init__(self) -> None:
        _validate_check_id(self.check_id)

        if not isinstance(self.outcome, VerificationOutcome):
            raise TypeError("Outcome must be a VerificationOutcome.")

        if not isinstance(self.summary, str):
            raise TypeError("Summary must be a string.")

        if len(self.summary) > 512:
            raise ValueError("Check summary exceeds 512 characters.")


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Derive acceptance from planned and observed check outcomes."""

    plan: VerificationPlan
    results: tuple[CheckResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.plan, VerificationPlan):
            raise TypeError("Plan must be a VerificationPlan.")

        if not isinstance(self.results, tuple):
            raise TypeError("Results must be supplied as a tuple.")

        expected = set(self.plan.check_ids)
        observed: set[str] = set()

        for result in self.results:
            if not isinstance(result, CheckResult):
                raise TypeError("Each result must be a CheckResult.")

            if result.check_id not in expected:
                raise ValueError("Unexpected verification check result.")

            if result.check_id in observed:
                raise ValueError("Duplicate verification check result.")

            observed.add(result.check_id)

    @property
    def missing_check_ids(self) -> tuple[str, ...]:
        """Return mandatory checks without corresponding evidence."""

        observed = {result.check_id for result in self.results}

        return tuple(
            check_id
            for check_id in self.plan.check_ids
            if check_id not in observed
        )

    @property
    def outcome(self) -> VerificationOutcome:
        """Resolve results using explicit fail-closed precedence."""

        outcomes = {result.outcome for result in self.results}

        if VerificationOutcome.ERROR in outcomes:
            return VerificationOutcome.ERROR

        if VerificationOutcome.FAIL in outcomes:
            return VerificationOutcome.FAIL

        if (
            not self.plan.check_ids
            or self.missing_check_ids
            or VerificationOutcome.INCONCLUSIVE in outcomes
        ):
            return VerificationOutcome.INCONCLUSIVE

        if VerificationOutcome.WARN in outcomes:
            return VerificationOutcome.WARN

        return VerificationOutcome.PASS

    @property
    def accepted(self) -> bool:
        """Only complete, warning-free success permits acceptance."""

        return self.outcome is VerificationOutcome.PASS

    def to_dict(self) -> dict[str, object]:
        """Return deterministic, JSON-compatible verification evidence."""

        by_id = {
            result.check_id: result
            for result in self.results
        }

        return {
            "schema_version": SCHEMA_VERSION,
            "outcome": self.outcome.value,
            "accepted": self.accepted,
            "planned_check_ids": list(self.plan.check_ids),
            "missing_check_ids": list(self.missing_check_ids),
            "results": [
                {
                    "check_id": check_id,
                    "outcome": by_id[check_id].outcome.value,
                    "summary": by_id[check_id].summary,
                }
                for check_id in self.plan.check_ids
                if check_id in by_id
            ],
        }
