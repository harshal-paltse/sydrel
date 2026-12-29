"""Deterministic in-memory fault generation for ML reliability tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

FAULT_SCHEMA_VERSION = 1


class FaultKind(StrEnum):
    """Supported synthetic dataset failure generators."""

    MISSING_VALUES = "missing_values"
    MISSING_FEATURE = "missing_feature"


@dataclass(frozen=True, slots=True)
class SyntheticFault:
    """Generated candidate and metadata, without acceptance authority.

    The DataFrame itself remains mutable. Consumers must treat it as
    an isolated test fixture, not as an approved production dataset.
    """

    kind: FaultKind
    feature: str
    affected_rows: int
    original_rows: int
    candidate: pd.DataFrame

    def to_dict(self) -> dict[str, object]:
        """Serialize fault metadata without dataset contents."""

        return {
            "schema_version": FAULT_SCHEMA_VERSION,
            "kind": self.kind.value,
            "feature": self.feature,
            "affected_rows": self.affected_rows,
            "original_rows": self.original_rows,
            "synthetic": True,
        }


def _validate_input(
    data: pd.DataFrame,
    feature: str,
) -> None:

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected an in-memory pandas DataFrame.")

    if data.empty:
        raise ValueError("Synthetic fault source must not be empty.")

    if not data.columns.is_unique:
        raise ValueError("Duplicate dataset columns are unsupported.")

    if not isinstance(feature, str) or not feature:
        raise ValueError("An explicit feature name is required.")

    if feature not in data.columns:
        raise ValueError("Selected feature does not exist.")


def inject_missing_values(
    data: pd.DataFrame,
    feature: str,
    *,
    fraction: float = 1.0,
) -> SyntheticFault:
    """Replace a fraction of non-missing values in a selected feature.

    The fraction applies to available non-missing rows. Selection is
    positional and deterministic, independent of DataFrame index
    labels. No original data is modified.
    """

    _validate_input(data, feature)

    if isinstance(fraction, bool) or not isinstance(
        fraction, (int, float)
    ):
        raise TypeError("Fraction must be a real number.")

    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("Fraction must be greater than 0 and at most 1.")

    eligible = np.flatnonzero(
        data[feature].notna().to_numpy(dtype=bool)
    )

    if len(eligible) == 0:
        raise ValueError(
            "Selected feature has no non-missing values to mutate."
        )

    count = min(
        len(eligible),
        math.ceil(len(eligible) * fraction),
    )

    positions = eligible[:count]

    mask = np.zeros(len(data), dtype=bool)
    mask[positions] = True

    candidate = data.copy(deep=True)

    candidate[feature] = candidate[feature].mask(mask)

    return SyntheticFault(
        kind=FaultKind.MISSING_VALUES,
        feature=feature,
        affected_rows=count,
        original_rows=len(data),
        candidate=candidate,
    )


def remove_feature(
    data: pd.DataFrame,
    feature: str,
) -> SyntheticFault:
    """Remove an explicitly selected feature from an isolated copy."""

    _validate_input(data, feature)

    if len(data.columns) < 2:
        raise ValueError(
            "Feature removal must leave at least one candidate column."
        )

    candidate = data.copy(deep=True).drop(
        columns=[feature]
    )

    return SyntheticFault(
        kind=FaultKind.MISSING_FEATURE,
        feature=feature,
        affected_rows=len(data),
        original_rows=len(data),
        candidate=candidate,
    )
