"""Goodness-of-fit tests for the GPD (chapter 4)."""

from .critical_values import critical_values, p_values
from .result import GoodnessOfFitResult, check_fit
from .statistics import anderson_darling, cramer_von_mises

__all__ = [
    "GoodnessOfFitResult",
    "anderson_darling",
    "check_fit",
    "cramer_von_mises",
    "critical_values",
    "p_values",
]
