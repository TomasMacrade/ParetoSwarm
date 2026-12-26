"""Joint decision of the two goodness-of-fit tests."""

from dataclasses import dataclass

from numpy.typing import ArrayLike

from ..distributions import GPD
from .critical_values import critical_values
from .statistics import anderson_darling, cramer_von_mises


@dataclass(frozen=True)
class GoodnessOfFitResult:
    """Result of the Anderson-Darling and Cramér-von Mises tests.

    Attributes:
        a2: Anderson-Darling statistic.
        w2: Cramér-von Mises statistic.
        a2_critical: Critical value of A².
        w2_critical: Critical value of W².
    """

    a2: float
    w2: float
    a2_critical: float
    w2_critical: float

    @property
    def passed(self) -> bool:
        """Whether neither test rejects the fit."""
        return self.a2 <= self.a2_critical and self.w2 <= self.w2_critical


def check_fit(excesses: ArrayLike, distribution: GPD, significance: float) -> GoodnessOfFitResult:
    """Check whether the excesses are compatible with the fitted GPD.

    Args:
        excesses: Excesses over the threshold.
        distribution: GPD fitted to those excesses.
        significance: Significance level α of each test.

    Returns:
        Statistics, critical values and decision.
    """
    a2_critical, w2_critical = critical_values(distribution.xi, significance)
    return GoodnessOfFitResult(
        a2=anderson_darling(excesses, distribution),
        w2=cramer_von_mises(excesses, distribution),
        a2_critical=a2_critical,
        w2_critical=w2_critical,
    )
