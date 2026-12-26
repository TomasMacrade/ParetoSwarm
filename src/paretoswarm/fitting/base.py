"""Common interface of the fitting methods."""

from dataclasses import dataclass
from typing import Protocol

from numpy.typing import ArrayLike

from ..distributions import GPD


@dataclass(frozen=True)
class FitResult:
    """Result of fitting a GPD.

    Attributes:
        distribution: GPD with the estimated parameters.
        log_likelihood: Log-likelihood reached.
    """

    distribution: GPD
    log_likelihood: float


class GPDFitter(Protocol):
    """Contract that any fitting method must satisfy.

    It allows PSO to be replaced with another method without touching the rest
    of the algorithm: any object with a compatible ``fit`` method will do.
    """

    def fit(self, excesses: ArrayLike) -> FitResult:
        """Fit a GPD to the excesses.

        Args:
            excesses: Positive amounts by which the data exceed the threshold.

        Returns:
            Estimated distribution and its log-likelihood.
        """
        ...
