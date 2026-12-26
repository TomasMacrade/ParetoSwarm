"""Generalized Pareto distribution (equation 5 of the thesis)."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import genpareto


@dataclass(frozen=True)
class GPD:
    """Generalized Pareto distribution of the excesses over a threshold.

    Attributes:
        xi: Shape parameter (ξ). If negative, the tail is bounded.
        sigma: Scale parameter (σ), greater than 0.
    """

    xi: float
    sigma: float

    def __post_init__(self) -> None:
        """Check the parameters.

        Raises:
            ValueError: If ``sigma`` is not positive or either is not finite.
        """
        if not (np.isfinite(self.xi) and np.isfinite(self.sigma) and self.sigma > 0):
            raise ValueError("xi and sigma must be finite, and sigma greater than 0.")

    def cdf(self, y: ArrayLike) -> NDArray[np.float64]:
        """Compute P(Y ≤ y).

        Args:
            y: Excesses over the threshold.

        Returns:
            Cumulative probability of each excess.
        """
        return np.asarray(genpareto.cdf(y, self.xi, scale=self.sigma))

    def sf(self, y: ArrayLike) -> NDArray[np.float64]:
        """Compute the survival function, P(Y > y).

        Args:
            y: Excesses over the threshold.

        Returns:
            Probability of exceeding each value.
        """
        return np.asarray(genpareto.sf(y, self.xi, scale=self.sigma))

    def log_likelihood(self, y: ArrayLike) -> float:
        """Compute the log-likelihood (equation 10 of the thesis).

        Args:
            y: Observed excesses.

        Returns:
            Log-likelihood, or ``-inf`` if any excess is impossible.
        """
        parameters = np.array([[self.xi, self.sigma]])
        return float(log_likelihood(parameters, np.asarray(y, dtype=np.float64))[0])


def is_valid(parameters: NDArray[np.float64], y_max: float) -> NDArray[np.bool_]:
    """Tell which (ξ, σ) pairs satisfy the constraints of section 3.3.

    The constraints are ξ ≥ -1, σ > 0 and (ξ/σ)·y_max > -1.

    Args:
        parameters: Matrix of shape ``(m, 2)`` with columns ξ and σ.
        y_max: Largest observed excess.

    Returns:
        Vector of ``m`` booleans.
    """
    xi, sigma = parameters[:, 0], parameters[:, 1]
    return (xi >= -1.0) & (sigma > 0.0) & (sigma + xi * y_max > 0.0)


def log_likelihood(parameters: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate equation 10 for several (ξ, σ) pairs at once.

    Args:
        parameters: Matrix of shape ``(m, 2)`` with columns ξ and σ.
        y: Vector of observed excesses.

    Returns:
        Vector of ``m`` log-likelihoods; ``-inf`` for invalid pairs.
    """
    result = np.full(len(parameters), -np.inf)
    valid = is_valid(parameters, float(np.max(y)))
    xi, sigma = parameters[valid, 0], parameters[valid, 1]
    n = y.size
    exponential = np.abs(xi) < 1e-8
    safe_xi = np.where(exponential, 1.0, xi)
    log_sum = np.log1p((safe_xi / sigma)[:, None] * y[None, :]).sum(axis=1)
    general = -n * np.log(sigma) - (1.0 + 1.0 / safe_xi) * log_sum
    limit = -n * np.log(sigma) - y.sum() / sigma
    result[valid] = np.where(exponential, limit, general)
    return result
