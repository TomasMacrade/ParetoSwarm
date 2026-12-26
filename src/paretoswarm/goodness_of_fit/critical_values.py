"""Asymptotic critical values of A² and W² for the GPD.

Choulakian and Stephens (2001) publish these values in a table. Here they are
computed from the same asymptotic theory, so they work for any significance
level: with ξ and σ estimated by maximum likelihood, both statistics converge
to a sum of χ²(1) variables weighted by the eigenvalues of the covariance of
the empirical process. The distribution depends on ξ but not on σ.
"""

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import brentq

from .._validation import validate_probability

XI_MIN = -0.5
"""Smallest ξ used in the computation; smaller values are replaced by it."""

XI_MAX = 0.9
"""Largest ξ used in the computation; larger values are replaced by it."""

_N_NODES = 200
_N_EIGENVALUES = 60


def critical_values(xi: float, significance: float) -> tuple[float, float]:
    """Compute the critical values of both tests.

    Args:
        xi: Estimated shape parameter. It is rounded to two decimals and
            clipped to the interval [``XI_MIN``, ``XI_MAX``].
        significance: Significance level α, between 0 and 1.

    Returns:
        Pair ``(critical A², critical W²)``. The fit is rejected if the
        statistic exceeds its critical value.

    Raises:
        ValueError: If ``significance`` is not between 0 and 1.
    """
    validate_probability(significance, "significance")
    return _critical_values(round(float(np.clip(xi, XI_MIN, XI_MAX)), 2), float(significance))


def p_values(xi: float, a2: float, w2: float) -> tuple[float, float]:
    """Compute the p-values of both tests.

    Args:
        xi: Estimated shape parameter. It is treated as in
            :func:`critical_values`.
        a2: Anderson-Darling statistic.
        w2: Cramér-von Mises statistic.

    Returns:
        Pair ``(p-value of A², p-value of W²)``, both between 0 and 1.
    """
    eigenvalues_a, eigenvalues_w = _eigenvalues(round(float(np.clip(xi, XI_MIN, XI_MAX)), 2))
    return _p_value(a2, eigenvalues_a), _p_value(w2, eigenvalues_w)


@lru_cache(maxsize=1024)
def _critical_values(xi: float, significance: float) -> tuple[float, float]:
    """Cached version of :func:`critical_values`.

    Args:
        xi: Shape parameter, already rounded and clipped.
        significance: Significance level α.

    Returns:
        Pair ``(critical A², critical W²)``.
    """
    eigenvalues_a, eigenvalues_w = _eigenvalues(xi)
    return _quantile(eigenvalues_a, significance), _quantile(eigenvalues_w, significance)


@lru_cache(maxsize=256)
def _eigenvalues(xi: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Get the weights of the χ² sums of A² and W².

    Discretizes the integral equation with Gauss-Legendre quadrature.

    Args:
        xi: Shape parameter.

    Returns:
        Eigenvalues for A² and for W², from largest to smallest.
    """
    nodes, weights = np.polynomial.legendre.leggauss(_N_NODES)
    # The change of variable s = v²(3 - 2v) packs nodes near the ends of (0, 1).
    v = (nodes + 1) / 2
    s = v**2 * (3 - 2 * v)
    weights = weights / 2 * 6 * v * (1 - v)
    tail = (1 - v) ** 2 * (1 + 2 * v)  # 1 - s, without losing precision
    log_tail = np.log(tail)
    if abs(xi) < 1e-6:
        d_xi = -tail * log_tail**2 / 2
        d_sigma = tail * log_tail
    else:
        power = np.expm1(xi * log_tail)
        d_xi = tail * (log_tail / xi - power / xi**2)
        d_sigma = tail * power / xi
    gradient = np.column_stack((d_xi, d_sigma))
    # Inverse of the Fisher information for σ = 1.
    inverse_fisher = (1 + xi) * np.array([[1 + xi, -1.0], [-1.0, 2.0]])
    covariance = np.minimum.outer(s, s) - np.outer(s, s)
    covariance -= gradient @ inverse_fisher @ gradient.T
    root_w = np.sqrt(weights)
    root_a = np.sqrt(weights / (s * tail))
    result = []
    for root in (root_a, root_w):
        eigenvalues = np.linalg.eigvalsh(covariance * np.outer(root, root))[::-1]
        result.append(np.clip(eigenvalues, 0.0, None))
    return result[0], result[1]


def _quantile(eigenvalues: NDArray[np.float64], significance: float) -> float:
    """Find the value that a weighted sum of χ²(1) exceeds with probability α.

    Args:
        eigenvalues: Weights of the sum, from largest to smallest.
        significance: Probability α of exceeding the value.

    Returns:
        Upper quantile of level α.
    """
    leading = eigenvalues[:_N_EIGENVALUES]
    remainder = float(eigenvalues[_N_EIGENVALUES:].sum())  # small weights contribute their mean
    scale = float(leading[0])
    weights = leading / scale
    mean = float(weights.sum())
    upper = mean + 10.0
    while _imhof_sf(upper, weights) > significance:
        upper *= 2
    lower = mean / 2
    while _imhof_sf(lower, weights) < significance:
        lower /= 2
    root = brentq(lambda q: _imhof_sf(q, weights) - significance, lower, upper, xtol=1e-6)
    return float(root) * scale + remainder


def _p_value(statistic: float, eigenvalues: NDArray[np.float64]) -> float:
    """Compute the probability of exceeding a statistic if the GPD is correct.

    Args:
        statistic: Observed value.
        eigenvalues: Weights of the χ² sum, from largest to smallest.

    Returns:
        P-value, between 0 and 1.
    """
    leading = eigenvalues[:_N_EIGENVALUES]
    scale = float(leading[0])
    q = (statistic - float(eigenvalues[_N_EIGENVALUES:].sum())) / scale
    if q <= 0:
        return 1.0
    return float(np.clip(_imhof_sf(q, leading / scale), 0.0, 1.0))


def _imhof_sf(q: float, weights: NDArray[np.float64]) -> float:
    """Compute P(Σ λᵢ·χ²ᵢ(1) > q) with Imhof's formula (1961).

    Args:
        q: Value to exceed.
        weights: Weights λᵢ of the sum.

    Returns:
        Probability of exceeding ``q``.
    """

    def integrand(u: float) -> float:
        """Integrand of the inversion formula.

        Args:
            u: Integration variable, greater than 0.

        Returns:
            Value of the integrand at ``u``.
        """
        angle = 0.5 * np.sum(np.arctan(weights * u)) - 0.5 * q * u
        log_rho = 0.25 * np.sum(np.log1p((weights * u) ** 2))
        return float(np.sin(angle) * np.exp(-log_rho) / u)

    limit = 1.0
    while 0.25 * np.sum(np.log1p((weights * limit) ** 2)) + np.log(limit) < 18.0:
        limit *= 1.5
    integral, _ = quad(integrand, 0.0, limit, limit=1000, epsabs=1e-8, epsrel=1e-8)
    return 0.5 + integral / np.pi
