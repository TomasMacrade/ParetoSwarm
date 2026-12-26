"""Anderson-Darling and Cramér-von Mises statistics."""

import numpy as np
from numpy.typing import ArrayLike

from .._validation import as_vector
from ..distributions import GPD


def anderson_darling(excesses: ArrayLike, distribution: GPD) -> float:
    """Compute the A² statistic (equation 16 of the thesis).

    Args:
        excesses: Excesses over the threshold, in any order.
        distribution: GPD fitted to those excesses.

    Returns:
        Value of A²; the larger it is, the worse the fit.
    """
    y = np.sort(as_vector(excesses, "excesses"))
    n = y.size
    smallest = np.finfo(np.float64).tiny
    log_f = np.log(np.maximum(distribution.cdf(y), smallest))
    log_s = np.log(np.maximum(distribution.sf(y), smallest))
    weights = 2 * np.arange(1, n + 1) - 1
    return float(-n - np.sum(weights * (log_f + log_s[::-1])) / n)


def cramer_von_mises(excesses: ArrayLike, distribution: GPD) -> float:
    """Compute the W² statistic (equation 17 of the thesis).

    Args:
        excesses: Excesses over the threshold, in any order.
        distribution: GPD fitted to those excesses.

    Returns:
        Value of W²; the larger it is, the worse the fit.
    """
    y = np.sort(as_vector(excesses, "excesses"))
    n = y.size
    expected = (2 * np.arange(1, n + 1) - 1) / (2 * n)
    return float(1 / (12 * n) + np.sum((distribution.cdf(y) - expected) ** 2))
