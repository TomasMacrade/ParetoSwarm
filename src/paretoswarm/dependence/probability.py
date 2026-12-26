"""Threshold probability with dependent data (algorithm 2 of the thesis)."""

import numpy as np
from numpy.typing import ArrayLike

from .._validation import as_vector


def non_exceedance_probability(data: ArrayLike, threshold: float, spacing: int) -> float:
    """Estimate P(X ≤ u) by averaging over subsets of spaced points.

    Subset *e* contains points e, e + D, e + 2D, ... The proportion of points
    less than or equal to the threshold is computed in each subset
    (equation 7), and then the proportions are averaged (equation 8).

    Args:
        data: Observations in time order.
        threshold: Threshold *u*.
        spacing: Number *D* of positions between points of a subset.

    Returns:
        Estimate of P(X ≤ u), between 0 and 1.

    Raises:
        ValueError: If ``spacing`` is less than 1 or the data are not valid.
    """
    if spacing < 1:
        raise ValueError("spacing must be at least 1.")
    x = as_vector(data)
    n_subsets = min(spacing, x.size)
    proportions = [np.mean(x[e::spacing] <= threshold) for e in range(n_subsets)]
    return float(np.mean(proportions))
