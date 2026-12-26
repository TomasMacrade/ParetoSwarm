"""Independence of the data above the threshold (algorithm 1 of the thesis)."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validation import as_times, as_vector


def cluster_maxima(
    data: ArrayLike,
    threshold: float,
    distance: float,
    times: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Cluster the data above the threshold and keep each cluster's maximum.

    Two consecutive points above the threshold belong to the same cluster if
    the time between them is less than ``distance``.

    Args:
        data: Observations in time order.
        threshold: Threshold *u*; only strictly greater values are considered.
        distance: Minimum distance between clusters, in the unit of ``times``
            (days for dates).
        times: Time of each point. If omitted, its position is used.

    Returns:
        Maximum of each cluster. Empty if no point exceeds the threshold.

    Raises:
        ValueError: If ``distance`` is not positive or the data are not valid.
    """
    if not distance > 0:
        raise ValueError("distance must be greater than 0.")
    x = as_vector(data)
    t = as_times(times, x.size)
    above = x > threshold
    if not np.any(above):
        return np.empty(0)
    x, t = x[above], t[above]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(t) >= distance) + 1))
    return np.maximum.reduceat(x, starts)
