"""Argument validation shared by the modules."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .exceptions import InsufficientDataError


def as_vector(data: ArrayLike, name: str = "data") -> NDArray[np.float64]:
    """Convert the input into a vector of finite real numbers.

    Args:
        data: One-dimensional sequence of numbers.
        name: Name of the argument, for error messages.

    Returns:
        Copy of the data as a one-dimensional array.

    Raises:
        InsufficientDataError: If there are no data.
        ValueError: If it is not one-dimensional or contains NaN or infinity.
    """
    vector = np.array(data, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if vector.size == 0:
        raise InsufficientDataError(f"{name} is empty.")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} contains NaN or infinity.")
    return vector


def as_times(times: ArrayLike | None, n: int) -> NDArray[np.float64]:
    """Convert observation times into increasing numbers.

    Args:
        times: Dates (converted to days) or numbers in any unit. If ``None``,
            the position of each point is used: 0, 1, 2, ...
        n: Expected number of observations.

    Returns:
        Vector of ``n`` times. Dates are expressed in days.

    Raises:
        ValueError: If the length does not match, a time is missing, or they
            are not strictly increasing.
    """
    if times is None:
        return np.arange(n, dtype=np.float64)
    raw = np.asarray(times)
    if raw.dtype == object or raw.dtype.kind in "US":
        raw = raw.astype("datetime64[us]")
    if raw.dtype.kind == "M":
        if np.any(np.isnat(raw)):
            raise ValueError("times contains missing dates.")
        raw = (raw - raw.min()) / np.timedelta64(1, "D") if raw.size else raw
    vector = as_vector(raw, "times")
    if vector.size != n:
        raise ValueError("times must have the same length as the data.")
    if np.any(np.diff(vector) <= 0):
        raise ValueError("times must be strictly increasing.")
    return vector


def validate_probability(value: float, name: str) -> float:
    """Check that a value is strictly between 0 and 1.

    Args:
        value: Number to check.
        name: Name of the argument, for the error message.

    Returns:
        The same value.

    Raises:
        ValueError: If it is outside the open interval (0, 1).
    """
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1.")
    return float(value)
