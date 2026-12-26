"""Exceptions and warnings raised by the library."""


class InsufficientDataError(ValueError):
    """There is not enough data for the requested computation."""


class ConvergenceWarning(UserWarning):
    """No threshold passed the tests, so the initial one was used."""


class NotFittedError(RuntimeError):
    """A result was requested before calling ``fit``."""
