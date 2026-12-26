"""Automatic threshold selection (algorithm 4 of the thesis)."""

import warnings
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validation import as_times, as_vector, validate_probability
from ..dependence import cluster_maxima
from ..distributions import GPD
from ..exceptions import ConvergenceWarning, InsufficientDataError
from ..fitting import GPDFitter, PSOFitter
from ..goodness_of_fit import GoodnessOfFitResult, check_fit

Decluster = Literal["always", "tests", "never"]
"""Where only the maximum of each cluster of nearby points is kept.

* ``"tests"``: only to choose the threshold. The final fit uses all the
  excesses, as proposed by Fawcett and Walshaw (2007).
* ``"always"``: in the tests and in the final fit, as in the thesis.
* ``"never"``: in no step. With dependent data the tests reject too often
  (Gleser and Moore, 1983), so it is only suitable for independent data.
"""


@dataclass(frozen=True)
class ThresholdResult:
    """Chosen threshold and model of the excesses.

    Attributes:
        threshold: Chosen threshold *u*.
        distribution: GPD fitted to the excesses over ``threshold``.
        goodness_of_fit: Result of the goodness-of-fit tests.
        n_excesses: Number of excesses used in the tests.
        n_fitted: Number of excesses used to fit ``distribution``. It differs
            from ``n_excesses`` if only the tests use cluster maxima.
        step: Step by which the threshold was raised (equation 19).
        n_steps: Number of times the initial threshold was raised.
    """

    threshold: float
    distribution: GPD
    goodness_of_fit: GoodnessOfFitResult
    n_excesses: int
    n_fitted: int
    step: float
    n_steps: int

    @property
    def converged(self) -> bool:
        """Whether the tests do not reject the fit at the chosen threshold.

        If ``False``, the thresholds with enough data ran out and the result
        corresponds to the first one, which keeps the most data.
        """
        return self.goodness_of_fit.passed


@dataclass(frozen=True)
class ThresholdSelector:
    """Find the lowest threshold whose excesses are compatible with a GPD.

    It starts at a quantile of the data and goes up by a fixed step until the
    Anderson-Darling and Cramér-von Mises tests do not reject the fit.

    If none passes without going below ``min_excesses`` excesses, it goes back
    to the initial threshold and issues a :class:`ConvergenceWarning`.

    Attributes:
        distance: Minimum distance between independent clusters, in the unit
            of ``times`` (days for dates).
        initial_quantile: Quantile of the data used as the first threshold.
        significance: Significance level α of the tests.
        divisions: Parts into which the range between the initial threshold
            and the maximum is divided to get the step (100 in equation 19).
        min_excesses: Minimum number of excesses used in the tests that the
            threshold must keep as it rises. The initial threshold is always
            evaluated, even if it has fewer.
        fitter: Method used to fit the GPD.
        decluster: Where nearby points are clustered. See :data:`Decluster`.
    """

    distance: float = 4
    initial_quantile: float = 0.9
    significance: float = 0.25
    divisions: int = 100
    min_excesses: int = 20
    fitter: GPDFitter = field(default_factory=PSOFitter)
    decluster: Decluster = "tests"

    def __post_init__(self) -> None:
        """Check the hyperparameters.

        Raises:
            ValueError: If any of them is out of range.
        """
        validate_probability(self.initial_quantile, "initial_quantile")
        validate_probability(self.significance, "significance")
        if not self.distance > 0:
            raise ValueError("distance must be greater than 0.")
        if self.divisions < 1:
            raise ValueError("divisions must be at least 1.")
        if self.min_excesses < 2:
            raise ValueError("min_excesses must be at least 2.")
        if self.decluster not in ("always", "tests", "never"):
            raise ValueError('decluster must be "always", "tests" or "never".')

    def select(self, data: ArrayLike, times: ArrayLike | None = None) -> ThresholdResult:
        """Choose the threshold and fit the GPD of the excesses.

        Args:
            data: Observations in time order.
            times: Time of each point. If omitted, its position is used.

        Returns:
            Chosen threshold, fitted distribution and details of the tests.

        Raises:
            InsufficientDataError: If there are not at least two independent
                excesses, the minimum needed to fit the two parameters.
            ValueError: If the data or the times are not valid.

        Warns:
            ConvergenceWarning: If no threshold passes the tests and the
                initial one is returned.
        """
        x = as_vector(data)
        t = as_times(times, x.size)
        initial = float(np.quantile(x, self.initial_quantile))
        step = (float(x.max()) - initial) / self.divisions
        first: ThresholdResult | None = None
        for n_steps in range(self.divisions):
            threshold = initial + n_steps * step
            if self.decluster == "never":
                selected = x[x > threshold]
            else:
                selected = cluster_maxima(x, threshold, self.distance, t)
            # A cluster may split as the threshold rises, so having few
            # excesses at this step does not rule out more at the next one.
            minimum = 2 if n_steps == 0 else self.min_excesses
            if selected.size < minimum:
                continue
            excesses = selected - threshold
            distribution = self.fitter.fit(excesses).distribution
            result = ThresholdResult(
                threshold=threshold,
                distribution=distribution,
                goodness_of_fit=check_fit(excesses, distribution, self.significance),
                n_excesses=int(selected.size),
                n_fitted=int(selected.size),
                step=step,
                n_steps=n_steps,
            )
            if result.converged:
                return self._final_fit(x, result)
            if first is None:
                first = result
        if first is None:
            raise InsufficientDataError(
                "At least two independent excesses are needed to fit the GPD."
            )
        warnings.warn(
            "No threshold passed the goodness-of-fit tests. Using the initial one, "
            f"{first.threshold:.6g}, with {first.n_excesses} excesses.",
            ConvergenceWarning,
            stacklevel=2,
        )
        return self._final_fit(x, first)

    def _final_fit(self, x: NDArray[np.float64], result: ThresholdResult) -> ThresholdResult:
        """Refit with all the excesses if only the tests use cluster maxima.

        Args:
            x: Full data.
            result: Result with the threshold already chosen.

        Returns:
            Final result. ``goodness_of_fit`` does not change: it corresponds
            to the cluster maxima.
        """
        if self.decluster != "tests":
            return result
        excesses = x[x > result.threshold] - result.threshold
        return replace(
            result,
            distribution=self.fitter.fit(excesses).distribution,
            n_fitted=int(excesses.size),
        )
