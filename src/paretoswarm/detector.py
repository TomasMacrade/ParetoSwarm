"""Final extreme value detection algorithm (section 5.1)."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import as_vector, validate_probability
from .dependence import non_exceedance_probability
from .exceptions import NotFittedError
from .fitting import GPDFitter, PSOFitter
from .threshold import Decluster, ThresholdResult, ThresholdSelector


class ExtremeDetector:
    """Find the value that is exceeded with a given probability.

    It first chooses the threshold *u* and fits a GPD to the excesses. Then it
    goes up from *u*, one step at a time, until the probability of exceeding
    the value is less than or equal to ``probability``. Data beyond that value
    are considered extreme.

    The default values are those of section 5.2, except for ``decluster``: to
    reproduce the thesis, use ``decluster="always"``.

    Attributes:
        threshold_result_: Threshold *u*, fitted GPD and tests. Available
            after calling :meth:`fit`. With ``tail="lower"`` it refers to the
            data with the sign flipped.
        threshold_probability_: Estimate of P(X ≤ u) on those same data.
        extreme_threshold_: Value beyond which a point is extreme, in the
            original scale of the data.
    """

    def __init__(
        self,
        probability: float = 0.001,
        distance: float = 4,
        spacing: int | None = None,
        initial_quantile: float = 0.9,
        significance: float = 0.25,
        min_excesses: int = 20,
        tail: Literal["upper", "lower"] = "upper",
        fitter: GPDFitter | None = None,
        decluster: Decluster = "tests",
    ) -> None:
        """Configure the detector.

        Args:
            probability: Probability p̂ that a point is extreme.
            distance: Minimum distance between independent clusters, in the
                unit of ``times`` (days for dates). Section 2.3.
            spacing: Positions between points when estimating the probability
                of the threshold (section 2.4). If omitted, ``distance``
                rounded up is used.
            initial_quantile: Quantile used as the first threshold.
            significance: Significance level α of the tests.
            min_excesses: Minimum number of excesses used in the tests that
                the threshold must keep as it rises. If that limit is reached
                without passing the tests, the initial threshold is used.
            tail: ``"upper"`` for high values or ``"lower"`` for low ones.
            fitter: Method used to fit the GPD. By default, *lbest* PSO.
            decluster: Where only the maximum of each cluster of nearby points
                is kept: ``"tests"``, only to choose the threshold, with all
                the excesses in the final fit; ``"always"``, as in the thesis;
                or ``"never"``, for independent data.

        Raises:
            ValueError: If any parameter is out of range.
        """
        if tail not in ("upper", "lower"):
            raise ValueError('tail must be "upper" or "lower".')
        self.probability = validate_probability(probability, "probability")
        self.tail = tail
        self.selector = ThresholdSelector(
            distance=distance,
            initial_quantile=initial_quantile,
            significance=significance,
            min_excesses=min_excesses,
            fitter=PSOFitter() if fitter is None else fitter,
            decluster=decluster,
        )
        self.spacing = int(np.ceil(distance)) if spacing is None else spacing
        if self.spacing < 1:
            raise ValueError("spacing must be at least 1.")
        self._sign = 1.0 if tail == "upper" else -1.0
        self._result: ThresholdResult | None = None
        self._threshold_probability = float("nan")
        self._extreme_threshold = float("nan")

    def fit(self, data: ArrayLike, times: ArrayLike | None = None) -> "ExtremeDetector":
        """Run the full algorithm on a series.

        Args:
            data: Observations in time order, without missing values.
            times: Date or time of each point. It should be given if the
                series has gaps. If omitted, the position is used.

        Returns:
            The same detector, now fitted.

        Raises:
            InsufficientDataError: If there are fewer than two independent
                excesses.
            ValueError: If the data or the times are not valid.

        Warns:
            ConvergenceWarning: If no threshold passes the tests. The detector
                is still fitted and ``threshold_result_.converged`` is
                ``False``.
        """
        x = self._sign * as_vector(data)
        result = self.selector.select(x, times)
        self._threshold_probability = non_exceedance_probability(x, result.threshold, self.spacing)
        self._result = result
        self._extreme_threshold = self._sign * self._find_value(result)
        return self

    def exceedance_probability(self, values: ArrayLike) -> NDArray[np.float64]:
        """Compute the probability of observing something beyond each value.

        Uses equation 9, which is only valid beyond the threshold *u*.

        Args:
            values: Values in the original scale of the data.

        Returns:
            Probabilities, or NaN for values that do not reach *u*.

        Raises:
            NotFittedError: If :meth:`fit` has not been called yet.
        """
        result = self.threshold_result_
        y = self._sign * np.asarray(values, dtype=np.float64) - result.threshold
        tail = (1.0 - self._threshold_probability) * result.distribution.sf(y)
        return np.where(y >= 0, tail, np.nan)

    def predict(self, data: ArrayLike) -> NDArray[np.bool_]:
        """Tell which points are extreme.

        Args:
            data: Values in the original scale.

        Returns:
            ``True`` for each point beyond ``extreme_threshold_``.

        Raises:
            NotFittedError: If :meth:`fit` has not been called yet.
        """
        limit = self._sign * self.extreme_threshold_
        return self._sign * np.asarray(data, dtype=np.float64) > limit

    @property
    def threshold_result_(self) -> ThresholdResult:
        """Threshold *u*, fitted GPD and result of the tests."""
        if self._result is None:
            raise NotFittedError("Call fit() first.")
        return self._result

    @property
    def threshold_probability_(self) -> float:
        """Estimate of P(X ≤ u)."""
        self.threshold_result_  # checks that it is fitted
        return self._threshold_probability

    @property
    def extreme_threshold_(self) -> float:
        """Value beyond which a point is considered extreme."""
        self.threshold_result_  # checks that it is fitted
        return self._extreme_threshold

    def _find_value(self, result: ThresholdResult) -> float:
        """Find v = u + k·c with P(X > v) ≤ p̂ and the smallest possible k.

        The step *c* is that of the selector (steps 7 and 8). The search
        doubles k and then bisects: it gives the same value as going up one
        step at a time, but finishes quickly even if the tail is heavy.

        Args:
            result: Chosen threshold and fitted GPD.

        Returns:
            Value *v*, in the scale used by the selector.
        """
        prob_above_u = 1.0 - self._threshold_probability

        def is_rare_enough(k: int) -> bool:
            """Tell whether P(X > u + k·c) ≤ p̂.

            Args:
                k: Number of steps above the threshold.

            Returns:
                ``True`` if the probability is already low enough.
            """
            tail = result.distribution.sf(k * result.step)
            return bool(prob_above_u * tail <= self.probability)

        if is_rare_enough(0):
            return result.threshold
        low, high = 0, 1
        while not is_rare_enough(high):
            low, high = high, high * 2
        while high - low > 1:
            middle = (low + high) // 2
            if is_rare_enough(middle):
                high = middle
            else:
                low = middle
        return result.threshold + high * result.step
