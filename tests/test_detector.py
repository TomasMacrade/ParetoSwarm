"""Tests for threshold selection and the full algorithm."""

import warnings

import numpy as np
import pytest
from scipy import stats

from paretoswarm import (
    GPD,
    ConvergenceWarning,
    ExtremeDetector,
    FitResult,
    InsufficientDataError,
    NotFittedError,
    PSOFitter,
    ThresholdSelector,
)

PSO = PSOFitter(seed=0)


@pytest.fixture(scope="module")
def series() -> np.ndarray:
    """Normal series of 5000 points."""
    return np.random.default_rng(0).normal(size=5000)


def test_finds_where_the_tail_starts() -> None:
    """If the tail changes at the 95% quantile, the threshold rises to it."""
    p = np.random.default_rng(0).uniform(size=10_000)
    cut = stats.norm.isf(0.05)
    tail = cut + stats.genpareto.isf(np.minimum(p / 0.05, 1), 0.1, scale=2)
    x = np.where(p > 0.05, stats.norm.isf(p), tail)
    result = ThresholdSelector(distance=1, fitter=PSO).select(x)
    assert result.converged
    assert 0.94 < np.mean(x <= result.threshold) < 0.98


def test_without_convergence_returns_to_the_initial_threshold() -> None:
    """With very discrete data it warns and uses the first threshold."""
    x = np.round(np.random.default_rng(1).normal(size=1500))
    with pytest.warns(ConvergenceWarning):
        result = ThresholdSelector(fitter=PSO).select(x)
    assert not result.converged
    assert result.n_steps == 0
    assert result.threshold == np.quantile(x, 0.9)


def test_constant_data_raise_an_error() -> None:
    """Without excesses there is nothing to fit."""
    with pytest.raises(InsufficientDataError):
        ExtremeDetector().fit(np.ones(100))


@pytest.mark.parametrize("decluster", ["always", "tests", "never"])
def test_estimates_a_known_value(series: np.ndarray, decluster: str) -> None:
    """The extreme value of a normal is close to the true one."""
    detector = ExtremeDetector(probability=0.001, distance=1, fitter=PSO, decluster=decluster)
    assert detector.fit(series).extreme_threshold_ == pytest.approx(stats.norm.isf(0.001), abs=0.4)


def test_finds_the_smallest_value_that_qualifies(series: np.ndarray) -> None:
    """The probability is low enough at the chosen value, but not one step before."""
    detector = ExtremeDetector(probability=0.001, fitter=PSO).fit(series)
    v, step = detector.extreme_threshold_, detector.threshold_result_.step
    current, previous = detector.exceedance_probability([v, v - step])
    assert current <= 0.001 < previous


def test_the_lower_tail_is_symmetric(series: np.ndarray) -> None:
    """Looking for minima is the same as looking for maxima with the sign flipped."""
    upper = ExtremeDetector(fitter=PSO).fit(series)
    lower = ExtremeDetector(tail="lower", fitter=PSO).fit(-series)
    assert lower.extreme_threshold_ == pytest.approx(-upper.extreme_threshold_)
    np.testing.assert_array_equal(lower.predict(-series), upper.predict(series))


def test_predict_and_probability(series: np.ndarray) -> None:
    """Only what exceeds the value is extreme; below the threshold there is no model."""
    detector = ExtremeDetector(fitter=PSO).fit(series)
    v = detector.extreme_threshold_
    np.testing.assert_array_equal(detector.predict([v - 0.01, v, v + 0.01]), [False, False, True])
    assert np.isnan(detector.exceedance_probability([0.0])[0])


def test_accepts_another_fitter(series: np.ndarray) -> None:
    """Any object with ``fit`` can replace PSO."""

    class Exponential:
        """Fits a GPD with ξ = 0."""

        def fit(self, excesses: np.ndarray) -> FitResult:
            """Use the mean of the excesses as the scale."""
            gpd = GPD(0.0, float(np.mean(excesses)))
            return FitResult(gpd, gpd.log_likelihood(excesses))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        detector = ExtremeDetector(fitter=Exponential()).fit(series)
    assert detector.threshold_result_.distribution.xi == 0


def test_the_recommended_option_is_the_default() -> None:
    """By default, only the tests use cluster maxima."""
    assert ThresholdSelector().decluster == "tests"
    assert ExtremeDetector().selector.decluster == "tests"


def test_declustering_only_in_the_tests(series: np.ndarray) -> None:
    """It keeps the threshold from the thesis and fits all the excesses."""
    always = ThresholdSelector(fitter=PSO, decluster="always").select(series)
    tests = ThresholdSelector(fitter=PSO, decluster="tests").select(series)
    excesses = series[series > tests.threshold] - tests.threshold
    assert tests.threshold == always.threshold
    assert tests.goodness_of_fit == always.goodness_of_fit
    assert tests.n_excesses == always.n_excesses < tests.n_fitted
    assert tests.n_fitted == excesses.size
    assert tests.distribution == PSO.fit(excesses).distribution


def test_never_declustering_uses_all_the_excesses(series: np.ndarray) -> None:
    """Not declustering is the same as treating each point as a cluster."""
    never = ThresholdSelector(fitter=PSO, decluster="never").select(series)
    each_one = ThresholdSelector(fitter=PSO, distance=1, decluster="always").select(series)
    assert never == each_one
    assert never.n_excesses == never.n_fitted == np.sum(series > never.threshold)


def test_reading_results_before_fitting_raises_an_error() -> None:
    """Results only exist after ``fit``."""
    with pytest.raises(NotFittedError):
        ExtremeDetector().extreme_threshold_


@pytest.mark.parametrize(
    "arguments",
    [
        {"probability": 0},
        {"probability": 1},
        {"distance": 0},
        {"initial_quantile": 1},
        {"significance": 0},
        {"min_excesses": 1},
        {"spacing": 0},
        {"tail": "left"},
        {"decluster": "sometimes"},
    ],
)
def test_rejects_invalid_parameters(arguments: dict[str, object]) -> None:
    """Out-of-range parameters raise an error when creating the detector."""
    with pytest.raises(ValueError):
        ExtremeDetector(**arguments)


@pytest.mark.parametrize(
    ("data", "times"),
    [
        ([1.0, np.nan, 2.0], None),
        ([], None),
        ([[1.0, 2.0]], None),
        ([1.0, 2.0, 3.0], [0, 1]),
        ([1.0, 2.0, 3.0], [0, 2, 1]),
        ([1.0, 2.0], np.array(["2020-01-01", "NaT"], dtype="datetime64[D]")),
    ],
)
def test_rejects_invalid_data(data: list, times: object) -> None:
    """Missing values, wrong shapes and inconsistent times raise an error."""
    with pytest.raises(ValueError):
        ExtremeDetector().fit(data, times)
