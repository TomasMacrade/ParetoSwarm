"""Tests for the goodness-of-fit tests."""

import numpy as np
import pytest
from scipy.stats import cramervonmises, genpareto

from paretoswarm import GPD
from paretoswarm.goodness_of_fit import (
    anderson_darling,
    check_fit,
    cramer_von_mises,
    critical_values,
    p_values,
)


def test_cramer_von_mises_matches_scipy() -> None:
    """Equation 17 gives the same result as SciPy."""
    y = genpareto.rvs(0.1, size=40, random_state=0)
    expected = cramervonmises(y, genpareto(0.1).cdf).statistic
    assert cramer_von_mises(y, GPD(0.1, 1.0)) == pytest.approx(expected)


def test_anderson_darling_by_hand() -> None:
    """With a single point at the median, A² = -1 + 2·log(2)."""
    assert anderson_darling([np.log(2)], GPD(0.0, 1.0)) == pytest.approx(2 * np.log(2) - 1)


@pytest.mark.parametrize("xi", [-0.5, -0.2, 0.0, 0.5])
def test_p_values_invert_critical_values(xi: float) -> None:
    """At the critical value of level α, the p-value is α."""
    for alpha in (0.05, 0.25, 0.5):
        np.testing.assert_allclose(p_values(xi, *critical_values(xi, alpha)), alpha, atol=1e-4)


def test_critical_values_grow_as_significance_drops() -> None:
    """A smaller level requires more evidence to reject."""
    a2, w2 = np.transpose([critical_values(0.0, alpha) for alpha in (0.5, 0.25, 0.1, 0.01)])
    assert np.all(np.diff(a2) > 0) and np.all(np.diff(w2) > 0)


def test_size_of_the_test() -> None:
    """If the GPD is correct, it is rejected about 25% of the time."""
    rng = np.random.default_rng(0)
    rejections = 0
    for _ in range(300):
        y = genpareto.rvs(0.0, size=200, random_state=rng)
        shape, _, scale = genpareto.fit(y, floc=0)
        rejections += anderson_darling(y, GPD(shape, scale)) > critical_values(shape, 0.25)[0]
    assert 0.17 < rejections / 300 < 0.33


def test_rejects_a_wrong_distribution() -> None:
    """Data concentrated away from 0 are not compatible with an exponential."""
    y = np.random.default_rng(0).normal(5, 0.5, 200)
    assert not check_fit(y, GPD(0.0, float(y.mean())), 0.05).passed
