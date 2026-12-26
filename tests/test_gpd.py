"""Tests for the generalized Pareto distribution."""

import numpy as np
import pytest
from scipy.stats import genpareto

from paretoswarm import GPD


@pytest.mark.parametrize("xi", [-0.4, 0.0, 0.3])
def test_log_likelihood_matches_scipy(xi: float) -> None:
    """Equation 10 gives the same result as SciPy, even with ξ = 0."""
    y = np.array([0.1, 0.5, 1.2, 2.0])
    expected = genpareto.logpdf(y, xi, scale=2).sum()
    assert GPD(xi, 2.0).log_likelihood(y) == pytest.approx(expected)


def test_log_likelihood_of_an_impossible_excess() -> None:
    """With ξ < 0 the tail ends at -σ/ξ."""
    assert GPD(-0.5, 1.0).log_likelihood([1.0, 2.5]) == -np.inf


def test_cdf_and_sf_add_up_to_one() -> None:
    """Both functions are complementary."""
    y = np.linspace(0, 5, 20)
    gpd = GPD(0.1, 1.5)
    np.testing.assert_allclose(gpd.cdf(y) + gpd.sf(y), 1)


@pytest.mark.parametrize("sigma", [0.0, -1.0, np.nan])
def test_rejects_invalid_scales(sigma: float) -> None:
    """The scale must be positive and finite."""
    with pytest.raises(ValueError):
        GPD(0.1, sigma)
