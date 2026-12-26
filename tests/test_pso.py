"""Tests for the particle swarm fit."""

import numpy as np
import pytest
from scipy.stats import genpareto

from paretoswarm import GPD, PSOFitter


@pytest.mark.parametrize("xi", [-0.3, 0.0, 0.2])
def test_reaches_the_scipy_maximum(xi: float) -> None:
    """PSO reaches the same likelihood as a classic optimizer."""
    y = genpareto.rvs(xi, scale=2, size=200, random_state=1)
    shape, _, scale = genpareto.fit(y, floc=0)
    result = PSOFitter(seed=0).fit(y)
    assert result.log_likelihood >= GPD(shape, scale).log_likelihood(y) - 0.05


def test_respects_the_constraints() -> None:
    """With small samples it keeps ξ ≥ -1 and every excess is possible."""
    for seed in range(10):
        y = genpareto.rvs(-0.4, scale=2, size=12, random_state=seed)
        gpd = PSOFitter(seed=0).fit(y).distribution
        assert gpd.xi >= -1
        assert gpd.sigma + gpd.xi * y.max() > 0


@pytest.mark.parametrize("factor", [1e-4, 0.01, 1000.0])
def test_does_not_depend_on_the_unit(factor: float) -> None:
    """Changing the unit of the data only changes the scale."""
    y = genpareto.rvs(0.1, size=100, random_state=1)
    original = PSOFitter(seed=0).fit(y)
    other = PSOFitter(seed=0).fit(y * factor)
    assert other.distribution.xi == pytest.approx(original.distribution.xi)
    assert other.distribution.sigma == pytest.approx(original.distribution.sigma * factor)
    assert other.log_likelihood == pytest.approx(other.distribution.log_likelihood(y * factor))


def test_the_seed_reproduces_the_result() -> None:
    """The same seed gives the same fit."""
    y = genpareto.rvs(0.1, size=50, random_state=3)
    assert PSOFitter(seed=5).fit(y) == PSOFitter(seed=5).fit(y)


def test_does_not_alter_the_global_generator() -> None:
    """Setting the seed does not change the user's random numbers."""
    np.random.seed(1)
    expected = np.random.random()
    np.random.seed(1)
    PSOFitter(n_iterations=2, seed=9).fit([0.5, 1.0, 2.0])
    assert np.random.random() == expected


@pytest.mark.parametrize(
    "arguments", [{"n_particles": 50}, {"c1": 0}, {"n_neighbors": 0}, {"n_iterations": 0}]
)
def test_rejects_invalid_hyperparameters(arguments: dict[str, int]) -> None:
    """Out-of-range hyperparameters raise an error."""
    with pytest.raises(ValueError):
        PSOFitter(**arguments)


def test_rejects_non_positive_excesses() -> None:
    """An excess must be greater than 0."""
    with pytest.raises(ValueError):
        PSOFitter().fit([1.0, 0.0])
