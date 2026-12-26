"""Tests for independence and threshold probability."""

import numpy as np
import pytest

from paretoswarm.dependence import cluster_maxima, non_exceedance_probability


def test_keeps_the_maximum_of_each_cluster() -> None:
    """Nearby points form one cluster; distant ones, another."""
    data = [0, 5, 7, 6, 0, 0, 0, 0, 0, 9, 0]
    np.testing.assert_array_equal(cluster_maxima(data, 1, distance=4), [7, 9])


def test_the_exact_distance_separates_clusters() -> None:
    """Two points exactly at the minimum distance are independent."""
    data = [5, 0, 0, 0, 6]
    assert cluster_maxima(data, 1, distance=4).size == 2
    assert cluster_maxima(data, 1, distance=5).size == 1


def test_uses_dates_and_not_positions() -> None:
    """A gap in the dates separates points that are contiguous."""
    dates = np.array(["2020-01-01", "2020-01-02", "2020-02-01"], dtype="datetime64[D]")
    np.testing.assert_array_equal(cluster_maxima([5, 6, 7], 1, 4, dates), [6, 7])


def test_without_excesses_returns_empty() -> None:
    """The comparison with the threshold is strict."""
    assert cluster_maxima([1, 2, 3], 3, distance=1).size == 0


def test_probability_with_equal_subsets_is_the_proportion() -> None:
    """With subsets of the same size it matches the simple proportion."""
    data = np.arange(12)
    assert non_exceedance_probability(data, 8, spacing=4) == pytest.approx(9 / 12)


def test_probability_averages_the_subsets() -> None:
    """With different sizes, each subset has the same weight."""
    # Subsets: [0, 9, 0] -> 2/3 and [9, 0] -> 1/2.
    assert non_exceedance_probability([0, 9, 9, 0, 0], 1, 2) == pytest.approx((2 / 3 + 1 / 2) / 2)
