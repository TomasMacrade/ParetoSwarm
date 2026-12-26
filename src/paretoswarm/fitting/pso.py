"""GPD fitting by particle swarm optimization (algorithm 3 of the thesis)."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isqrt

import numpy as np
import pyswarms.backend as ps
from numpy.typing import ArrayLike, NDArray
from pyswarms.backend.topology import Ring

from .._validation import as_vector
from ..distributions import GPD
from ..distributions.gpd import is_valid, log_likelihood
from .base import FitResult


@dataclass(frozen=True)
class PSOFitter:
    """Maximize the GPD likelihood with *local best* (*lbest*) PSO.

    ``pyswarms`` computes the neighborhood and the velocity (equation 15): at
    each iteration, the ``Ring(static=False)`` topology finds the *k* nearest
    particles. The initial grid and the GPD constraints are specific to this
    algorithm and are implemented here.

    The default values are those of section 5.2.

    Attributes:
        n_particles: Number *j* of particles; must be a perfect square.
        c1: Weight of the personal best.
        c2: Weight of the local best.
        n_neighbors: Number *k* of nearest particles, including itself.
        n_iterations: Number of iterations.
        seed: Seed for reproducible results, or ``None``.
    """

    n_particles: int = 100
    c1: float = 0.1
    c2: float = 0.2
    n_neighbors: int = 3
    n_iterations: int = 250
    seed: int | None = None

    def __post_init__(self) -> None:
        """Check the hyperparameters.

        Raises:
            ValueError: If any of them is out of range.
        """
        if self.n_particles < 4 or isqrt(self.n_particles) ** 2 != self.n_particles:
            raise ValueError("n_particles must be a perfect square, 4 or greater.")
        if self.c1 <= 0 or self.c2 <= 0:
            raise ValueError("c1 and c2 must be greater than 0.")
        if self.n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1.")
        if self.n_iterations < 1:
            raise ValueError("n_iterations must be at least 1.")

    def fit(self, excesses: ArrayLike) -> FitResult:
        """Estimate ξ and σ from the excesses over the threshold.

        The excesses are divided by their mean before searching, so that the
        initial grid works for any unit of measurement. σ is returned in the
        original scale; ξ does not depend on the scale.

        Args:
            excesses: Positive amounts by which the data exceed the threshold.

        Returns:
            Estimated distribution and its log-likelihood.

        Raises:
            ValueError: If any excess is not positive.
        """
        y = as_vector(excesses, "excesses")
        if np.any(y <= 0):
            raise ValueError("All excesses must be greater than 0.")
        scale = float(y.mean())
        y = y / scale
        y_max = float(y.max())
        positions = self._initial_grid(y_max)
        with _numpy_seed(self.seed):
            velocities = np.random.uniform(-0.5, 0.5, positions.shape)
            swarm = ps.Swarm(
                position=positions,
                velocity=velocities,
                options={"c1": self.c1, "c2": self.c2, "w": 1.0},
            )
            swarm.pbest_pos = positions.copy()
            swarm.pbest_cost = -log_likelihood(positions, y)
            topology = Ring(static=False)
            k = min(self.n_neighbors, len(positions))
            for _ in range(self.n_iterations):
                swarm.best_pos, _ = topology.compute_gbest(swarm, p=2, k=k)
                swarm.velocity = topology.compute_velocity(swarm)
                proposal = swarm.position + swarm.velocity
                allowed = is_valid(proposal, y_max)
                swarm.position = np.where(allowed[:, None], proposal, swarm.position)
                swarm.current_cost = -log_likelihood(swarm.position, y)
                swarm.pbest_pos, swarm.pbest_cost = ps.compute_pbest(swarm)
        best = int(np.argmin(swarm.pbest_cost))
        xi, sigma = swarm.pbest_pos[best]
        return FitResult(
            distribution=GPD(xi=float(xi), sigma=float(sigma) * scale),
            log_likelihood=-float(swarm.pbest_cost[best]) - y.size * float(np.log(scale)),
        )

    def _initial_grid(self, y_max: float) -> NDArray[np.float64]:
        """Spread the particles over -1 ≤ ξ < 3 and 0 < σ ≤ 4.

        Args:
            y_max: Largest normalized excess.

        Returns:
            ``(m, 2)`` matrix with the particles that satisfy the constraints.
        """
        side = isqrt(self.n_particles)
        step = 4.0 / side
        xi = -1.0 + step * np.arange(side)
        sigma = step * np.arange(1, side + 1)
        grid = np.array(np.meshgrid(xi, sigma, indexing="ij")).reshape(2, -1).T
        return grid[is_valid(grid, y_max)]


@contextmanager
def _numpy_seed(seed: int | None) -> Iterator[None]:
    """Set NumPy's global seed and restore its state afterwards.

    This is needed because ``pyswarms`` uses NumPy's global generator.

    Args:
        seed: Seed to use. With ``None`` nothing is changed.

    Yields:
        Nothing; the block runs with the seed set.
    """
    if seed is None:
        yield
        return
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)
