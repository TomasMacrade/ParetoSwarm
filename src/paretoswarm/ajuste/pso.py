"""Ajuste de la GPD por enjambre de partículas (algoritmo 3 de la tesis)."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isqrt

import numpy as np
import pyswarms.backend as ps
from numpy.typing import ArrayLike, NDArray
from pyswarms.backend.topology import Ring

from .._validacion import como_vector
from ..distribuciones import GPD
from ..distribuciones.gpd import es_valida, log_verosimilitud
from .base import ResultadoAjuste


@dataclass(frozen=True)
class AjustadorPSO:
    """Maximiza la verosimilitud de la GPD con PSO *local best* (*lbest*).

    La vecindad y la velocidad (ecuación 15) las calcula ``pyswarms``: en cada
    iteración, la topología ``Ring(static=False)`` busca las *k* partículas más
    cercanas. La grilla inicial y las restricciones de la GPD son propias de
    este algoritmo y se implementan acá.

    Los valores por defecto son los de la sección 5.2.

    Attributes:
        particulas: Cantidad *j* de partículas; debe ser un cuadrado perfecto.
        c1: Peso del máximo personal.
        c2: Peso del máximo local.
        vecinos: Cantidad *k* de partículas cercanas, contando a la propia.
        iteraciones: Cantidad de iteraciones.
        semilla: Semilla para obtener resultados reproducibles, o ``None``.
    """

    particulas: int = 100
    c1: float = 0.1
    c2: float = 0.2
    vecinos: int = 3
    iteraciones: int = 250
    semilla: int | None = None

    def __post_init__(self) -> None:
        """Comprueba los hiperparámetros.

        Raises:
            ValueError: Si alguno está fuera de su rango.
        """
        if self.particulas < 4 or isqrt(self.particulas) ** 2 != self.particulas:
            raise ValueError("particulas debe ser un cuadrado perfecto, de 4 o más.")
        if self.c1 <= 0 or self.c2 <= 0:
            raise ValueError("c1 y c2 deben ser mayores que 0.")
        if self.vecinos < 1:
            raise ValueError("vecinos debe ser al menos 1.")
        if self.iteraciones < 1:
            raise ValueError("iteraciones debe ser al menos 1.")

    def ajustar(self, excesos: ArrayLike) -> ResultadoAjuste:
        """Estima ξ y σ a partir de los excesos sobre el umbral.

        Los excesos se dividen por su media antes de buscar, para que la grilla
        inicial sirva en cualquier unidad de medida. σ se devuelve en la escala
        original; ξ no depende de la escala.

        Args:
            excesos: Cantidades positivas en que los datos superan el umbral.

        Returns:
            Distribución estimada y su log-verosimilitud.

        Raises:
            ValueError: Si algún exceso no es positivo.
        """
        y = como_vector(excesos, "excesos")
        if np.any(y <= 0):
            raise ValueError("Todos los excesos deben ser mayores que 0.")
        escala = float(y.mean())
        y = y / escala
        y_max = float(y.max())
        posiciones = self._grilla_inicial(y_max)
        with _semilla_numpy(self.semilla):
            velocidades = np.random.uniform(-0.5, 0.5, posiciones.shape)
            enjambre = ps.Swarm(
                position=posiciones,
                velocity=velocidades,
                options={"c1": self.c1, "c2": self.c2, "w": 1.0},
            )
            enjambre.pbest_pos = posiciones.copy()
            enjambre.pbest_cost = -log_verosimilitud(posiciones, y)
            topologia = Ring(static=False)
            k = min(self.vecinos, len(posiciones))
            for _ in range(self.iteraciones):
                enjambre.best_pos, _ = topologia.compute_gbest(enjambre, p=2, k=k)
                enjambre.velocity = topologia.compute_velocity(enjambre)
                propuesta = enjambre.position + enjambre.velocity
                legales = es_valida(propuesta, y_max)
                enjambre.position = np.where(legales[:, None], propuesta, enjambre.position)
                enjambre.current_cost = -log_verosimilitud(enjambre.position, y)
                enjambre.pbest_pos, enjambre.pbest_cost = ps.compute_pbest(enjambre)
        mejor = int(np.argmin(enjambre.pbest_cost))
        xi, sigma = enjambre.pbest_pos[mejor]
        return ResultadoAjuste(
            distribucion=GPD(xi=float(xi), sigma=float(sigma) * escala),
            log_verosimilitud=-float(enjambre.pbest_cost[mejor]) - y.size * float(np.log(escala)),
        )

    def _grilla_inicial(self, y_max: float) -> NDArray[np.float64]:
        """Distribuye las partículas en -1 ≤ ξ < 3 y 0 < σ ≤ 4.

        Args:
            y_max: Mayor exceso normalizado.

        Returns:
            Matriz ``(m, 2)`` con las partículas que cumplen las restricciones.
        """
        lado = isqrt(self.particulas)
        paso = 4.0 / lado
        xi = -1.0 + paso * np.arange(lado)
        sigma = paso * np.arange(1, lado + 1)
        grilla = np.array(np.meshgrid(xi, sigma, indexing="ij")).reshape(2, -1).T
        return grilla[es_valida(grilla, y_max)]


@contextmanager
def _semilla_numpy(semilla: int | None) -> Iterator[None]:
    """Fija la semilla global de NumPy y luego restaura su estado.

    Hace falta porque ``pyswarms`` usa el generador global de NumPy.

    Args:
        semilla: Semilla a usar. Con ``None`` no se modifica nada.

    Yields:
        Nada; el bloque se ejecuta con la semilla fijada.
    """
    if semilla is None:
        yield
        return
    estado = np.random.get_state()
    np.random.seed(semilla)
    try:
        yield
    finally:
        np.random.set_state(estado)
