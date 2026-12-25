"""Distribución generalizada de Pareto (ecuación 5 de la tesis)."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import genpareto


@dataclass(frozen=True)
class GPD:
    """Distribución generalizada de Pareto de los excesos sobre un umbral.

    Attributes:
        xi: Parámetro de forma (ξ). Si es negativo, la cola es acotada.
        sigma: Parámetro de escala (σ), mayor que 0.
    """

    xi: float
    sigma: float

    def __post_init__(self) -> None:
        """Comprueba los parámetros.

        Raises:
            ValueError: Si ``sigma`` no es positivo o alguno no es finito.
        """
        if not (np.isfinite(self.xi) and np.isfinite(self.sigma) and self.sigma > 0):
            raise ValueError("xi y sigma deben ser finitos, y sigma mayor que 0.")

    def acumulada(self, y: ArrayLike) -> NDArray[np.float64]:
        """Calcula P(Y ≤ y).

        Args:
            y: Excesos sobre el umbral.

        Returns:
            Probabilidad acumulada de cada exceso.
        """
        return np.asarray(genpareto.cdf(y, self.xi, scale=self.sigma))

    def supervivencia(self, y: ArrayLike) -> NDArray[np.float64]:
        """Calcula P(Y > y).

        Args:
            y: Excesos sobre el umbral.

        Returns:
            Probabilidad de superar cada exceso.
        """
        return np.asarray(genpareto.sf(y, self.xi, scale=self.sigma))

    def log_verosimilitud(self, y: ArrayLike) -> float:
        """Calcula la log-verosimilitud (ecuación 10 de la tesis).

        Args:
            y: Excesos observados.

        Returns:
            Log-verosimilitud, o ``-inf`` si algún exceso es imposible.
        """
        parametros = np.array([[self.xi, self.sigma]])
        return float(log_verosimilitud(parametros, np.asarray(y, dtype=np.float64))[0])


def es_valida(parametros: NDArray[np.float64], y_max: float) -> NDArray[np.bool_]:
    """Indica qué pares (ξ, σ) cumplen las restricciones de la sección 3.3.

    Las restricciones son ξ ≥ -1, σ > 0 y (ξ/σ)·y_max > -1.

    Args:
        parametros: Matriz de forma ``(m, 2)`` con columnas ξ y σ.
        y_max: Mayor exceso observado.

    Returns:
        Vector de ``m`` booleanos.
    """
    xi, sigma = parametros[:, 0], parametros[:, 1]
    return (xi >= -1.0) & (sigma > 0.0) & (sigma + xi * y_max > 0.0)


def log_verosimilitud(
    parametros: NDArray[np.float64], y: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Evalúa la ecuación 10 para varios pares (ξ, σ) a la vez.

    Args:
        parametros: Matriz de forma ``(m, 2)`` con columnas ξ y σ.
        y: Vector de excesos observados.

    Returns:
        Vector de ``m`` log-verosimilitudes; ``-inf`` en los pares no válidos.
    """
    resultado = np.full(len(parametros), -np.inf)
    validos = es_valida(parametros, float(np.max(y)))
    xi, sigma = parametros[validos, 0], parametros[validos, 1]
    n = y.size
    exponencial = np.abs(xi) < 1e-8
    xi_seguro = np.where(exponencial, 1.0, xi)
    suma_log = np.log1p((xi_seguro / sigma)[:, None] * y[None, :]).sum(axis=1)
    general = -n * np.log(sigma) - (1.0 + 1.0 / xi_seguro) * suma_log
    limite = -n * np.log(sigma) - y.sum() / sigma
    resultado[validos] = np.where(exponencial, limite, general)
    return resultado
