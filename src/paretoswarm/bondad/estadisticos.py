"""Estadísticos de Anderson-Darling y Cramér-von Mises."""

import numpy as np
from numpy.typing import ArrayLike

from .._validacion import como_vector
from ..distribuciones import GPD


def anderson_darling(excesos: ArrayLike, distribucion: GPD) -> float:
    """Calcula el estadístico A² (ecuación 16 de la tesis).

    Args:
        excesos: Excesos sobre el umbral, en cualquier orden.
        distribucion: GPD ajustada a esos excesos.

    Returns:
        Valor de A²; cuanto mayor es, peor es el ajuste.
    """
    y = np.sort(como_vector(excesos, "excesos"))
    n = y.size
    minimo = np.finfo(np.float64).tiny
    log_f = np.log(np.maximum(distribucion.acumulada(y), minimo))
    log_s = np.log(np.maximum(distribucion.supervivencia(y), minimo))
    pesos = 2 * np.arange(1, n + 1) - 1
    return float(-n - np.sum(pesos * (log_f + log_s[::-1])) / n)


def cramer_von_mises(excesos: ArrayLike, distribucion: GPD) -> float:
    """Calcula el estadístico W² (ecuación 17 de la tesis).

    Args:
        excesos: Excesos sobre el umbral, en cualquier orden.
        distribucion: GPD ajustada a esos excesos.

    Returns:
        Valor de W²; cuanto mayor es, peor es el ajuste.
    """
    y = np.sort(como_vector(excesos, "excesos"))
    n = y.size
    esperados = (2 * np.arange(1, n + 1) - 1) / (2 * n)
    return float(1 / (12 * n) + np.sum((distribucion.acumulada(y) - esperados) ** 2))
