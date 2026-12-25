"""Independencia de los datos sobre el umbral (algoritmo 1 de la tesis)."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._validacion import como_tiempos, como_vector


def maximos_independientes(
    datos: ArrayLike,
    umbral: float,
    distancia: float,
    tiempos: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Agrupa los datos sobre el umbral y conserva el máximo de cada grupo.

    Dos datos consecutivos sobre el umbral pertenecen al mismo grupo si los
    separa una distancia temporal menor que ``distancia``.

    Args:
        datos: Observaciones en orden temporal.
        umbral: Umbral *u*; se consideran los datos estrictamente mayores.
        distancia: Distancia mínima entre grupos, en la unidad de ``tiempos``
            (días si son fechas).
        tiempos: Instante de cada dato. Si se omite, se usa su posición.

    Returns:
        Máximo de cada grupo. Vacío si ningún dato supera el umbral.

    Raises:
        ValueError: Si ``distancia`` no es positiva o los datos no son válidos.
    """
    if not distancia > 0:
        raise ValueError("distancia debe ser mayor que 0.")
    x = como_vector(datos)
    t = como_tiempos(tiempos, x.size)
    sobre = x > umbral
    if not np.any(sobre):
        return np.empty(0)
    x, t = x[sobre], t[sobre]
    inicios = np.concatenate(([0], np.flatnonzero(np.diff(t) >= distancia) + 1))
    return np.maximum.reduceat(x, inicios)
