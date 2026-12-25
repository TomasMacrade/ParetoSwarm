"""Probabilidad del umbral con datos dependientes (algoritmo 2 de la tesis)."""

import numpy as np
from numpy.typing import ArrayLike

from .._validacion import como_vector


def probabilidad_no_excedencia(datos: ArrayLike, umbral: float, separacion: int) -> float:
    """Estima P(X ≤ u) promediando subconjuntos de datos espaciados.

    El subconjunto *e* contiene los datos e, e + D, e + 2D, ... Se calcula la
    proporción de datos menores o iguales al umbral en cada subconjunto
    (ecuación 7) y luego el promedio de las proporciones (ecuación 8).

    Args:
        datos: Observaciones en orden temporal.
        umbral: Umbral *u*.
        separacion: Cantidad *D* de posiciones entre datos de un subconjunto.

    Returns:
        Estimación de P(X ≤ u), entre 0 y 1.

    Raises:
        ValueError: Si ``separacion`` es menor que 1 o los datos no son válidos.
    """
    if separacion < 1:
        raise ValueError("separacion debe ser al menos 1.")
    x = como_vector(datos)
    grupos = min(separacion, x.size)
    proporciones = [np.mean(x[e::separacion] <= umbral) for e in range(grupos)]
    return float(np.mean(proporciones))
