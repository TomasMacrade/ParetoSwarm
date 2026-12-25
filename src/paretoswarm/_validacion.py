"""Validación de argumentos compartida por los módulos."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .excepciones import DatosInsuficientesError


def como_vector(datos: ArrayLike, nombre: str = "datos") -> NDArray[np.float64]:
    """Convierte la entrada en un vector de reales finitos.

    Args:
        datos: Secuencia unidimensional de números.
        nombre: Nombre del argumento, para los mensajes de error.

    Returns:
        Copia de los datos como arreglo de una dimensión.

    Raises:
        DatosInsuficientesError: Si no hay ningún dato.
        ValueError: Si no es unidimensional o contiene NaN o infinitos.
    """
    vector = np.array(datos, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{nombre} debe tener una sola dimensión.")
    if vector.size == 0:
        raise DatosInsuficientesError(f"{nombre} está vacío.")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{nombre} contiene NaN o infinitos.")
    return vector


def como_tiempos(tiempos: ArrayLike | None, n: int) -> NDArray[np.float64]:
    """Convierte los instantes de observación a números crecientes.

    Args:
        tiempos: Fechas (se convierten a días) o números en cualquier unidad.
            Si es ``None`` se usa la posición de cada dato: 0, 1, 2, ...
        n: Cantidad de observaciones esperada.

    Returns:
        Vector de ``n`` instantes. Las fechas quedan expresadas en días.

    Raises:
        ValueError: Si la longitud no coincide, falta algún instante o no
            están en orden estrictamente creciente.
    """
    if tiempos is None:
        return np.arange(n, dtype=np.float64)
    crudos = np.asarray(tiempos)
    if crudos.dtype == object or crudos.dtype.kind in "US":
        crudos = crudos.astype("datetime64[us]")
    if crudos.dtype.kind == "M":
        if np.any(np.isnat(crudos)):
            raise ValueError("tiempos contiene fechas faltantes.")
        crudos = (crudos - crudos.min()) / np.timedelta64(1, "D") if crudos.size else crudos
    vector = como_vector(crudos, "tiempos")
    if vector.size != n:
        raise ValueError("tiempos debe tener la misma longitud que los datos.")
    if np.any(np.diff(vector) <= 0):
        raise ValueError("tiempos debe ser estrictamente creciente.")
    return vector


def validar_probabilidad(valor: float, nombre: str) -> float:
    """Comprueba que un valor esté estrictamente entre 0 y 1.

    Args:
        valor: Número a comprobar.
        nombre: Nombre del argumento, para el mensaje de error.

    Returns:
        El mismo valor.

    Raises:
        ValueError: Si está fuera del intervalo abierto (0, 1).
    """
    if not 0.0 < valor < 1.0:
        raise ValueError(f"{nombre} debe estar entre 0 y 1, sin incluirlos.")
    return float(valor)
