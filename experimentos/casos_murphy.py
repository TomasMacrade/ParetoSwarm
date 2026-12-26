"""Prueba ParetoSwarm en los casos simulados de Murphy, Tawn y Varty (2025).

Usa las series que publicaron los autores y los umbrales que eligieron sus
códigos originales en R para tres métodos: el propio (EQD), el de Wadsworth
(2016) y el de Northrop et al. (2017). Es un terreno neutral, o favorable a
ellos: los casos no se diseñaron para esta librería.

Los datos son independientes, así que no se agrupan. Los resultados se analizan
en ``umbral.ipynb``. Para regenerarlos desde la raíz del repositorio::

    pip install -e ".[experimentos]"
    python experimentos/casos_murphy.py
"""

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from urllib.parse import quote

import numpy as np
import pandas as pd
from scipy import stats

from comparacion import CARPETA, RESULTADOS
from paretoswarm import GPD
from umbral import Modelo, umbral_automatico, umbral_bader, umbral_fijo

URL = (
    "https://raw.githubusercontent.com/conor-murphy4/automated_threshold_selection/"
    "5126754ac9f5037c03dd7dd206a9913d26a11046/"
)
SERIES = 200
METODOS = {
    "ParetoSwarm desde 5 %": partial(umbral_automatico, cuantil=0.05),
    "ParetoSwarm desde 80 %": partial(umbral_automatico, cuantil=0.8),
    "ParetoSwarm desde 90 %": partial(umbral_automatico, cuantil=0.9),
    "Bader et al.": partial(umbral_bader, cuantil=0.75),
    "Umbral fijo 90 %": partial(umbral_fijo, cuantil=0.9),
}
ORIGINALES = {"Murphy et al.": "eqd", "Wadsworth": "wads", "Northrop et al.": "north"}


@dataclass(frozen=True)
class Caso:
    """Caso simulado con cola conocida.

    Attributes:
        datos: Nombre del archivo de datos.
        sufijo: Terminación de los archivos con los umbrales de los autores.
        superar_uno: Probabilidad de superar 1, donde empieza la GPD, o
            ``None`` si los datos son normales.
        sigma: Escala de la GPD en ese umbral.
        xi: Forma de la GPD.
    """

    datos: str
    sufijo: str
    superar_uno: float | None = None
    sigma: float = 0.0
    xi: float = 0.0

    def verdadero(self, p: float) -> float:
        """Calcula el valor que se supera con probabilidad ``p``.

        Args:
            p: Probabilidad de superar el valor.

        Returns:
            Valor verdadero.
        """
        if self.superar_uno is None:
            return float(stats.norm.isf(p))
        return 1 + float(stats.genpareto.isf(p / self.superar_uno, self.xi, scale=self.sigma))


CASOS = {
    "Caso 1 (n = 1200)": Caso("Case_1", "case1", 5 / 6, 0.5, 0.1),
    "Caso 2 (n = 480)": Caso("Case_2", "case2", 5 / 6, 0.5, 0.1),
    "Caso 3 (n = 2400)": Caso("Case_3", "case3", 5 / 6, 0.5, -0.05),
    "Caso 4 (n = 1000)": Caso("Case_4", "case4", 1 - 0.7206618, 0.6, 0.1),
    "Normal (n = 2000)": Caso("Gaussian", "gauss"),
}


def _leer(ruta: str) -> pd.DataFrame:
    """Lee un archivo de los autores, descargándolo la primera vez.

    Args:
        ruta: Ruta dentro de su repositorio.

    Returns:
        Tabla leída.
    """
    archivo = CARPETA / "datos" / "murphy" / ruta.rsplit("/", 1)[-1]
    if not archivo.exists():
        archivo.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(URL + quote(ruta), index_col=0).to_csv(archivo)
    return pd.read_csv(archivo, index_col=0)


def _filas(nombre: str, serie: int, metodo: str, modelo: Modelo, n: int) -> list[dict[str, object]]:
    """Evalúa un modelo en los tres eventos del artículo.

    Args:
        nombre: Clave de :data:`CASOS`.
        serie: Número de serie.
        metodo: Nombre del método.
        modelo: Modelo de la cola.
        n: Cantidad de datos de la serie.

    Returns:
        Una fila por probabilidad: 1/n, 1/(10n) y 1/(100n).
    """
    return [
        {
            "caso": nombre,
            "serie": serie,
            "metodo": metodo,
            "evento": f"1/({k}n)" if k > 1 else "1/n",
            "error": modelo.valor(1 / (k * n)) - CASOS[nombre].verdadero(1 / (k * n)),
            "cuantil": modelo.cuantil,
        }
        for k in (1, 10, 100)
    ]


def _evaluar(tarea: tuple[str, int, np.ndarray]) -> list[dict[str, object]]:
    """Aplica los métodos de :data:`METODOS` a una serie.

    Args:
        tarea: Caso, número de serie y datos.

    Returns:
        Una fila por método y probabilidad.
    """
    nombre, serie, x = tarea
    t = np.arange(x.size, dtype=np.float64)
    filas: list[dict[str, object]] = []
    for metodo, funcion in METODOS.items():
        filas += _filas(nombre, serie, metodo, funcion(x, t, distancia=1), x.size)
    return filas


def _originales(nombre: str, datos: pd.DataFrame) -> list[dict[str, object]]:
    """Evalúa los umbrales y parámetros publicados por los autores.

    Args:
        nombre: Clave de :data:`CASOS`.
        datos: Series del caso, una por columna.

    Returns:
        Una fila por serie, método y probabilidad. Se omiten las series en las
        que el método original no devolvió un umbral.
    """
    filas: list[dict[str, object]] = []
    for metodo, prefijo in ORIGINALES.items():
        tabla = _leer(f"output/threshold_selection/{prefijo}_{CASOS[nombre].sufijo}.csv")
        for serie in range(SERIES):
            fila = tabla.iloc[serie]
            if fila[["thr", "scale", "shape", "len"]].isna().any():
                continue
            x = datos.iloc[:, serie].to_numpy()
            modelo = Modelo(
                float(fila["thr"]),
                GPD(float(fila["shape"]), float(fila["scale"])),
                float(fila["len"]) / x.size,
                True,
                float(np.mean(x <= fila["thr"])),
            )
            filas += _filas(nombre, serie, metodo, modelo, x.size)
    return filas


def experimento() -> pd.DataFrame:
    """Compara todos los métodos en los casos de los autores.

    Returns:
        Una fila por caso, serie, método y probabilidad.
    """
    tareas: list[tuple[str, int, np.ndarray]] = []
    filas: list[dict[str, object]] = []
    for nombre, caso in CASOS.items():
        datos = _leer(f"data/{caso.datos}.csv")
        filas += _originales(nombre, datos)
        tareas += [(nombre, i, datos.iloc[:, i].to_numpy()) for i in range(SERIES)]
    with ProcessPoolExecutor() as procesos:
        for grupo in procesos.map(_evaluar, tareas, chunksize=4):
            filas += grupo
    return pd.DataFrame(filas)


def main() -> None:
    """Ejecuta el experimento y guarda sus resultados."""
    RESULTADOS.mkdir(exist_ok=True)
    inicio = time.perf_counter()
    experimento().to_csv(RESULTADOS / "casos_murphy.csv.gz", index=False, float_format="%.6g")
    print(f"casos_murphy: {time.perf_counter() - inicio:.0f} s")


if __name__ == "__main__":
    main()
