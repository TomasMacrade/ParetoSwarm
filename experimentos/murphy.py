"""Compara ParetoSwarm con el método de Murphy, Tawn y Varty (2025).

Contiene dos experimentos, que se analizan en ``murphy.ipynb``:

1. Casos simulados de los autores: usa las series que publicaron y los umbrales
   que eligieron sus códigos originales en R para tres métodos: el propio (EQD),
   el de Wadsworth (2016) y el de Northrop et al. (2017). Los datos son
   independientes, así que no se agrupan.
2. Series reales de ``umbral.py``: usa una implementación propia de EQD.

Para regenerar los resultados desde la raíz del repositorio::

    pip install -e ".[experimentos]"
    python experimentos/murphy.py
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
from paretoswarm.dependencia import maximos_independientes
from umbral import (
    DISTANCIA,
    Metodos,
    Modelo,
    Serie,
    _modelo,
    experimento_series,
    umbral_automatico,
    umbral_bader,
    umbral_fijo,
)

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


def _mv_por_lote(y: Serie) -> tuple[Serie, Serie]:
    """Ajusta una GPD por máxima verosimilitud a cada fila de una matriz.

    Usa la verosimilitud perfilada en θ = ξ/σ, que depende de un solo
    parámetro: primero una grilla y después una búsqueda de sección áurea. Se
    exige ξ ≥ -1.

    Args:
        y: Matriz con una muestra de excesos por fila.

    Returns:
        Vectores de ξ y de σ.
    """
    maximo = y.max(axis=1)

    def perfil(v: Serie) -> tuple[Serie, Serie, Serie]:
        """Evalúa la verosimilitud perfilada en θ = (exp(v) - 1)/máximo.

        Args:
            v: Un punto por fila.

        Returns:
            Log-verosimilitud media, ξ y σ.
        """
        v = np.where(np.abs(v) < 1e-6, 1e-6, v)
        theta = np.expm1(v) / maximo
        xi = np.log1p(theta[:, None] * y).mean(axis=1)
        sigma = xi / theta
        return np.where(xi >= -1, -np.log(sigma) - xi - 1, -np.inf), xi, sigma

    grilla = np.concatenate((-np.geomspace(12, 0.02, 25), np.geomspace(0.02, 8, 25)))
    valores = np.array([perfil(np.full(len(y), v))[0] for v in grilla])
    mejor = valores.argmax(axis=0)
    a = grilla[np.maximum(mejor - 1, 0)]
    b = grilla[np.minimum(mejor + 1, grilla.size - 1)]
    razon = (np.sqrt(5) - 1) / 2
    c, d = b - razon * (b - a), a + razon * (b - a)
    f_c, f_d = perfil(c)[0], perfil(d)[0]
    for _ in range(30):
        izquierda = f_c >= f_d
        a, b = np.where(izquierda, a, c), np.where(izquierda, d, b)
        nuevo = np.where(izquierda, b - razon * (b - a), a + razon * (b - a))
        f_nuevo = perfil(nuevo)[0]
        c, d = np.where(izquierda, nuevo, d), np.where(izquierda, c, nuevo)
        f_c, f_d = np.where(izquierda, f_nuevo, f_d), np.where(izquierda, f_c, f_nuevo)
    _, xi, sigma = perfil((a + b) / 2)
    return xi, sigma


def umbral_murphy(
    x: Serie,
    t: Serie,
    cuantil: float,
    distancia: int = DISTANCIA,
    grilla: Serie | None = None,
) -> Modelo:
    """Elige el umbral con el método EQD de Murphy, Tawn y Varty (2025).

    Para cada candidato remuestrea los excesos 100 veces, ajusta una GPD a cada
    remuestra y mide la distancia media entre 500 cuantiles de la remuestra y
    del modelo. Elige el candidato con menor distancia promedio. Usa los
    valores por defecto del artículo.

    Diferencias con el artículo: se conservan los máximos de cada grupo, igual
    que en los demás métodos, y se omiten los candidatos con menos de 20
    excesos.

    Args:
        x: Datos de ajuste.
        t: Instantes, en días.
        cuantil: Primer candidato. Con 0 se usa la grilla del artículo, de 0 a
            95 % cada 5 %. Con otro valor, 20 candidatos hasta el 99,5 %.
        distancia: Distancia mínima entre datos independientes.
        grilla: Cuantiles candidatos, para reemplazar a los anteriores.

    Returns:
        Modelo de la cola.
    """
    if grilla is None:
        grilla = np.arange(0, 100, 5) / 100 if cuantil == 0 else np.linspace(cuantil, 0.995, 20)
    rng = np.random.default_rng(0)
    p = np.arange(1, 501) / 501
    mejor: tuple[float, float, Serie] | None = None
    for u in np.unique(np.quantile(x, grilla)):
        excesos = maximos_independientes(x, float(u), distancia, t) - u
        if excesos.size < 20:
            continue
        remuestras = rng.choice(excesos, (100, excesos.size))
        xi, sigma = _mv_por_lote(remuestras)
        modelo = (sigma / xi)[:, None] * np.expm1(-xi[:, None] * np.log1p(-p))
        observados = np.quantile(remuestras, p, axis=1).T
        eqd = float(np.abs(modelo - observados).mean())
        if mejor is None or eqd < mejor[0]:
            mejor = (eqd, float(u), excesos)
    if mejor is None:
        raise ValueError("Ningún candidato tiene al menos 20 excesos.")
    _, u, excesos = mejor
    xi, sigma = _mv_por_lote(excesos[None, :])
    return _modelo(x, u, GPD(float(xi[0]), float(sigma[0])), True, distancia)


EN_SERIES: Metodos = {
    "Murphy et al.": (umbral_murphy, 0.0),
    "Murphy et al. desde 90 %": (umbral_murphy, 0.9),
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


def experimento_casos() -> pd.DataFrame:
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
    """Ejecuta los dos experimentos y guarda sus resultados."""
    RESULTADOS.mkdir(exist_ok=True)
    for nombre, experimento in (
        ("murphy_series", partial(experimento_series, EN_SERIES)),
        ("murphy_casos", experimento_casos),
    ):
        inicio = time.perf_counter()
        experimento().to_csv(RESULTADOS / f"{nombre}.csv.gz", index=False, float_format="%.6g")
        print(f"{nombre}: {time.perf_counter() - inicio:.0f} s", flush=True)


if __name__ == "__main__":
    main()
