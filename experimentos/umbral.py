"""Prueba cuándo conviene buscar el umbral en lugar de fijarlo.

Compara ParetoSwarm con un POT de umbral fijo en los cuantiles 80, 90 y 95 %,
siempre con el mismo ajuste (PSO), para aislar el efecto del umbral. También
lo compara con otro método de búsqueda automática, el de Bader, Yan y Zhang
(2018). Los resultados se analizan en ``umbral.ipynb``.

Para regenerarlos desde la raíz del repositorio::

    pip install -e ".[experimentos]"
    python experimentos/umbral.py
"""

import time
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from comparacion import CARPETA, RESULTADOS, AjustadorScipy, cargar_temperaturas
from paretoswarm import GPD, AjustadorPSO, SelectorUmbral
from paretoswarm.bondad import anderson_darling, valores_p
from paretoswarm.dependencia import maximos_independientes, probabilidad_no_excedencia

URL_LLUVIA = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "8383fa7db0259757228a67dbe7847a4df3fc64ad/data/2020/2020-01-07/rainfall.csv"
)
URL_MAR = (
    "https://raw.githubusercontent.com/georgebv/pyextremes-notebooks/"
    "bda03b8d9c16990eaece15c03916eefcc731e24d/data/battery_wl.csv"
)
DISTANCIA = 4
ANIOS_AJUSTE = 30
REPETICIONES = 10
PROBABILIDADES = (0.001, 0.0002)

Serie = NDArray[np.float64]


@dataclass(frozen=True)
class Modelo:
    """Modelo de la cola que produce cada método.

    Attributes:
        umbral: Umbral utilizado.
        distribucion: GPD de los excesos.
        superar_umbral: Probabilidad de superar el umbral.
        convergio: Si los tests no rechazan el ajuste.
        cuantil: Proporción de los datos por debajo del umbral.
    """

    umbral: float
    distribucion: GPD
    superar_umbral: float
    convergio: bool
    cuantil: float

    def valor(self, probabilidad: float) -> float:
        """Calcula el valor que se supera con cierta probabilidad.

        Args:
            probabilidad: Probabilidad de superar el valor.

        Returns:
            Valor extremo.
        """
        gpd = self.distribucion
        proporcion = min(probabilidad / self.superar_umbral, 1.0)
        return self.umbral + float(stats.genpareto.isf(proporcion, gpd.xi, scale=gpd.sigma))


def _modelo(
    x: Serie, umbral: float, distribucion: GPD, convergio: bool, distancia: int
) -> Modelo:
    """Completa el modelo con las probabilidades del umbral.

    Args:
        x: Datos de ajuste.
        umbral: Umbral utilizado.
        distribucion: GPD de los excesos.
        convergio: Si los tests no rechazan el ajuste.
        distancia: Distancia mínima entre datos independientes.

    Returns:
        Modelo de la cola.
    """
    no_superar = probabilidad_no_excedencia(x, umbral, distancia)
    return Modelo(umbral, distribucion, 1 - no_superar, convergio, float(np.mean(x <= umbral)))


def umbral_fijo(x: Serie, t: Serie, cuantil: float, distancia: int = DISTANCIA) -> Modelo:
    """Ajusta un POT con umbral fijo.

    Args:
        x: Datos de ajuste.
        t: Instantes, en días.
        cuantil: Cuantil usado como umbral.
        distancia: Distancia mínima entre datos independientes.

    Returns:
        Modelo de la cola.
    """
    u = float(np.quantile(x, cuantil))
    excesos = maximos_independientes(x, u, distancia, t) - u
    return _modelo(x, u, AjustadorPSO(semilla=0).ajustar(excesos).distribucion, True, distancia)


def umbral_automatico(x: Serie, t: Serie, cuantil: float, distancia: int = DISTANCIA) -> Modelo:
    """Ajusta un POT con el umbral que elige ParetoSwarm.

    Args:
        x: Datos de ajuste.
        t: Instantes, en días.
        cuantil: Cuantil inicial.
        distancia: Distancia mínima entre datos independientes.

    Returns:
        Modelo de la cola.
    """
    selector = SelectorUmbral(
        distancia=distancia, cuantil_inicial=cuantil, ajustador=AjustadorPSO(semilla=0)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = selector.seleccionar(x, t)
    return _modelo(x, r.umbral, r.distribucion, r.convergio, distancia)


def umbral_bader(x: Serie, t: Serie, cuantil: float, distancia: int = DISTANCIA) -> Modelo:
    """Elige el umbral con el método de Bader, Yan y Zhang (2018).

    Aplica el test de Anderson-Darling a los candidatos del artículo, del
    cuantil 75 % al 99,5 %, y descarta los primeros *k* según la regla
    *ForwardStop*, que controla la tasa de falsos descubrimientos al 5 %. Usa el
    primer umbral no descartado.

    Diferencias con el artículo: se conservan los máximos de cada grupo, igual
    que en los demás métodos, se omiten los candidatos con menos de 20 excesos
    y, si todos se descartan, se usa el último en lugar de no dar resultado.

    Args:
        x: Datos de ajuste.
        t: Instantes, en días.
        cuantil: Se omiten los candidatos menores a este cuantil.
        distancia: Distancia mínima entre datos independientes.

    Returns:
        Modelo de la cola.
    """
    grilla = np.concatenate((np.arange(75, 97, 2), np.arange(970, 996) / 10)) / 100
    umbrales = np.unique(np.quantile(x, np.unique(np.append(grilla[grilla > cuantil], cuantil))))
    ajustes: list[tuple[float, GPD]] = []
    p_valores: list[float] = []
    for u in umbrales:
        excesos = maximos_independientes(x, float(u), distancia, t) - u
        if excesos.size < 20:
            continue
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            gpd = AjustadorScipy().ajustar(excesos).distribucion
        ajustes.append((float(u), gpd))
        p_valores.append(valores_p(gpd.xi, anderson_darling(excesos, gpd), 0.0)[0])
    p = np.minimum(p_valores, 1 - 1e-12)
    forward_stop = np.cumsum(-np.log1p(-p)) / np.arange(1, p.size + 1)
    rechazados = np.flatnonzero(forward_stop <= 0.05)
    elegido = int(rechazados[-1]) + 1 if rechazados.size else 0
    convergio = elegido < len(ajustes)
    u, gpd = ajustes[min(elegido, len(ajustes) - 1)]
    return _modelo(x, u, gpd, convergio, distancia)


Metodos = dict[str, tuple[Callable[[Serie, Serie, float], Modelo], float]]
"""Función y cuantil inicial de cada método."""

METODOS: Metodos = {
    "ParetoSwarm desde 80 %": (umbral_automatico, 0.8),
    "ParetoSwarm desde 90 %": (umbral_automatico, 0.9),
    "Bader et al.": (umbral_bader, 0.75),
    "Bader et al. desde 90 %": (umbral_bader, 0.9),
    "Umbral fijo 80 %": (umbral_fijo, 0.8),
    "Umbral fijo 90 %": (umbral_fijo, 0.9),
    "Umbral fijo 95 %": (umbral_fijo, 0.95),
}


def _dos_regimenes(cola: Serie) -> Serie:
    """Cuerpo normal y, desde el cuantil 95 %, una cola GPD más pesada.

    Args:
        cola: Probabilidades de superar cada valor.

    Returns:
        Valores correspondientes.
    """
    corte = stats.norm.isf(0.05)
    extremo = corte + stats.genpareto.isf(np.minimum(cola / 0.05, 1.0), 0.1, scale=2)
    return np.where(cola > 0.05, stats.norm.isf(cola), extremo)


def _mezcla(proporcion: float, media: float, desvio: float) -> Callable[[Serie], Serie]:
    """Mezcla de una normal estándar con otra población menos frecuente.

    Args:
        proporcion: Peso de la población menos frecuente.
        media: Su media.
        desvio: Su desvío estándar.

    Returns:
        Función que convierte probabilidades de cola en valores.
    """
    grilla = np.linspace(-8, media + 12 * desvio, 200_001)
    log_cola = np.log(
        (1 - proporcion) * stats.norm.sf(grilla)
        + proporcion * stats.norm.sf(grilla, media, desvio)
    )

    def inversa(cola: Serie) -> Serie:
        """Interpola la inversa de la función de supervivencia.

        Args:
            cola: Probabilidades de superar cada valor.

        Returns:
            Valores correspondientes.
        """
        return np.interp(-np.log(cola), -log_cola, grilla)

    return inversa


CASOS: dict[str, Callable[[Serie], Serie]] = {
    "Control: exponencial": lambda cola: -np.log(cola),
    "Cola distinta desde el 95 %": _dos_regimenes,
    "Mezcla: 5 % de otra población": _mezcla(0.05, 4.0, 1.0),
    "Mezcla: 2 % de otra población": _mezcla(0.02, 5.0, 1.5),
}


def _simular(tarea: tuple[str, int, int]) -> list[dict[str, object]]:
    """Simula una serie AR(1) (correlación 0,6) y aplica los métodos.

    Args:
        tarea: Nombre del caso, cantidad de datos y semilla.

    Returns:
        Una fila por método y probabilidad.
    """
    caso, n, semilla = tarea
    rng = np.random.default_rng([semilla, n, 7])
    ruido = rng.normal(size=n)
    z = np.empty(n)
    z[0] = ruido[0]
    for i in range(1, n):
        z[i] = 0.6 * z[i - 1] + 0.8 * ruido[i]
    x = CASOS[caso](stats.norm.sf(z))
    filas: list[dict[str, object]] = []
    for metodo, (funcion, cuantil) in METODOS.items():
        modelo = funcion(x, np.arange(n, dtype=np.float64), cuantil)
        for p in PROBABILIDADES:
            verdadero = float(CASOS[caso](np.array([p]))[0])
            filas.append(
                {
                    "caso": caso,
                    "n": n,
                    "semilla": semilla,
                    "metodo": metodo,
                    "probabilidad": p,
                    "error_relativo": modelo.valor(p) / verdadero - 1,
                    "cuantil": modelo.cuantil,
                    "convergio": modelo.convergio,
                }
            )
    return filas


def experimento_casos(repeticiones: int = 100) -> pd.DataFrame:
    """Compara los métodos en series con valor extremo conocido.

    Args:
        repeticiones: Series por caso y tamaño.

    Returns:
        Una fila por serie, método y probabilidad.
    """
    tareas = [(c, n, s) for c in CASOS for n in (2000, 10_000) for s in range(repeticiones)]
    with ProcessPoolExecutor() as procesos:
        filas = procesos.map(_simular, tareas, chunksize=4)
        return pd.DataFrame([f for grupo in filas for f in grupo])


def _descargar(url: str, nombre: str) -> pd.DataFrame:
    """Lee una tabla, descargándola la primera vez.

    Args:
        url: Dirección del archivo CSV.
        nombre: Nombre con el que se guarda.

    Returns:
        Tabla leída.
    """
    archivo = CARPETA / "datos" / nombre
    if not archivo.exists():
        archivo.parent.mkdir(exist_ok=True)
        pd.read_csv(url, low_memory=False).to_csv(archivo, index=False)
    return pd.read_csv(archivo, low_memory=False)


def cargar_series() -> dict[str, pd.Series]:
    """Reúne las series diarias con al menos 50 años de datos.

    Las temperaturas mínimas se cambian de signo, para buscar siempre valores
    altos. Al nivel del mar se le resta su tendencia de largo plazo, de 2,87 mm
    por año.

    Returns:
        Series indexadas por fecha, sin faltantes.
    """
    series: dict[str, pd.Series] = {}
    lluvia = _descargar(URL_LLUVIA, "rainfall.csv")
    lluvia = lluvia[lluvia["period"].fillna(1) == 1].dropna(subset="rainfall")
    lluvia["fecha"] = pd.to_datetime(lluvia[["year", "month", "day"]].astype(int))
    for (ciudad, _), g in lluvia.groupby(["city_name", "station_name"]):
        series[f"Lluvia {ciudad}"] = g.set_index("fecha")["rainfall"].sort_index()
    mar = _descargar(URL_MAR, "battery_wl.csv")
    nivel = pd.Series(mar.iloc[:, 1].to_numpy(), pd.to_datetime(mar.iloc[:, 0])).dropna()
    anios = (nivel.index - pd.Timestamp("1992-01-01")).days / 365.2425
    diario = (nivel - 2.87e-3 * anios).resample("D").max().dropna()
    series["Nivel del mar Nueva York"] = diario
    for (ciudad, extremo), g in cargar_temperaturas().groupby(["ciudad", "extremo"]):
        signo = 1 if extremo == "max" else -1
        series[f"Temperatura {extremo} {str(ciudad).title()}"] = signo * g.set_index("fecha")["valor"]
    return {k: s for k, s in series.items() if _anios_completos(s).size >= 50}


def _anios_completos(serie: pd.Series) -> NDArray[np.int64]:
    """Lista los años con al menos 330 días de datos.

    Args:
        serie: Serie diaria.

    Returns:
        Años que cumplen la condición.
    """
    dias = serie.groupby(serie.index.year).size()
    return dias.index[dias >= 330].to_numpy()


def _evaluar_serie(
    tarea: tuple[str, pd.Series, int], metodos: Metodos = METODOS
) -> list[dict[str, object]]:
    """Ajusta con 30 años al azar y evalúa con los demás.

    Args:
        tarea: Nombre, serie y número de repetición.
        metodos: Métodos a evaluar.

    Returns:
        Una fila por método y probabilidad.
    """
    nombre, serie, repeticion = tarea
    completos = _anios_completos(serie)
    rng = np.random.default_rng([repeticion, *nombre.encode()])
    ajuste = np.isin(serie.index.year, rng.choice(completos, ANIOS_AJUSTE, replace=False))
    x = serie.to_numpy(dtype=np.float64)
    t = (serie.index - pd.Timestamp("1850-01-01")).days.to_numpy(dtype=np.float64)
    prueba = x[~ajuste]
    filas: list[dict[str, object]] = []
    for metodo, (funcion, cuantil) in metodos.items():
        modelo = funcion(x[ajuste], t[ajuste], cuantil)
        for p in PROBABILIDADES:
            valor = modelo.valor(p)
            diferencia = prueba - valor
            filas.append(
                {
                    "serie": nombre,
                    "repeticion": repeticion,
                    "metodo": metodo,
                    "probabilidad": p,
                    "valor": valor,
                    "referencia": float(np.quantile(prueba, 1 - p)),
                    "superan": int(np.sum(diferencia > 0)),
                    "dias_prueba": prueba.size,
                    "perdida": float(np.mean(np.maximum((1 - p) * diferencia, -p * diferencia))),
                    "cuantil": modelo.cuantil,
                    "convergio": modelo.convergio,
                }
            )
    return filas


def experimento_series(metodos: Metodos = METODOS) -> pd.DataFrame:
    """Compara los métodos en series reales largas.

    Args:
        metodos: Métodos a evaluar.

    Returns:
        Una fila por serie, repetición, método y probabilidad.
    """
    tareas = [(k, s, r) for k, s in cargar_series().items() for r in range(REPETICIONES)]
    with ProcessPoolExecutor() as procesos:
        grupos = procesos.map(partial(_evaluar_serie, metodos=metodos), tareas)
        return pd.DataFrame([f for filas in grupos for f in filas])


def main() -> None:
    """Ejecuta los dos experimentos y guarda sus resultados."""
    RESULTADOS.mkdir(exist_ok=True)
    for nombre, experimento in (
        ("umbral_series", experimento_series),
        ("umbral_casos", experimento_casos),
    ):
        inicio = time.perf_counter()
        experimento().to_csv(RESULTADOS / f"{nombre}.csv.gz", index=False, float_format="%.6g")
        print(f"{nombre}: {time.perf_counter() - inicio:.0f} s", flush=True)


if __name__ == "__main__":
    main()
