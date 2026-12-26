"""Prueba si conviene agrupar los datos cercanos, y en qué pasos.

La tesis conserva el máximo de cada grupo de días en todo el método. Fawcett y
Walshaw (2007) proponen ajustar con todos los excesos. Contiene cuatro
experimentos, que se analizan en ``agrupamiento.ipynb``:

1. Tests: con qué frecuencia rechazan una GPD correcta si hay dependencia.
2. Series reales: todos los métodos, con ambos ajustes finales, en las 18 series
   de ``umbral.py`` y en 28 nuevas de ríos, lluvia, temperatura, viento y
   finanzas.
3. Umbral conveniente: error de cada umbral fijo en esas series.
4. Simulaciones: los casos de ``umbral.py``.

Para regenerar los resultados desde la raíz del repositorio::

    pip install -e ".[experimentos]"
    python experimentos/agrupamiento.py
"""

import time
import warnings
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from scipy import stats

import umbral
from comun import CARPETA, RESULTADOS
from murphy import EN_SERIES, _mv_por_lote
from paretoswarm import GPD, AjustadorPSO, SelectorUmbral
from paretoswarm.bondad import anderson_darling, cramer_von_mises, valores_p
from paretoswarm.dependencia import maximos_independientes
from paretoswarm.umbral.selector import Agrupar
from umbral import CASOS, DISTANCIA, METODOS, Modelo, Serie, _modelo

PROBABILIDADES = (0.001, 0.0002)
REPETICIONES = 6
UMBRALES = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)
COMMITS = {
    "FlowScreen": "a318aed60e1bd365aa02286913a7feac72876fcd",
    "airGR": "4bb401c6529e20116db357369c9f2bc34f959992",
    "extRemes": "81e58ee6c7d6b99bad08a41683beab48ad01ecbc",
    "hydroTSM": "e7437dd8a3fc9c19ab81562a50e69eb45ed98f73",
    "hydrostats": "19063dfe518bbd4d1dfd57fbef42964320c0094f",
    "ismev": "25223b17285d45bf3911efd79ac75f363e7ae495",
    "lfstat": "a1c4e9772c14be6b2a344d0ad1c2822c01855d44",
    "mev": "a16dac20776db23c3c332ce1e4b9c2785e362213",
    "qrmdata": "fdf2539473e37d9624e7dbca93f006b762d87eef",
}
"""Versión de cada paquete de R, en su copia de GitHub, de donde salen los datos."""


@dataclass(frozen=True)
class SerieReal:
    """Serie diaria preparada para las pruebas.

    Attributes:
        tema: Tipo de datos.
        x: Valores, orientados para buscar siempre los más altos.
        t: Instante de cada valor, en días.
        anio: Año de cada valor.
    """

    tema: str
    x: Serie
    t: Serie
    anio: Serie


def _tabla(paquete: str, ruta: str, **opciones: object) -> pd.DataFrame:
    """Lee un archivo de un paquete de R, descargándolo la primera vez.

    Args:
        paquete: Nombre del paquete.
        ruta: Ruta dentro del paquete.
        **opciones: Argumentos de ``pandas.read_csv`` para archivos de texto.

    Returns:
        Tabla leída.
    """
    archivo = CARPETA / "datos" / "paquetes" / f"{paquete}_{ruta.rsplit('/', 1)[-1]}"
    if not archivo.exists():
        archivo.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/cran/{paquete}/{COMMITS[paquete]}/{ruta}"
        urlretrieve(url, archivo)
    if archivo.suffix.lower() in (".rda", ".rdata"):
        import pyreadr

        return next(iter(pyreadr.read_r(archivo).values()))
    return pd.read_csv(archivo, **opciones)


def _con_fechas(tema: str, fechas: pd.Series, valores: pd.Series, signo: int = 1) -> SerieReal:
    """Prepara una serie con fechas.

    Args:
        tema: Tipo de datos.
        fechas: Fecha de cada valor.
        valores: Valores, que pueden tener faltantes.
        signo: -1 para buscar los valores más bajos.

    Returns:
        Serie sin faltantes ni fechas repetidas.
    """
    v = pd.to_numeric(pd.Series(valores.to_numpy()), errors="coerce")
    s = pd.Series(v.to_numpy(dtype=np.float64), pd.DatetimeIndex(pd.to_datetime(fechas)))
    s = s[s.index.notna()].dropna().sort_index()
    s = s[~s.index.duplicated()]
    t = (s.index - pd.Timestamp("1850-01-01")).days.to_numpy(dtype=np.float64)
    return SerieReal(tema, signo * s.to_numpy(), t, s.index.year.to_numpy())


def _sin_fechas(tema: str, valores: Serie, por_anio: float) -> SerieReal:
    """Prepara una serie completa que no trae fechas.

    Args:
        tema: Tipo de datos.
        valores: Valores consecutivos.
        por_anio: Cantidad de valores por año.

    Returns:
        Serie con años numerados desde 0.
    """
    t = np.arange(valores.size, dtype=np.float64)
    return SerieReal(tema, valores, t, np.floor(t / por_anio).astype(int))


def cargar_series_nuevas() -> dict[str, SerieReal]:
    """Reúne las series nuevas.

    Son las series diarias de al menos 20 años halladas en paquetes de R de
    valores extremos, hidrología y finanzas, con una por fuente y variable. En
    los activos financieros se usan las pérdidas diarias, en porcentaje.

    Returns:
        Series por nombre.
    """
    series: dict[str, SerieReal] = {}
    d = _tabla("FlowScreen", "data/caniapiscau.rda")
    series["Río Caniapiscau (Canadá)"] = _con_fechas("Ríos", d["Date"], d["Flow"])
    d = _tabla("FlowScreen", "inst/extdata/WSC_example.csv", low_memory=False)
    d["Date"] = pd.to_datetime(d["Date"].astype(str).str[:10], format="%Y/%m/%d", errors="coerce")
    series["Río Bow (Canadá)"] = _con_fechas("Ríos", d["Date"], d["Flow"])
    d = _tabla("FlowScreen", "inst/extdata/USGS_example.csv")
    fechas = pd.to_datetime(d["Date"], format="%m/%d/%y")
    series["Río USGS 04079000 (EE. UU.)"] = _con_fechas("Ríos", fechas, d["X_00060_00003"])
    d = _tabla("FlowScreen", "inst/extdata/ROBIN_example.csv")
    series["Río ROBIN CL00006 (Chile)"] = _con_fechas("Ríos", d["date"], d["flow"])
    d = _tabla("airGR", "data/L0123001.rda")
    series["Río L0123001 (Francia)"] = _con_fechas("Ríos", d["DatesR"], d["Qls"])
    d = _tabla("hydroTSM", "data/Cauquenes7336001.RData")
    fechas = pd.Series(pd.date_range("1979-01-01", periods=len(d)))
    series["Río Cauquenes (Chile)"] = _con_fechas("Ríos", fechas, d["Qobs_m3s"])
    for nombre, archivo in (("Ngaruroro (Nueva Zelanda)", "ngaruroro"), ("Ray (Inglaterra)", "ray")):
        d = _tabla("lfstat", f"data/{archivo}.rda")
        series[f"Río {nombre}"] = _con_fechas("Ríos", pd.to_datetime(d[["year", "month", "day"]]), d["flow"])
    for nombre in ("Acheron", "Cooper"):
        d = _tabla("hydrostats", f"data/{nombre}.txt", sep="\t")
        fechas = pd.to_datetime(d["Date"], format="%d/%m/%Y")
        series[f"Río {nombre} (Australia)"] = _con_fechas("Ríos", fechas, d["Q"])

    fort = _tabla("extRemes", "data/FCwx.rda")
    fechas = pd.to_datetime(dict(year=fort["Year"], month=fort["Mn"], day=fort["Dy"]))
    series["Lluvia Fort Collins (EE. UU.)"] = _con_fechas("Lluvia", fechas, fort["Prec"])
    series["Temperatura max Fort Collins"] = _con_fechas("Temperatura", fechas, fort["MxT"])
    series["Temperatura min Fort Collins"] = _con_fechas("Temperatura", fechas, fort["MnT"], -1)
    d = _tabla("extRemes", "data/Denmint.rda")
    fechas = pd.to_datetime(dict(year=d["Year"], month=d["Mon"], day=d["Day"]))
    series["Temperatura min Denver"] = _con_fechas("Temperatura", fechas, d["Min"], -1)
    temuco = _tabla("hydroTSM", "data/MaquehueTemuco.RData")
    fechas = pd.Series(pd.date_range("1950-01-01", periods=len(temuco)))
    series["Lluvia Temuco (Chile)"] = _con_fechas("Lluvia", fechas, temuco["pcp"])
    series["Temperatura max Temuco"] = _con_fechas("Temperatura", fechas, temuco["tmx"])
    series["Temperatura min Temuco"] = _con_fechas("Temperatura", fechas, temuco["tmn"], -1)
    for nombre, paquete, archivo in (
        ("San Martino (Italia)", "hydroTSM", "data/SanMartinoPPts.RData"),
        ("sudoeste de Inglaterra", "ismev", "data/rain.rda"),
        ("Maiquetía (Venezuela)", "mev", "data/maiquetia.rda"),
    ):
        valores = _tabla(paquete, archivo).iloc[:, 0].to_numpy(dtype=np.float64)
        series[f"Lluvia {nombre}"] = _sin_fechas("Lluvia", valores, 365.25)
    d = _tabla("mev", "data/frwind.rda")
    series["Viento S1 (Francia)"] = _con_fechas("Viento", d["date"], d["S1"])
    for nombre in ("SP500", "FTSE", "NIKKEI", "HSI", "DAX", "GOLD", "OIL_Brent"):
        precio = _tabla("qrmdata", f"data/{nombre}.rda").iloc[:, 0].dropna().to_numpy(dtype=np.float64)
        series[f"Pérdidas {nombre}"] = _sin_fechas("Finanzas", -100 * np.diff(np.log(precio)), 252)
    return series


def cargar_series_anteriores() -> dict[str, SerieReal]:
    """Adapta las 18 series de ``umbral.py``.

    Returns:
        Series por nombre.
    """
    temas = {"Lluvia": "Lluvia", "Nivel": "Mar", "Temperatura": "Temperatura"}
    return {
        nombre: _con_fechas(temas[nombre.split()[0]], pd.Series(s.index), s)
        for nombre, s in umbral.cargar_series().items()
    }


def _particion(nombre: str, serie: SerieReal, repeticion: int) -> tuple[Serie, Serie, Serie]:
    """Sortea los años de ajuste: la mitad de los completos, 30 como máximo.

    Args:
        nombre: Nombre de la serie, que interviene en el sorteo.
        serie: Serie a dividir.
        repeticion: Número de repetición.

    Returns:
        Datos de ajuste, sus instantes y datos de prueba.
    """
    anios, dias = np.unique(serie.anio, return_counts=True)
    completos = anios[dias >= 0.9 * np.median(dias)]
    rng = np.random.default_rng([repeticion, 11, *nombre.encode()])
    elegidos = rng.choice(completos, min(30, completos.size // 2), replace=False)
    ajuste = np.isin(serie.anio, elegidos)
    return serie.x[ajuste], serie.t[ajuste], serie.x[~ajuste]


def _ajustar(x: Serie, u: float, excesos: Serie) -> Modelo:
    """Ajusta una GPD por máxima verosimilitud.

    Args:
        x: Datos de ajuste.
        u: Umbral.
        excesos: Excesos a utilizar.

    Returns:
        Modelo de la cola.
    """
    xi, sigma = _mv_por_lote(excesos[None, :])
    return _modelo(x, u, GPD(float(xi[0]), float(sigma[0])), True, DISTANCIA)


def _paretoswarm(x: Serie, t: Serie, cuantil: float, agrupar: Agrupar) -> Modelo:
    """Aplica ParetoSwarm tal como lo hace la librería, con PSO en todos los ajustes.

    Args:
        x: Datos de ajuste.
        t: Instantes, en días.
        cuantil: Cuantil inicial.
        agrupar: Dónde se agrupan los datos cercanos.

    Returns:
        Modelo de la cola.
    """
    selector = SelectorUmbral(
        distancia=DISTANCIA, cuantil_inicial=cuantil, ajustador=AjustadorPSO(semilla=0), agrupar=agrupar
    )
    r = selector.seleccionar(x, t)
    return _modelo(x, r.umbral, r.distribucion, r.convergio, DISTANCIA)


def _modelos(x: Serie, t: Serie) -> Iterator[tuple[str, str, Modelo]]:
    """Aplica todos los métodos con ambos ajustes finales.

    Con todos los excesos, ParetoSwarm es la librería con ``agrupar="tests"``.
    Los demás métodos se ajustan por máxima verosimilitud.

    Args:
        x: Datos de ajuste.
        t: Instantes, en días.

    Yields:
        Método, datos del ajuste final y modelo. Se omiten los que fallan.
    """
    for metodo, (funcion, cuantil) in {**METODOS, **EN_SERIES}.items():
        try:
            modelo = funcion(x, t, cuantil)
        except (ValueError, IndexError):
            continue
        yield metodo, "máximos", modelo
        if metodo.startswith("ParetoSwarm"):
            yield metodo, "todos", _paretoswarm(x, t, cuantil, "tests")
        else:
            yield metodo, "todos", _ajustar(x, modelo.umbral, x[x > modelo.umbral] - modelo.umbral)
    yield "ParetoSwarm desde 90 %, sin agrupar", "todos", _paretoswarm(x, t, 0.9, "nunca")


def _evaluar(tarea: tuple[str, SerieReal, int]) -> list[dict[str, object]]:
    """Evalúa los métodos y los umbrales fijos en una serie real.

    Args:
        tarea: Nombre, serie y número de repetición.

    Returns:
        Una fila por método, ajuste final y probabilidad.
    """
    nombre, serie, repeticion = tarea
    x, t, prueba = _particion(nombre, serie, repeticion)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelos = list(_modelos(x, t))
    for cuantil in UMBRALES:
        u = float(np.quantile(x, cuantil))
        opciones = {
            "máximos": maximos_independientes(x, u, DISTANCIA, t) - u,
            "todos": x[x > u] - u,
        }
        for ajuste, excesos in opciones.items():
            if excesos.size >= 20:
                modelos.append((f"q{cuantil}", ajuste, _ajustar(x, u, excesos)))
    filas = []
    for metodo, ajuste, modelo in modelos:
        for p in PROBABILIDADES:
            valor = modelo.valor(p)
            diferencia = prueba - valor
            filas.append(
                {
                    "serie": nombre,
                    "tema": serie.tema,
                    "repeticion": repeticion,
                    "metodo": metodo,
                    "ajuste": ajuste,
                    "probabilidad": p,
                    "valor": valor,
                    "referencia": float(np.quantile(prueba, 1 - p)),
                    "perdida": float(np.mean(np.maximum((1 - p) * diferencia, -p * diferencia))),
                    "cuantil": modelo.cuantil,
                }
            )
    return filas


def experimento_series() -> pd.DataFrame:
    """Compara los métodos y los umbrales fijos en 46 series reales.

    Returns:
        Una fila por serie, repetición, método, ajuste final y probabilidad.
        Los métodos ``q0.5`` a ``q0.98`` son umbrales fijos.
    """
    grupos = {"nueva": cargar_series_nuevas(), "anterior": cargar_series_anteriores()}
    tareas = [(k, s, r) for g in grupos.values() for k, s in g.items() for r in range(REPETICIONES)]
    with ProcessPoolExecutor() as procesos:
        filas = [f for grupo in procesos.map(_evaluar, tareas) for f in grupo]
    datos = pd.DataFrame(filas)
    datos.insert(1, "grupo", np.where(datos["serie"].isin(list(grupos["nueva"])), "nueva", "anterior"))
    return datos


def _ar1(rng: np.random.Generator, n: int, correlacion: float) -> Serie:
    """Simula un proceso AR(1) gaussiano de varianza 1.

    Args:
        rng: Generador de números aleatorios.
        n: Cantidad de datos.
        correlacion: Correlación entre datos consecutivos.

    Returns:
        Serie simulada.
    """
    z = rng.normal(size=n)
    for i in range(1, n):
        z[i] = correlacion * z[i - 1] + np.sqrt(1 - correlacion**2) * z[i]
    return z


def _maximos_moviles(rng: np.random.Generator, n: int, theta: float) -> Serie:
    """Simula un proceso cuyos extremos ocurren en grupos.

    Es un proceso autorregresivo de máximos (ARMAX), con índice extremal
    ``theta``: cada grupo de extremos tiene en promedio ``1/theta`` datos.

    Args:
        rng: Generador de números aleatorios.
        n: Cantidad de datos.
        theta: Índice extremal, entre 0 y 1.

    Returns:
        Serie simulada, con distribución exponencial.
    """
    y = 1 / rng.exponential(size=n)
    for i in range(1, n):
        y[i] = max((1 - theta) * y[i - 1], theta * y[i])
    return -np.log(-np.expm1(-1 / y))


def _simular(tarea: tuple[str, int, int]) -> list[dict[str, object]]:
    """Aplica los métodos a una serie simulada con dependencia.

    Args:
        tarea: Caso de ``umbral.py``, cantidad de datos y semilla.

    Returns:
        Una fila por método, ajuste final y probabilidad.
    """
    caso, n, semilla = tarea
    x = CASOS[caso](stats.norm.sf(_ar1(np.random.default_rng([semilla, n, 7]), n, 0.6)))
    filas = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for metodo, ajuste, modelo in _modelos(x, np.arange(n, dtype=np.float64)):
            for p in PROBABILIDADES:
                verdadero = float(CASOS[caso](np.array([p]))[0])
                filas.append(
                    {
                        "caso": caso,
                        "n": n,
                        "semilla": semilla,
                        "metodo": metodo,
                        "ajuste": ajuste,
                        "probabilidad": p,
                        "error_relativo": modelo.valor(p) / verdadero - 1,
                        "cuantil": modelo.cuantil,
                    }
                )
    return filas


def experimento_casos(repeticiones: int = 60) -> pd.DataFrame:
    """Compara los métodos en los casos simulados de ``umbral.py``.

    Args:
        repeticiones: Series por caso y tamaño.

    Returns:
        Una fila por serie, método, ajuste final y probabilidad.
    """
    tareas = [(c, n, s) for c in CASOS for n in (2000, 10_000) for s in range(repeticiones)]
    with ProcessPoolExecutor() as procesos:
        grupos = procesos.map(_simular, tareas, chunksize=2)
        return pd.DataFrame([f for filas in grupos for f in filas])


def experimento_tests(repeticiones: int = 1000) -> pd.DataFrame:
    """Mide con qué frecuencia los tests rechazan una GPD correcta.

    Los datos son exponenciales, así que los excesos sobre cualquier umbral
    siguen exactamente una GPD. Se usa el cuantil 90 % de 5000 datos. La
    dependencia es de dos tipos: AR(1) gaussiano, cuyos extremos tienden a ser
    independientes, y ARMAX, cuyos extremos ocurren en grupos.

    Args:
        repeticiones: Series por proceso.

    Returns:
        Una fila por serie y por forma de elegir los excesos, con los valores p.
    """
    filas = []
    procesos = {
        "Independientes": lambda rng: rng.exponential(size=5000),
        "AR(1), correlación 0,6": lambda rng: -stats.norm.logsf(_ar1(rng, 5000, 0.6)),
        "AR(1), correlación 0,9": lambda rng: -stats.norm.logsf(_ar1(rng, 5000, 0.9)),
        "Grupos de 2 en promedio": lambda rng: _maximos_moviles(rng, 5000, 0.5),
        "Grupos de 5 en promedio": lambda rng: _maximos_moviles(rng, 5000, 0.2),
    }
    for numero, (proceso, generar) in enumerate(procesos.items()):
        for semilla in range(repeticiones):
            x = generar(np.random.default_rng([semilla, numero, 3]))
            u = float(np.quantile(x, 0.9))
            opciones = {
                "todos": x[x > u] - u,
                "máximos": maximos_independientes(x, u, DISTANCIA) - u,
            }
            for excesos, y in opciones.items():
                xi, sigma = _mv_por_lote(y[None, :])
                gpd = GPD(float(xi[0]), float(sigma[0]))
                p_a2, p_w2 = valores_p(gpd.xi, anderson_darling(y, gpd), cramer_von_mises(y, gpd))
                filas.append(
                    {
                        "proceso": proceso,
                        "semilla": semilla,
                        "excesos": excesos,
                        "cantidad": y.size,
                        "p_a2": p_a2,
                        "p_w2": p_w2,
                    }
                )
    return pd.DataFrame(filas)


def main() -> None:
    """Ejecuta los experimentos y guarda sus resultados."""
    RESULTADOS.mkdir(exist_ok=True)
    for nombre, experimento in (
        ("agrupamiento_tests", experimento_tests),
        ("agrupamiento_series", experimento_series),
        ("agrupamiento_casos", experimento_casos),
    ):
        inicio = time.perf_counter()
        experimento().to_csv(RESULTADOS / f"{nombre}.csv.gz", index=False, float_format="%.6g")
        print(f"{nombre}: {time.perf_counter() - inicio:.0f} s", flush=True)


if __name__ == "__main__":
    main()
