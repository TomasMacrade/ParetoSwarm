"""Compara ParetoSwarm con otros métodos para estimar valores extremos.

Contiene cuatro experimentos, que usa ``comparacion.ipynb``:

1. Temperaturas reales: ajusta con pocos años y evalúa con todos los demás.
2. Series simuladas: compara cada estimación con el valor verdadero.
3. Optimizadores: compara PSO con la máxima verosimilitud de SciPy.
4. Convergencia: mide cuándo sube el umbral y si eso mejora la estimación.

Para regenerar los resultados desde la raíz del repositorio::

    pip install -e ".[experimentos]"
    python experimentos/comparacion.py
"""

import time
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from paretoswarm import GPD, AjustadorPSO, DetectorExtremos, ResultadoAjuste
from paretoswarm.dependencia import maximos_independientes, probabilidad_no_excedencia
from paretoswarm.distribuciones.gpd import log_verosimilitud

CARPETA = Path(__file__).resolve().parent
RESULTADOS = CARPETA / "resultados"
URL_DATOS = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "8383fa7db0259757228a67dbe7847a4df3fc64ad/data/2020/2020-01-07/temperature.csv"
)

PROBABILIDAD = 0.001
DISTANCIA = 4
ANIOS_AJUSTE = 9
REPETICIONES = 10

Serie = NDArray[np.float64]
Metodo = Callable[[Serie, Serie], tuple[float, bool]]
"""Recibe datos y tiempos; devuelve el valor extremo y si hubo convergencia."""


class AjustadorScipy:
    """Ajusta la GPD con la máxima verosimilitud de ``scipy.stats``."""

    def ajustar(self, excesos: ArrayLike) -> ResultadoAjuste:
        """Estima ξ y σ con ``scipy.stats.genpareto.fit``.

        Args:
            excesos: Cantidades positivas en que los datos superan el umbral.

        Returns:
            Distribución estimada y su log-verosimilitud.
        """
        y = np.asarray(excesos, dtype=np.float64)
        xi, _, sigma = stats.genpareto.fit(y, floc=0)
        distribucion = GPD(float(xi), float(sigma))
        return ResultadoAjuste(distribucion, distribucion.log_verosimilitud(y))


def _paretoswarm(
    x: Serie, t: Serie, ajustador: AjustadorPSO | AjustadorScipy
) -> tuple[float, bool]:
    """Aplica el detector con sus valores por defecto.

    Args:
        x: Datos de ajuste.
        t: Instantes, en días.
        ajustador: Método de ajuste de la GPD.

    Returns:
        Valor extremo y si se superaron los tests.
    """
    detector = DetectorExtremos(PROBABILIDAD, DISTANCIA, ajustador=ajustador).ajustar(x, t)
    return detector.umbral_extremo_, detector.resultado_umbral_.convergio


def paretoswarm(x: Serie, t: Serie) -> tuple[float, bool]:
    """ParetoSwarm: umbral automático y PSO. Ver :data:`Metodo`."""
    return _paretoswarm(x, t, AjustadorPSO(semilla=0))


def umbral_automatico_scipy(x: Serie, t: Serie) -> tuple[float, bool]:
    """Igual a ParetoSwarm, con SciPy en lugar de PSO. Ver :data:`Metodo`."""
    return _paretoswarm(x, t, AjustadorScipy())


def _cola_gpd(x: Serie, umbral: float, xi: float, sigma: float) -> float:
    """Calcula el valor que se supera con probabilidad ``PROBABILIDAD``.

    Args:
        x: Datos de ajuste.
        umbral: Umbral de la GPD.
        xi: Parámetro de forma.
        sigma: Parámetro de escala.

    Returns:
        Valor extremo.
    """
    superar_u = 1 - probabilidad_no_excedencia(x, umbral, DISTANCIA)
    return umbral + float(stats.genpareto.isf(PROBABILIDAD / superar_u, xi, scale=sigma))


def _pot_fijo(x: Serie, t: Serie, cuantil: float) -> tuple[float, bool]:
    """POT con umbral fijo, ajustado con SciPy.

    Args:
        x: Datos de ajuste.
        t: Instantes, en días.
        cuantil: Cuantil de los datos usado como umbral.

    Returns:
        Valor extremo y ``True``, porque no hay búsqueda del umbral.
    """
    u = float(np.quantile(x, cuantil))
    gpd = AjustadorScipy().ajustar(maximos_independientes(x, u, DISTANCIA, t) - u).distribucion
    return _cola_gpd(x, u, gpd.xi, gpd.sigma), True


def pot_fijo_80(x: Serie, t: Serie) -> tuple[float, bool]:
    """POT con umbral fijo en el cuantil 80 % y SciPy. Ver :data:`Metodo`."""
    return _pot_fijo(x, t, 0.8)


def pot_fijo_90(x: Serie, t: Serie) -> tuple[float, bool]:
    """POT con umbral fijo en el cuantil 90 % y SciPy. Ver :data:`Metodo`."""
    return _pot_fijo(x, t, 0.9)


def pot_fijo_pwm(x: Serie, t: Serie) -> tuple[float, bool]:
    """POT con umbral fijo y momentos ponderados (Hosking y Wallis, 1987).

    Ver :data:`Metodo`.
    """
    u = float(np.quantile(x, 0.9))
    y = np.sort(maximos_independientes(x, u, DISTANCIA, t) - u)
    n = y.size
    a0 = y.mean()
    a1 = np.sum((n - np.arange(1, n + 1)) / (n - 1) * y) / n
    xi = 2 - a0 / (a0 - 2 * a1)
    sigma = 2 * a0 * a1 / (a0 - 2 * a1)
    return _cola_gpd(x, u, float(xi), float(sigma)), True


def maximos_por_bloque(x: Serie, t: Serie) -> tuple[float, bool]:
    """GEV ajustada al máximo de cada bloque de unos 30 días (enfoque clásico).

    Un hueco de más de 30 días separa bloques: en los datos reales cada bloque
    es un mes. En las series sin huecos se usan bloques de 30 datos.
    Ver :data:`Metodo`.
    """
    cortes = np.flatnonzero(np.diff(t) > 30) + 1
    if cortes.size == 0:
        cortes = np.arange(30, x.size, 30)
    bloques = np.split(x, cortes)
    maximos = [b.max() for b in bloques]
    n = float(np.mean([b.size for b in bloques]))
    c, mu, sigma = stats.genextreme.fit(maximos)
    return float(stats.genextreme.ppf((1 - PROBABILIDAD) ** n, c, mu, sigma)), True


def normal(x: Serie, t: Serie) -> tuple[float, bool]:
    """Cuantil de una distribución normal. Ver :data:`Metodo`."""
    return float(stats.norm.isf(PROBABILIDAD, x.mean(), x.std(ddof=1))), True


def cuantil_empirico(x: Serie, t: Serie) -> tuple[float, bool]:
    """Cuantil de los datos observados. Ver :data:`Metodo`."""
    return float(np.quantile(x, 1 - PROBABILIDAD)), True


METODOS: dict[str, Metodo] = {
    "ParetoSwarm": paretoswarm,
    "Umbral automático + SciPy": umbral_automatico_scipy,
    "POT 80 % + SciPy": pot_fijo_80,
    "POT 90 % + SciPy": pot_fijo_90,
    "POT 90 % + PWM": pot_fijo_pwm,
    "Máximos por bloque (GEV)": maximos_por_bloque,
    "Normal": normal,
    "Cuantil empírico": cuantil_empirico,
}


def cargar_temperaturas() -> pd.DataFrame:
    """Descarga las temperaturas diarias, o las lee si ya se descargaron.

    Returns:
        Tabla con ciudad, extremo (``max`` o ``min``), fecha y temperatura.
    """
    archivo = CARPETA / "datos" / "temperature.csv"
    if not archivo.exists():
        archivo.parent.mkdir(exist_ok=True)
        pd.read_csv(URL_DATOS).to_csv(archivo, index=False)
    datos = pd.read_csv(archivo, parse_dates=["date"]).dropna(subset="temperature")
    datos = datos.rename(
        columns={"city_name": "ciudad", "temp_type": "extremo", "date": "fecha", "temperature": "valor"}
    )
    return datos[["ciudad", "extremo", "fecha", "valor"]].sort_values(["ciudad", "extremo", "fecha"])


def perdida_cuantil(datos: Serie, valor: float) -> float:
    """Calcula la pérdida de cuantil media; cuanto menor, mejor.

    Args:
        datos: Datos de evaluación.
        valor: Estimación del cuantil 1 - ``PROBABILIDAD``.

    Returns:
        Pérdida media, en la unidad de los datos.
    """
    diferencia = datos - valor
    return float(np.mean(np.maximum((1 - PROBABILIDAD) * diferencia, -PROBABILIDAD * diferencia)))


def _aplicar(nombre: str, x: Serie, t: Serie) -> tuple[float, bool]:
    """Ejecuta un método sin mostrar advertencias.

    Args:
        nombre: Clave de :data:`METODOS`.
        x: Datos de ajuste.
        t: Instantes, en días.

    Returns:
        Valor extremo (NaN si el método falla) y si hubo convergencia.
    """
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            valor, convergio = METODOS[nombre](x, t)
        except (ValueError, RuntimeError):
            return float("nan"), False
    return (valor, convergio) if np.isfinite(valor) else (float("nan"), False)


def _evaluar_mes(tarea: tuple[str, str, int, pd.DataFrame]) -> list[dict[str, object]]:
    """Evalúa todos los métodos para una ciudad, extremo y mes.

    Los años de ajuste se sortean, en vez de tomarse consecutivos, para que el
    calentamiento a lo largo del siglo no se confunda con error del método.

    Args:
        tarea: Ciudad, extremo, mes y datos de ese mes en todos los años.

    Returns:
        Una fila por repetición y método.
    """
    ciudad, extremo, mes, datos = tarea
    signo = 1.0 if extremo == "max" else -1.0
    x = signo * datos["valor"].to_numpy()
    anio = datos["fecha"].dt.year.to_numpy()
    t = (datos["fecha"] - pd.Timestamp("1900-01-01")).dt.days.to_numpy(dtype=np.float64)
    completos = [a for a in np.unique(anio) if np.sum(anio == a) >= 25]
    rng = np.random.default_rng([mes, int(extremo == "max"), *ciudad.encode()])
    filas: list[dict[str, object]] = []
    for repeticion in range(REPETICIONES):
        ajuste = np.isin(anio, rng.choice(completos, ANIOS_AJUSTE, replace=False))
        prueba = x[~ajuste]
        referencia = float(np.quantile(prueba, 1 - PROBABILIDAD))
        for nombre in METODOS:
            valor, convergio = _aplicar(nombre, x[ajuste], t[ajuste])
            filas.append(
                {
                    "ciudad": ciudad,
                    "extremo": extremo,
                    "mes": mes,
                    "repeticion": repeticion,
                    "metodo": nombre,
                    "valor": signo * valor,
                    "convergio": convergio,
                    "error": valor - referencia,
                    "superan": int(np.sum(prueba > valor)),
                    "dias_prueba": prueba.size,
                    "perdida": perdida_cuantil(prueba, valor),
                }
            )
    return filas


def experimento_temperaturas() -> pd.DataFrame:
    """Ajusta con 9 años al azar y evalúa con todos los demás.

    Returns:
        Una fila por ciudad, extremo, mes, repetición y método.
    """
    datos = cargar_temperaturas()
    tareas = [
        (str(c), str(e), int(m), g)
        for (c, e, m), g in datos.groupby(["ciudad", "extremo", datos["fecha"].dt.month])
    ]
    with ProcessPoolExecutor() as procesos:
        return pd.DataFrame([f for filas in procesos.map(_evaluar_mes, tareas) for f in filas])


DISTRIBUCIONES = {
    "Normal": stats.norm(),
    "Cola acotada (GEV, ξ = -0,2)": stats.genextreme(0.2),
    "Cola pesada (t de Student, 4 gl)": stats.t(4),
}


def _simular(tarea: tuple[str, int, int]) -> list[dict[str, object]]:
    """Simula una serie dependiente y aplica todos los métodos.

    La dependencia proviene de un proceso AR(1) gaussiano con correlación 0,6.

    Args:
        tarea: Nombre de la distribución, cantidad de datos y semilla.

    Returns:
        Una fila por método.
    """
    nombre_dist, n, semilla = tarea
    distribucion = DISTRIBUCIONES[nombre_dist]
    rng = np.random.default_rng([semilla, n])
    ruido = rng.normal(size=n)
    z = np.empty(n)
    z[0] = ruido[0]
    for i in range(1, n):
        z[i] = 0.6 * z[i - 1] + 0.8 * ruido[i]
    x = distribucion.isf(stats.norm.sf(z))
    verdadero = float(distribucion.isf(PROBABILIDAD))
    filas: list[dict[str, object]] = []
    for nombre in METODOS:
        valor, convergio = _aplicar(nombre, x, np.arange(n, dtype=np.float64))
        filas.append(
            {
                "distribucion": nombre_dist,
                "n": n,
                "semilla": semilla,
                "metodo": nombre,
                "error": valor - verdadero,
                "convergio": convergio,
            }
        )
    return filas


def experimento_simulacion(repeticiones: int = 300) -> pd.DataFrame:
    """Compara los métodos con series cuyo valor extremo se conoce.

    Args:
        repeticiones: Series simuladas por distribución y tamaño.

    Returns:
        Una fila por serie y método.
    """
    tareas = [(d, n, s) for d in DISTRIBUCIONES for n in (270, 2000) for s in range(repeticiones)]
    with ProcessPoolExecutor() as procesos:
        filas = procesos.map(_simular, tareas, chunksize=20)
        return pd.DataFrame([f for grupo in filas for f in grupo])


def experimento_optimizadores(repeticiones: int = 200) -> pd.DataFrame:
    """Compara PSO y SciPy sobre las mismas muestras de una GPD.

    Args:
        repeticiones: Muestras por combinación de ξ y tamaño.

    Returns:
        Una fila por muestra, con parámetros, log-verosimilitud y tiempo.
    """

    def muestras() -> Iterator[tuple[float, int, int, Serie]]:
        """Genera las muestras.

        Yields:
            ξ verdadero, tamaño, número de repetición y excesos (σ = 2).
        """
        for xi in (-0.4, -0.2, 0.1):
            for n in (15, 30, 100):
                for r in range(repeticiones):
                    rng = np.random.default_rng([r, n, int(10 * (xi + 1))])
                    yield xi, n, r, stats.genpareto.rvs(xi, scale=2, size=n, random_state=rng)

    filas: list[dict[str, object]] = []
    for xi, n, r, y in muestras():
        fila: dict[str, object] = {"xi": xi, "n": n, "repeticion": r}
        for nombre, ajustador in (("pso", AjustadorPSO(semilla=0)), ("scipy", AjustadorScipy())):
            inicio = time.perf_counter()
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                ajuste = ajustador.ajustar(y)
            fila[f"ms_{nombre}"] = 1000 * (time.perf_counter() - inicio)
            fila[f"xi_{nombre}"] = ajuste.distribucion.xi
            fila[f"sigma_{nombre}"] = ajuste.distribucion.sigma
            parametros = np.array([[ajuste.distribucion.xi, ajuste.distribucion.sigma]])
            fila[f"log_l_{nombre}"] = float(log_verosimilitud(parametros, y)[0])
        filas.append(fila)
    return pd.DataFrame(filas)


def _convergencia_mes(tarea: tuple[str, str, int, pd.DataFrame]) -> list[dict[str, object]]:
    """Prueba el detector con distintos tamaños de muestra y umbrales iniciales.

    Args:
        tarea: Ciudad, extremo, mes y datos de ese mes en todos los años.

    Returns:
        Una fila por cantidad de años, repetición y umbral inicial.
    """
    ciudad, extremo, mes, datos = tarea
    signo = 1.0 if extremo == "max" else -1.0
    x = signo * datos["valor"].to_numpy()
    anio = datos["fecha"].dt.year.to_numpy()
    t = (datos["fecha"] - pd.Timestamp("1900-01-01")).dt.days.to_numpy(dtype=np.float64)
    completos = [a for a in np.unique(anio) if np.sum(anio == a) >= 25]
    rng = np.random.default_rng([99, mes, int(extremo == "max"), *ciudad.encode()])
    filas: list[dict[str, object]] = []
    for anios in (9, 30):
        for repeticion in range(3):
            ajuste = np.isin(anio, rng.choice(completos, anios, replace=False))
            prueba = x[~ajuste]
            referencia = float(np.quantile(prueba, 1 - PROBABILIDAD))
            for cuantil in (0.8, 0.9):
                fijo, _ = _aplicar(f"POT {100 * cuantil:.0f} % + SciPy", x[ajuste], t[ajuste])
                detector = DetectorExtremos(
                    PROBABILIDAD, DISTANCIA, cuantil_inicial=cuantil, ajustador=AjustadorPSO(semilla=0)
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    detector.ajustar(x[ajuste], t[ajuste])
                resultado = detector.resultado_umbral_
                filas.append(
                    {
                        "ciudad": ciudad,
                        "extremo": extremo,
                        "mes": mes,
                        "anios": anios,
                        "repeticion": repeticion,
                        "cuantil_inicial": cuantil,
                        "excesos": resultado.cantidad_excesos,
                        "incrementos": resultado.incrementos,
                        "convergio": resultado.convergio,
                        "error": detector.umbral_extremo_ - referencia,
                        "perdida": perdida_cuantil(prueba, detector.umbral_extremo_),
                        "error_fijo": fijo - referencia,
                        "perdida_fijo": perdida_cuantil(prueba, fijo),
                    }
                )
    return filas


def experimento_convergencia() -> pd.DataFrame:
    """Mide el efecto de los años de ajuste y del umbral inicial.

    Returns:
        Una fila por serie mensual, cantidad de años, repetición y umbral inicial.
    """
    datos = cargar_temperaturas()
    tareas = [
        (str(c), str(e), int(m), g)
        for (c, e, m), g in datos.groupby(["ciudad", "extremo", datos["fecha"].dt.month])
    ]
    with ProcessPoolExecutor() as procesos:
        return pd.DataFrame([f for filas in procesos.map(_convergencia_mes, tareas) for f in filas])


def main() -> None:
    """Ejecuta los cuatro experimentos y guarda sus resultados."""
    RESULTADOS.mkdir(exist_ok=True)
    for nombre, experimento in (
        ("temperaturas", experimento_temperaturas),
        ("simulacion", experimento_simulacion),
        ("optimizadores", experimento_optimizadores),
        ("convergencia", experimento_convergencia),
    ):
        inicio = time.perf_counter()
        experimento().to_csv(RESULTADOS / f"{nombre}.csv.gz", index=False, float_format="%.6g")
        print(f"{nombre}: {time.perf_counter() - inicio:.0f} s")


if __name__ == "__main__":
    main()
