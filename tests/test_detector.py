"""Tests de la elección del umbral y del algoritmo completo."""

import warnings

import numpy as np
import pytest
from scipy import stats

from paretoswarm import (
    GPD,
    AjustadorPSO,
    ConvergenciaWarning,
    DatosInsuficientesError,
    DetectorExtremos,
    NoAjustadoError,
    ResultadoAjuste,
    SelectorUmbral,
)

PSO = AjustadorPSO(semilla=0)


@pytest.fixture(scope="module")
def serie() -> np.ndarray:
    """Serie normal de 5000 datos."""
    return np.random.default_rng(0).normal(size=5000)


def test_encuentra_donde_empieza_la_cola() -> None:
    """Si la cola cambia en el cuantil 95 %, el umbral sube hasta ahí."""
    p = np.random.default_rng(0).uniform(size=10_000)
    corte = stats.norm.isf(0.05)
    cola = corte + stats.genpareto.isf(np.minimum(p / 0.05, 1), 0.1, scale=2)
    x = np.where(p > 0.05, stats.norm.isf(p), cola)
    resultado = SelectorUmbral(distancia=1, ajustador=PSO).seleccionar(x)
    assert resultado.convergio
    assert 0.94 < np.mean(x <= resultado.umbral) < 0.98


def test_sin_convergencia_vuelve_al_umbral_inicial() -> None:
    """Con datos muy discretos avisa y usa el primer umbral."""
    x = np.round(np.random.default_rng(1).normal(size=1500))
    with pytest.warns(ConvergenciaWarning):
        resultado = SelectorUmbral(ajustador=PSO).seleccionar(x)
    assert not resultado.convergio
    assert resultado.incrementos == 0
    assert resultado.umbral == np.quantile(x, 0.9)


def test_datos_constantes_dan_error() -> None:
    """Sin excesos no se puede ajustar nada."""
    with pytest.raises(DatosInsuficientesError):
        DetectorExtremos().ajustar(np.ones(100))


def test_estima_un_valor_conocido(serie: np.ndarray) -> None:
    """El valor extremo de una normal se acerca al verdadero."""
    detector = DetectorExtremos(probabilidad=0.001, distancia=1, ajustador=PSO).ajustar(serie)
    assert detector.umbral_extremo_ == pytest.approx(stats.norm.isf(0.001), abs=0.4)


def test_busca_el_menor_valor_que_cumple(serie: np.ndarray) -> None:
    """La probabilidad cumple en el valor elegido y no un paso antes."""
    detector = DetectorExtremos(probabilidad=0.001, ajustador=PSO).ajustar(serie)
    v, paso = detector.umbral_extremo_, detector.resultado_umbral_.intervalo
    actual, anterior = detector.probabilidad_extremo([v, v - paso])
    assert actual <= 0.001 < anterior


def test_la_cola_inferior_es_simetrica(serie: np.ndarray) -> None:
    """Buscar mínimos equivale a buscar máximos con el signo cambiado."""
    superior = DetectorExtremos(ajustador=PSO).ajustar(serie)
    inferior = DetectorExtremos(cola="inferior", ajustador=PSO).ajustar(-serie)
    assert inferior.umbral_extremo_ == pytest.approx(-superior.umbral_extremo_)
    np.testing.assert_array_equal(inferior.predecir(-serie), superior.predecir(serie))


def test_predecir_y_probabilidad(serie: np.ndarray) -> None:
    """Solo es extremo lo que supera el valor; bajo el umbral no hay modelo."""
    detector = DetectorExtremos(ajustador=PSO).ajustar(serie)
    v = detector.umbral_extremo_
    np.testing.assert_array_equal(detector.predecir([v - 0.01, v, v + 0.01]), [False, False, True])
    assert np.isnan(detector.probabilidad_extremo([0.0])[0])


def test_acepta_otro_ajustador(serie: np.ndarray) -> None:
    """Cualquier objeto con ``ajustar`` puede reemplazar a PSO."""

    class Exponencial:
        """Ajusta una GPD con ξ = 0."""

        def ajustar(self, excesos: np.ndarray) -> ResultadoAjuste:
            """Usa la media de los excesos como escala."""
            gpd = GPD(0.0, float(np.mean(excesos)))
            return ResultadoAjuste(gpd, gpd.log_verosimilitud(excesos))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenciaWarning)
        detector = DetectorExtremos(ajustador=Exponencial()).ajustar(serie)
    assert detector.resultado_umbral_.distribucion.xi == 0


def test_agrupar_solo_en_los_tests(serie: np.ndarray) -> None:
    """Mantiene el umbral de la tesis y ajusta con todos los excesos."""
    siempre = SelectorUmbral(ajustador=PSO).seleccionar(serie)
    tests = SelectorUmbral(ajustador=PSO, agrupar="tests").seleccionar(serie)
    excesos = serie[serie > tests.umbral] - tests.umbral
    assert tests.umbral == siempre.umbral
    assert tests.prueba == siempre.prueba
    assert tests.cantidad_excesos == siempre.cantidad_excesos < tests.cantidad_ajuste
    assert tests.cantidad_ajuste == excesos.size
    assert tests.distribucion == PSO.ajustar(excesos).distribucion


def test_no_agrupar_nunca_usa_todos_los_excesos(serie: np.ndarray) -> None:
    """Sin agrupar equivale a tratar cada dato como un grupo."""
    nunca = SelectorUmbral(ajustador=PSO, agrupar="nunca").seleccionar(serie)
    cada_uno = SelectorUmbral(ajustador=PSO, distancia=1).seleccionar(serie)
    assert nunca == cada_uno
    assert nunca.cantidad_excesos == nunca.cantidad_ajuste == np.sum(serie > nunca.umbral)


def test_consultar_antes_de_ajustar_da_error() -> None:
    """Los resultados existen recién después de ``ajustar``."""
    with pytest.raises(NoAjustadoError):
        DetectorExtremos().umbral_extremo_


@pytest.mark.parametrize(
    "argumentos",
    [
        {"probabilidad": 0},
        {"probabilidad": 1},
        {"distancia": 0},
        {"cuantil_inicial": 1},
        {"significacion": 0},
        {"min_excesos": 1},
        {"separacion": 0},
        {"cola": "izquierda"},
        {"agrupar": "a veces"},
    ],
)
def test_rechaza_parametros_invalidos(argumentos: dict[str, object]) -> None:
    """Los parámetros fuera de rango dan error al crear el detector."""
    with pytest.raises(ValueError):
        DetectorExtremos(**argumentos)


@pytest.mark.parametrize(
    ("datos", "tiempos"),
    [
        ([1.0, np.nan, 2.0], None),
        ([], None),
        ([[1.0, 2.0]], None),
        ([1.0, 2.0, 3.0], [0, 1]),
        ([1.0, 2.0, 3.0], [0, 2, 1]),
        ([1.0, 2.0], np.array(["2020-01-01", "NaT"], dtype="datetime64[D]")),
    ],
)
def test_rechaza_datos_invalidos(datos: list, tiempos: object) -> None:
    """Faltantes, formas incorrectas y tiempos inconsistentes dan error."""
    with pytest.raises(ValueError):
        DetectorExtremos().ajustar(datos, tiempos)
