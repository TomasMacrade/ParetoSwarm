"""Tests del ajuste por enjambre de partículas."""

import numpy as np
import pytest
from scipy.stats import genpareto

from paretoswarm import GPD, AjustadorPSO


@pytest.mark.parametrize("xi", [-0.3, 0.0, 0.2])
def test_alcanza_el_maximo_de_scipy(xi: float) -> None:
    """PSO llega a la misma verosimilitud que un optimizador clásico."""
    y = genpareto.rvs(xi, scale=2, size=200, random_state=1)
    forma, _, escala = genpareto.fit(y, floc=0)
    ajuste = AjustadorPSO(semilla=0).ajustar(y)
    assert ajuste.log_verosimilitud >= GPD(forma, escala).log_verosimilitud(y) - 0.05


def test_respeta_las_restricciones() -> None:
    """Con muestras chicas mantiene ξ ≥ -1 y todos los excesos son posibles."""
    for semilla in range(10):
        y = genpareto.rvs(-0.4, scale=2, size=12, random_state=semilla)
        gpd = AjustadorPSO(semilla=0).ajustar(y).distribucion
        assert gpd.xi >= -1
        assert gpd.sigma + gpd.xi * y.max() > 0


@pytest.mark.parametrize("factor", [1e-4, 0.01, 1000.0])
def test_no_depende_de_la_unidad(factor: float) -> None:
    """Cambiar la unidad de los datos solo cambia la escala."""
    y = genpareto.rvs(0.1, size=100, random_state=1)
    original = AjustadorPSO(semilla=0).ajustar(y)
    otra = AjustadorPSO(semilla=0).ajustar(y * factor)
    assert otra.distribucion.xi == pytest.approx(original.distribucion.xi)
    assert otra.distribucion.sigma == pytest.approx(original.distribucion.sigma * factor)
    assert otra.log_verosimilitud == pytest.approx(
        otra.distribucion.log_verosimilitud(y * factor)
    )


def test_la_semilla_reproduce_el_resultado() -> None:
    """La misma semilla da el mismo ajuste."""
    y = genpareto.rvs(0.1, size=50, random_state=3)
    assert AjustadorPSO(semilla=5).ajustar(y) == AjustadorPSO(semilla=5).ajustar(y)


def test_no_altera_el_generador_global() -> None:
    """Fijar la semilla no cambia los números aleatorios del usuario."""
    np.random.seed(1)
    esperado = np.random.random()
    np.random.seed(1)
    AjustadorPSO(iteraciones=2, semilla=9).ajustar([0.5, 1.0, 2.0])
    assert np.random.random() == esperado


@pytest.mark.parametrize("argumentos", [{"particulas": 50}, {"c1": 0}, {"vecinos": 0}, {"iteraciones": 0}])
def test_rechaza_hiperparametros_invalidos(argumentos: dict[str, int]) -> None:
    """Los hiperparámetros fuera de rango dan error."""
    with pytest.raises(ValueError):
        AjustadorPSO(**argumentos)


def test_rechaza_excesos_no_positivos() -> None:
    """Un exceso debe ser mayor que 0."""
    with pytest.raises(ValueError):
        AjustadorPSO().ajustar([1.0, 0.0])
