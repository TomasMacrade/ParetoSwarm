"""Tests de la distribución generalizada de Pareto."""

import numpy as np
import pytest
from scipy.stats import genpareto

from paretoswarm import GPD


@pytest.mark.parametrize("xi", [-0.4, 0.0, 0.3])
def test_log_verosimilitud_coincide_con_scipy(xi: float) -> None:
    """La ecuación 10 da lo mismo que SciPy, incluso con ξ = 0."""
    y = np.array([0.1, 0.5, 1.2, 2.0])
    esperada = genpareto.logpdf(y, xi, scale=2).sum()
    assert GPD(xi, 2.0).log_verosimilitud(y) == pytest.approx(esperada)


def test_log_verosimilitud_de_un_exceso_imposible() -> None:
    """Con ξ < 0 la cola termina en -σ/ξ."""
    assert GPD(-0.5, 1.0).log_verosimilitud([1.0, 2.5]) == -np.inf


def test_acumulada_y_supervivencia_suman_uno() -> None:
    """Ambas funciones son complementarias."""
    y = np.linspace(0, 5, 20)
    gpd = GPD(0.1, 1.5)
    np.testing.assert_allclose(gpd.acumulada(y) + gpd.supervivencia(y), 1)


@pytest.mark.parametrize("sigma", [0.0, -1.0, np.nan])
def test_rechaza_escalas_invalidas(sigma: float) -> None:
    """La escala debe ser positiva y finita."""
    with pytest.raises(ValueError):
        GPD(0.1, sigma)
