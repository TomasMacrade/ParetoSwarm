"""Tests de las pruebas de bondad de ajuste."""

import numpy as np
import pytest
from scipy.stats import cramervonmises, genpareto

from paretoswarm import GPD
from paretoswarm.bondad import (
    anderson_darling,
    cramer_von_mises,
    probar_ajuste,
    valores_criticos,
    valores_p,
)


def test_cramer_von_mises_coincide_con_scipy() -> None:
    """La ecuación 17 da lo mismo que SciPy."""
    y = genpareto.rvs(0.1, size=40, random_state=0)
    esperado = cramervonmises(y, genpareto(0.1).cdf).statistic
    assert cramer_von_mises(y, GPD(0.1, 1.0)) == pytest.approx(esperado)


def test_anderson_darling_calculado_a_mano() -> None:
    """Con un solo dato en la mediana, A² = -1 + 2·log(2)."""
    assert anderson_darling([np.log(2)], GPD(0.0, 1.0)) == pytest.approx(2 * np.log(2) - 1)


@pytest.mark.parametrize("xi", [-0.5, -0.2, 0.0, 0.5])
def test_los_valores_p_invierten_a_los_criticos(xi: float) -> None:
    """En el valor crítico de nivel α, el valor p es α."""
    for alfa in (0.05, 0.25, 0.5):
        np.testing.assert_allclose(valores_p(xi, *valores_criticos(xi, alfa)), alfa, atol=1e-4)


def test_los_criticos_crecen_al_bajar_la_significacion() -> None:
    """Un nivel más chico exige más evidencia para rechazar."""
    a2, w2 = np.transpose([valores_criticos(0.0, alfa) for alfa in (0.5, 0.25, 0.1, 0.01)])
    assert np.all(np.diff(a2) > 0) and np.all(np.diff(w2) > 0)


def test_tamano_del_test() -> None:
    """Si la GPD es correcta, se rechaza cerca de un 25 % de las veces."""
    rng = np.random.default_rng(0)
    rechazos = 0
    for _ in range(300):
        y = genpareto.rvs(0.0, size=200, random_state=rng)
        forma, _, escala = genpareto.fit(y, floc=0)
        rechazos += anderson_darling(y, GPD(forma, escala)) > valores_criticos(forma, 0.25)[0]
    assert 0.17 < rechazos / 300 < 0.33


def test_rechaza_una_distribucion_equivocada() -> None:
    """Datos concentrados lejos de 0 no son compatibles con una exponencial."""
    y = np.random.default_rng(0).normal(5, 0.5, 200)
    assert not probar_ajuste(y, GPD(0.0, float(y.mean())), 0.05).aprobada
