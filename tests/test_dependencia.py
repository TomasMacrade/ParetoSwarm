"""Tests de independencia y probabilidad del umbral."""

import numpy as np
import pytest

from paretoswarm.dependencia import maximos_independientes, probabilidad_no_excedencia


def test_conserva_el_maximo_de_cada_grupo() -> None:
    """Los datos cercanos forman un grupo; los lejanos, otro."""
    datos = [0, 5, 7, 6, 0, 0, 0, 0, 0, 9, 0]
    np.testing.assert_array_equal(maximos_independientes(datos, 1, distancia=4), [7, 9])


def test_la_distancia_exacta_separa_grupos() -> None:
    """Dos datos a una distancia igual a la mínima son independientes."""
    datos = [5, 0, 0, 0, 6]
    assert maximos_independientes(datos, 1, distancia=4).size == 2
    assert maximos_independientes(datos, 1, distancia=5).size == 1


def test_usa_las_fechas_y_no_la_posicion() -> None:
    """Un hueco en las fechas separa datos que están contiguos."""
    fechas = np.array(["2020-01-01", "2020-01-02", "2020-02-01"], dtype="datetime64[D]")
    np.testing.assert_array_equal(maximos_independientes([5, 6, 7], 1, 4, fechas), [6, 7])


def test_sin_excesos_devuelve_vacio() -> None:
    """El umbral se compara de forma estricta."""
    assert maximos_independientes([1, 2, 3], 3, distancia=1).size == 0


def test_probabilidad_con_grupos_iguales_es_la_proporcion() -> None:
    """Con subconjuntos del mismo tamaño coincide con la proporción simple."""
    datos = np.arange(12)
    assert probabilidad_no_excedencia(datos, 8, separacion=4) == pytest.approx(9 / 12)


def test_probabilidad_promedia_los_subconjuntos() -> None:
    """Con tamaños distintos, cada subconjunto pesa lo mismo."""
    # Subconjuntos: [0, 9, 0] -> 2/3 y [9, 0] -> 1/2.
    assert probabilidad_no_excedencia([0, 9, 9, 0, 0], 1, 2) == pytest.approx((2 / 3 + 1 / 2) / 2)
