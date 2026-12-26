"""Tests de bondad de ajuste para la GPD (capítulo 4)."""

from .criticos import valores_criticos, valores_p
from .estadisticos import anderson_darling, cramer_von_mises
from .prueba import ResultadoPrueba, probar_ajuste

__all__ = [
    "ResultadoPrueba",
    "anderson_darling",
    "cramer_von_mises",
    "probar_ajuste",
    "valores_criticos",
    "valores_p",
]
