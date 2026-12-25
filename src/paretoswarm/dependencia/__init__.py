"""Tratamiento de la dependencia temporal (secciones 2.3 y 2.4)."""

from .agrupamiento import maximos_independientes
from .probabilidad import probabilidad_no_excedencia

__all__ = ["maximos_independientes", "probabilidad_no_excedencia"]
