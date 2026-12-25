"""Estimación de los parámetros de la GPD (capítulo 3)."""

from .base import AjustadorGPD, ResultadoAjuste
from .pso import AjustadorPSO

__all__ = ["AjustadorGPD", "AjustadorPSO", "ResultadoAjuste"]
