"""Decisión conjunta de los dos tests de bondad de ajuste."""

from dataclasses import dataclass

from numpy.typing import ArrayLike

from ..distribuciones import GPD
from .criticos import valores_criticos
from .estadisticos import anderson_darling, cramer_von_mises


@dataclass(frozen=True)
class ResultadoPrueba:
    """Resultado de los tests de Anderson-Darling y Cramér-von Mises.

    Attributes:
        a2: Estadístico de Anderson-Darling.
        w2: Estadístico de Cramér-von Mises.
        a2_critico: Valor crítico de A².
        w2_critico: Valor crítico de W².
    """

    a2: float
    w2: float
    a2_critico: float
    w2_critico: float

    @property
    def aprobada(self) -> bool:
        """Indica si ninguno de los dos tests rechaza el ajuste."""
        return self.a2 <= self.a2_critico and self.w2 <= self.w2_critico


def probar_ajuste(excesos: ArrayLike, distribucion: GPD, significacion: float) -> ResultadoPrueba:
    """Evalúa si los excesos son compatibles con la GPD ajustada.

    Args:
        excesos: Excesos sobre el umbral.
        distribucion: GPD ajustada a esos excesos.
        significacion: Nivel de significación α de cada test.

    Returns:
        Estadísticos, valores críticos y decisión.
    """
    a2_critico, w2_critico = valores_criticos(distribucion.xi, significacion)
    return ResultadoPrueba(
        a2=anderson_darling(excesos, distribucion),
        w2=cramer_von_mises(excesos, distribucion),
        a2_critico=a2_critico,
        w2_critico=w2_critico,
    )
