"""Interfaz común de los métodos de ajuste."""

from dataclasses import dataclass
from typing import Protocol

from numpy.typing import ArrayLike

from ..distribuciones import GPD


@dataclass(frozen=True)
class ResultadoAjuste:
    """Resultado de ajustar una GPD.

    Attributes:
        distribucion: GPD con los parámetros estimados.
        log_verosimilitud: Valor de la log-verosimilitud alcanzado.
    """

    distribucion: GPD
    log_verosimilitud: float


class AjustadorGPD(Protocol):
    """Contrato que debe cumplir cualquier método de ajuste.

    Permite reemplazar PSO por otro método sin tocar el resto del algoritmo:
    alcanza con un objeto que tenga un método ``ajustar`` compatible.
    """

    def ajustar(self, excesos: ArrayLike) -> ResultadoAjuste:
        """Ajusta una GPD a los excesos.

        Args:
            excesos: Cantidades positivas en que los datos superan el umbral.

        Returns:
            Distribución estimada y su log-verosimilitud.
        """
        ...
