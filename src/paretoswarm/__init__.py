"""Detección automática de valores extremos con *peaks over threshold* (POT).

Implementa el algoritmo de la tesis «Detección automática de valores
meteorológicos extremos en la cuenca Matanza-Riachuelo» (Macrade, 2023).

Uso típico::

    from paretoswarm import DetectorExtremos

    detector = DetectorExtremos(probabilidad=0.001, distancia=4)
    detector.ajustar(temperaturas_maximas, tiempos=fechas)
    detector.umbral_extremo_             # valor a partir del cual es extremo
    detector.predecir(temperaturas_maximas)  # True donde el valor es extremo

Cada paso también puede usarse por separado:

* :mod:`paretoswarm.dependencia`: independencia y probabilidad del umbral.
* :mod:`paretoswarm.distribuciones`: distribución generalizada de Pareto.
* :mod:`paretoswarm.ajuste`: estimación de parámetros con PSO *lbest*.
* :mod:`paretoswarm.bondad`: tests de Anderson-Darling y Cramér-von Mises.
* :mod:`paretoswarm.umbral`: elección automática del umbral.
"""

from .ajuste import AjustadorGPD, AjustadorPSO, ResultadoAjuste
from .detector import DetectorExtremos
from .distribuciones import GPD
from .excepciones import DatosInsuficientesError, NoAjustadoError, UmbralNoEncontradoError
from .umbral import ResultadoUmbral, SelectorUmbral

__version__ = "0.1.0"

__all__ = [
    "AjustadorGPD",
    "AjustadorPSO",
    "DatosInsuficientesError",
    "DetectorExtremos",
    "GPD",
    "NoAjustadoError",
    "ResultadoAjuste",
    "ResultadoUmbral",
    "SelectorUmbral",
    "UmbralNoEncontradoError",
]
