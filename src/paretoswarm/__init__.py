"""Automatic detection of extreme values with *peaks over threshold* (POT).

Implements the algorithm from the thesis "Detección automática de valores
meteorológicos extremos en la cuenca Matanza-Riachuelo" (Macrade, 2023).
Section, equation and algorithm numbers in the documentation refer to it.

Typical use::

    from paretoswarm import ExtremeDetector

    detector = ExtremeDetector(probability=0.001, distance=4)
    detector.fit(max_temperatures, times=dates)
    detector.extreme_threshold_         # value above which a point is extreme
    detector.predict(max_temperatures)  # True where the value is extreme

Each step can also be used on its own:

* :mod:`paretoswarm.dependence`: independence and threshold probability.
* :mod:`paretoswarm.distributions`: generalized Pareto distribution.
* :mod:`paretoswarm.fitting`: parameter estimation with *lbest* PSO.
* :mod:`paretoswarm.goodness_of_fit`: Anderson-Darling and Cramér-von Mises tests.
* :mod:`paretoswarm.threshold`: automatic threshold selection.
"""

from .detector import ExtremeDetector
from .distributions import GPD
from .exceptions import ConvergenceWarning, InsufficientDataError, NotFittedError
from .fitting import FitResult, GPDFitter, PSOFitter
from .threshold import ThresholdResult, ThresholdSelector

__version__ = "0.1.0"

__all__ = [
    "GPD",
    "ConvergenceWarning",
    "ExtremeDetector",
    "FitResult",
    "GPDFitter",
    "InsufficientDataError",
    "NotFittedError",
    "PSOFitter",
    "ThresholdResult",
    "ThresholdSelector",
]
