"""Treatment of temporal dependence (sections 2.3 and 2.4)."""

from .declustering import cluster_maxima
from .probability import non_exceedance_probability

__all__ = ["cluster_maxima", "non_exceedance_probability"]
