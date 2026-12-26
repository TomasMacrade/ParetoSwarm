"""Rutas, datos y ajuste que comparten los experimentos."""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats

from paretoswarm import GPD, ResultadoAjuste

CARPETA = Path(__file__).resolve().parent
RESULTADOS = CARPETA / "resultados"
URL_DATOS = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "8383fa7db0259757228a67dbe7847a4df3fc64ad/data/2020/2020-01-07/temperature.csv"
)


class AjustadorScipy:
    """Ajusta la GPD con la máxima verosimilitud de ``scipy.stats``."""

    def ajustar(self, excesos: ArrayLike) -> ResultadoAjuste:
        """Estima ξ y σ con ``scipy.stats.genpareto.fit``.

        Args:
            excesos: Cantidades positivas en que los datos superan el umbral.

        Returns:
            Distribución estimada y su log-verosimilitud.
        """
        y = np.asarray(excesos, dtype=np.float64)
        xi, _, sigma = stats.genpareto.fit(y, floc=0)
        distribucion = GPD(float(xi), float(sigma))
        return ResultadoAjuste(distribucion, distribucion.log_verosimilitud(y))


def cargar_temperaturas() -> pd.DataFrame:
    """Descarga las temperaturas diarias, o las lee si ya se descargaron.

    Returns:
        Tabla con ciudad, extremo (``max`` o ``min``), fecha y temperatura.
    """
    archivo = CARPETA / "datos" / "temperature.csv"
    if not archivo.exists():
        archivo.parent.mkdir(exist_ok=True)
        pd.read_csv(URL_DATOS).to_csv(archivo, index=False)
    datos = pd.read_csv(archivo, parse_dates=["date"]).dropna(subset="temperature")
    datos = datos.rename(
        columns={"city_name": "ciudad", "temp_type": "extremo", "date": "fecha", "temperature": "valor"}
    )
    return datos[["ciudad", "extremo", "fecha", "valor"]].sort_values(["ciudad", "extremo", "fecha"])
