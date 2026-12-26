"""Dibuja la portada del repositorio, en español y en inglés, con datos reales y la librería.

Para regenerarla desde la raíz del repositorio::

    pip install -e ".[experimentos]"
    python experimentos/portada.py
"""

import matplotlib.pyplot as plt

from comun import CARPETA, cargar_temperaturas
from paretoswarm import AjustadorPSO, DetectorExtremos

FONDO, TINTA, TENUE, PUNTOS, EXTREMO = "#0e1726", "#ffffff", "#a9b6c9", "#4b6a94", "#ff9f43"

TEXTOS = {
    "portada.png": (
        "Detección automática de valores extremos en Python",
        "Extremo: más de {} °C",
        ",",
        "Temperatura máxima de cada día de enero en Sídney. En naranja, los valores que se superan "
        "cerca de 1 de cada 100 días.",
    ),
    "portada_en.png": (
        "Automatic extreme value detection in Python",
        "Extreme: above {} °C",
        ".",
        "Maximum temperature of every January day in Sydney. In orange, the values exceeded on about "
        "1 in 100 days.",
    ),
}
"""Subtítulo, rótulo, separador decimal y pie de cada imagen."""


def main() -> None:
    """Detecta los días extremos de enero en Sídney y guarda las imágenes."""
    datos = cargar_temperaturas()
    datos = datos[(datos["ciudad"] == "SYDNEY") & (datos["extremo"] == "max") & (datos["fecha"].dt.month == 1)]
    valores, fechas = datos["valor"].to_numpy(), datos["fecha"].to_numpy()
    detector = DetectorExtremos(probabilidad=0.01, agrupar="tests", ajustador=AjustadorPSO(semilla=0))
    detector.ajustar(valores, tiempos=fechas)
    extremos, limite = detector.predecir(valores), detector.umbral_extremo_
    print(f"{valores.size} días, {extremos.sum()} extremos, límite {limite:.1f} °C, {detector.resultado_umbral_}")

    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    for archivo, (subtitulo, rotulo, decimal, pie) in TEXTOS.items():
        fig = plt.figure(figsize=(12.8, 6.4), facecolor=FONDO)
        fig.text(0.06, 0.83, "ParetoSwarm", color=TINTA, fontsize=46, fontweight="bold")
        fig.text(0.06, 0.745, subtitulo, color=TENUE, fontsize=21)
        ax = fig.add_axes((0.06, 0.15, 0.88, 0.52), facecolor=FONDO)
        ax.scatter(fechas[~extremos], valores[~extremos], s=9, color=PUNTOS, linewidth=0)
        ax.scatter(fechas[extremos], valores[extremos], s=70, color=EXTREMO, edgecolor=FONDO, linewidth=1.2, zorder=3)
        ax.axhline(limite, color=EXTREMO, lw=1.5, ls=(0, (5, 4)))
        ax.text(1.0, 1.03, rotulo.format(f"{limite:.1f}".replace(".", decimal)), transform=ax.transAxes,
                color=EXTREMO, fontsize=16, fontweight="bold", ha="right")
        ax.margins(x=0.01)
        ax.spines[:].set_visible(False)
        ax.set_yticks([20, 30, 40], ["20 °C", "30 °C", "40 °C"])
        ax.tick_params(colors=TENUE, labelsize=13, length=0)
        fig.text(0.06, 0.045, pie, color=TENUE, fontsize=13)
        fig.savefig(CARPETA.parent / "docs" / archivo, dpi=200, facecolor=FONDO)
        plt.close(fig)


if __name__ == "__main__":
    main()
