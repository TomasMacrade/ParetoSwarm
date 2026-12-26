"""Valores críticos asintóticos de A² y W² para la GPD.

Choulakian y Stephens (2001) publican estos valores en una tabla. Acá se
calculan con la misma teoría asintótica, de modo que sirven para cualquier
nivel de significación: con ξ y σ estimados por máxima verosimilitud, ambos
estadísticos convergen a una suma de variables χ²(1) ponderadas por los
autovalores de la covarianza del proceso empírico. La distribución depende de
ξ, pero no de σ.
"""

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import brentq

from .._validacion import validar_probabilidad

XI_MIN = -0.5
"""Menor ξ usado en el cálculo; para valores menores se usa este."""

XI_MAX = 0.9
"""Mayor ξ usado en el cálculo; para valores mayores se usa este."""

_NODOS = 200
_AUTOVALORES = 60


def valores_criticos(xi: float, significacion: float) -> tuple[float, float]:
    """Calcula los valores críticos de ambos tests.

    Args:
        xi: Parámetro de forma estimado. Se redondea a dos decimales y se
            limita al intervalo [``XI_MIN``, ``XI_MAX``].
        significacion: Nivel de significación α, entre 0 y 1.

    Returns:
        Par ``(A² crítico, W² crítico)``. Se rechaza el ajuste si el
        estadístico supera su valor crítico.

    Raises:
        ValueError: Si ``significacion`` no está entre 0 y 1.
    """
    validar_probabilidad(significacion, "significacion")
    return _criticos(round(float(np.clip(xi, XI_MIN, XI_MAX)), 2), float(significacion))


def valores_p(xi: float, a2: float, w2: float) -> tuple[float, float]:
    """Calcula los valores p de ambos tests.

    Args:
        xi: Parámetro de forma estimado. Se trata igual que en
            :func:`valores_criticos`.
        a2: Estadístico de Anderson-Darling.
        w2: Estadístico de Cramér-von Mises.

    Returns:
        Par ``(valor p de A², valor p de W²)``, ambos entre 0 y 1.
    """
    autovalores_a, autovalores_w = _autovalores(round(float(np.clip(xi, XI_MIN, XI_MAX)), 2))
    return _valor_p(a2, autovalores_a), _valor_p(w2, autovalores_w)


@lru_cache(maxsize=1024)
def _criticos(xi: float, significacion: float) -> tuple[float, float]:
    """Versión con memoria de :func:`valores_criticos`.

    Args:
        xi: Parámetro de forma, ya redondeado y limitado.
        significacion: Nivel de significación α.

    Returns:
        Par ``(A² crítico, W² crítico)``.
    """
    autovalores_a, autovalores_w = _autovalores(xi)
    return _cuantil(autovalores_a, significacion), _cuantil(autovalores_w, significacion)


@lru_cache(maxsize=256)
def _autovalores(xi: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Obtiene los pesos de las sumas de χ² de A² y W².

    Discretiza la ecuación integral con cuadratura de Gauss-Legendre.

    Args:
        xi: Parámetro de forma.

    Returns:
        Autovalores para A² y para W², de mayor a menor.
    """
    nodos, pesos = np.polynomial.legendre.leggauss(_NODOS)
    # El cambio s = v²(3 - 2v) concentra nodos en los extremos de (0, 1).
    v = (nodos + 1) / 2
    s = v**2 * (3 - 2 * v)
    pesos = pesos / 2 * 6 * v * (1 - v)
    cola = (1 - v) ** 2 * (1 + 2 * v)  # 1 - s, sin perder precisión
    log_cola = np.log(cola)
    if abs(xi) < 1e-6:
        d_xi = -cola * log_cola**2 / 2
        d_sigma = cola * log_cola
    else:
        potencia = np.expm1(xi * log_cola)
        d_xi = cola * (log_cola / xi - potencia / xi**2)
        d_sigma = cola * potencia / xi
    gradiente = np.column_stack((d_xi, d_sigma))
    # Inversa de la información de Fisher para σ = 1.
    fisher_inversa = (1 + xi) * np.array([[1 + xi, -1.0], [-1.0, 2.0]])
    covarianza = np.minimum.outer(s, s) - np.outer(s, s)
    covarianza -= gradiente @ fisher_inversa @ gradiente.T
    raiz_w = np.sqrt(pesos)
    raiz_a = np.sqrt(pesos / (s * cola))
    resultado = []
    for raiz in (raiz_a, raiz_w):
        autovalores = np.linalg.eigvalsh(covarianza * np.outer(raiz, raiz))[::-1]
        resultado.append(np.clip(autovalores, 0.0, None))
    return resultado[0], resultado[1]


def _cuantil(autovalores: NDArray[np.float64], significacion: float) -> float:
    """Busca el valor que una suma ponderada de χ²(1) supera con probabilidad α.

    Args:
        autovalores: Pesos de la suma, de mayor a menor.
        significacion: Probabilidad α de superar el valor buscado.

    Returns:
        Cuantil superior de nivel α.
    """
    principales = autovalores[:_AUTOVALORES]
    resto = float(autovalores[_AUTOVALORES:].sum())  # los pesos chicos aportan su media
    escala = float(principales[0])
    pesos = principales / escala
    media = float(pesos.sum())
    superior = media + 10.0
    while _supervivencia_imhof(superior, pesos) > significacion:
        superior *= 2
    inferior = media / 2
    while _supervivencia_imhof(inferior, pesos) < significacion:
        inferior /= 2
    raiz = brentq(
        lambda q: _supervivencia_imhof(q, pesos) - significacion, inferior, superior, xtol=1e-6
    )
    return float(raiz) * escala + resto


def _valor_p(estadistico: float, autovalores: NDArray[np.float64]) -> float:
    """Calcula la probabilidad de superar un estadístico si la GPD es correcta.

    Args:
        estadistico: Valor observado.
        autovalores: Pesos de la suma de χ², de mayor a menor.

    Returns:
        Valor p, entre 0 y 1.
    """
    principales = autovalores[:_AUTOVALORES]
    escala = float(principales[0])
    q = (estadistico - float(autovalores[_AUTOVALORES:].sum())) / escala
    if q <= 0:
        return 1.0
    return float(np.clip(_supervivencia_imhof(q, principales / escala), 0.0, 1.0))


def _supervivencia_imhof(q: float, pesos: NDArray[np.float64]) -> float:
    """Calcula P(Σ λᵢ·χ²ᵢ(1) > q) con la fórmula de Imhof (1961).

    Args:
        q: Valor a superar.
        pesos: Pesos λᵢ de la suma.

    Returns:
        Probabilidad de superar ``q``.
    """

    def integrando(u: float) -> float:
        """Integrando de la fórmula de inversión.

        Args:
            u: Variable de integración, mayor que 0.

        Returns:
            Valor del integrando en ``u``.
        """
        angulo = 0.5 * np.sum(np.arctan(pesos * u)) - 0.5 * q * u
        log_rho = 0.25 * np.sum(np.log1p((pesos * u) ** 2))
        return float(np.sin(angulo) * np.exp(-log_rho) / u)

    limite = 1.0
    while 0.25 * np.sum(np.log1p((pesos * limite) ** 2)) + np.log(limite) < 18.0:
        limite *= 1.5
    integral, _ = quad(integrando, 0.0, limite, limit=1000, epsabs=1e-8, epsrel=1e-8)
    return 0.5 + integral / np.pi
