"""Elección automática del umbral (algoritmo 4 de la tesis)."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from .._validacion import como_tiempos, como_vector, validar_probabilidad
from ..ajuste import AjustadorGPD, AjustadorPSO
from ..bondad import ResultadoPrueba, probar_ajuste
from ..dependencia import maximos_independientes
from ..distribuciones import GPD
from ..excepciones import UmbralNoEncontradoError


@dataclass(frozen=True)
class ResultadoUmbral:
    """Umbral elegido y modelo de los excesos.

    Attributes:
        umbral: Umbral *u* elegido.
        distribucion: GPD ajustada a los excesos sobre ``umbral``.
        prueba: Resultado de los tests de bondad de ajuste.
        cantidad_excesos: Cantidad de máximos independientes utilizados.
        intervalo: Paso con el que se incrementó el umbral (ecuación 19).
        incrementos: Cantidad de veces que se incrementó el umbral inicial.
    """

    umbral: float
    distribucion: GPD
    prueba: ResultadoPrueba
    cantidad_excesos: int
    intervalo: float
    incrementos: int


@dataclass(frozen=True)
class SelectorUmbral:
    """Busca el menor umbral cuyos excesos son compatibles con una GPD.

    Parte de un cuantil de los datos y sube de a un intervalo fijo hasta que
    los tests de Anderson-Darling y Cramér-von Mises no rechazan el ajuste.

    Attributes:
        distancia: Distancia mínima entre grupos independientes, en la unidad
            de ``tiempos`` (días si son fechas).
        cuantil_inicial: Cuantil de los datos usado como primer umbral.
        significacion: Nivel de significación α de los tests.
        divisiones: Partes en que se divide el rango entre el umbral inicial y
            el máximo para obtener el intervalo (100 en la ecuación 19).
        min_excesos: Cantidad mínima de excesos independientes para ajustar.
        ajustador: Método de ajuste de la GPD.
    """

    distancia: float = 4
    cuantil_inicial: float = 0.9
    significacion: float = 0.25
    divisiones: int = 100
    min_excesos: int = 10
    ajustador: AjustadorGPD = field(default_factory=AjustadorPSO)

    def __post_init__(self) -> None:
        """Comprueba los hiperparámetros.

        Raises:
            ValueError: Si alguno está fuera de su rango.
        """
        validar_probabilidad(self.cuantil_inicial, "cuantil_inicial")
        validar_probabilidad(self.significacion, "significacion")
        if not self.distancia > 0:
            raise ValueError("distancia debe ser mayor que 0.")
        if self.divisiones < 1:
            raise ValueError("divisiones debe ser al menos 1.")
        if self.min_excesos < 2:
            raise ValueError("min_excesos debe ser al menos 2.")

    def seleccionar(self, datos: ArrayLike, tiempos: ArrayLike | None = None) -> ResultadoUmbral:
        """Elige el umbral y ajusta la GPD de los excesos.

        Args:
            datos: Observaciones en orden temporal.
            tiempos: Instante de cada dato. Si se omite, se usa su posición.

        Returns:
            Umbral elegido, distribución ajustada y detalle de los tests.

        Raises:
            UmbralNoEncontradoError: Si se agotan los excesos disponibles sin
                que ningún umbral supere los tests.
            ValueError: Si los datos o los tiempos no son válidos.
        """
        x = como_vector(datos)
        t = como_tiempos(tiempos, x.size)
        inicial = float(np.quantile(x, self.cuantil_inicial))
        intervalo = (float(x.max()) - inicial) / self.divisiones
        for incrementos in range(self.divisiones):
            umbral = inicial + incrementos * intervalo
            maximos = maximos_independientes(x, umbral, self.distancia, t)
            # Al subir el umbral un grupo puede dividirse, así que tener pocos
            # excesos en este paso no impide que haya más en el siguiente.
            if maximos.size < self.min_excesos:
                continue
            excesos = maximos - umbral
            distribucion = self.ajustador.ajustar(excesos).distribucion
            prueba = probar_ajuste(excesos, distribucion, self.significacion)
            if prueba.aprobada:
                return ResultadoUmbral(
                    umbral=umbral,
                    distribucion=distribucion,
                    prueba=prueba,
                    cantidad_excesos=int(maximos.size),
                    intervalo=intervalo,
                    incrementos=incrementos,
                )
        raise UmbralNoEncontradoError(
            f"Ningún umbral superó los tests con al menos {self.min_excesos} excesos "
            "independientes. Probá con más datos o con una significación menor."
        )
