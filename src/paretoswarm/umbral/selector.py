"""Elección automática del umbral (algoritmo 4 de la tesis)."""

import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from .._validacion import como_tiempos, como_vector, validar_probabilidad
from ..ajuste import AjustadorGPD, AjustadorPSO
from ..bondad import ResultadoPrueba, probar_ajuste
from ..dependencia import maximos_independientes
from ..distribuciones import GPD
from ..excepciones import ConvergenciaWarning, DatosInsuficientesError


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

    @property
    def convergio(self) -> bool:
        """Indica si los tests no rechazan el ajuste en el umbral elegido.

        Si es ``False``, se agotaron los umbrales con datos suficientes y el
        resultado corresponde al primero, que es el que más datos conserva.
        """
        return self.prueba.aprobada


@dataclass(frozen=True)
class SelectorUmbral:
    """Busca el menor umbral cuyos excesos son compatibles con una GPD.

    Parte de un cuantil de los datos y sube de a un intervalo fijo hasta que
    los tests de Anderson-Darling y Cramér-von Mises no rechazan el ajuste.

    Si ninguno los supera sin bajar de ``min_excesos`` excesos, vuelve al
    umbral inicial y emite una :class:`ConvergenciaWarning`.

    Attributes:
        distancia: Distancia mínima entre grupos independientes, en la unidad
            de ``tiempos`` (días si son fechas).
        cuantil_inicial: Cuantil de los datos usado como primer umbral.
        significacion: Nivel de significación α de los tests.
        divisiones: Partes en que se divide el rango entre el umbral inicial y
            el máximo para obtener el intervalo (100 en la ecuación 19).
        min_excesos: Cantidad mínima de excesos independientes que debe
            conservar el umbral al subir. El umbral inicial se evalúa siempre,
            aunque tenga menos.
        ajustador: Método de ajuste de la GPD.
    """

    distancia: float = 4
    cuantil_inicial: float = 0.9
    significacion: float = 0.25
    divisiones: int = 100
    min_excesos: int = 20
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
            DatosInsuficientesError: Si no hay al menos dos excesos
                independientes, el mínimo para ajustar los dos parámetros.
            ValueError: Si los datos o los tiempos no son válidos.

        Warns:
            ConvergenciaWarning: Si ningún umbral supera los tests y se
                devuelve el inicial.
        """
        x = como_vector(datos)
        t = como_tiempos(tiempos, x.size)
        inicial = float(np.quantile(x, self.cuantil_inicial))
        intervalo = (float(x.max()) - inicial) / self.divisiones
        primero: ResultadoUmbral | None = None
        for incrementos in range(self.divisiones):
            umbral = inicial + incrementos * intervalo
            maximos = maximos_independientes(x, umbral, self.distancia, t)
            # Al subir el umbral un grupo puede dividirse, así que tener pocos
            # excesos en este paso no impide que haya más en el siguiente.
            minimo = 2 if incrementos == 0 else self.min_excesos
            if maximos.size < minimo:
                continue
            excesos = maximos - umbral
            distribucion = self.ajustador.ajustar(excesos).distribucion
            resultado = ResultadoUmbral(
                umbral=umbral,
                distribucion=distribucion,
                prueba=probar_ajuste(excesos, distribucion, self.significacion),
                cantidad_excesos=int(maximos.size),
                intervalo=intervalo,
                incrementos=incrementos,
            )
            if resultado.convergio:
                return resultado
            if primero is None:
                primero = resultado
        if primero is None:
            raise DatosInsuficientesError(
                "Hacen falta al menos dos excesos independientes para ajustar la GPD."
            )
        warnings.warn(
            "Ningún umbral superó los tests de ajuste. Se usa el inicial, "
            f"{primero.umbral:.6g}, con {primero.cantidad_excesos} excesos independientes.",
            ConvergenciaWarning,
            stacklevel=2,
        )
        return primero
