"""Algoritmo final de detección de valores extremos (sección 5.1)."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validacion import como_vector, validar_probabilidad
from .ajuste import AjustadorGPD, AjustadorPSO
from .dependencia import probabilidad_no_excedencia
from .excepciones import NoAjustadoError
from .umbral import Agrupar, ResultadoUmbral, SelectorUmbral


class DetectorExtremos:
    """Halla el valor que se supera con una probabilidad dada.

    Primero elige el umbral *u* y ajusta una GPD a los excesos. Después sube
    desde *u*, de a un intervalo, hasta que la probabilidad de superar el
    valor es menor o igual que ``probabilidad``. Los datos más allá de ese
    valor se consideran extremos.

    Los valores por defecto son los usados en la sección 5.2.

    Attributes:
        resultado_umbral_: Umbral *u*, GPD ajustada y tests. Existe después de
            llamar a :meth:`ajustar`. Con ``cola="inferior"`` está expresado
            sobre los datos con el signo cambiado.
        probabilidad_umbral_: Estimación de P(X ≤ u) sobre esos mismos datos.
        umbral_extremo_: Valor a partir del cual un dato es extremo, en la
            escala original de los datos.
    """

    def __init__(
        self,
        probabilidad: float = 0.001,
        distancia: float = 4,
        separacion: int | None = None,
        cuantil_inicial: float = 0.9,
        significacion: float = 0.25,
        min_excesos: int = 20,
        cola: Literal["superior", "inferior"] = "superior",
        ajustador: AjustadorGPD | None = None,
        agrupar: Agrupar = "siempre",
    ) -> None:
        """Configura el detector.

        Args:
            probabilidad: Probabilidad p̂ de que un dato sea extremo.
            distancia: Distancia mínima entre grupos independientes, en la
                unidad de ``tiempos`` (días si son fechas). Sección 2.3.
            separacion: Posiciones entre datos al estimar la probabilidad del
                umbral (sección 2.4). Si se omite, se usa ``distancia``
                redondeada hacia arriba.
            cuantil_inicial: Cuantil usado como primer umbral.
            significacion: Nivel de significación α de los tests.
            min_excesos: Cantidad mínima de excesos independientes que debe
                conservar el umbral al subir. Si se llega a ese límite sin
                superar los tests, se vuelve al umbral inicial.
            cola: ``"superior"`` para valores altos o ``"inferior"`` para bajos.
            ajustador: Método de ajuste de la GPD. Por defecto, PSO *lbest*.
            agrupar: Dónde se conserva solo el máximo de cada grupo de datos
                cercanos: ``"siempre"``, como en la tesis; ``"tests"``, solo
                para elegir el umbral, con todos los excesos en el ajuste
                final; o ``"nunca"``, para datos independientes.

        Raises:
            ValueError: Si algún parámetro está fuera de su rango.
        """
        if cola not in ("superior", "inferior"):
            raise ValueError('cola debe ser "superior" o "inferior".')
        self.probabilidad = validar_probabilidad(probabilidad, "probabilidad")
        self.cola = cola
        self.selector = SelectorUmbral(
            distancia=distancia,
            cuantil_inicial=cuantil_inicial,
            significacion=significacion,
            min_excesos=min_excesos,
            ajustador=AjustadorPSO() if ajustador is None else ajustador,
            agrupar=agrupar,
        )
        self.separacion = int(np.ceil(distancia)) if separacion is None else separacion
        if self.separacion < 1:
            raise ValueError("separacion debe ser al menos 1.")
        self._signo = 1.0 if cola == "superior" else -1.0
        self._resultado: ResultadoUmbral | None = None
        self._probabilidad_umbral = float("nan")
        self._umbral_extremo = float("nan")

    def ajustar(self, datos: ArrayLike, tiempos: ArrayLike | None = None) -> "DetectorExtremos":
        """Ejecuta el algoritmo completo sobre una serie.

        Args:
            datos: Observaciones en orden temporal, sin valores faltantes.
            tiempos: Fecha o instante de cada dato. Conviene indicarlo si la
                serie tiene huecos. Si se omite, se usa la posición.

        Returns:
            El mismo detector, ya ajustado.

        Raises:
            DatosInsuficientesError: Si hay menos de dos excesos independientes.
            ValueError: Si los datos o los tiempos no son válidos.

        Warns:
            ConvergenciaWarning: Si ningún umbral supera los tests. El detector
                queda ajustado y ``resultado_umbral_.convergio`` es ``False``.
        """
        x = self._signo * como_vector(datos)
        resultado = self.selector.seleccionar(x, tiempos)
        self._probabilidad_umbral = probabilidad_no_excedencia(
            x, resultado.umbral, self.separacion
        )
        self._resultado = resultado
        self._umbral_extremo = self._signo * self._buscar_valor(resultado)
        return self

    def probabilidad_extremo(self, valores: ArrayLike) -> NDArray[np.float64]:
        """Calcula la probabilidad de observar algo más extremo que cada valor.

        Usa la ecuación 9, válida solo más allá del umbral *u*.

        Args:
            valores: Valores en la escala original de los datos.

        Returns:
            Probabilidades, o NaN en los valores que no superan *u*.

        Raises:
            NoAjustadoError: Si todavía no se llamó a :meth:`ajustar`.
        """
        resultado = self.resultado_umbral_
        y = self._signo * np.asarray(valores, dtype=np.float64) - resultado.umbral
        cola = (1.0 - self._probabilidad_umbral) * resultado.distribucion.supervivencia(y)
        return np.where(y >= 0, cola, np.nan)

    def predecir(self, datos: ArrayLike) -> NDArray[np.bool_]:
        """Indica qué datos son extremos.

        Args:
            datos: Valores en la escala original.

        Returns:
            ``True`` en cada dato que está más allá de ``umbral_extremo_``.

        Raises:
            NoAjustadoError: Si todavía no se llamó a :meth:`ajustar`.
        """
        limite = self._signo * self.umbral_extremo_
        return self._signo * np.asarray(datos, dtype=np.float64) > limite

    @property
    def resultado_umbral_(self) -> ResultadoUmbral:
        """Umbral *u*, GPD ajustada y resultado de los tests."""
        if self._resultado is None:
            raise NoAjustadoError("Primero hay que llamar a ajustar().")
        return self._resultado

    @property
    def probabilidad_umbral_(self) -> float:
        """Estimación de P(X ≤ u)."""
        self.resultado_umbral_  # comprueba que esté ajustado
        return self._probabilidad_umbral

    @property
    def umbral_extremo_(self) -> float:
        """Valor a partir del cual un dato se considera extremo."""
        self.resultado_umbral_  # comprueba que esté ajustado
        return self._umbral_extremo

    def _buscar_valor(self, resultado: ResultadoUmbral) -> float:
        """Busca v = u + k·c con P(X > v) ≤ p̂ y el menor k posible.

        Usa como paso *c* el intervalo del selector (pasos 7 y 8). La búsqueda
        duplica k y después biseca: da lo mismo que avanzar de a uno, pero
        termina rápido aunque la cola sea pesada.

        Args:
            resultado: Umbral elegido y GPD ajustada.

        Returns:
            Valor *v*, en la escala con la que trabaja el selector.
        """
        prob_superar_u = 1.0 - self._probabilidad_umbral

        def cumple(k: int) -> bool:
            """Indica si P(X > u + k·c) ≤ p̂.

            Args:
                k: Cantidad de intervalos sobre el umbral.

            Returns:
                ``True`` si la probabilidad ya es lo bastante baja.
            """
            cola = resultado.distribucion.supervivencia(k * resultado.intervalo)
            return bool(prob_superar_u * cola <= self.probabilidad)

        if cumple(0):
            return resultado.umbral
        no_cumple, si_cumple = 0, 1
        while not cumple(si_cumple):
            no_cumple, si_cumple = si_cumple, si_cumple * 2
        while si_cumple - no_cumple > 1:
            medio = (no_cumple + si_cumple) // 2
            if cumple(medio):
                si_cumple = medio
            else:
                no_cumple = medio
        return resultado.umbral + si_cumple * resultado.intervalo
