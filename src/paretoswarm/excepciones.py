"""Excepciones y advertencias propias de la librería."""


class DatosInsuficientesError(ValueError):
    """No hay datos suficientes para realizar el cálculo pedido."""


class ConvergenciaWarning(UserWarning):
    """Ningún umbral superó los tests y se usó el inicial."""


class NoAjustadoError(RuntimeError):
    """Se consultó un resultado antes de llamar a ``ajustar``."""
