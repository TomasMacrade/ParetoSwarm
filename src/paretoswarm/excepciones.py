"""Excepciones propias de la librería."""


class DatosInsuficientesError(ValueError):
    """No hay datos suficientes para realizar el cálculo pedido."""


class UmbralNoEncontradoError(RuntimeError):
    """Ningún umbral candidato superó los tests con suficientes excesos."""


class NoAjustadoError(RuntimeError):
    """Se consultó un resultado antes de llamar a ``ajustar``."""
