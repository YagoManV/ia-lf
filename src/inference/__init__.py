"""
Módulo de inferencia para el sistema de simplificación NORMAL→LF.

Expone la API pública del submódulo ``src/inference/``:

- :class:`InferenceConfig` — parámetros de generación (beam search).
- :class:`LFSimplifier` — wrapper sobre el modelo exportado con métodos
  ``simplify`` y ``simplify_batch``.
"""
from src.inference.config import InferenceConfig
from src.inference.simplifier import LFSimplifier

__all__ = [
    "InferenceConfig",
    "LFSimplifier",
]
