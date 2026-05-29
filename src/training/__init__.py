"""
Módulo de entrenamiento para el sistema de simplificación NORMAL→LF.

Expone la API pública del submódulo ``src/training/``:

- :class:`TrainingConfig` — hiperparámetros del fine-tuning con LoRA.
- :class:`SimplificationDataset` — Dataset de PyTorch para mT5.
- :func:`train_val_split_stratified` — partición estratificada por fuente.
- :func:`sari_sentence`, :func:`corpus_sari` — métricas SARI.
- :func:`make_compute_metrics` — fábrica de ``compute_metrics`` para el Trainer.
- :func:`train_model` — función principal de entrenamiento.
"""
from src.training.config import TrainingConfig
from src.training.dataset import SimplificationDataset, train_val_split_stratified
from src.training.metrics import corpus_sari, make_compute_metrics, sari_sentence
from src.training.trainer import train_model

__all__ = [
    "TrainingConfig",
    "SimplificationDataset",
    "train_val_split_stratified",
    "sari_sentence",
    "corpus_sari",
    "make_compute_metrics",
    "train_model",
]
