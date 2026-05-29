"""
Dataset de PyTorch y utilidades de partición para el fine-tuning NORMAL→LF.

Este módulo proporciona dos componentes independientes:

- :class:`SimplificationDataset`: adapta los pares alineados (NORMAL, LF) al
  formato de tokens que espera mT5 para el fine-tuning seq2seq con teacher
  forcing.
- :func:`train_val_split_stratified`: divide un conjunto de pares en
  entrenamiento y validación preservando la distribución de fuentes, de modo
  que ambos subconjuntos representen todas las fuentes con el mismo ratio.
"""
from __future__ import annotations

import random
from typing import Any

from torch.utils.data import Dataset

from src.training.config import TrainingConfig


class SimplificationDataset(Dataset):
    """
    Dataset de PyTorch para el fine-tuning NORMAL→LF con mT5.

    Cada ejemplo se compone de:

    - **Input del encoder**: ``config.prefix + normal_text``, tokenizado con
      truncación a ``config.max_input_len`` tokens.
    - **Etiquetas del decoder**: ``lf_text``, tokenizado con truncación a
      ``config.max_target_len`` tokens. El
      :class:`~transformers.DataCollatorForSeq2Seq` reemplaza los tokens de
      padding en las etiquetas por ``-100`` para excluirlos del cálculo de la
      pérdida de entropía cruzada.

    Args:
        pairs: Lista de dicts con al menos los campos ``"normal_text"`` y
            ``"lf_text"``.
        tokenizer: Tokenizador compatible con mT5
            (:class:`~transformers.AutoTokenizer`).
        config: Configuración del entrenamiento. Determina el prefijo de tarea
            y las longitudes máximas de tokenización. Si es ``None`` se usan
            los valores por defecto de :class:`TrainingConfig`.

    Example:
        >>> ds = SimplificationDataset(pairs, tokenizer, config)
        >>> item = ds[0]
        >>> set(item.keys()) >= {"input_ids", "attention_mask", "labels"}
        True
    """

    def __init__(
        self,
        pairs: list[dict],
        tokenizer: Any,
        config: TrainingConfig | None = None,
    ) -> None:
        self._pairs = pairs
        self._tokenizer = tokenizer
        self._config = config or TrainingConfig()

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> dict:
        pair = self._pairs[idx]
        model_inputs = self._tokenizer(
            self._config.prefix + pair["normal_text"],
            max_length=self._config.max_input_len,
            truncation=True,
        )
        labels = self._tokenizer(
            text_target=pair["lf_text"],
            max_length=self._config.max_target_len,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs


def train_val_split_stratified(
    pairs: list[dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """
    Divide un conjunto de pares en entrenamiento y validación con
    estratificación por fuente.

    El split se realiza de forma independiente para cada valor del campo
    ``"source"``, garantizando que ambos subconjuntos representen todas las
    fuentes con el mismo ratio ``val_ratio``. Esta estrategia evita que el
    conjunto de validación quede dominado por la fuente de mayor tamaño cuando
    las fuentes tienen tamaños desequilibrados.

    La función es determinista dado un valor fijo de ``seed``. Para reproducir
    el mismo conjunto de validación del notebook 06 (158 pares), usar
    ``val_ratio=0.2`` y ``seed=42``.

    Args:
        pairs: Lista de dicts que deben incluir el campo ``"source"``. Los
            pares sin este campo se agrupan bajo la clave ``"unknown"``.
        val_ratio: Fracción del conjunto a reservar para validación. Por
            defecto ``0.2`` (20%).
        seed: Semilla aleatoria para reproducibilidad.

    Returns:
        Tupla ``(train_pairs, val_pairs)`` con listas independientes. Los
        elementos de ``val_pairs`` no aparecen en ``train_pairs``.

    Example:
        >>> train, val = train_val_split_stratified(pairs, val_ratio=0.2, seed=42)
        >>> abs(len(val) / len(pairs) - 0.2) < 0.02  # ratio aproximado por fuente
        True
    """
    rng = random.Random(seed)
    by_source: dict[str, list[dict]] = {}
    for p in pairs:
        by_source.setdefault(p.get("source", "unknown"), []).append(p)

    train_all: list[dict] = []
    val_all: list[dict] = []
    for _, src_pairs in sorted(by_source.items()):
        shuffled = src_pairs.copy()
        rng.shuffle(shuffled)
        n_val = max(1, round(len(shuffled) * val_ratio))
        val_all.extend(shuffled[:n_val])
        train_all.extend(shuffled[n_val:])

    rng.shuffle(train_all)
    rng.shuffle(val_all)
    return train_all, val_all
