"""
Métricas de evaluación para el sistema de simplificación de texto.

Implementa la métrica SARI (Xu et al., 2016) en dos variantes —a nivel de
oración y de corpus— y proporciona una función de fábrica para su integración
directa con :class:`~transformers.Seq2SeqTrainer`.

Referencias
-----------
Xu, W., Napoles, C., Pavlick, E., Chen, Q. y Callison-Burch, C. (2016).
Optimizing Statistical Machine Translation for Text Simplification.
*Transactions of the Association for Computational Linguistics*, 4, 401–415.
https://doi.org/10.1162/tacl_a_00107
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable

import numpy as np
from sacrebleu.metrics import BLEU


# ── Utilidades internas ────────────────────────────────────────────────────────


def _get_ngrams(tokens: list[str], n: int) -> Counter:
    """Calcula los n-gramas de orden ``n`` de una lista de tokens."""
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _f1(prec: float, rec: float) -> float:
    """Media armónica entre precisión y recall; devuelve 0 si el denominador es 0."""
    return 2.0 * prec * rec / (prec + rec) if prec + rec > 0.0 else 0.0


# ── API pública ────────────────────────────────────────────────────────────────


def sari_sentence(
    source: str,
    hypothesis: str,
    references: list[str],
    max_n: int = 4,
) -> float:
    """
    Calcula la puntuación SARI a nivel de oración (Xu et al., 2016).

    SARI evalúa simultáneamente tres tipos de operaciones de edición sobre
    n-gramas de orden 1 a ``max_n``:

    - **ADD**: n-gramas que la hipótesis añade respecto a la fuente y que
      aparecen en la referencia (expansiones léxicas correctas).
    - **KEEP**: n-gramas de la fuente que tanto la referencia como la hipótesis
      conservan (retención correcta de información relevante).
    - **DELETE**: n-gramas de la fuente que la referencia elimina y la hipótesis
      también elimina (simplificaciones correctas por supresión).

    La puntuación final es la media aritmética de las tres componentes:

    .. math::

        \\text{SARI} = \\frac{1}{3}
            \\left(F_1^{\\text{add}} + F_1^{\\text{keep}} + P^{\\text{delete}}\\right)

    promediada sobre los órdenes 1 a ``max_n``.

    A diferencia de BLEU, SARI penaliza explícitamente tanto la ausencia de
    simplificación (DELETE bajo) como la generación de contenido ajeno a la
    referencia (ADD bajo), lo que la hace más adecuada para evaluar sistemas de
    simplificación de texto.

    Args:
        source: Texto original en lenguaje natural (sin simplificar).
        hypothesis: Texto generado por el sistema de simplificación.
        references: Lista de textos de referencia en Lectura Fácil. Si se
            proporcionan varios, la referencia unificada toma el máximo de
            cada n-grama entre todas ellas.
        max_n: Orden máximo de n-gramas sobre el que se promedia la puntuación.
            El valor por defecto (4) sigue la configuración original de Xu
            et al. (2016).

    Returns:
        Puntuación SARI en el rango [0, 100]. Un valor de 0 indica que la
        hipótesis no comparte ningún patrón de edición con la referencia; 100
        indicaría una correspondencia perfecta con la referencia.
    """
    src_tok = source.lower().split()
    hyp_tok = hypothesis.lower().split()
    ref_toks = [r.lower().split() for r in references]

    if not src_tok or not hyp_tok:
        return 0.0

    sari_per_n: list[float] = []
    for n in range(1, max_n + 1):
        src_ng = _get_ngrams(src_tok, n)
        hyp_ng = _get_ngrams(hyp_tok, n)

        # Referencia unificada: máximo de cada n-grama entre todas las referencias
        ref_ng: Counter = Counter()
        for r_tok in ref_toks:
            for k, v in _get_ngrams(r_tok, n).items():
                ref_ng[k] = max(ref_ng[k], v)

        # ADD: n-gramas nuevos en hipótesis que están en la referencia
        add_hyp = Counter({k: v for k, v in hyp_ng.items() if k not in src_ng})
        add_ref = Counter({k: v for k, v in ref_ng.items() if k not in src_ng})
        add_both = add_hyp & add_ref
        add_prec = sum(add_both.values()) / max(sum(add_hyp.values()), 1)
        add_rec = sum(add_both.values()) / max(sum(add_ref.values()), 1)

        # KEEP: n-gramas del original que tanto hipótesis como referencia conservan
        keep_hyp = hyp_ng & src_ng
        keep_ref = ref_ng & src_ng
        keep_both = keep_hyp & keep_ref
        keep_prec = sum(keep_both.values()) / max(sum(keep_hyp.values()), 1)
        keep_rec = sum(keep_both.values()) / max(sum(keep_ref.values()), 1)

        # DELETE: n-gramas del original que hipótesis elimina y referencia también elimina
        del_hyp = Counter({k: v for k, v in src_ng.items() if k not in hyp_ng})
        del_ref = Counter({k: v for k, v in src_ng.items() if k not in ref_ng})
        del_both = del_hyp & del_ref
        del_prec = sum(del_both.values()) / max(sum(del_hyp.values()), 1)

        sari_per_n.append((_f1(add_prec, add_rec) + _f1(keep_prec, keep_rec) + del_prec) / 3.0)

    return 100.0 * sum(sari_per_n) / len(sari_per_n)


def corpus_sari(
    sources: list[str],
    hypotheses: list[str],
    references: list[str],
) -> float:
    """
    Calcula la puntuación SARI a nivel de corpus.

    La puntuación de corpus se define como la media aritmética de las
    puntuaciones individuales de cada par (source, hypothesis, reference). Esta
    formulación sigue la implementación de referencia de Xu et al. (2016).

    Args:
        sources: Lista de textos originales (NORMAL), uno por ejemplo.
        hypotheses: Lista de textos generados por el sistema, alineada con
            ``sources``.
        references: Lista de textos de referencia en Lectura Fácil, alineada
            con ``sources``.

    Returns:
        Puntuación SARI media sobre el corpus, en el rango [0, 100]. Devuelve
        0.0 si la lista está vacía.
    """
    if not sources:
        return 0.0
    scores = [
        sari_sentence(s, h, [r])
        for s, h, r in zip(sources, hypotheses, references)
    ]
    return sum(scores) / len(scores)


def make_compute_metrics(tokenizer: Any) -> Callable[[Any], dict[str, float]]:
    """
    Construye la función ``compute_metrics`` compatible con
    :class:`~transformers.Seq2SeqTrainer`.

    El Trainer invoca esta función al final de cada época de evaluación cuando
    ``predict_with_generate=True``. Calcula BLEU-4 (sacrebleu, tokenización
    ``"13a"``) sobre las secuencias generadas, que se usa como señal de
    selección del mejor checkpoint (``metric_for_best_model="eval_bleu"``).

    Se utiliza BLEU —y no SARI— como señal de selección del Trainer porque la
    implementación de SARI requiere acceso a los textos fuente originales, que
    el Trainer no proporciona en la interfaz ``compute_metrics``. BLEU es una
    aproximación suficiente para la selección de checkpoints; la evaluación
    definitiva con SARI se realiza en el notebook 07.

    Los valores negativos en las predicciones (padding introducido por el
    Trainer al homogeneizar las secuencias de salida) se reemplazan por el
    ``pad_token_id`` antes de decodificar para evitar ``OverflowError`` al
    convertir identificadores fuera del rango del vocabulario.

    Args:
        tokenizer: Tokenizador HuggingFace con atributo ``pad_token_id`` y
            método ``batch_decode``.

    Returns:
        Función ``compute_metrics(eval_preds) -> {"bleu": float}`` lista para
        pasarse al ``Seq2SeqTrainer``.
    """
    bleu_fn = BLEU(tokenize="13a", effective_order=True)

    def compute_metrics(eval_preds: Any) -> dict[str, float]:
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        # Los IDs negativos son artefactos del padding interno del Trainer
        preds = np.where(preds < 0, tokenizer.pad_token_id, preds)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds = [
            p.strip() for p in tokenizer.batch_decode(preds, skip_special_tokens=True)
        ]
        decoded_labels = [
            lb.strip() for lb in tokenizer.batch_decode(labels, skip_special_tokens=True)
        ]
        result = bleu_fn.corpus_score(decoded_preds, [decoded_labels])
        return {"bleu": round(result.score, 4)}

    return compute_metrics
