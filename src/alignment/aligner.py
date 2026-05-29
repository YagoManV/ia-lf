"""
Algoritmos de alineado monotónico para pares de textos paralelos.

Implementa dos variantes del algoritmo de Needleman-Wunsch adaptadas a las
necesidades del proyecto. Ambas variantes soportan los mismos tres tipos de
correspondencia:

- ``1:1``: correspondencia directa entre una unidad NORMAL y una LF.
- ``1:2``: una unidad NORMAL → dos unidades LF consecutivas (la edición LF
  divide en dos lo que la edición normal expresa en una).
- ``2:1``: dos unidades NORMAL → una unidad LF (la edición LF condensa).

Funciones disponibles:

- :func:`align_paragraphs`: alineado 1:1/1:2/2:1 de listas de párrafos con
  DP global. Cubre casos como un párrafo largo en la edición normal que se
  divide en dos párrafos cortos en LF.

- :func:`align_sentences_in_pair`: alineado 1:1/1:2/2:1 de frases dentro de
  un par de párrafos ya alineado.

Ambas funciones operan sobre embeddings numpy normalizados y devuelven listas
de dicts con los campos ``lf_text``, ``normal_text``, ``alignment_type`` y
``similarity``.
"""
from __future__ import annotations

import numpy as np


# ── Alineado de párrafos ──────────────────────────────────────────────────────

def align_paragraphs(
    lf_texts: list[str],
    normal_texts: list[str],
    lf_embs: np.ndarray,
    normal_embs: np.ndarray,
    gap_penalty: float = 0.0,
) -> list[dict]:
    """
    Alinea dos listas de párrafos mediante Needleman-Wunsch extendido.

    Construye matrices de similitud coseno y ejecuta un DP que encuentra la
    correspondencia óptima respetando el orden narrativo. Se permiten tres
    tipos de alineado:

    - **1:1**: un párrafo NORMAL ↔ un párrafo LF (correspondencia directa).
    - **1:2**: un párrafo NORMAL → dos párrafos LF consecutivos. Habitual en
      ediciones LF que dividen en dos lo que la edición normal expresa en un
      solo párrafo largo.
    - **2:1**: dos párrafos NORMAL consecutivos → un párrafo LF. Ocurre cuando
      la edición LF condensa en una unidad lo que la normal separa en dos.

    Con ``gap_penalty=0`` los párrafos sin correspondencia en la otra edición
    se saltan sin penalización, lo que permite absorber grandes diferencias de
    cobertura entre ambas ediciones.

    La similitud de ``1:2`` y ``2:1`` se calcula entre un embedding individual
    y el embedding medio normalizado de los dos embeddings a combinar.

    Args:
        lf_texts: Textos de los párrafos LF.
        normal_texts: Textos de los párrafos NORMAL.
        lf_embs: Embeddings de ``lf_texts``, shape ``(n_lf, dim)``.
        normal_embs: Embeddings de ``normal_texts``, shape ``(n_normal, dim)``.
        gap_penalty: Puntuación asignada a saltar un párrafo sin alinearlo.
            Con ``0.0`` los saltos son gratuitos; valores negativos los penalizan.

    Returns:
        Lista de dicts con campos ``lf_paragraph_id``, ``normal_paragraph_id``,
        ``lf_text``, ``normal_text``, ``alignment_type`` (``"1:1"``, ``"1:2"``
        o ``"2:1"``) y ``similarity`` (similitud coseno del par). En alineados
        ``1:2`` el ``lf_text`` concatena los dos párrafos LF; en ``2:1`` el
        ``normal_text`` concatena los dos párrafos NORMAL. Los pares están en
        orden narrativo.
    """
    n_lf = len(lf_texts)
    n_normal = len(normal_texts)

    # Normalizar para similitud coseno
    lf_norm = lf_embs / np.linalg.norm(lf_embs, axis=1, keepdims=True)
    normal_norm = normal_embs / np.linalg.norm(normal_embs, axis=1, keepdims=True)

    # Matriz 1:1
    sim11 = (lf_norm @ normal_norm.T).astype(np.float64)

    # Matriz 1:2 — media de pares consecutivos de LF vs cada NORMAL
    sim12: np.ndarray | None = None
    if n_lf >= 2:
        lf_pairs = lf_norm[:-1] + lf_norm[1:]
        lf_pairs /= np.linalg.norm(lf_pairs, axis=1, keepdims=True)
        sim12 = (lf_pairs @ normal_norm.T).astype(np.float64)

    # Matriz 2:1 — cada LF vs media de pares consecutivos de NORMAL
    sim21: np.ndarray | None = None
    if n_normal >= 2:
        normal_pairs = normal_norm[:-1] + normal_norm[1:]
        normal_pairs /= np.linalg.norm(normal_pairs, axis=1, keepdims=True)
        sim21 = (lf_norm @ normal_pairs.T).astype(np.float64)

    NEG_INF = -1e9
    dp = np.full((n_lf + 1, n_normal + 1), NEG_INF)
    # back: 0=1:1  1=1:2  2=2:1  3=skip_lf  4=skip_normal
    back = np.full((n_lf + 1, n_normal + 1), -1, dtype=np.int8)

    dp[0, 0] = 0.0
    for i in range(1, n_lf + 1):
        dp[i, 0] = dp[i - 1, 0] + gap_penalty
        back[i, 0] = 3
    for j in range(1, n_normal + 1):
        dp[0, j] = dp[0, j - 1] + gap_penalty
        back[0, j] = 4

    for i in range(1, n_lf + 1):
        for j in range(1, n_normal + 1):
            best, best_b = NEG_INF, -1

            # 1:1
            s = dp[i - 1, j - 1] + sim11[i - 1, j - 1]
            if s > best:
                best, best_b = s, 0

            # 1:2 — dos LF consecutivos ← un NORMAL
            if sim12 is not None and i >= 2:
                s = dp[i - 2, j - 1] + sim12[i - 2, j - 1]
                if s > best:
                    best, best_b = s, 1

            # 2:1 — un LF ← dos NORMAL consecutivos
            if sim21 is not None and j >= 2:
                s = dp[i - 1, j - 2] + sim21[i - 1, j - 2]
                if s > best:
                    best, best_b = s, 2

            # skip LF
            s = dp[i - 1, j] + gap_penalty
            if s > best:
                best, best_b = s, 3

            # skip NORMAL
            s = dp[i, j - 1] + gap_penalty
            if s > best:
                best, best_b = s, 4

            dp[i, j] = best
            back[i, j] = best_b

    # Backtracking
    pairs: list[dict] = []
    i, j = n_lf, n_normal
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
            continue
        if j == 0:
            i -= 1
            continue
        b = int(back[i, j])
        if b == 0:  # 1:1
            pairs.append(
                {
                    "lf_paragraph_id": i - 1,
                    "normal_paragraph_id": j - 1,
                    "lf_text": lf_texts[i - 1],
                    "normal_text": normal_texts[j - 1],
                    "alignment_type": "1:1",
                    "similarity": round(float(sim11[i - 1, j - 1]), 4),
                }
            )
            i -= 1
            j -= 1
        elif b == 1:  # 1:2 — dos LF ← un NORMAL
            pairs.append(
                {
                    "lf_paragraph_id": i - 2,
                    "normal_paragraph_id": j - 1,
                    "lf_text": lf_texts[i - 2] + " " + lf_texts[i - 1],
                    "normal_text": normal_texts[j - 1],
                    "alignment_type": "1:2",
                    "similarity": round(float(sim12[i - 2, j - 1]), 4),
                }
            )
            i -= 2
            j -= 1
        elif b == 2:  # 2:1 — un LF ← dos NORMAL
            pairs.append(
                {
                    "lf_paragraph_id": i - 1,
                    "normal_paragraph_id": j - 2,
                    "lf_text": lf_texts[i - 1],
                    "normal_text": normal_texts[j - 2] + " " + normal_texts[j - 1],
                    "alignment_type": "2:1",
                    "similarity": round(float(sim21[i - 1, j - 2]), 4),
                }
            )
            i -= 1
            j -= 2
        elif b == 3:  # skip LF
            i -= 1
        else:  # skip NORMAL (b == 4)
            j -= 1

    pairs.reverse()
    return pairs


# ── Alineado de frases ────────────────────────────────────────────────────────

def align_sentences_in_pair(
    lf_sents: list[str],
    normal_sents: list[str],
    embed_lookup: dict[str, np.ndarray],
    gap_penalty: float = 0.0,
) -> list[dict]:
    """
    Alinea las frases dentro de un par de párrafos ya alineado.

    Extiende el DP de Needleman-Wunsch con tres tipos de correspondencia:

    - **1:1**: una frase NORMAL ↔ una frase LF (match directo).
    - **1:2**: una frase NORMAL → dos frases LF consecutivas (la edición normal
      condensa dos ideas en una frase que LF expande en dos).
    - **2:1**: dos frases NORMAL consecutivas → una frase LF (la edición normal
      usa dos frases donde LF usa una más concisa).

    La similitud de los tipos ``1:2`` y ``2:1`` se calcula entre un embedding
    individual y el embedding medio (normalizado) de los dos embeddings a
    combinar.

    Args:
        lf_sents: Lista de frases del lado LF.
        normal_sents: Lista de frases del lado NORMAL.
        embed_lookup: Diccionario ``{texto: embedding}`` para todas las frases.
            Se obtiene de :meth:`~src.alignment.embedder.Embedder.encode_lookup`.
        gap_penalty: Puntuación por saltar una frase sin alinearla.

    Returns:
        Lista de dicts con campos ``lf_text``, ``normal_text``,
        ``alignment_type`` (``"1:1"``, ``"1:2"`` o ``"2:1"``) y ``similarity``.
        Los pares están en orden narrativo.
    """
    n_lf = len(lf_sents)
    n_normal = len(normal_sents)

    if n_lf == 0 or n_normal == 0:
        return []

    lf_emb = np.stack([embed_lookup[s] for s in lf_sents])
    normal_emb = np.stack([embed_lookup[s] for s in normal_sents])

    lf_norm = lf_emb / np.linalg.norm(lf_emb, axis=1, keepdims=True)
    normal_norm = normal_emb / np.linalg.norm(normal_emb, axis=1, keepdims=True)

    # Matriz 1:1
    sim11 = (lf_norm @ normal_norm.T).astype(np.float32)

    # Matriz 1:2 — media de pares consecutivos de LF vs. cada NORMAL
    sim12: np.ndarray | None = None
    if n_lf >= 2:
        lf_pairs = lf_norm[:-1] + lf_norm[1:]
        lf_pairs /= np.linalg.norm(lf_pairs, axis=1, keepdims=True)
        sim12 = (lf_pairs @ normal_norm.T).astype(np.float32)

    # Matriz 2:1 — cada LF vs. media de pares consecutivos de NORMAL
    sim21: np.ndarray | None = None
    if n_normal >= 2:
        normal_pairs = normal_norm[:-1] + normal_norm[1:]
        normal_pairs /= np.linalg.norm(normal_pairs, axis=1, keepdims=True)
        sim21 = (lf_norm @ normal_pairs.T).astype(np.float32)

    NEG_INF = -1e9
    dp = np.full((n_lf + 1, n_normal + 1), NEG_INF, dtype=np.float64)
    # back: 0=1:1  1=1:2  2=2:1  3=skip_lf  4=skip_normal
    back = np.full((n_lf + 1, n_normal + 1), -1, dtype=np.int8)

    dp[0, 0] = 0.0
    for i in range(1, n_lf + 1):
        dp[i, 0] = dp[i - 1, 0] + gap_penalty
        back[i, 0] = 3
    for j in range(1, n_normal + 1):
        dp[0, j] = dp[0, j - 1] + gap_penalty
        back[0, j] = 4

    for i in range(1, n_lf + 1):
        for j in range(1, n_normal + 1):
            best, best_b = NEG_INF, -1

            # 1:1
            s = dp[i - 1, j - 1] + sim11[i - 1, j - 1]
            if s > best:
                best, best_b = s, 0

            # 1:2 — dos LF consecutivas ← una NORMAL
            if sim12 is not None and i >= 2:
                s = dp[i - 2, j - 1] + sim12[i - 2, j - 1]
                if s > best:
                    best, best_b = s, 1

            # 2:1 — una LF ← dos NORMAL consecutivas
            if sim21 is not None and j >= 2:
                s = dp[i - 1, j - 2] + sim21[i - 1, j - 2]
                if s > best:
                    best, best_b = s, 2

            # skip LF
            s = dp[i - 1, j] + gap_penalty
            if s > best:
                best, best_b = s, 3

            # skip NORMAL
            s = dp[i, j - 1] + gap_penalty
            if s > best:
                best, best_b = s, 4

            dp[i, j] = best
            back[i, j] = best_b

    # Backtracking
    result: list[dict] = []
    i, j = n_lf, n_normal
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
            continue
        if j == 0:
            i -= 1
            continue
        b = int(back[i, j])
        if b == 0:
            result.append(
                {
                    "lf_text": lf_sents[i - 1],
                    "normal_text": normal_sents[j - 1],
                    "alignment_type": "1:1",
                    "similarity": round(float(sim11[i - 1, j - 1]), 4),
                }
            )
            i -= 1
            j -= 1
        elif b == 1:
            result.append(
                {
                    "lf_text": lf_sents[i - 2] + " " + lf_sents[i - 1],
                    "normal_text": normal_sents[j - 1],
                    "alignment_type": "1:2",
                    "similarity": round(float(sim12[i - 2, j - 1]), 4),
                }
            )
            i -= 2
            j -= 1
        elif b == 2:
            result.append(
                {
                    "lf_text": lf_sents[i - 1],
                    "normal_text": normal_sents[j - 2] + " " + normal_sents[j - 1],
                    "alignment_type": "2:1",
                    "similarity": round(float(sim21[i - 1, j - 2]), 4),
                }
            )
            i -= 1
            j -= 2
        elif b == 3:
            i -= 1
        else:
            j -= 1

    result.reverse()
    return result
