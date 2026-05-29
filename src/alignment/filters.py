"""
Filtros de calidad para pares de párrafos y frases alineados.

Se aplican dos filtros en cascada sobre el output del alineado:

1. **Umbral de similitud coseno**: descarta pares con similitud inferior al
   umbral configurado. Elimina los alineados débiles donde el DP no encontró
   una correspondencia semántica real.

2. **Filtro de pares triviales** (solo para frases): descarta pares donde
   *ambos* lados tienen menos de ``min_words`` palabras. Estos pares son casi
   siempre copias directas (``"— Sí."`` ↔ ``"— Sí."``) que no aportan
   información sobre la transformación NORMAL ↔ LF. Se conservan los pares
   donde *solo uno* de los lados es corto, porque muestran condensación o
   expansión real.
"""
from __future__ import annotations


def filter_pairs(
    pairs: list[dict],
    threshold: float = 0.6,
) -> list[dict]:
    """
    Filtra pares de párrafos por similitud coseno mínima.

    Args:
        pairs: Lista de dicts con campo ``"similarity"`` (output de
            :func:`~src.alignment.aligner.align_paragraphs`).
        threshold: Similitud mínima para retener un par. El valor por defecto
            es (``0.6``).

    Returns:
        Lista filtrada en el mismo orden que la entrada.
    """
    return [p for p in pairs if p["similarity"] >= threshold]


def filter_sentence_pairs(
    pairs: list[dict],
    threshold: float = 0.6,
    min_words: int = 5,
) -> list[dict]:
    """
    Filtra pares de frases por similitud y longitud mínima.

    Aplica dos filtros en cascada:

    1. **Similitud**: descarta pares con ``similarity < threshold``.
    2. **Pares triviales**: descarta pares donde *ambos* lados tienen menos de
       ``min_words`` palabras.

    Args:
        pairs: Lista de dicts con campos ``"similarity"``, ``"lf_text"`` y
            ``"normal_text"`` (output de
            :func:`~src.alignment.aligner.align_sentences_in_pair`).
        threshold: Similitud mínima para retener un par.
        min_words: Número mínimo de palabras que debe tener *al menos uno* de
            los dos lados para que el par no se considere trivial.

    Returns:
        Lista filtrada en el mismo orden que la entrada.
    """
    def _passes(pair: dict) -> bool:
        if pair["similarity"] < threshold:
            return False
        lf_words = len(pair["lf_text"].split())
        normal_words = len(pair["normal_text"].split())
        # Descarta solo si AMBOS lados son cortos (par trivial/copia directa)
        if lf_words < min_words and normal_words < min_words:
            return False
        return True

    return [p for p in pairs if _passes(p)]
