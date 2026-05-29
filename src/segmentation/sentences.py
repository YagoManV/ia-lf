"""
Segmentación genérica de párrafos en frases.

La regex de segmentación es la misma en todos los libros: corta en los puntos
donde hay un signo de puntuación terminal seguido de una mayúscula, signo de
apertura o guión de diálogo. El campo ``sentence_id`` permite rastrear cada
frase hasta su párrafo de origen y, a través de él, hasta la página del PDF.
"""
from __future__ import annotations

import re

_SENTENCE_SPLIT_RE = re.compile(
    r'(?<=[.!?])\s+(?=(?:[A-ZÁÉÍÓÚÑ¿¡""“”]|—))'
)
"""
Regex de segmentación en frases.

Corta cuando se dan simultáneamente:

1. **Lookbehind**: signo de puntuación terminal (``.``, ``!``, ``?``).
2. Uno o más espacios.
3. **Lookahead**: mayúscula, signo de apertura (``¡``, ``¿``), comilla
   tipográfica o guión de diálogo.

El uso de lookahead y lookbehind garantiza que los delimitadores no se consumen
y permanecen en sus respectivas frases.

**Limitación conocida**: no distingue abreviaturas (``"Sr."``, ``"Dra."``) de
finales de frase reales. Para corpus pequeños como los de este proyecto es
aceptable; en corpus grandes convendría usar ``spaCy``.
"""


def split_sentences(paragraph_text: str) -> list[str]:
    """
    Divide el texto de un párrafo en frases individuales.

    Args:
        paragraph_text: Texto completo de un párrafo (en una sola línea).

    Returns:
        Lista de strings, una por frase detectada. Las frases vacías se
        descartan.
    """
    parts = _SENTENCE_SPLIT_RE.split(paragraph_text)
    return [part.strip() for part in parts if part.strip()]


def build_sentence_rows(paragraph_rows: list[dict]) -> list[dict]:
    """
    Segmenta una lista de párrafos en frases y devuelve registros JSONL.

    Cada registro de frase hereda los campos ``doc`` y ``paragraph_id`` del
    párrafo de origen y añade ``sentence_id`` (índice de la frase dentro del
    párrafo, base 0).

    Args:
        paragraph_rows: Lista de dicts con al menos los campos ``doc``,
            ``paragraph_id`` y ``text`` (output de
            :func:`~src.segmentation.paragraphs.build_paragraph_rows`).

    Returns:
        Lista de dicts con campos ``doc``, ``paragraph_id``, ``sentence_id``
        y ``text``.
    """
    sentence_rows: list[dict] = []
    for row in paragraph_rows:
        for sentence_id, sentence in enumerate(split_sentences(row["text"])):
            sentence_rows.append(
                {
                    "doc": row["doc"],
                    "paragraph_id": row["paragraph_id"],
                    "sentence_id": sentence_id,
                    "text": sentence,
                }
            )
    return sentence_rows
