"""
Segmentación genérica de texto en párrafos.

Este módulo es independiente de la fuente: recibe texto plano (ya extraído y
limpiado) y produce registros JSONL con metadatos de trazabilidad. La única
dependencia de la fuente es el campo ``doc`` (el ``doc_id`` del extractor) y
la función opcional ``text_transform``, que permite aplicar transformaciones
específicas de la fuente a nivel de párrafo (p. ej., eliminación de etiquetas
de personaje en diálogos LF).
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Optional

_NORMALIZE_DIALOGUE_RE = re.compile(r"—\s*")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_PUNCT_SPACE_RE = re.compile(r"[ \t]+([,.;:!?])")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")


def normalize_text(text: str) -> str:
    """
    Normaliza convenciones tipográficas antes de la segmentación.

    Aplica cuatro transformaciones que no alteran la estructura de párrafos
    del texto (los saltos de línea se conservan):

    1. **NBSP → espacio**: garantiza que los regex de segmentación no fallen
       por espacios no estándar.
    2. **Guiones de diálogo** (``—``): normalizados para que siempre vayan
       seguidos de exactamente un espacio.
    3. **Espacios y tabuladores múltiples**: colapsados a un único espacio.
       Los saltos de línea se conservan intencionalmente.
    4. **Espacios antes de puntuación**: eliminados (``"hola ."`` → ``"hola."``).

    Args:
        text: Texto de un párrafo o del libro completo.

    Returns:
        Texto normalizado sin alterar su estructura de párrafos.
    """
    text = text.replace(" ", " ")
    text = _NORMALIZE_DIALOGUE_RE.sub("— ", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _PUNCT_SPACE_RE.sub(r"\1", text)
    return text.strip()


def split_paragraphs(text: str) -> list[str]:
    """
    Divide el texto en párrafos separados por líneas en blanco.

    Args:
        text: Texto completo del libro (o de varias páginas concatenadas).

    Returns:
        Lista de strings con el texto de cada párrafo (sin blancos iniciales
        ni finales). Los párrafos vacíos se descartan.
    """
    paragraphs = _PARAGRAPH_SPLIT_RE.split(text.strip())
    return [p.strip() for p in paragraphs if p.strip()]


def collapse_paragraph_lines(paragraph: str) -> str:
    """
    Colapsa los saltos de línea internos de un párrafo en espacios.

    Necesario para el texto LF, donde los saltos de línea intrapárrafo son
    intencionales en el diseño del PDF pero no son relevantes como dato de
    entrenamiento del modelo.

    Args:
        paragraph: Texto de un párrafo que puede contener saltos de línea
            internos.

    Returns:
        Texto del párrafo en una sola línea.
    """
    lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
    return " ".join(lines)


def build_paragraph_rows(
    raw_text: str,
    doc_name: str,
    text_transform: Optional[Callable[[str], str]] = None,
) -> list[dict]:
    """
    Segmenta un texto completo en párrafos y devuelve registros JSONL.

    Proceso por párrafo:

    1. :func:`collapse_paragraph_lines` — une las líneas internas.
    2. :func:`normalize_text` — normaliza guiones, espacios y puntuación.
    3. ``text_transform`` — transformación opcional específica de la fuente
       (p. ej., :func:`~src.extraction.el_principito.lf.remove_dialogue_prefix`).
    4. Se descarta el párrafo si queda vacío tras las transformaciones.

    Args:
        raw_text: Texto completo del libro (páginas concatenadas con
            ``"\\n\\n"`` entre ellas).
        doc_name: Identificador de la fuente (campo ``doc`` en la salida,
            típicamente el ``doc_id`` del extractor).
        text_transform: Función opcional ``str → str`` aplicada a cada párrafo
            tras la normalización. Si es ``None``, no se aplica ninguna
            transformación adicional.

    Returns:
        Lista de dicts con campos ``doc``, ``paragraph_id`` y ``text``.
        El ``paragraph_id`` es el índice de orden del párrafo en el texto
        original (los párrafos vacíos no consumen ID).
    """
    raw_paragraphs = split_paragraphs(raw_text)
    rows: list[dict] = []

    for i, raw_paragraph in enumerate(raw_paragraphs):
        text = collapse_paragraph_lines(raw_paragraph)
        text = normalize_text(text)
        if text_transform is not None:
            text = text_transform(text)
        if text:
            rows.append({"doc": doc_name, "paragraph_id": i, "text": text})

    return rows


def merge_short_paragraphs(
    paragraphs: list[dict],
    min_words: int = 20,
) -> list[dict]:
    """
    Fusiona párrafos consecutivos hasta alcanzar un mínimo de palabras.

    En ediciones de Lectura Fácil con tipografía muy fragmentada (una idea
    por párrafo), el número de párrafos LF puede ser 3-4 veces mayor que el
    de la edición normal. Esta desproporción perjudica el alineado de
    Needleman-Wunsch, que tiene que saltar demasiados párrafos LF sin
    correspondencia en la edición normal.

    Esta función agrupa párrafos consecutivos hasta que la suma de palabras
    supera ``min_words``, produciendo unidades semánticamente más comparables
    con los párrafos de la edición normal.

    Args:
        paragraphs: Lista de dicts con campos ``doc``, ``paragraph_id`` y
            ``text`` (output de :func:`build_paragraph_rows`).
        min_words: Número mínimo de palabras por párrafo fusionado. Los
            párrafos individuales que ya superan este umbral no se fusionan.

    Returns:
        Lista de dicts con la misma estructura que la entrada. El campo
        ``paragraph_id`` de cada grupo es el del primer párrafo del grupo.
    """
    if min_words <= 0 or not paragraphs:
        return paragraphs

    result: list[dict] = []
    buffer: list[dict] = []
    buffer_words = 0

    for para in paragraphs:
        buffer.append(para)
        buffer_words += len(para["text"].split())

        if buffer_words >= min_words:
            result.append(
                {
                    "doc": buffer[0]["doc"],
                    "paragraph_id": buffer[0]["paragraph_id"],
                    "text": " ".join(p["text"] for p in buffer),
                }
            )
            buffer = []
            buffer_words = 0

    # Párrafos sobrantes: se añaden al último resultado para no perderlos.
    if buffer:
        if result:
            result[-1]["text"] += " " + " ".join(p["text"] for p in buffer)
        else:
            result.append(
                {
                    "doc": buffer[0]["doc"],
                    "paragraph_id": buffer[0]["paragraph_id"],
                    "text": " ".join(p["text"] for p in buffer),
                }
            )

    return result
