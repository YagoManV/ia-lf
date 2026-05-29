"""
Extractor de texto para la edición normal de *El Principito*.

Esta edición presenta dos artefactos propios del sistema de maquetación que
no aparecen en la edición LF:

- **Hyphenation**: palabras partidas al final de línea con guion
  (``"cons-\\ntructora"`` → ``"constructora"``).
- **Line wrapping**: saltos de línea artificiales dentro de un párrafo que
  hay que eliminar para obtener párrafos en una sola línea.

Además incluye cabeceras y pies de página repetidos con el título del libro y
el nombre del autor, y numeración romana de capítulos.
"""
from __future__ import annotations

import re
from pathlib import Path

import fitz

from src.extraction.base import PageRecord, SourceExtractor
from src.extraction.cleaning import (
    clean_text_basic,
    collapse_whitespace,
    fix_hyphenation,
    normalize_unicode,
    remove_page_numbers,
    unwrap_lines,
)
from src.extraction.pdf_utils import get_page_text


# Regex para números romanos en línea sola (mayúsculas, de I a MMMM)
_ROMAN_LINE = r"(?:M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))"


def _clean_text_normal(text: str) -> str:
    """
    Limpieza completa específica para la edición normal de *El Principito*.

    Aplica las transformaciones genéricas de ``cleaning.py`` más las específicas
    de esta edición:

    1. Normalización unicode.
    2. Corrección de hyphenation (antes del unwrap).
    3. Eliminación de cabeceras/pies con el título del libro y el autor.
    4. Eliminación de numeración de página (arábiga y romana).
    5. Unwrap: elimina saltos de línea artificiales intrapárrafo.
    6. Colapso de espacios y saltos excesivos.

    Args:
        text: Texto crudo de una página extraído por PyMuPDF.

    Returns:
        Texto limpio listo para la segmentación en párrafos.
    """
    text = normalize_unicode(text)

    # Hyphenation ANTES del unwrap para unir sílabas correctamente
    text = fix_hyphenation(text)

    # Cabeceras/pies específicos de esta edición (líneas exactas)
    text = re.sub(r"(?m)^\s*El Principito\s*$\r?\n?", "\n", text)
    text = re.sub(r"(?m)^\s*Antoine de Saint-Exupéry\s*$\r?\n?", "\n", text)

    # Numeración arábiga y romana en línea sola
    text = re.sub(rf"(?m)^\s*(?:\d+|{_ROMAN_LINE})\s*$\r?\n?", "\n", text)

    # Unwrap: saltos simples → espacio (conserva párrafos reales con doble salto)
    text = unwrap_lines(text)

    text = collapse_whitespace(text)
    return text.strip()


#: Páginas no narrativas de la edición normal (portada, créditos, etc.)
_NORMAL_DELETE_PAGES: frozenset[int] = frozenset({4, 5, 7, 8, 9, 118, 120})


class ElPrincipitoNormalExtractor(SourceExtractor):
    """
    Extractor para la edición normal (estándar) de *El Principito*.

    Pipeline por página:

    1. Extracción con :func:`~src.extraction.pdf_utils.get_page_text`.
    2. Limpieza con :func:`_clean_text_normal` (incluye corrección de
       hyphenation, unwrap y eliminación de cabeceras).
    """

    @property
    def doc_id(self) -> str:
        return "el_principito_normal"

    def extract(self, pdf_path: Path) -> list[PageRecord]:
        """
        Extrae las páginas narrativas de la edición normal de *El Principito*.

        Args:
            pdf_path: Ruta al PDF ``el_principito_NORMAL.pdf``.

        Returns:
            Lista de ``PageRecord`` con el texto limpio de cada página narrativa.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(pdf_path)

        doc = fitz.open(pdf_path)
        pages: list[PageRecord] = []

        for i in range(len(doc)):
            page_num = i + 1
            if page_num in _NORMAL_DELETE_PAGES:
                continue

            page = doc.load_page(i)
            txt = get_page_text(page)
            txt = _clean_text_normal(txt)

            if txt:
                pages.append({"page": page_num, "text": txt})

        doc.close()
        return pages
