"""
Extractor de texto para la edición en Lectura Fácil de *El Principito*.

Esta edición tiene tres elementos estructurales propios que no existen en la
edición normal y que deben eliminarse antes del alineado:

1. **Portadas de sección**: páginas que anuncian una nueva parte del libro.
   No contienen texto narrativo y se saltan completamente.
2. **Bloques aclarativos laterales**: cajas de vocabulario en el margen derecho.
   Se detectan por su posición geométrica (``x0 ≥ 55 % del ancho``).
3. **Etiquetas de personaje en diálogos**: la edición usa ``"principito — texto"``
   en lugar del estándar ``"— texto"``. Se eliminan mediante
   :func:`remove_dialogue_prefix` que se expone como ``paragraph_transform``.
"""
from __future__ import annotations

import re
from pathlib import Path

import fitz

from src.extraction.base import PageRecord, SourceExtractor
from src.extraction.cleaning import clean_text_basic
from src.extraction.pdf_utils import (
    extract_sidebar_blocks,
    get_page_text,
    remove_sidebar_blocks,
)


# ── Eliminación de etiquetas de personaje ────────────────────────────────────

_DIALOGUE_PREFIX_RE = re.compile(
    r"^(?:[a-záéíóúñ]+ )*[a-záéíóúñ]+ — ",
    re.IGNORECASE,
)
"""
Regex que detecta prefijos de personaje al inicio de un párrafo LF.

Cubre prefijos de una o varias palabras en minúscula seguidas de `` — ``:
``"principito — "``, ``"yo — "``, ``"hombre de negocios — "``, etc.
"""


def remove_dialogue_prefix(text: str) -> str:
    """
    Elimina la etiqueta de personaje al inicio de un párrafo de diálogo LF.

    La edición LF de *El Principito* usa una convención tipográfica propia:
    el nombre o rol del personaje precede al guión de diálogo::

        principito — ¿Un mes?     →   — ¿Un mes?
        hombre de negocios — Nada →   — Nada

    Esta etiqueta no forma parte del estándar de Lectura Fácil y no tiene
    equivalente en la edición normal. Mantenerla introduciría asimetría en
    los pares de entrenamiento y sesgo hacia nombres específicos del libro.

    Args:
        text: Texto de un párrafo ya colapsado y normalizado.

    Returns:
        Texto sin el prefijo de personaje, o el mismo texto si no hay prefijo.
    """
    return _DIALOGUE_PREFIX_RE.sub("— ", text)


# ── Portadas de sección ───────────────────────────────────────────────────────

def _get_section_titles(text: str, sections: list[str]) -> bool:
    """
    Detecta si una página es una portada de parte y extrae sus títulos de sección.

    Args:
        text: Texto limpio de la página.
        sections: Lista en la que se añaden los títulos de sección detectados.

    Returns:
        ``True`` si la página es una portada de parte (debe saltarse).
    """
    m = re.match(r"^\s*Parte\s+\d+:\n[^\n]+(?:\n([\s\S]*))?$", text)
    if not m:
        return False
    sections_txt = m.group(1)
    if sections_txt:
        sections.extend(
            line.strip() for line in sections_txt.splitlines() if line.strip()
        )
    return True


def _delete_section_title(text: str, titles: set[str]) -> str:
    """
    Elimina el título de sección al principio de una página de contenido.

    Solo actúa sobre el inicio del texto (donde aparecen estructuralmente los
    títulos) para evitar eliminar menciones dentro del texto narrativo.

    Args:
        text: Texto limpio de la página.
        titles: Conjunto de títulos de sección activos.

    Returns:
        Texto sin el título de sección inicial.
    """
    lines = text.splitlines()
    i = 0

    while i < len(lines) and lines[i].strip() == "":
        i += 1

    while i < len(lines):
        s = lines[i].strip()
        if s in titles:
            i += 1
            while i < len(lines) and lines[i].strip() == "":
                i += 1
            continue
        if s.endswith(":") and s[:-1].strip() in titles:
            i += 2
            while i < len(lines) and lines[i].strip() == "":
                i += 1
            continue
        break

    return "\n".join(lines[i:])


# ── Extractor ─────────────────────────────────────────────────────────────────

#: Páginas no narrativas de la edición LF (portada, créditos, índice, etc.)
_LF_DELETE_PAGES: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6, 96})


class ElPrincipitoLFExtractor(SourceExtractor):
    """
    Extractor para la edición en Lectura Fácil de *El Principito*.

    Pipeline por página:

    1. Extracción con :func:`~src.extraction.pdf_utils.get_page_text`.
    2. Pre-limpieza: normaliza el guión de diálogo que PyMuPDF une al texto
       siguiente sin espacio.
    3. Limpieza básica con :func:`~src.extraction.cleaning.clean_text_basic`.
    4. Detección de portada de parte → si es portada, extrae títulos y salta.
    5. Eliminación de título de sección al principio de la primera página de
       cada sección.
    6. Detección y eliminación de bloques aclarativos laterales (vía
       :func:`~src.extraction.pdf_utils.extract_sidebar_blocks`).
    7. Segunda pasada de limpieza básica.

    El método :meth:`paragraph_transform` aplica :func:`remove_dialogue_prefix`
    durante la segmentación en párrafos (ver ``segmentation/paragraphs.py``).
    """

    @property
    def doc_id(self) -> str:
        return "el_principito_lf"

    def paragraph_transform(self, text: str) -> str:
        return remove_dialogue_prefix(text)

    def extract(self, pdf_path: Path) -> list[PageRecord]:
        """
        Extrae las páginas narrativas de la edición LF de *El Principito*.

        Args:
            pdf_path: Ruta al PDF ``el_principito_LF.pdf``.

        Returns:
            Lista de ``PageRecord`` con el texto limpio de cada página narrativa.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(pdf_path)

        doc = fitz.open(pdf_path)
        pages: list[PageRecord] = []
        section_titles: list[str] = []

        for i in range(len(doc)):
            page_num = i + 1
            if page_num in _LF_DELETE_PAGES:
                continue

            page = doc.load_page(i)
            txt = get_page_text(page)

            # Normaliza el guión de diálogo pegado al texto siguiente
            txt = re.sub(r"\s*\n+(—)", r" \1", txt)
            txt = clean_text_basic(txt.strip())

            # Portada de sección → extraer títulos y saltarla
            sections: list[str] = []
            if _get_section_titles(txt, sections):
                section_titles = sections
                continue

            # Eliminar título de sección al inicio de la primera página narrativa
            if section_titles:
                txt = _delete_section_title(txt, set(section_titles))
                txt = clean_text_basic(txt)

            # Eliminar bloques aclarativos laterales
            sidebar_blocks = extract_sidebar_blocks(page)
            txt = remove_sidebar_blocks(txt, sidebar_blocks)
            txt = clean_text_basic(txt)

            if txt:
                pages.append({"page": page_num, "text": txt})

        doc.close()
        return pages
