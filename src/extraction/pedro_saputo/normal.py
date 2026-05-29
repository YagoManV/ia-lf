"""
Extractor de texto para la edición normal de *Vida de Pedro Saputo*.

La edición normal proviene de **textos.info** (biblioteca digital abierta),
lo que implica un PDF generado digitalmente a partir de un texto ya limpio:

- Sin hyphenation (sin palabras partidas por guion al final de línea).
- Con **line wrapping**: los párrafos se distribuyen en líneas de anchura fija
  que hay que re-unir con :func:`~src.extraction.cleaning.unwrap_lines`.
- Numeración de página simple (número arábigo al pie de página central),
  eliminada por :func:`~src.extraction.cleaning.clean_text_basic`.
- Páginas de sección "Libro N" (solo el título) intercaladas entre libros.

**Páginas a saltar:**

- Páginas 1-3: portada (``textos.info``), metadatos y ``"Libro primero"``.
- Páginas "Libro N" (``"Libro segundo"``, ``"Libro tercero"``…) que aparecen
  como páginas vacías de un solo renglón entre los libros de la novela.

Los encabezados de capítulo (``"Capítulo I. Nacimiento de Pedro Saputo"``)
se eliminan a nivel de párrafo mediante ``paragraph_transform``: no tienen
equivalente directo en la edición LF y actúan como ruido para el alineado
semántico.
"""
from __future__ import annotations

import re
from pathlib import Path

import fitz

from src.extraction.base import PageRecord, SourceExtractor
from src.extraction.cleaning import clean_text_basic, unwrap_lines
from src.extraction.pdf_utils import get_page_text


_LIBRO_RE = re.compile(
    r"^Libro (primero|segundo|tercero|cuarto|quinto|sexto)$",
    re.IGNORECASE,
)
"""Detecta páginas que solo contienen un encabezado de sección ``"Libro N"``."""

_CHAPTER_TITLE_RE = re.compile(
    r"^Capítulo [IVXLCDM]+\.",
    re.IGNORECASE,
)
"""
Detecta párrafos que son encabezados de capítulo del estilo
``"Capítulo I. Nacimiento de Pedro Saputo"``.

Estos párrafos se eliminan en ``paragraph_transform`` porque no tienen
equivalente directo en la edición LF (los capítulos LF empiezan directamente
con el texto narrativo) y actúan como ruido para el alineado semántico.
"""

#: Páginas no narrativas al inicio del PDF (portada, metadatos, "Libro primero").
_NORMAL_SKIP_PAGES: frozenset[int] = frozenset({1, 2, 3})


class PedroSaputoNormalExtractor(SourceExtractor):
    """
    Extractor para la edición normal de *Vida de Pedro Saputo* (textos.info).

    Pipeline por página:

    1. Saltar páginas 1-3 (portada, metadatos, ``"Libro primero"``).
    2. Extraer texto con :func:`~src.extraction.pdf_utils.get_page_text`.
    3. Eliminar saltos de línea artificiales intrapárrafo
       (:func:`~src.extraction.cleaning.unwrap_lines`).
    4. Limpieza básica (elimina número de página, normaliza unicode y espacios).
    5. Saltar páginas que solo contengan ``"Libro N"``.

    El método :meth:`paragraph_transform` elimina los encabezados de capítulo
    (``"Capítulo I. Nacimiento..."``), que son ruido para el alineado semántico.
    """

    @property
    def doc_id(self) -> str:
        return "pedro_saputo_normal"

    def paragraph_transform(self, text: str) -> str:
        """
        Elimina párrafos que son encabezados de capítulo.

        Los títulos de capítulo de la edición normal (``"Capítulo I. Nacimiento
        de Pedro Saputo"``) no tienen equivalente en la edición LF y producen
        pares de baja similitud que contaminan el dataset.

        Args:
            text: Texto de un párrafo ya normalizado.

        Returns:
            Texto del párrafo, o cadena vacía si era un título de capítulo.
        """
        if _CHAPTER_TITLE_RE.match(text):
            return ""
        return text

    def extract(self, pdf_path: Path) -> list[PageRecord]:
        """
        Extrae las páginas narrativas de la edición normal de *Pedro Saputo*.

        Args:
            pdf_path: Ruta al PDF ``Vida_de_Pedro_Saputo_NORMAL.pdf``.

        Returns:
            Lista de ``PageRecord`` con el texto limpio de cada página narrativa.

        Raises:
            FileNotFoundError: Si ``pdf_path`` no existe.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(pdf_path)

        doc = fitz.open(pdf_path)
        pages: list[PageRecord] = []

        for i in range(len(doc)):
            page_num = i + 1

            if page_num in _NORMAL_SKIP_PAGES:
                continue

            page = doc.load_page(i)
            txt = get_page_text(page)

            # Unwrap ANTES de clean_text_basic: une las líneas de cada párrafo
            # en una sola línea preservando los separadores reales de párrafo (\\n\\n).
            txt = unwrap_lines(txt)
            txt = clean_text_basic(txt)

            if not txt:
                continue

            # Saltar páginas que solo contienen "Libro N"
            if _LIBRO_RE.fullmatch(txt.strip()):
                continue

            pages.append({"page": page_num, "text": txt})

        doc.close()
        return pages
