"""
Extractor de texto para la edición en Lectura Fácil de *Vida de Pedro Saputo*.

La edición LF está dividida en tres volúmenes con estructuras similares pero
no idénticas:

- **Libro 1** (141 pág.): 10 capítulos, intro de 10 páginas internas.
- **Libro 2** (250 pág.): 15 capítulos, intro de 14 páginas internas.
- **Libro 3** (298 pág.): 15 capítulos, intro de 18 páginas internas.

Diferencias tipográficas entre volúmenes:

- **Formato de diálogo**: Libro 1/3 usan ``"Nombre:\\n\\n-\\n\\n"``;
  Libro 2 usa ``"Nombre:\\n-\\n\\n"`` (un solo salto antes del guión).
  El regex de conversión cubre ambos con ``\\n\\n?``.
- **Información del narrador**: Libro 1/3 → ``"Información de El Luisico:"``;
  Libro 2 → ``"Información de Pepenjuanes:"``. Se detecta con regex genérico.
- **Portadas de capítulo**: Libros 1/3 tienen texto extractable; Libro 2 son
  ilustraciones puras sin texto.
- **Página de transición**: Todos los volúmenes tienen una página de ilustración
  sin footer (PDF página 7) ANTES de la sección introductoria con footer.

La sección introductoria se elimina con una **máquina de estados** que detecta
la frontera intro/narrativa como la primera página sin footer ``Página N de M``
que aparece DESPUÉS de haber visto páginas con footer (= portada del capítulo 1).

Para procesar los tres volúmenes en una sola lista usa
:meth:`~src.extraction.base.SourceExtractor.extract_many`::

    extractor = PedroSaputoLFExtractor()
    pages = extractor.extract_many([
        Path("data/raw/Vida_de_Pedro_Saputo_1_LF.pdf"),
        Path("data/raw/Vida_de_Pedro_Saputo_2_LF.pdf"),
        Path("data/raw/Vida_de_Pedro_Saputo_3_LF.pdf"),
    ])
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


# ── Patrones de limpieza ──────────────────────────────────────────────────────

_FOOTER_RE = re.compile(r"Página \d+ de \d+\n?")
"""Footer ``Página N de M`` que aparece en todas las páginas de contenido."""

_SPEAKER_DIALOGUE_RE = re.compile(
    r"[A-ZÁÉÍÓÚÑ][a-záéíóúñA-ZÁÉÍÓÚÑ\s\.\-0-9]{0,60}:\n\n?-\n\n"
)
"""
Convierte etiquetas de personaje + guión de diálogo al formato estándar.

Cubre dos variantes según el volumen:

- ``"Nombre:\\n\\n-\\n\\n"`` (Libros 1 y 3).
- ``"Nombre:\\n-\\n\\n"`` (Libro 2, un solo salto antes del guión).

El carácter ``0-9`` en la clase permite nombres numerados como
``"Vecino de Almudévar 3:"``.

Antes: ``"Pedro Saputo:\\n\\n-\\n\\nSi me riñes..."``
Después: ``"— Si me riñes..."``
"""


def _strip_footer(text: str) -> str:
    """Elimina el footer ``Página N de M`` del texto de una página."""
    return _FOOTER_RE.sub("", text).strip()


def _to_alpha_start(text: str) -> str:
    """
    Elimina los caracteres no-letra del inicio del texto.

    Necesario porque algunos bloques de PyMuPDF incluyen bullets Unicode
    (``\\uf0fc``, ``\\uf0b7``, ``•``…) antes del texto real, lo que impide
    detectar el prefijo correcto.

    Args:
        text: Texto de página.

    Returns:
        Texto a partir del primer carácter de letra.
    """
    return re.sub(r"^[^A-ZÁÉÍÓÚÑa-záéíóúñ]+", "", text)


def _is_chapter_cover(text: str) -> bool:
    """
    Detecta si una página es una portada de capítulo con texto extractable.

    Aplicable a Libros 1 y 3, donde las portadas tienen el texto "Capítulo N"
    y el subtítulo. En Libro 2 las portadas son ilustraciones puras (texto vacío)
    y se detectan mediante la ausencia de footer en la máquina de estados.

    Args:
        text: Texto de página limpio (footer ya eliminado).

    Returns:
        ``True`` si la página es una portada de capítulo con texto.
    """
    clean = _to_alpha_start(text)
    return bool(re.match(r"^Capítulo \d+", clean)) and len(text.strip()) < 150


def _is_within_chapter_non_narrative(text: str) -> bool:
    """
    Detecta páginas no narrativas dentro de la sección narrativa.

    A diferencia de la sección introductoria (eliminada por estado), estas
    páginas aparecen al final de cada capítulo y deben filtrarse de forma
    puntual. Identifica:

    - Portadas de capítulos posteriores al primero.
    - Páginas "Curiosidades del capítulo" (solas o combinadas con otras).
    - Páginas "Información de [personaje]" (El Luisico, Pepenjuanes…).

    Args:
        text: Texto limpio de la página (footer ya eliminado).

    Returns:
        ``True`` si la página debe saltarse.
    """
    clean = _to_alpha_start(text)

    # Portadas de capítulo posteriores
    if _is_chapter_cover(clean):
        return True

    # "Curiosidades del capítulo" — puede aparecer sola o combinada con "Información de X"
    if "Curiosidades del" in text:
        return True

    # "Información de X" → cubre "Información de El Luisico", "Información de Pepenjuanes"…
    if re.match(r"^Información de ", clean):
        return True

    # Variante sin artículo
    if clean.startswith("Información del Luisico"):
        return True

    return False


def _is_end_section(text: str) -> bool:
    """
    Detecta el inicio de la sección de resumen/cómic al final del volumen.

    En la fase narrativa, cualquier página que empiece con ``"Resumen"`` es
    parte de la sección final no narrativa (resumen del libro, portada del cómic).
    Esta comprobación es segura porque ``"Resumen del autor:"`` ya quedó
    excluida durante la fase intro (nunca llega aquí).

    Identifica:

    - ``"Resumen"`` (portada del cómic en Libro 1/3).
    - ``"Resumen del libro N"`` (página de contraportada en Libro 2).
    - ``"Cómic Libro N"`` (portada directa del cómic).

    Args:
        text: Texto limpio de la página.

    Returns:
        ``True`` si se ha llegado a la sección final no narrativa.
    """
    first_line = text.split("\n")[0].strip()
    return bool(re.match(r"^Resumen\b", first_line)) or bool(re.match(r"^Cómic\b", text))


def _convert_speaker_dialogue(text: str) -> str:
    """
    Convierte el formato de diálogo con etiqueta de personaje al estándar.

    La edición LF precede cada intervención con el nombre del personaje en
    una línea propia seguida de un guión indentado. Tras extracción con
    PyMuPDF el resultado varía por volumen::

        Libro 1/3: "Pedro:\\n\\n-\\n\\nTexto..."
        Libro 2:   "Pedro:\\n-\\n\\nTexto..."

    Esta función unifica ambos en el formato estándar ``"— Texto..."``.

    Args:
        text: Texto de página con los bloques ya concatenados.

    Returns:
        Texto con etiquetas de personaje sustituidas por ``"— "``.
    """
    return _SPEAKER_DIALOGUE_RE.sub("— ", text)


# ── Extractor ─────────────────────────────────────────────────────────────────

class PedroSaputoLFExtractor(SourceExtractor):
    """
    Extractor para la edición en Lectura Fácil de *Vida de Pedro Saputo*.

    Usa una máquina de estados de dos fases:

    **Fase intro** (``in_intro=True``): salta todas las páginas hasta encontrar
    la primera página SIN footer ``Página N de M`` que aparece DESPUÉS de haber
    visto páginas con footer. Esta página es la portada del capítulo 1, que
    puede tener texto (Libros 1/3) o estar vacía (Libro 2). La detección es
    robusta porque todas las páginas de la sección introductoria tienen footer,
    y las portadas de capítulo nunca tienen footer extractable.

    **Fase narrativa** (``in_intro=False``): extrae páginas aplicando solo los
    filtros específicos de la narrativa (portadas de capítulo siguientes,
    curiosidades, información del narrador, sección de cómic).

    Pipeline por página (en fase narrativa):

    1. Extraer con :func:`~src.extraction.pdf_utils.get_page_text`.
    2. Eliminar footer ``Página N de M``.
    3. Detectar inicio de sección cómic → marcar fin.
    4. Detectar páginas no narrativas dentro del capítulo → saltar.
    5. Eliminar bloques aclarativos laterales.
    6. Convertir ``"Personaje:\\n\\n?-\\n\\n"`` → ``"— "``.
    7. Limpieza final.
    """

    @property
    def doc_id(self) -> str:
        return "pedro_saputo_lf"

    def paragraph_transform(self, text: str) -> str:
        """
        Elimina párrafos que solo contienen un guión solitario.

        Estos aparecen cuando el corte de página separa la etiqueta de
        personaje del guión de diálogo, dejando ``"-"`` como primer bloque
        de la página siguiente. En ese caso el contenido de la página ya
        arrancará sin ``"— "`` pero con el texto de la intervención directamente.

        Args:
            text: Texto de un párrafo normalizado.

        Returns:
            Texto del párrafo, o cadena vacía si era solo ``"-"``.
        """
        if text.strip() == "-":
            return ""
        return text

    def extract(self, pdf_path: Path) -> list[PageRecord]:
        """
        Extrae las páginas narrativas de un volumen LF de *Pedro Saputo*.

        Args:
            pdf_path: Ruta a uno de los tres volúmenes PDF de la edición LF.

        Returns:
            Lista de ``PageRecord`` con el texto narrativo limpio.

        Raises:
            FileNotFoundError: Si ``pdf_path`` no existe.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(pdf_path)

        doc = fitz.open(pdf_path)
        pages: list[PageRecord] = []
        in_intro = True
        # Se vuelve True en cuanto vemos la primera página con footer.
        # Necesario para ignorar la ilustración sin footer que precede a la intro.
        seen_footer_in_intro = False
        in_end_section = False

        for i in range(len(doc)):
            page_num = i + 1

            # Las 6 primeras páginas son siempre no narrativas en los 3 volúmenes.
            if page_num <= 6:
                continue

            if in_end_section:
                continue

            page = doc.load_page(i)
            raw_txt = get_page_text(page)
            has_footer = bool(_FOOTER_RE.search(raw_txt))

            # ── Fase intro ───────────────────────────────────────────────────
            if in_intro:
                if has_footer:
                    # Página de intro con footer → anotamos que ya estamos en la intro
                    seen_footer_in_intro = True
                else:
                    # Página sin footer:
                    # - Si ya hemos visto páginas con footer → es la portada del capítulo 1
                    #   → fin de la intro (la saltamos también)
                    # - Si no → es la ilustración pre-intro (PDF pág. 7 en todos los libros)
                    #   → la saltamos igualmente
                    if seen_footer_in_intro:
                        in_intro = False
                # Saltar siempre en la fase intro
                continue

            # ── Fase narrativa ───────────────────────────────────────────────
            txt = _strip_footer(raw_txt)
            txt = clean_text_basic(txt)

            if not txt:
                continue  # Páginas de ilustración entre capítulos

            if _is_end_section(txt):
                in_end_section = True
                continue

            if _is_within_chapter_non_narrative(txt):
                continue

            # Eliminar bloques aclarativos laterales
            sidebar_blocks = extract_sidebar_blocks(page)
            txt = remove_sidebar_blocks(txt, sidebar_blocks)
            txt = _strip_footer(txt)
            txt = clean_text_basic(txt)

            # Convertir etiquetas de personaje + guión → "— "
            txt = _convert_speaker_dialogue(txt)
            txt = clean_text_basic(txt)

            # Descartar páginas con contenido residual muy corto (artefactos
            # de sidebar removal o bloques sin texto narrativo real).
            if len(txt.split()) >= 3:
                pages.append({"page": page_num, "text": txt})

        doc.close()
        return pages
