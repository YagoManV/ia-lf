"""
Utilidades genéricas de extracción de texto con PyMuPDF.

Contiene dos grupos de funciones:

- **Extracción por página** (:func:`get_page_text`): reconstruye el texto
  de una página preservando la estructura de párrafos.

- **Detección de bloques laterales** (:func:`extract_sidebar_blocks`,
  :func:`remove_sidebar_blocks`): identifica y elimina cajas de texto
  situadas en el margen derecho mediante criterios geométricos. Usadas
  tanto en la edición LF de *El Principito* como en la de *Pedro Saputo*.
"""
from __future__ import annotations

import fitz

from src.extraction.cleaning import clean_text_basic


# ── Extracción de texto por página ────────────────────────────────────────────

def get_page_text(page: fitz.Page) -> str:
    """
    Extrae el texto de una página PyMuPDF detectando saltos de párrafo.

    Recorre la estructura de bloques y líneas devuelta por
    ``page.get_text("dict")`` y reconstruye el texto **detectando cambios de
    párrafo** mediante el espacio vertical entre líneas consecutivas: un salto
    superior a 10 puntos tipográficos entre la parte inferior de una línea y la
    superior de la siguiente se interpreta como un nuevo párrafo y genera un
    salto de línea adicional.

    Este comportamiento es más fiable que ``page.get_text("text")`` porque
    preserva la estructura de párrafos incluso en textos donde PyMuPDF no
    la detecta automáticamente.

    Args:
        page: Objeto ``fitz.Page`` ya cargado.

    Returns:
        Texto de la página con saltos de línea simples entre líneas del mismo
        párrafo y saltos de línea dobles entre párrafos distintos.
    """
    page_dict = page.get_text("dict")

    lines_list = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # 0 = bloque de texto
            continue
        lines_list.extend(block.get("lines", []))

    lines_out: list[str] = []
    previous_y1 = 0.0

    for line in lines_list:
        current_y0 = line["bbox"][1]
        line_spacing = abs(current_y0 - previous_y1)

        spans = line.get("spans", [])
        line_text = "".join(span.get("text", "") for span in spans).strip()

        if line_text:
            if line_spacing > 10:
                lines_out.append("\n")
            lines_out.append(line_text)
            previous_y1 = line["bbox"][3]

    return "\n".join(lines_out)


# ── Detección y eliminación de bloques laterales ───────────────────────────────

def _make_block(lines: list[dict]) -> dict:
    """Construye un dict de bloque normalizado a partir de una lista de líneas."""
    x0 = min(ln["bbox"][0] for ln in lines)
    y0 = min(ln["bbox"][1] for ln in lines)
    x1 = max(ln["bbox"][2] for ln in lines)
    y1 = max(ln["bbox"][3] for ln in lines)
    return {"type": 0, "bbox": (x0, y0, x1, y1), "lines": lines}


def get_subblocks(block: dict, tolerance: int = 15) -> list[dict]:
    """
    Subdivide un bloque PyMuPDF agrupando líneas por coordenada ``x0`` inicial.

    PyMuPDF puede agrupar en un mismo bloque líneas de columnas distintas.
    Esta función las separa con una tolerancia de ``tolerance`` puntos.

    Args:
        block: Bloque de texto devuelto por ``page.get_text("dict")``.
        tolerance: Tolerancia en puntos para agrupar líneas por ``x0``.

    Returns:
        Lista de sub-bloques, cada uno con su propio ``bbox``.
    """
    if block.get("type") != 0:
        return [block]
    lines = block.get("lines", [])
    if not lines:
        return [block]

    subblocks: list[dict] = []
    current: list[dict] = []
    ref_x0: float | None = None

    for line in lines:
        x0 = line["bbox"][0]
        if not current:
            current = [line]
            ref_x0 = x0
            continue
        if abs(x0 - ref_x0) <= tolerance:
            current.append(line)
        else:
            subblocks.append(_make_block(current))
            current = [line]
            ref_x0 = x0

    if current:
        subblocks.append(_make_block(current))
    return subblocks


def block_to_text(block: dict) -> str:
    """
    Reconstruye el texto de un bloque uniendo los spans de cada línea y
    aplicando :func:`~src.extraction.cleaning.clean_text_basic`.

    Args:
        block: Sub-bloque con campo ``"lines"``.

    Returns:
        Texto limpio del bloque.
    """
    lines_out = []
    for line in block.get("lines", []):
        line_text = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
        if line_text:
            lines_out.append(line_text)
    return clean_text_basic("\n".join(lines_out))


def extract_sidebar_blocks(
    page: fitz.Page,
    right_margin_ratio: float = 0.55,
    max_block_width_ratio: float = 0.4,
) -> list[dict]:
    """
    Detecta los bloques aclarativos situados en el margen derecho de una página.

    Criterio geométrico:

    - El bloque comienza en la mitad derecha de la página
      (``x0 ≥ page_width × right_margin_ratio``).
    - El bloque es estrecho
      (``width ≤ page_width × max_block_width_ratio``).

    Aplicable a las ediciones LF de *El Principito* y *Pedro Saputo*, que
    incluyen cajas de vocabulario o expresiones en el margen.

    Args:
        page: Objeto ``fitz.Page`` ya cargado.
        right_margin_ratio: Fracción del ancho a partir de la cual se considera
            que un bloque está en el margen derecho. Por defecto ``0.55``.
        max_block_width_ratio: Fracción máxima del ancho de página que puede
            tener un bloque lateral. Por defecto ``0.4``.

    Returns:
        Lista de dicts con ``"text"`` y ``"bbox"`` de cada bloque lateral.
    """
    page_width = page.rect.width
    page_dict = page.get_text("dict")

    all_subblocks: list[dict] = []
    for block in page_dict.get("blocks", []):
        all_subblocks.extend(get_subblocks(block))

    results = []
    for block in all_subblocks:
        if block.get("type") != 0:
            continue
        x0, _y0, x1, _y1 = block["bbox"]
        width = x1 - x0
        text = block_to_text(block)
        if not text:
            continue
        if (x0 >= page_width * right_margin_ratio
                and width <= page_width * max_block_width_ratio):
            results.append(
                {
                    "text": text,
                    "bbox": [
                        round(x0, 1), round(_y0, 1),
                        round(x1, 1), round(_y1, 1),
                    ],
                }
            )
    return results


def remove_sidebar_blocks(text: str, blocks: list[dict]) -> str:
    """
    Elimina del texto de una página el contenido de los bloques laterales.

    Args:
        text: Texto de la página ya extraído con :func:`get_page_text`.
        blocks: Bloques laterales detectados por :func:`extract_sidebar_blocks`.

    Returns:
        Texto sin el contenido de los bloques laterales.
    """
    cleaned = text
    for block in blocks:
        cleaned = cleaned.replace(block["text"], "")
    return cleaned.strip()
