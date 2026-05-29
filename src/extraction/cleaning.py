"""
Utilidades genéricas de limpieza de texto extraído de PDF.

Estas funciones no tienen dependencias de PyMuPDF y se aplican a cualquier
texto sin importar la fuente. La limpieza específica de cada libro (cabeceras
concretas, hyphenation, bloques laterales…) se implementa en el extractor
correspondiente dentro de su subdirectorio.
"""
from __future__ import annotations

import re
import unicodedata


def normalize_unicode(text: str) -> str:
    """
    Normaliza artefactos unicode habituales en texto extraído de PDF.

    Aplica cuatro transformaciones:

    1. **NFKC**: convierte ligaduras tipográficas (``ﬁ`` → ``fi``) y formas
       compatibles a su representación canónica.
    2. **Soft hyphen** (``\\u00ad``): carácter invisible que los sistemas de
       maquetación insertan como punto de corte potencial de palabra.
    3. **BOM / replacement** (``\\ufeff``, ``\\ufffd``): artefactos de PDFs
       con codificaciones no estándar.
    4. **NBSP** (``\\u00a0``): espacio no rompible → espacio ASCII normal.

    Args:
        text: Texto crudo tal como lo devuelve PyMuPDF.

    Returns:
        Texto con artefactos unicode eliminados o normalizados.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")
    text = text.replace("﻿", "").replace("�", "")
    text = text.replace(" ", " ")
    return text


def remove_page_numbers(text: str) -> str:
    """
    Elimina líneas que solo contienen un número arábigo.

    Estas líneas son artefactos de cabecera o pie de página en la mayoría
    de los PDFs de libros. Se opera línea por línea con un regex multilínea.

    Args:
        text: Texto de una página o del libro completo.

    Returns:
        Texto sin líneas de numeración de página arábiga.
    """
    return re.sub(r"(?m)^\d+\s*$\n?", "", text)


def collapse_whitespace(text: str) -> str:
    """
    Normaliza espacios y saltos de línea excesivos.

    Aplica tres transformaciones en orden:

    1. Colapsa espacios y tabuladores múltiples a un único espacio
       (los saltos de línea se conservan intencionalmente).
    2. Reduce tres o más saltos de línea consecutivos a dos
       (el separador de párrafo estándar en el proyecto).
    3. Elimina espacios al inicio y al final de cada línea.

    Args:
        text: Texto con posibles espacios múltiples o saltos excesivos.

    Returns:
        Texto con espaciado normalizado.
    """
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?:\r?\n){3,}", "\n\n", text)
    text = re.sub(r" *\r?\n *", "\n", text)
    return text


def clean_text_basic(text: str) -> str:
    """
    Limpieza básica aplicable a cualquier texto extraído de PDF.

    Combina ``normalize_unicode``, ``remove_page_numbers`` y
    ``collapse_whitespace`` en una única llamada. Es el mínimo de limpieza
    recomendado antes de pasar el texto a la segmentación genérica.

    Args:
        text: Texto crudo extraído por PyMuPDF.

    Returns:
        Texto limpio y normalizado, sin espacios iniciales/finales.
    """
    text = normalize_unicode(text)
    text = remove_page_numbers(text)
    text = collapse_whitespace(text)
    return text.strip()


def fix_hyphenation(text: str) -> str:
    """
    Une palabras partidas por guion al final de línea.

    En los PDFs de ediciones normales, el sistema de maquetación corta palabras
    largas al final de línea con un guion (hyphenation). PyMuPDF extrae estas
    roturas como ``"cons-\\ntructora"``. Esta función las une como
    ``"constructora"``.

    Esta transformación debe aplicarse **antes** de eliminar los saltos de línea
    intrapárrafo (unwrap), de lo contrario el guion quedaría unido al espacio en
    lugar de a la sílaba siguiente.

    Args:
        text: Texto con posibles palabras partidas por guion.

    Returns:
        Texto con palabras unidas.
    """
    return re.sub(r"(\w)-\s*\r?\n\s*(\w)", r"\1\2", text)


def unwrap_lines(text: str) -> str:
    """
    Elimina saltos de línea artificiales dentro de un párrafo (line wrapping).

    En los PDFs de ediciones normales, el maquetador introduce saltos de línea
    para que el texto quepa en la columna. Estos saltos son invisibles al leer
    el PDF pero aparecen en el texto extraído, rompiendo párrafos en múltiples
    líneas artificiales.

    Esta función sustituye los saltos de línea simples (intrapárrafo) por un
    espacio, conservando los dobles (separadores reales de párrafo).

    Args:
        text: Texto con posibles saltos de línea artificiales.

    Returns:
        Texto con los párrafos en una sola línea.
    """
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)
