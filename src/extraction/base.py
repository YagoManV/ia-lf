"""
Interfaz base para todos los extractores de texto PDF del proyecto.

Define el contrato que deben cumplir los extractores específicos de cada fuente
y el tipo de dato que producen (``PageRecord``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TypedDict


class PageRecord(TypedDict):
    """Registro de una página extraída de un PDF."""

    page: int
    """Número de página en el PDF original (base 1)."""

    text: str
    """Texto limpio de la página, listo para segmentación."""


class SourceExtractor(ABC):
    """
    Clase base abstracta para extractores de texto PDF.

    Cada fuente de datos (libro, edición) implementa su propio extractor
    heredando de esta clase. El extractor es responsable de:

    1. Leer el PDF página por página con PyMuPDF.
    2. Aplicar la limpieza específica de esa fuente (cabeceras, pies, bloques
       laterales, corrección de hyphenation, etc.).
    3. Devolver una lista de ``PageRecord`` listos para la segmentación genérica.

    La segmentación en párrafos y frases la realizan los módulos de
    ``segmentation/``, que son independientes de la fuente.

    Example:
        >>> from pathlib import Path
        >>> from src.extraction.el_principito.lf import ElPrincipitoLFExtractor
        >>> extractor = ElPrincipitoLFExtractor()
        >>> pages = extractor.extract(Path("data/raw/el_principito_LF.pdf"))
        >>> print(len(pages), "páginas extraídas")
    """

    @property
    @abstractmethod
    def doc_id(self) -> str:
        """
        Identificador único de esta fuente (p. ej. ``"el_principito_lf"``).

        Se usa como valor del campo ``doc`` en los registros JSONL de salida,
        lo que permite rastrear el origen de cada fragmento de texto cuando
        se trabaja con múltiples libros.
        """
        ...

    @abstractmethod
    def extract(self, pdf_path: Path) -> list[PageRecord]:
        """
        Extrae y limpia el texto de un PDF página por página.

        Args:
            pdf_path: Ruta al fichero PDF a procesar.

        Returns:
            Lista de ``PageRecord`` con una entrada por página que contiene
            contenido narrativo. Se omiten páginas en blanco, portadas y
            páginas puramente decorativas.

        Raises:
            FileNotFoundError: Si ``pdf_path`` no existe.
        """
        ...

    def extract_many(self, pdf_paths: list[Path]) -> list[PageRecord]:
        """
        Extrae y concatena páginas de múltiples ficheros PDF.

        Útil cuando una edición está dividida en varios volúmenes (p. ej.,
        ``Vida_de_Pedro_Saputo_1_LF.pdf``, ``_2_LF.pdf``, ``_3_LF.pdf``).
        Los números de página se renumeran secuencialmente para que sean únicos
        en el conjunto combinado.

        Args:
            pdf_paths: Lista de rutas PDF ordenadas (volumen 1, 2, …).

        Returns:
            Lista de ``PageRecord`` con numeración de página continua.
        """
        all_pages: list[PageRecord] = []
        page_offset = 0
        for path in pdf_paths:
            pages = self.extract(path)
            for record in pages:
                all_pages.append(
                    {"page": record["page"] + page_offset, "text": record["text"]}
                )
            if pages:
                page_offset = all_pages[-1]["page"]
        return all_pages

    def paragraph_transform(self, text: str) -> str:
        """
        Transformación opcional aplicada a cada párrafo durante la segmentación.

        Permite que el extractor defina limpieza adicional a nivel de párrafo
        (p. ej., eliminar etiquetas de personaje en diálogos de la edición LF).
        Por defecto devuelve el texto sin cambios. Las subclases que necesiten
        este paso deben sobreescribir este método.

        Args:
            text: Texto del párrafo ya colapsado y normalizado.

        Returns:
            Texto transformado.
        """
        return text
