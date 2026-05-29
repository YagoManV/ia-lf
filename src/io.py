"""
Utilidades de entrada/salida para el formato JSONL del proyecto.

Todas las etapas del pipeline leen y escriben ficheros JSONL (un objeto JSON
por línea). Este módulo centraliza esas operaciones para evitar duplicación.
"""
from __future__ import annotations

import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    """
    Lee un fichero JSONL y devuelve su contenido como lista de dicts.

    Args:
        path: Ruta al fichero ``.jsonl`` a leer.

    Returns:
        Lista de dicts, uno por línea no vacía del fichero.

    Raises:
        FileNotFoundError: Si ``path`` no existe.
    """
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """
    Escribe una lista de dicts en un fichero JSONL.

    Crea los directorios padre si no existen. Los caracteres no ASCII (tildes,
    ñ, etc.) se escriben directamente en UTF-8 sin escapar (``ensure_ascii=False``).

    Args:
        path: Ruta de destino del fichero ``.jsonl``.
        rows: Lista de dicts a serializar, uno por línea.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
