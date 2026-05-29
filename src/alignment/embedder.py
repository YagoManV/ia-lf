"""
Wrapper sobre ``sentence-transformers`` con caché de embeddings en disco.

La codificación semántica es el paso más costoso del pipeline de alineado.
Este módulo la encapsula en una clase que guarda los embeddings en ficheros
``.npy`` (vectores) y ``.json`` (textos correspondientes) para reutilizarlos
en ejecuciones posteriores sin necesidad de cargar el modelo de nuevo.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """
    Codificador semántico con caché en disco.

    Carga el modelo de ``sentence-transformers`` en el primer uso y lo mantiene
    en memoria. Los embeddings se cachean automáticamente si se proporciona
    un ``cache_dir`` y una ``cache_key``.

    Args:
        model_name: Nombre del modelo de ``sentence-transformers`` a usar.
            Por defecto ``"paraphrase-multilingual-mpnet-base-v2"`` (768 dim,
            optimizado para comparación semántica multilingüe).
        cache_dir: Directorio donde se guardan los ficheros de caché. Si es
            ``None``, no se usa caché.

    Example:
        >>> embedder = Embedder(cache_dir=Path("data/interim/embeddings"))
        >>> embs = embedder.encode(texts, cache_key="lf_paragraphs")
        >>> lookup = embedder.encode_lookup(sentence_texts, cache_key="sentences")
    """

    DEFAULT_MODEL = "paraphrase-multilingual-mpnet-base-v2"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: Path | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Carga el modelo de forma diferida (solo cuando se necesita por primera vez)."""
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(
        self,
        texts: list[str],
        cache_key: str | None = None,
        batch_size: int = 128,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Codifica una lista de textos en embeddings semánticos.

        Si ``cache_dir`` y ``cache_key`` están disponibles, intenta cargar
        los embeddings desde el caché antes de codificar. Si el caché no
        existe o la lista de textos ha cambiado, codifica y guarda.

        Args:
            texts: Lista de strings a codificar.
            cache_key: Nombre base del fichero de caché (sin extensión).
                Si es ``None``, no se usa caché.
            batch_size: Tamaño del batch para la codificación.
            show_progress_bar: Si ``True``, muestra una barra de progreso.

        Returns:
            Array de shape ``(len(texts), embedding_dim)`` en ``float32``.
        """
        if cache_key and self._cache_dir:
            cached = self._load_cache(cache_key, texts)
            if cached is not None:
                return cached

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        embeddings = embeddings.astype(np.float32)

        if cache_key and self._cache_dir:
            self._save_cache(cache_key, texts, embeddings)

        return embeddings

    def encode_lookup(
        self,
        texts: list[str],
        cache_key: str | None = None,
        batch_size: int = 128,
        show_progress_bar: bool = False,
    ) -> dict[str, np.ndarray]:
        """
        Codifica textos únicos y devuelve un diccionario ``texto → embedding``.

        Deduplica los textos antes de codificar para evitar repeticiones
        costosas. Útil para el alineado a nivel de frases, donde el mismo
        texto puede aparecer en varios pares de párrafos.

        Args:
            texts: Lista de strings (puede contener duplicados).
            cache_key: Nombre base del fichero de caché.
            batch_size: Tamaño del batch para la codificación.
            show_progress_bar: Si ``True``, muestra una barra de progreso.

        Returns:
            Diccionario ``{texto: embedding}`` para todos los textos únicos.
        """
        unique = list(dict.fromkeys(texts))  # preserva orden, elimina duplicados
        embeddings = self.encode(
            unique,
            cache_key=cache_key,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )
        return {text: embeddings[i] for i, text in enumerate(unique)}

    # ── Caché ─────────────────────────────────────────────────────────────────

    def _cache_paths(self, key: str) -> tuple[Path, Path]:
        """Devuelve las rutas del fichero de textos y el de embeddings del caché."""
        assert self._cache_dir is not None
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        return (
            self._cache_dir / f"{key}_texts.json",
            self._cache_dir / f"{key}_emb.npy",
        )

    def _load_cache(
        self, key: str, expected_texts: list[str]
    ) -> np.ndarray | None:
        """
        Carga embeddings desde el caché si los textos coinciden exactamente.

        Args:
            key: Clave del caché.
            expected_texts: Lista de textos que se esperan en el caché.

        Returns:
            Array de embeddings si el caché es válido, ``None`` si no existe
            o si los textos no coinciden.
        """
        texts_path, emb_path = self._cache_paths(key)
        if not (texts_path.exists() and emb_path.exists()):
            return None
        with texts_path.open(encoding="utf-8") as f:
            cached_texts: list[str] = json.load(f)
        if cached_texts != expected_texts:
            return None
        return np.load(emb_path)

    def _save_cache(
        self, key: str, texts: list[str], embeddings: np.ndarray
    ) -> None:
        """
        Guarda textos y embeddings en el caché.

        Args:
            key: Clave del caché.
            texts: Lista de textos codificados.
            embeddings: Array de embeddings correspondientes.
        """
        texts_path, emb_path = self._cache_paths(key)
        with texts_path.open("w", encoding="utf-8") as f:
            json.dump(texts, f, ensure_ascii=False)
        np.save(emb_path, embeddings)
