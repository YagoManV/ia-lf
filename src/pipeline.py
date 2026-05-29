"""
Orquestador del pipeline completo de extracción, segmentación y alineado.

Este módulo conecta todas las capas del proyecto en una función de alto nivel
(:func:`run_pipeline`) que produce los ficheros ``pairs.jsonl`` y
``sentence_pairs.jsonl`` a partir de los PDFs de una fuente.

El pipeline se diseñó para ser **aditivo**: cada llamada a :func:`run_pipeline`
produce un conjunto de pares para una fuente concreta. Para construir un dataset
combinado de varios libros basta con llamarlo varias veces y concatenar los
ficheros de salida, o usar :func:`merge_pair_files`.

Flujo de datos::

    PDF LF  ──► extractor LF  ──► páginas LF  ──┐
                                                  ├─► segmentación ──► párrafos/frases
    PDF NORMAL ─► extractor NORMAL ─► páginas NORMAL ──┘
                                                  │
                                                  ├─► embeddings ──► similitud coseno
                                                  │
                                                  └─► DP (NW) ──► filtrado ──► pairs.jsonl
                                                                           └─► sentence_pairs.jsonl
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.alignment.aligner import align_paragraphs, align_sentences_in_pair
from src.alignment.embedder import Embedder
from src.alignment.filters import filter_pairs, filter_sentence_pairs
from src.extraction.base import SourceExtractor
from src.io import load_jsonl, write_jsonl
from src.segmentation.paragraphs import build_paragraph_rows
from src.segmentation.sentences import build_sentence_rows, split_sentences


@dataclass
class PipelineConfig:
    """
    Parámetros de configuración del pipeline.

    Todos los umbrales tienen valores por defecto calibrados sobre el corpus
    de *El Principito*. Se pueden ajustar por fuente si el corpus lo requiere.
    """

    #: Umbral de similitud coseno mínima para retener un par de párrafos.
    paragraph_threshold: float = 0.6

    #: Umbral de similitud coseno mínima para retener un par de frases.
    sentence_threshold: float = 0.6

    #: Número mínimo de palabras que debe tener al menos un lado de un par de
    #: frases para no ser considerado trivial.
    min_words: int = 5

    #: Penalización por saltar un párrafo sin alinearlo en el DP.
    gap_penalty: float = 0.0

    #: Nombre del modelo de sentence-transformers para los embeddings.
    embedding_model: str = Embedder.DEFAULT_MODEL

    #: Si ``True``, muestra barras de progreso durante la codificación.
    show_progress: bool = True


def run_pipeline(
    lf_extractor: SourceExtractor,
    normal_extractor: SourceExtractor,
    lf_pdf_paths: list[Path],
    normal_pdf_paths: list[Path],
    output_dir: Path,
    embed_cache_dir: Path,
    config: Optional[PipelineConfig] = None,
    source_name: Optional[str] = None,
    pages_dir: Optional[Path] = None,
    embedder: Optional[Embedder] = None,
) -> dict:
    """
    Ejecuta el pipeline completo para una fuente de datos.

    Produce dos tipos de ficheros:

    - ``{source}_LF.pages.jsonl`` y ``{source}_NORMAL.pages.jsonl`` en
      ``pages_dir`` (o en ``output_dir`` si no se especifica).
    - ``pairs.jsonl`` y ``sentence_pairs.jsonl`` en ``output_dir``
      (se añaden a los ficheros existentes para soportar el dataset aditivo).

    Args:
        lf_extractor: Extractor para la edición en Lectura Fácil.
        normal_extractor: Extractor para la edición normal.
        lf_pdf_paths: Lista de rutas PDF del lado LF (uno o varios volúmenes).
        normal_pdf_paths: Lista de rutas PDF del lado normal.
        output_dir: Directorio de salida para ``pairs.jsonl`` y
            ``sentence_pairs.jsonl``.
        embed_cache_dir: Directorio para el caché de embeddings.
        config: Configuración del pipeline. Si es ``None`` se usan los valores
            por defecto de :class:`PipelineConfig`.
        source_name: Nombre de la fuente (p. ej. ``"el_principito"``). Se usa
            como prefijo en los nombres de fichero de páginas y como valor del
            campo ``source`` en los pares. Si es ``None`` se deriva del
            ``doc_id`` del extractor LF.
        pages_dir: Directorio donde guardar los ficheros de páginas
            (``*.pages.jsonl``). Si es ``None`` se usa ``output_dir``. Permite
            separar páginas intermedias (``data/interim/``) de pares procesados
            (``data/processed/``).
        embedder: Instancia de :class:`~src.alignment.embedder.Embedder` ya
            inicializada. Si se proporciona, se reutiliza en lugar de crear una
            nueva. Recomendado en Jupyter para evitar problemas de cliente HTTP
            cerrado (``httpx.RuntimeError``) al reinicializar el modelo más de
            una vez en el mismo kernel.

    Returns:
        Diccionario con estadísticas del pipeline: número de páginas,
        párrafos, pares y pares de frases producidos.
    """
    if config is None:
        config = PipelineConfig()
    if source_name is None:
        source_name = lf_extractor.doc_id.replace("_lf", "")

    output_dir.mkdir(parents=True, exist_ok=True)
    _pages_dir = pages_dir or output_dir
    _pages_dir.mkdir(parents=True, exist_ok=True)
    if embedder is None:
        embedder = Embedder(model_name=config.embedding_model, cache_dir=embed_cache_dir)

    # ── 1. Extracción ─────────────────────────────────────────────────────────
    print(f"[{source_name}] Extrayendo páginas LF…")
    lf_pages = lf_extractor.extract_many(lf_pdf_paths)
    print(f"[{source_name}] Extrayendo páginas NORMAL…")
    normal_pages = normal_extractor.extract_many(normal_pdf_paths)

    write_jsonl(_pages_dir / f"{source_name}_LF.pages.jsonl", lf_pages)
    write_jsonl(_pages_dir / f"{source_name}_NORMAL.pages.jsonl", normal_pages)
    print(
        f"[{source_name}] Páginas: {len(lf_pages)} LF, {len(normal_pages)} NORMAL"
    )

    # ── 2. Segmentación ───────────────────────────────────────────────────────
    lf_full_text = "\n\n".join(p["text"] for p in lf_pages if p["text"])
    normal_full_text = "\n\n".join(p["text"] for p in normal_pages if p["text"])

    lf_paragraphs = build_paragraph_rows(
        lf_full_text,
        doc_name=lf_extractor.doc_id,
        text_transform=lf_extractor.paragraph_transform,
    )
    normal_paragraphs = build_paragraph_rows(
        normal_full_text,
        doc_name=normal_extractor.doc_id,
        text_transform=normal_extractor.paragraph_transform,
    )
    print(
        f"[{source_name}] Párrafos: {len(lf_paragraphs)} LF, "
        f"{len(normal_paragraphs)} NORMAL"
    )

    # ── 3. Embeddings de párrafos ─────────────────────────────────────────────
    print(f"[{source_name}] Codificando párrafos LF…")
    lf_texts = [p["text"] for p in lf_paragraphs]
    normal_texts = [p["text"] for p in normal_paragraphs]

    lf_embs = embedder.encode(
        lf_texts,
        cache_key=f"{source_name}_lf_paragraphs",
        show_progress_bar=config.show_progress,
    )
    print(f"[{source_name}] Codificando párrafos NORMAL…")
    normal_embs = embedder.encode(
        normal_texts,
        cache_key=f"{source_name}_normal_paragraphs",
        show_progress_bar=config.show_progress,
    )

    # ── 4. Alineado de párrafos ───────────────────────────────────────────────
    print(f"[{source_name}] Alineando párrafos…")
    raw_pairs = align_paragraphs(
        lf_texts, normal_texts, lf_embs, normal_embs, gap_penalty=config.gap_penalty
    )
    filtered_pairs = filter_pairs(raw_pairs, threshold=config.paragraph_threshold)
    print(
        f"[{source_name}] Pares de párrafos: {len(raw_pairs)} totales, "
        f"{len(filtered_pairs)} tras filtrado (sim ≥ {config.paragraph_threshold})"
    )

    # Añadir metadatos de trazabilidad y fuente
    pairs_path = output_dir / "pairs.jsonl"
    existing_pairs = load_jsonl(pairs_path) if pairs_path.exists() else []
    pair_id_offset = len(existing_pairs)

    final_pairs = []
    for i, pair in enumerate(filtered_pairs):
        final_pairs.append(
            {
                "pair_id": pair_id_offset + i,
                "source": source_name,
                "alignment_type": pair.get("alignment_type", "1:1"),
                "lf_paragraph_id": pair["lf_paragraph_id"],
                "normal_paragraph_id": pair["normal_paragraph_id"],
                "lf_text": pair["lf_text"],
                "normal_text": pair["normal_text"],
                "similarity": pair["similarity"],
            }
        )

    write_jsonl(pairs_path, existing_pairs + final_pairs)
    print(f"[{source_name}] pairs.jsonl: {len(existing_pairs + final_pairs)} pares totales")

    # ── 5. Alineado de frases ─────────────────────────────────────────────────
    print(f"[{source_name}] Codificando frases…")
    all_sent_texts: list[str] = []
    for pair in final_pairs:
        all_sent_texts.extend(split_sentences(pair["lf_text"]))
        all_sent_texts.extend(split_sentences(pair["normal_text"]))

    embed_lookup = embedder.encode_lookup(
        all_sent_texts,
        cache_key=f"{source_name}_sentences",
        show_progress_bar=config.show_progress,
    )

    print(f"[{source_name}] Alineando frases…")
    all_sentence_pairs: list[dict] = []
    for pair in final_pairs:
        lf_sents = split_sentences(pair["lf_text"])
        normal_sents = split_sentences(pair["normal_text"])
        local_pairs = align_sentences_in_pair(lf_sents, normal_sents, embed_lookup)
        for sp in local_pairs:
            all_sentence_pairs.append(
                {
                    "paragraph_pair_id": pair["pair_id"],
                    "source": pair.get("source", ""),
                    **sp,
                }
            )

    filtered_sents = filter_sentence_pairs(
        all_sentence_pairs,
        threshold=config.sentence_threshold,
        min_words=config.min_words,
    )
    print(
        f"[{source_name}] Pares de frases: {len(all_sentence_pairs)} totales, "
        f"{len(filtered_sents)} tras filtrado"
    )

    # Añadir a sentence_pairs.jsonl existente
    sent_pairs_path = output_dir / "sentence_pairs.jsonl"
    existing_sents = load_jsonl(sent_pairs_path) if sent_pairs_path.exists() else []
    sent_id_offset = len(existing_sents)

    for i, sp in enumerate(filtered_sents):
        sp["sentence_pair_id"] = sent_id_offset + i

    write_jsonl(sent_pairs_path, existing_sents + filtered_sents)
    print(
        f"[{source_name}] sentence_pairs.jsonl: "
        f"{len(existing_sents + filtered_sents)} pares totales"
    )

    return {
        "lf_pages": len(lf_pages),
        "normal_pages": len(normal_pages),
        "lf_paragraphs": len(lf_paragraphs),
        "normal_paragraphs": len(normal_paragraphs),
        "paragraph_pairs": len(final_pairs),
        "sentence_pairs": len(filtered_sents),
    }


def merge_pair_files(pair_files: list[Path], output_path: Path) -> None:
    """
    Concatena varios ficheros ``pairs.jsonl`` en uno solo, renumerando los IDs.

    Útil para combinar manualmente los outputs de varias fuentes en un único
    fichero de entrenamiento.

    Args:
        pair_files: Lista de rutas a ficheros ``pairs.jsonl`` a combinar.
        output_path: Ruta del fichero de salida combinado.
    """
    combined: list[dict] = []
    for path in pair_files:
        for pair in load_jsonl(path):
            pair["pair_id"] = len(combined)
            combined.append(pair)
    write_jsonl(output_path, combined)
    print(f"Combinados {len(combined)} pares en {output_path}")
