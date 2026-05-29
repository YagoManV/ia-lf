"""
Wrapper de alto nivel sobre el modelo exportado de simplificación NORMAL→LF.

Este módulo expone la clase :class:`LFSimplifier`, que encapsula la carga del
modelo, la gestión del dispositivo de cómputo y la lógica de generación en una
interfaz mínima de dos métodos públicos: :meth:`~LFSimplifier.simplify` para
un único texto y :meth:`~LFSimplifier.simplify_batch` para listas.

El modelo subyacente es ``google/mt5-base`` con los adaptadores LoRA fusionados
mediante ``merge_and_unload()`` en el notebook 06. Al estar fusionados, el
modelo es un ``AutoModelForSeq2SeqLM`` estándar que no requiere la librería
``peft`` en tiempo de inferencia.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.inference.config import InferenceConfig


class LFSimplifier:
    """
    Simplificador de texto NORMAL → Lectura Fácil basado en mT5-base con LoRA.

    Carga el modelo exportado desde disco en el primer uso (carga diferida) y
    mantiene tokenizador y modelo en memoria para reutilizarlos entre llamadas.
    La gestión del dispositivo es automática: si hay GPU disponible se usa por
    defecto, con posibilidad de forzar CPU.

    Args:
        model_path: Ruta al directorio del modelo exportado, p. ej.
            ``Path("models/exported/simplificador_lf")``. Debe contener los
            ficheros ``config.json``, ``tokenizer.json`` y los pesos del
            modelo (``model.safetensors`` o equivalente).
        device: Dispositivo de inferencia. Si es ``None`` se selecciona
            automáticamente: ``"cuda"`` si hay GPU disponible, ``"cpu"`` en
            caso contrario. Valores válidos: ``"cuda"``, ``"cpu"``.
        config: Parámetros de generación. Si es ``None`` se usan los valores
            por defecto de :class:`InferenceConfig`, que reproducen la
            configuración evaluada en el notebook 07 (SARI=36.27).
        dtype: Tipo de dato para los pesos del modelo. Por defecto
            ``torch.bfloat16``, que reduce el consumo de VRAM a la mitad
            respecto a ``float32`` sin pérdida apreciable de calidad.

    Example:
        >>> from pathlib import Path
        >>> from src.inference import LFSimplifier
        >>> simplifier = LFSimplifier(Path("models/exported/simplificador_lf"))
        >>> simplifier.simplify("El zorro tenía muchos pensamientos complejos.")
        'El zorro tenía muchos pensamientos.'
    """

    def __init__(
        self,
        model_path: Path | str,
        device: str | None = None,
        config: InferenceConfig | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self._model_path = Path(model_path)
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._config = config or InferenceConfig()
        self._dtype = dtype

        # La carga real ocurre en la primera llamada a simplify / simplify_batch
        self._tokenizer: AutoTokenizer | None = None
        self._model: AutoModelForSeq2SeqLM | None = None

    # ── Propiedades ────────────────────────────────────────────────────────────

    @property
    def device(self) -> str:
        """Dispositivo de inferencia activo (``"cuda"`` o ``"cpu"``)."""
        return self._device

    @property
    def model_path(self) -> Path:
        """Ruta al directorio del modelo cargado."""
        return self._model_path

    @property
    def is_loaded(self) -> bool:
        """``True`` si el modelo ya está cargado en memoria."""
        return self._model is not None

    # ── Carga diferida ─────────────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        """Carga tokenizador y modelo si aún no se han cargado."""
        if self._model is not None:
            return
        if not self._model_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo exportado en: {self._model_path}\n"
                "Ejecuta el notebook 06 para generar el modelo exportado."
            )
        self._tokenizer = AutoTokenizer.from_pretrained(str(self._model_path))
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            str(self._model_path), dtype=self._dtype
        )
        self._model.to(self._device)
        self._model.eval()

    # ── API pública ────────────────────────────────────────────────────────────

    def simplify(self, text: str) -> str:
        """
        Simplifica un único texto de lenguaje natural a Lectura Fácil.

        Equivalente a ``simplify_batch([text])[0]``, pero con una interfaz más
        cómoda para uso interactivo o procesamiento uno a uno.

        Args:
            text: Texto en lenguaje natural (NORMAL) a simplificar. No es
                necesario preprocesarlo; la tokenización y el prefijo de tarea
                se añaden internamente.

        Returns:
            Texto simplificado en Lectura Fácil. Si el modelo genera una
            secuencia vacía, se devuelve ``"—"`` como marcador de fallo.

        Example:
            >>> simplifier.simplify("El principito habitaba en un asteroide muy pequeño.")
            'El principito vivía en un asteroide.'
        """
        return self.simplify_batch([text])[0]

    def simplify_batch(self, texts: list[str]) -> list[str]:
        """
        Simplifica una lista de textos de lenguaje natural a Lectura Fácil.

        Los textos se procesan en lotes de ``config.batch_size`` para gestionar
        el uso de memoria. El orden de las salidas corresponde con el de las
        entradas.

        Args:
            texts: Lista de textos en lenguaje natural (NORMAL) a simplificar.
                La lista puede contener un único elemento o miles de textos;
                el tamaño del lote se gestiona internamente.

        Returns:
            Lista de textos simplificados en Lectura Fácil, con el mismo
            número de elementos que ``texts``. Las posiciones con salida vacía
            se sustituyen por ``"—"``.
        """
        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None

        results: list[str] = []
        for batch in self._iter_batches(texts, self._config.batch_size):
            batch_inputs = [self._config.prefix + t for t in batch]
            enc = self._tokenizer(
                batch_inputs,
                return_tensors="pt",
                max_length=self._config.max_input_len,
                truncation=True,
                padding=True,
            ).to(self._device)

            with torch.no_grad():
                output_ids = self._model.generate(
                    **enc,
                    num_beams=self._config.num_beams,
                    max_new_tokens=self._config.max_new_tokens,
                    early_stopping=True,
                    no_repeat_ngram_size=self._config.no_repeat_ngram_size,
                    repetition_penalty=self._config.repetition_penalty,
                    length_penalty=self._config.length_penalty,
                )

            decoded = self._tokenizer.batch_decode(
                output_ids, skip_special_tokens=True
            )
            results.extend(d if d.strip() else "—" for d in decoded)

        return results

    # ── Utilidades ─────────────────────────────────────────────────────────────

    @staticmethod
    def _iter_batches(items: list[str], size: int) -> Iterator[list[str]]:
        """Divide una lista en sublistas de longitud máxima ``size``."""
        for i in range(0, len(items), size):
            yield items[i : i + size]

    # ── Constructor alternativo ────────────────────────────────────────────────

    @classmethod
    def from_project_root(
        cls,
        project_root: Path | str,
        device: str | None = None,
        config: InferenceConfig | None = None,
    ) -> "LFSimplifier":
        """
        Construye un :class:`LFSimplifier` a partir de la raíz del proyecto.

        Resuelve automáticamente la ruta canónica del modelo exportado
        (``models/exported/simplificador_lf/``) relativa a ``project_root``.
        Útil en scripts que se ejecutan desde directorios arbitrarios.

        Args:
            project_root: Ruta a la raíz del proyecto ``ia-lf/``.
            device: Dispositivo de inferencia. Ver :class:`LFSimplifier`.
            config: Parámetros de generación. Ver :class:`LFSimplifier`.

        Returns:
            Instancia de :class:`LFSimplifier` configurada con la ruta canónica.

        Example:
            >>> from pathlib import Path
            >>> from src.inference import LFSimplifier
            >>> s = LFSimplifier.from_project_root(Path("."))
            >>> s.simplify("Texto de ejemplo.")
            '...'
        """
        model_path = Path(project_root) / "models" / "exported" / "simplificador_lf"
        return cls(model_path=model_path, device=device, config=config)
