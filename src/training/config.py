"""
Configuración del proceso de fine-tuning con LoRA para mT5-base.

El dataclass :class:`TrainingConfig` centraliza todos los hiperparámetros del
entrenamiento, desde la selección del modelo base hasta los parámetros de la
estrategia LoRA y del bucle de optimización. Los valores por defecto reproducen
exactamente la configuración con la que se obtuvo el modelo exportado (config
``frases``, SARI=36.18 en validación).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrainingConfig:
    """
    Hiperparámetros del fine-tuning de mT5-base con LoRA para la tarea NORMAL→LF.

    Los valores por defecto corresponden a la configuración ``frases`` del
    notebook 06, que obtuvo SARI=36.18 en el conjunto de validación fijo de
    158 pares de párrafos.

    Args:
        model_name: Identificador HuggingFace del modelo base seq2seq.
        prefix: Prefijo de tarea que se antepone al input del encoder. Sigue el
            paradigma T5 de instrucción en texto plano.
        max_input_len: Longitud máxima del encoder en tokens (subword). Se fija
            en 256 para cubrir el percentil 90 del corpus (234 tokens) sin
            truncar el contenido narrativo relevante.
        max_target_len: Longitud máxima del decoder en tokens. El máximo
            observado en el corpus LF es 193 tokens; 128 cubre el 98.3% de los
            ejemplos sin truncación.
        lora_r: Rango de las matrices adaptadoras LoRA. Controla la capacidad
            expresiva de los adaptadores; valores más altos implican más
            parámetros entrenables.
        lora_alpha: Factor de escala LoRA. El ratio ``alpha/r`` (aquí 2.0) es el
            valor estándar recomendado en Hu et al. (2022).
        lora_dropout: Tasa de dropout aplicada a los adaptadores durante el
            entrenamiento para regularización.
        lora_modules: Nombres de los módulos de atención sobre los que se
            aplica LoRA. ``["q", "v"]`` son las matrices de query y value de
            todas las capas de atención de mT5.
        num_epochs: Número máximo de épocas; el entrenamiento puede detenerse
            antes por ``early_stopping_patience``.
        batch_size: Tamaño del batch por dispositivo (GPU o CPU).
        gradient_accumulation_steps: Número de pasos de acumulación de gradiente
            antes de actualizar los pesos. El batch efectivo es
            ``batch_size × gradient_accumulation_steps = 16``.
        learning_rate: Tasa de aprendizaje para el optimizador AdaFactor.
        warmup_steps: Pasos de calentamiento lineal del scheduler.
        weight_decay: Coeficiente de regularización L2.
        label_smoothing_factor: Factor de suavizado de etiquetas; reduce el
            sobreajuste a los tokens exactos de las referencias de entrenamiento.
        early_stopping_patience: Número de épocas sin mejora en ``eval_bleu``
            antes de detener el entrenamiento anticipadamente.
        generation_max_length: Longitud máxima de generación durante la
            evaluación integrada en el Trainer.
        seed: Semilla aleatoria global para reproducibilidad.
    """

    # ── Modelo base ────────────────────────────────────────────────────────────
    model_name: str = "google/mt5-base"
    prefix: str = "simplifica: "
    max_input_len: int = 256
    max_target_len: int = 128

    # ── Configuración LoRA ─────────────────────────────────────────────────────
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_modules: list[str] = field(default_factory=lambda: ["q", "v"])

    # ── Bucle de entrenamiento ─────────────────────────────────────────────────
    num_epochs: int = 30
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    label_smoothing_factor: float = 0.1
    early_stopping_patience: int = 8
    generation_max_length: int = 128
    seed: int = 42
