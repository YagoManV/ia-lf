"""
Configuración del proceso de inferencia para el modelo de simplificación LF.

El dataclass :class:`InferenceConfig` centraliza todos los parámetros que
controlan la generación de texto: estrategia de búsqueda, longitudes y
penalizaciones. Los valores por defecto reproducen exactamente la configuración
empleada en la evaluación del notebook 07 (SARI=36.27 sobre el conjunto de
validación fijo), lo que garantiza resultados reproducibles y comparables con
los reportados en la documentación de referencia.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class InferenceConfig:
    """
    Parámetros de generación del sistema de simplificación NORMAL→LF.

    Los valores por defecto reproducen la configuración de beam search empleada
    en los notebooks 06 y 07. Modificarlos puede alterar la calidad de las
    simplificaciones respecto a los resultados evaluados.

    Args:
        prefix: Prefijo de tarea que se antepone al texto de entrada antes de
            la tokenización. Debe coincidir con el usado durante el fine-tuning
            (``"simplifica: "``).
        max_input_len: Longitud máxima del input en tokens tras la tokenización.
            Entradas más largas se truncan por la derecha; el contenido truncado
            no influye en la generación.
        num_beams: Número de hipótesis mantenidas en paralelo durante la
            búsqueda en haz (*beam search*). Valores más altos mejoran la
            calidad a costa de mayor tiempo de cómputo.
        max_new_tokens: Número máximo de tokens que puede generar el decoder.
            Limita la longitud de la salida independientemente del contenido.
        no_repeat_ngram_size: Tamaño del n-grama cuya repetición se prohíbe
            durante la generación. Evita bucles de repetición propios de los
            modelos seq2seq con datos escasos.
        repetition_penalty: Factor de penalización sobre los logits de tokens
            ya generados. Valores > 1.0 desincentivan la repetición de
            vocabulario ya emitido.
        length_penalty: Exponente aplicado a la longitud de la secuencia en
            el score de beam search. Valores > 1.0 favorecen secuencias más
            largas; valores < 1.0 favorecen secuencias más cortas.
        batch_size: Número de textos procesados en paralelo por llamada al
            modelo. Ajustar según la VRAM disponible.
    """

    # ── Preprocesado del input ─────────────────────────────────────────────────
    prefix: str = "simplifica: "
    max_input_len: int = 256

    # ── Parámetros de beam search ──────────────────────────────────────────────
    num_beams: int = 4
    max_new_tokens: int = 128
    no_repeat_ngram_size: int = 3
    repetition_penalty: float = 1.1
    length_penalty: float = 1.2

    # ── Procesamiento por lotes ────────────────────────────────────────────────
    batch_size: int = 8
