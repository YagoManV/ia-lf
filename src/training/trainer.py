"""
Fine-tuning de mT5-base con LoRA para la tarea de simplificación NORMAL→LF.

La función principal :func:`train_model` encapsula el ciclo completo de
entrenamiento:

1. Verificación de la disponibilidad de VRAM y carga diferida del modelo base.
2. Configuración de los adaptadores LoRA mediante la librería ``peft``.
3. Entrenamiento con :class:`~transformers.Seq2SeqTrainer` y evaluación por
   generación real (``predict_with_generate=True``).
4. Guardado de los adaptadores LoRA en disco (no del modelo completo).

La gestión de VRAM sigue el patrón establecido en el notebook 06: el modelo
se devuelve en CPU tras el entrenamiento, y el llamador debe moverlo a GPU
únicamente durante la generación. Con una GPU de 8 GB esto permite entrenar
varias configuraciones de forma secuencial sin reiniciar el kernel.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from src.training.config import TrainingConfig
from src.training.dataset import SimplificationDataset
from src.training.metrics import make_compute_metrics


# ── Utilidades internas ────────────────────────────────────────────────────────


def _is_stale_checkpoint(best_dir: Path, config: TrainingConfig) -> bool:
    """
    Determina si un directorio de checkpoint es incompatible con la
    configuración de entrenamiento actual.

    Un checkpoint se considera obsoleto si:

    - No contiene ``adapter_config.json`` (pertenece a un fine-tuning completo
      sin LoRA, incompatible con el flujo de carga de ``peft``).
    - El campo ``base_model_name_or_path`` del checkpoint no coincide con
      ``config.model_name``.
    - El rango LoRA registrado en ``adapter_config.json`` difiere de
      ``config.lora_r``.

    Args:
        best_dir: Ruta al subdirectorio ``best/`` del checkpoint a inspeccionar.
        config: Configuración activa del entrenamiento con la que se compara.

    Returns:
        ``True`` si el checkpoint debe descartarse y reentrenarse desde cero;
        ``False`` si es reutilizable con la configuración actual.
    """
    adapter_cfg_path = best_dir / "adapter_config.json"
    if not adapter_cfg_path.exists():
        return True  # Checkpoint de full fine-tuning anterior: incompatible con LoRA
    try:
        cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        base = cfg.get("base_model_name_or_path", "")
        if base and config.model_name not in base and base not in config.model_name:
            return True
        if cfg.get("r") != config.lora_r:
            return True
    except Exception:
        return True
    return False


# ── API pública ────────────────────────────────────────────────────────────────


def train_model(
    config_name: str,
    train_pairs: list[dict],
    val_pairs: list[dict],
    checkpoint_dir: Path,
    config: TrainingConfig | None = None,
    force_retrain: bool = False,
) -> tuple[Any, Any]:
    """
    Fine-tunea mT5-base con LoRA sobre pares de simplificación NORMAL→LF.

    Si existe un checkpoint LoRA compatible en
    ``checkpoint_dir / config_name / best/`` y ``force_retrain=False``, se
    cargan los adaptadores desde disco y se omite el entrenamiento. En caso
    contrario, se entrena desde cero y se guardan los adaptadores al finalizar.

    **Gestión de VRAM**: el modelo se devuelve en CPU en ambos casos. Para
    generar texto tras el entrenamiento, moverlo a GPU con ``model.to("cuda")``
    y devolverlo con ``model.to("cpu")`` + ``torch.cuda.empty_cache()`` tras
    cada sesión de generación. Con 8 GB de VRAM esto permite entrenar las tres
    configuraciones (``parrafos``, ``frases``, ``mezclado``) en secuencia sin
    reiniciar el proceso.

    **LoRA**: solo se entrenan las matrices adaptadoras en las capas de atención
    configuradas (~1.8 M parámetros, 0.18 % del modelo). El resto del modelo
    permanece congelado. Tras el entrenamiento, se guardan únicamente los
    adaptadores (~14 MB por configuración). Para producir un modelo regular
    reutilizable sin ``peft``, llamar a ``model.merge_and_unload()`` y guardar
    el resultado (véase el notebook 06).

    Args:
        config_name: Nombre identificador de la configuración de datos, p. ej.
            ``"frases"``, ``"parrafos"`` o ``"mezclado"``. Se usa como nombre
            del subdirectorio dentro de ``checkpoint_dir``.
        train_pairs: Lista de pares de entrenamiento. Cada dict debe contener
            los campos ``"normal_text"`` y ``"lf_text"``.
        val_pairs: Lista de pares de validación, en el mismo formato que
            ``train_pairs``. No deben solaparse con ``train_pairs``.
        checkpoint_dir: Directorio raíz de checkpoints, p. ej.
            ``models/checkpoints/``. Se crea si no existe.
        config: Hiperparámetros del entrenamiento. Si es ``None`` se usan los
            valores por defecto de :class:`TrainingConfig`, que reproducen la
            configuración ``frases`` del notebook 06.
        force_retrain: Si es ``True``, borra el checkpoint existente y
            reentrena desde cero aunque exista un checkpoint compatible.

    Returns:
        Tupla ``(model, tokenizer)`` con el modelo en CPU. El modelo es una
        instancia de :class:`~peft.PeftModel` con los adaptadores LoRA cargados.

    Raises:
        RuntimeError: Si la VRAM disponible es inferior a 3 GB libres antes de
            cargar el modelo base, lo que indica riesgo de OOM durante el
            entrenamiento.
    """
    if config is None:
        config = TrainingConfig()

    best_dir = checkpoint_dir / config_name / "best"

    # ── Caché: cargar si existe un checkpoint compatible ──────────────────────
    if not force_retrain and best_dir.exists():
        if _is_stale_checkpoint(best_dir, config):
            print(f"  Checkpoint obsoleto o incompatible ({config_name}), eliminando…")
            shutil.rmtree(checkpoint_dir / config_name)
        else:
            print(f"  Cargando adaptadores LoRA desde caché: {best_dir}")
            base = AutoModelForSeq2SeqLM.from_pretrained(
                config.model_name, dtype=torch.bfloat16
            )
            model = PeftModel.from_pretrained(base, str(best_dir))
            model.config.use_cache = False
            tok = AutoTokenizer.from_pretrained(str(best_dir))
            return model.to("cpu"), tok

    if force_retrain and (checkpoint_dir / config_name).exists():
        print(f"  force_retrain=True: eliminando checkpoint de '{config_name}'…")
        shutil.rmtree(checkpoint_dir / config_name)

    # ── Verificación de VRAM disponible ──────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.cuda.empty_cache()
    if device == "cuda":
        free_gb = torch.cuda.mem_get_info(0)[0] / 1e9
        print(f"  VRAM libre antes de cargar: {free_gb:.2f} GB")
        if free_gb < 3.0:
            raise RuntimeError(
                f"VRAM insuficiente ({free_gb:.2f} GB libres). "
                "Reinicia el kernel y cierra otros procesos que usen la GPU."
            )

    # ── Modelo base y configuración LoRA ──────────────────────────────────────
    tok = AutoTokenizer.from_pretrained(config.model_name)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        config.model_name, dtype=torch.bfloat16
    )
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.lora_modules,
        lora_dropout=config.lora_dropout,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    # Requerido para la compatibilidad de gradient checkpointing con PEFT
    model.enable_input_require_grads()

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"  Parámetros entrenables: {n_train:,} / {n_total:,} ({n_train / n_total * 100:.2f}%)")

    # ── Datasets y data collator ───────────────────────────────────────────────
    train_ds = SimplificationDataset(train_pairs, tok, config)
    val_ds = SimplificationDataset(val_pairs, tok, config)
    collator = DataCollatorForSeq2Seq(
        tok, model=model, padding=True, label_pad_token_id=-100
    )

    # ── Argumentos del Seq2SeqTrainer ─────────────────────────────────────────
    out_dir = checkpoint_dir / config_name
    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        weight_decay=config.weight_decay,
        label_smoothing_factor=config.label_smoothing_factor,
        optim="adafactor",
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        save_total_limit=2,
        predict_with_generate=True,
        generation_max_length=config.generation_max_length,
        metric_for_best_model="eval_bleu",
        greater_is_better=True,
        report_to="none",
        seed=config.seed,
        logging_steps=10,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        data_collator=collator,
        compute_metrics=make_compute_metrics(tok),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=config.early_stopping_patience
            )
        ],
    )
    trainer.train()

    # Guardar únicamente los adaptadores LoRA (~14 MB por configuración)
    model = trainer.model
    model.save_pretrained(best_dir)
    tok.save_pretrained(best_dir)
    print(f"  Adaptadores LoRA guardados en: {best_dir}")

    # Devolver en CPU para liberar VRAM antes de la siguiente configuración
    return model.to("cpu"), tok
