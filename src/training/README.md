# `training/` — Fine-tuning con LoRA para la tarea NORMAL→LF

Este módulo encapsula toda la lógica de entrenamiento del sistema de
simplificación de texto. Extrae y formaliza el código desarrollado en el
notebook 06 en componentes reutilizables, tipados y documentados, siguiendo
los mismos principios de diseño que el resto del pipeline modular en `src/`.

---

## Motivación

El proceso de fine-tuning de `google/mt5-base` con adaptadores LoRA implica
varias decisiones de diseño no triviales —gestión de VRAM, prevención de data
leakage en la partición, integración de SARI con el Trainer de HuggingFace—
que en el notebook 06 aparecen mezcladas con la narrativa de exploración. Este
módulo separa esas decisiones en componentes independientes con contratos bien
definidos, de modo que puedan ser invocados desde cualquier script o notebook
sin replicar código.

---

## Ficheros

| Fichero | Contenido |
|---|---|
| `config.py` | `TrainingConfig`: dataclass con todos los hiperparámetros |
| `dataset.py` | `SimplificationDataset` + `train_val_split_stratified` |
| `metrics.py` | `sari_sentence`, `corpus_sari`, `make_compute_metrics` |
| `trainer.py` | `train_model`: función principal de entrenamiento |

---

## `config.py` — Hiperparámetros

El dataclass `TrainingConfig` centraliza todos los parámetros del proceso de
fine-tuning en un único objeto con valores por defecto validados
experimentalmente. Los valores predeterminados reproducen la configuración
`frases` del notebook 06 (SARI=36.18 en validación).

```python
from src.training import TrainingConfig

# Usar los valores por defecto (reproducen config 'frases' del nb06)
config = TrainingConfig()

# Personalizar para un experimento nuevo
config = TrainingConfig(lora_r=8, num_epochs=20, learning_rate=1e-4)
```

**Parámetros LoRA principales:**

| Parámetro | Valor | Justificación |
|---|---|---|
| `lora_r` | 16 | Rango de las matrices adaptadoras; equilibrio capacidad/regularización |
| `lora_alpha` | 32 | Escala (`alpha/r = 2`): valor estándar de Hu et al. (2022) |
| `lora_dropout` | 0.05 | Regularización sobre los adaptadores |
| `lora_modules` | `["q", "v"]` | Matrices de query y value en todas las capas de atención |

Con esta configuración, el número de parámetros entrenables es de ~1.8 M
(0.18% de los 580 M totales de mT5-base), lo que reduce drásticamente el
riesgo de sobreajuste con datasets de ~1000 ejemplos.

---

## `dataset.py` — Dataset y partición

### `SimplificationDataset`

Adapta los pares del corpus al formato de tokens que espera mT5 para
fine-tuning seq2seq con teacher forcing:

- **Encoder**: `"simplifica: " + normal_text` (truncado a 256 tokens).
- **Decoder (etiquetas)**: `lf_text` (truncado a 128 tokens).

```python
from src.training import SimplificationDataset, TrainingConfig

config = TrainingConfig()
ds = SimplificationDataset(pairs, tokenizer, config)
item = ds[0]  # {"input_ids": [...], "attention_mask": [...], "labels": [...]}
```

### `train_val_split_stratified`

Genera la partición entrenamiento/validación preservando la distribución de
fuentes. **Debe usarse con la misma semilla en todos los experimentos** para
garantizar que el conjunto de validación sea siempre el mismo y que las
comparaciones entre configuraciones sean justas.

```python
from src.training import train_val_split_stratified

# Reproduce exactamente el split del notebook 06 (158 pares de validación)
train_pairs, val_pairs = train_val_split_stratified(
    paragraph_pairs, val_ratio=0.2, seed=42
)

# Prevención de data leakage: filtrar frases derivadas de párrafos de validación
val_pair_ids = {p["pair_id"] for p in val_pairs}
sentence_train = [sp for sp in sentence_pairs if sp["paragraph_pair_id"] not in val_pair_ids]
```

---

## `metrics.py` — SARI y métricas de evaluación

### SARI (Xu et al., 2016)

Métrica diseñada específicamente para la evaluación de sistemas de
simplificación de texto. Evalúa tres tipos de operaciones de edición sobre
n-gramas de órdenes 1 a 4:

| Componente | Operación | Fórmula |
|---|---|---|
| ADD | N-gramas añadidos presentes en la referencia | F₁(add_hyp ∩ add_ref) |
| KEEP | N-gramas del original conservados correctamente | F₁(keep_hyp ∩ keep_ref) |
| DELETE | N-gramas del original eliminados correctamente | P(del_hyp ∩ del_ref) |

$$\text{SARI} = \frac{1}{3}\left(F_1^{\text{add}} + F_1^{\text{keep}} + P^{\text{delete}}\right)$$

A diferencia de BLEU, SARI penaliza la ausencia de simplificación (DELETE bajo)
y la generación de contenido ajeno a la referencia (ADD bajo), lo que la hace
más informativa para esta tarea.

```python
from src.training import sari_sentence, corpus_sari

# Nivel de oración
score = sari_sentence(source="texto original", hypothesis="texto simplificado",
                      references=["texto de referencia LF"])

# Nivel de corpus
score = corpus_sari(sources, hypotheses, references)
```

### `make_compute_metrics`

Produce la función `compute_metrics` compatible con `Seq2SeqTrainer`. Se usa
BLEU —y no SARI— como señal de selección de checkpoint porque la interfaz del
Trainer no proporciona acceso a los textos fuente, que SARI necesita.

```python
from src.training import make_compute_metrics

compute_metrics = make_compute_metrics(tokenizer)
# Se pasa directamente al Seq2SeqTrainer
```

---

## `trainer.py` — Entrenamiento principal

### `train_model`

Función principal de entrenamiento. Carga el modelo base, aplica LoRA,
ejecuta el bucle de entrenamiento con `Seq2SeqTrainer` y guarda los adaptadores.
Si ya existe un checkpoint compatible, lo carga desde disco y omite el
entrenamiento.

```python
from pathlib import Path
from src.training import TrainingConfig, train_model

config = TrainingConfig()
model, tokenizer = train_model(
    config_name="frases",
    train_pairs=sentence_train,
    val_pairs=val_pairs,
    checkpoint_dir=Path("models/checkpoints"),
    config=config,
    force_retrain=False,  # True para ignorar el checkpoint existente
)

# El modelo se devuelve en CPU. Mover a GPU solo para generar:
model.to("cuda")
outputs = model.generate(...)
model.to("cpu")
torch.cuda.empty_cache()
```

**Patrón de evaluación multi-configuración** (reproducción del notebook 06):

```python
import torch
from pathlib import Path
from src.training import TrainingConfig, train_val_split_stratified, train_model
from src.io import load_jsonl

ROOT = Path(".")
paragraph_pairs = load_jsonl(ROOT / "data/processed/pairs.jsonl")
sentence_pairs  = load_jsonl(ROOT / "data/processed/sentence_pairs.jsonl")

_, val_pairs = train_val_split_stratified(paragraph_pairs, seed=42)
train_par, _  = train_val_split_stratified(paragraph_pairs, seed=42)

val_ids = {p["pair_id"] for p in val_pairs}
train_sent = [sp for sp in sentence_pairs if sp["paragraph_pair_id"] not in val_ids]

configs = {
    "parrafos": train_par,
    "frases":   train_sent,
    "mezclado": train_par + train_sent,
}

config = TrainingConfig()
for name, train_data in configs.items():
    model, tok = train_model(
        config_name=name,
        train_pairs=train_data,
        val_pairs=val_pairs,
        checkpoint_dir=ROOT / "models/checkpoints",
        config=config,
    )
    torch.cuda.empty_cache()
```

---

## Exportación del modelo entrenado

Los adaptadores LoRA guardados por `train_model` no son directamente cargables
con `transformers` estándar; requieren `peft`. Para producir un modelo
reutilizable sin dependencias adicionales, combinar los adaptadores con el
modelo base mediante `merge_and_unload()`:

```python
from transformers import AutoModelForSeq2SeqLM
from peft import PeftModel

base = AutoModelForSeq2SeqLM.from_pretrained("google/mt5-base")
peft_model = PeftModel.from_pretrained(base, "models/checkpoints/frases/best")
merged = peft_model.merge_and_unload()
merged.save_pretrained("models/exported/simplificador_lf")
```

El directorio `models/exported/simplificador_lf/` puede cargarse con
`AutoModelForSeq2SeqLM.from_pretrained()` sin necesitar `peft`.

---

## Referencias

- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L.
  y Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR
  2022*. https://arxiv.org/abs/2106.09685
- Xu, W., Napoles, C., Pavlick, E., Chen, Q. y Callison-Burch, C. (2016).
  Optimizing Statistical Machine Translation for Text Simplification.
  *Transactions of the Association for Computational Linguistics*, 4, 401–415.
  https://doi.org/10.1162/tacl_a_00107
- Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M.,
  Zhou, Y., Li, W. y Liu, P. J. (2020). Exploring the Limits of Transfer
  Learning with a Unified Text-to-Text Transformer. *Journal of Machine
  Learning Research*, 21(140), 1–67.
