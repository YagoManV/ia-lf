# `inference/` — Wrapper de inferencia para el simplificador LF

Este módulo proporciona la interfaz de alto nivel sobre el modelo de
simplificación exportado. Su propósito es aislar la lógica de carga, gestión
del dispositivo y generación de texto, de modo que cualquier código externo
—scripts, notebooks, APIs, herramientas de demostración— pueda invocar el
modelo a través de una interfaz mínima y bien definida sin tener que gestionar
directamente las abstracciones de HuggingFace.

---

## Motivación

El modelo exportado en `models/exported/simplificador_lf/` es un modelo
`AutoModelForSeq2SeqLM` estándar (mT5-base con adaptadores LoRA fusionados
mediante `merge_and_unload()`). Su uso correcto requiere coordinar varios
aspectos no triviales:

- **Prefijo de tarea**: el encoder espera el texto precedido de
  `"simplifica: "`, igual que durante el fine-tuning.
- **Parámetros de beam search**: los parámetros de generación evaluados en el
  notebook 07 (SARI=36.27) son específicos; cambiarlos sin evaluación puede
  degradar la calidad.
- **Gestión del dispositivo**: cargar el modelo en GPU o CPU y mover los
  tensores de entrada al dispositivo correcto.
- **Procesamiento por lotes**: dividir listas largas en lotes para no agotar
  la memoria.

`LFSimplifier` encapsula todas estas responsabilidades en dos métodos
(`simplify` y `simplify_batch`) con contratos claros.

---

## Ficheros

| Fichero | Contenido |
|---|---|
| `config.py` | `InferenceConfig`: parámetros de generación con valores por defecto validados |
| `simplifier.py` | `LFSimplifier`: wrapper con carga diferida, gestión de dispositivo y API de inferencia |

---

## `config.py` — Parámetros de generación

El dataclass `InferenceConfig` centraliza los parámetros de beam search. Los
valores por defecto son los mismos que se usaron en la evaluación del notebook
07, lo que garantiza reproducibilidad de los resultados reportados.

```python
from src.inference import InferenceConfig

# Usar valores por defecto (reproducen la evaluación del nb07)
config = InferenceConfig()

# Ajustar para un uso específico
config = InferenceConfig(num_beams=2, max_new_tokens=64)
```

**Parámetros de beam search:**

| Parámetro | Valor | Efecto |
|---|---|---|
| `num_beams` | 4 | Exploración de 4 hipótesis en paralelo |
| `max_new_tokens` | 128 | Longitud máxima de salida en tokens |
| `no_repeat_ngram_size` | 3 | Prohibición de repetir trigramas |
| `repetition_penalty` | 1.1 | Desincentivo de repetición de vocabulario |
| `length_penalty` | 1.2 | Ligero favorecimiento de salidas más largas |

---

## `simplifier.py` — Clase `LFSimplifier`

### Construcción

```python
from pathlib import Path
from src.inference import LFSimplifier

# Ruta explícita al modelo exportado
simplifier = LFSimplifier(Path("models/exported/simplificador_lf"))

# Constructor alternativo: resuelve la ruta desde la raíz del proyecto
simplifier = LFSimplifier.from_project_root(Path("."))

# Con configuración personalizada
from src.inference import InferenceConfig
config = InferenceConfig(num_beams=2)
simplifier = LFSimplifier(Path("models/exported/simplificador_lf"), config=config)
```

El modelo **no se carga en memoria hasta la primera llamada** a `simplify` o
`simplify_batch` (carga diferida). Esto permite crear la instancia al inicio
del programa sin incurrir en el coste de carga (~2 s en GPU) si finalmente no
se usa.

### Selección de dispositivo

Por defecto, `LFSimplifier` usa CUDA si hay GPU disponible y CPU en caso
contrario:

```python
# Forzar CPU (útil para reproducibilidad o entornos sin GPU)
simplifier = LFSimplifier(model_path, device="cpu")

# Forzar GPU
simplifier = LFSimplifier(model_path, device="cuda")
```

### Uso básico

```python
from pathlib import Path
from src.inference import LFSimplifier

simplifier = LFSimplifier.from_project_root(Path("."))

# Un único texto
texto_normal = (
    "El principito vivía en un asteroide muy pequeño, apenas más grande "
    "que una casa, con tres volcanes y una rosa."
)
texto_lf = simplifier.simplify(texto_normal)
print(texto_lf)

# Lista de textos (más eficiente que llamar simplify() repetidamente)
textos = [
    "Las flores llevan millones de años fabricando espinas.",
    "El zorro explicó que domesticar significa crear lazos.",
]
resultados = simplifier.simplify_batch(textos)
for original, simplificado in zip(textos, resultados):
    print(f"NORMAL: {original}")
    print(f"LF:     {simplificado}\n")
```

### Uso en notebooks

En un entorno Jupyter, crear la instancia una sola vez y reutilizarla evita
recargar el modelo (~2 GB en VRAM) en cada celda:

```python
# Celda 1 — cargar el modelo una vez
from pathlib import Path
from src.inference import LFSimplifier

PROJECT_ROOT = Path("..").resolve()
simplifier = LFSimplifier.from_project_root(PROJECT_ROOT)
print(f"Dispositivo: {simplifier.device}")
print(f"Modelo cargado: {simplifier.is_loaded}")  # False hasta la primera llamada

# Celda 2 — usar el modelo (se carga en esta llamada)
result = simplifier.simplify("Texto de ejemplo para la demostración.")
print(result)
```

### Procesamiento de un corpus

Para procesar un fichero JSONL de pares, `simplify_batch` acepta listas
arbitrariamente largas y gestiona internamente la división en lotes:

```python
from pathlib import Path
from src.inference import LFSimplifier
from src.io import load_jsonl

PROJECT_ROOT = Path("..").resolve()
simplifier = LFSimplifier.from_project_root(PROJECT_ROOT)

pairs = load_jsonl(PROJECT_ROOT / "data/processed/pairs.jsonl")
normal_texts = [p["normal_text"] for p in pairs]

# Procesa todos los textos en lotes de 8 (por defecto)
predictions = simplifier.simplify_batch(normal_texts)

for pair, pred in zip(pairs[:5], predictions[:5]):
    print(f"NORMAL : {pair['normal_text'][:80]}")
    print(f"LF ref : {pair['lf_text'][:80]}")
    print(f"LF pred: {pred[:80]}\n")
```

---

## Notas sobre rendimiento

| Dispositivo | Tiempo por texto (aprox.) | Observaciones |
|---|---|---|
| RTX 4060 (8 GB VRAM) | ~0.3 s | Con `bfloat16` y `num_beams=4` |
| CPU (8 núcleos) | ~4–8 s | Sin aceleración GPU; útil para pruebas |

El modelo ocupa aproximadamente 2.3 GB en VRAM con `bfloat16` (el tipo por
defecto). Si la VRAM es insuficiente, usar `device="cpu"` o reducir
`num_beams`.

---

## Limitaciones conocidas

El comportamiento del modelo es **extractivo**: tiende a seleccionar y truncar
vocabulario del texto de entrada en lugar de reformularlo semánticamente
(tasa de copia media de 0.84 en el conjunto de validación). Las simplificaciones
resultantes son gramaticalmente correctas y cumplen el requisito de brevedad
(longitud media de 9.5 palabras por frase), pero pueden no introducir cambios
léxicos sustanciales respecto al original.

La debilidad más significativa es la incapacidad de manejar pares de tipo 1:2
(un párrafo NORMAL que en la edición LF se divide en dos párrafos más cortos):
el modelo no aprende a generar dos ideas separadas a partir de una sola
entrada, limitando su utilidad en textos con alta densidad informativa.

---

## Referencias

- Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M.,
  Zhou, Y., Li, W. y Liu, P. J. (2020). Exploring the Limits of Transfer
  Learning with a Unified Text-to-Text Transformer. *Journal of Machine
  Learning Research*, 21(140), 1–67.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L.
  y Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR
  2022*. https://arxiv.org/abs/2106.09685
- Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac,
  P., Rault, T., Louf, R., Funtowicz, M. y Brew, J. (2020). Transformers:
  State-of-the-Art Natural Language Processing. *Proceedings of the 2020
  Conference on Empirical Methods in Natural Language Processing: System
  Demonstrations*, 38–45. https://doi.org/10.18653/v1/2020.emnlp-demos.6
