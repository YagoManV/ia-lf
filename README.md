# IA para Lectura Fácil (LF)

> TFG de Ingeniería de Software — Transformación automática de textos a Lectura Fácil mediante IA semántica.

---

## Descripción

Este proyecto desarrolla un sistema de Inteligencia Artificial capaz de transformar textos en español a su equivalente en **Lectura Fácil (LF)**, un estándar de accesibilidad que simplifica el vocabulario y la estructura de los textos para hacerlos comprensibles a personas con dificultades lectoras (discapacidad intelectual, baja alfabetización, hablantes no nativos, etc.).

El enfoque es **semántico**: el objetivo no es solo simplificar sintácticamente, sino cambiar el vocabulario y el estilo de escritura para que el texto sea más claro y directo, respetando las pautas de LF.

El corpus de entrenamiento combina dos libros con sus respectivas ediciones normales y en Lectura Fácil: *El principito* (Antoine de Saint-Exupéry) y *Vida de Pedro Saputo* (Braulio Foz).

---

## Estructura del proyecto

```
ia-lf/
├── data/
│   ├── raw/                        # PDFs originales (no modificar)
│   │   ├── el_principito_LF.pdf
│   │   ├── el_principito_NORMAL.pdf
│   │   ├── Vida_de_Pedro_Saputo_1_LF.pdf
│   │   ├── Vida_de_Pedro_Saputo_2_LF.pdf
│   │   ├── Vida_de_Pedro_Saputo_3_LF.pdf
│   │   └── Vida_de_Pedro_Saputo_NORMAL.pdf
│   ├── interim/                    # Textos extraídos por página y embeddings en caché
│   │   ├── el_principito_LF.pages.jsonl
│   │   ├── el_principito_NORMAL.pages.jsonl
│   │   ├── pedro_saputo_LF.pages.jsonl
│   │   ├── pedro_saputo_NORMAL.pages.jsonl
│   │   └── embeddings/             # Caché de embeddings semánticos
│   └── processed/                  # Dataset de pares alineados (ambas fuentes combinadas)
│       ├── pairs.jsonl             # 789 pares de párrafos NORMAL ↔ LF
│       └── sentence_pairs.jsonl    # 899 pares de frases NORMAL ↔ LF
├── models/
│   ├── checkpoints/                # Checkpoints LoRA por configuración de entrenamiento
│   └── exported/
│       └── simplificador_lf/       # Modelo exportado (mT5-base + LoRA fusionado)
├── notebooks/
│   ├── 00_sanity.ipynb             # Verificación del entorno (GPU/CUDA)
│   ├── 01_extract_text.ipynb       # Extracción y limpieza de texto desde PDF (El Principito)
│   ├── 02_build_dataset.ipynb      # Segmentación y construcción del dataset (El Principito)
│   ├── 03_align.ipynb              # Alineado de párrafos NORMAL ↔ LF (El Principito)
│   ├── 04_align_sentences.ipynb    # Alineado de frases 1:1/1:2/2:1 (El Principito)
│   ├── 05_pipeline.ipynb           # Pipeline modular src/ — ambas fuentes combinadas
│   ├── 06_train.ipynb              # Fine-tuning mT5-base con LoRA (3 configs)
<<<<<<< HEAD
│   └── 07_evaluate.ipynb           # Evaluación completa del modelo exportado
=======
│   ├── 07_evaluate.ipynb           # Evaluación completa del modelo exportado
│   └── 08_demo.ipynb               # Demo interactiva: prueba libre y comparativa de configs
>>>>>>> 144d6dd (Initial commit: pipeline, dataset y modelo simplificador LF)
├── reports/
│   ├── figures/
│   └── metrics/
├── results/                        # Figuras y salidas de evaluación
└── src/                            # Código fuente modular del pipeline
    ├── extraction/                 # Extractores por fuente (El Principito, Pedro Saputo)
    ├── segmentation/               # Segmentación en párrafos y frases
    ├── alignment/                  # Embeddings, alineado NW y filtros de calidad
    ├── training/                   # Fine-tuning LoRA: config, dataset, métricas, trainer
    ├── inference/                  # Wrapper de inferencia: LFSimplifier
    ├── pipeline.py                 # Orquestador completo extracción→alineado→JSONL
    └── io.py                       # Utilidades JSONL
```

---

## Pipeline de datos

El proyecto sigue dos capas paralelas:

- **Notebooks 01–04**: pipeline prototipo sobre *El Principito*, documentado paso a paso.
- **`src/` + Notebook 05**: pipeline modular que procesa ambas fuentes de forma reproducible.

### Notebooks 01–04 — Prototipo sobre *El Principito*

```
PDF raw  →  [01]  →  interim/  →  [02]  →  processed/paragraphs + sentences
                                  [03]  →  pairs.jsonl
                                  [04]  →  sentence_pairs.jsonl
```

**Notebook 01 — Extracción de texto** (`01_extract_text.ipynb`)

Extrae texto de los PDFs con PyMuPDF. Pipelines de limpieza diferenciados:

- **Edición LF**: eliminación geométrica de bloques aclarativos laterales (`x0 ≥ 55%` del ancho), portadas de sección y artefactos unicode.
- **Edición NORMAL**: corrección de hyphenation, eliminación de line wrapping y cabeceras/pies de página repetidos.

**Notebook 02 — Segmentación** (`02_build_dataset.ipynb`)

Divide los textos en párrafos (por líneas en blanco) y frases (por regex de puntuación terminal). Solo para la edición LF aplica `remove_dialogue_prefix()` para eliminar las etiquetas de personaje propias de esa edición (`"principito — texto"` → `"— texto"`).

**Notebook 03 — Alineado de párrafos** (`03_align.ipynb`)

Construye pares paralelos NORMAL ↔ LF:

1. Embeddings semánticos con `paraphrase-multilingual-mpnet-base-v2` (768 dim, cacheados en disco).
2. Algoritmo Needleman-Wunsch (DP monotónico) para correspondencia óptima respetando el orden narrativo.
3. Filtrado: similitud coseno ≥ 0.58.

Resultado: 378 pares (similitud media 0.807).

**Notebook 04 — Alineado de frases** (`04_align_sentences.ipynb`)

DP extendido con tres tipos de correspondencia: **1:1** (match directo), **1:2** (una frase NORMAL → dos LF) y **2:1** (dos NORMAL → una LF). Filtros: similitud ≥ 0.62, eliminación de pares triviales (ambos lados < 5 palabras).

Resultado: 414 pares (similitud media 0.840). Distribución de tipos: 1:1 (86%), 2:1 (11%), 1:2 (4%).

### Notebook 05 — Pipeline modular multi-fuente

```
PDFs (ambas fuentes)  →  src/extraction  →  src/segmentation  →  src/alignment  →  pairs.jsonl
                                                                                  →  sentence_pairs.jsonl
```

Ejecuta `src/run_pipeline()` sobre *El Principito* y *Vida de Pedro Saputo*. Produce el dataset combinado con campo `source` y `alignment_type` por par. Configuraciones diferenciadas por fuente:

| Fuente | `paragraph_threshold` | `sentence_threshold` | Motivo |
|---|---|---|---|
| *El Principito* | 0.58 | 0.62 | Simplificación directa, alta similitud |
| *Vida de Pedro Saputo* | 0.55 | 0.58 | Reescritura editorial más libre, menor similitud |

### Notebook 06 — Entrenamiento con LoRA

Fine-tuning de `google/mt5-base` (580 M parámetros) usando **LoRA** (*Low-Rank Adaptation*): solo se entrenan las matrices adaptadoras de las capas de atención Q y V (~1.8M parámetros, 0.18% del total), manteniendo el resto del modelo congelado. Esto evita el overfitting que se produce al entrenar 580M parámetros con solo ~1000 ejemplos.

Se comparan tres configuraciones de datos de entrenamiento sobre un conjunto de validación estratificado fijo (158 pares, 20% de cada fuente):

| Config | Datos | N entrenamiento | BLEU | SARI |
|---|---|---|---|---|
| `parrafos` | Pares de párrafos | 631 | 2.79 | 33.12 |
| `frases` | Pares de frases | 732 | 1.67 | **36.18** |
| `mezclado` | Párrafos + frases | 1363 | 2.82 | 35.53 |

El modelo `frases` es el mejor por SARI (métrica diseñada específicamente para simplificación de texto) y está exportado en `models/exported/simplificador_lf/`.

### Notebook 07 — Evaluación del modelo exportado

Evaluación completa del modelo exportado sobre el conjunto de validación fijo (158 pares de párrafos, no vistos durante el entrenamiento). Incluye métricas globales, desglose por fuente y tipo de alineamiento, análisis de longitudes y compresión, análisis de copias, análisis cualitativo extendido y verificación de alineación con las pautas LF.

| Sistema | BLEU | SARI |
|---|---|---|
| Baseline de copia (output = input) | 3.70 | 6.16 |
| Modelo `frases` | 1.69 | **36.27** |

Desglose por fuente:

| Fuente | BLEU | SARI |
|---|---|---|
| *El Principito* | 12.88 | 37.83 |
| *Pedro Saputo* | 0.29 | 34.78 |

Hallazgos principales: el modelo realiza **simplificación extractiva** (tasa de copia media 0.84), produce frases de longitud media 9.5 palabras (referencia LF: 10.0) y alcanza un ratio de compresión de 0.44. La debilidad estructural son los pares 1:2 (BLEU=0.19): el modelo no aprende a expandir un párrafo en dos.

---

## Datos del corpus

### Dataset combinado (`data/processed/`)

| Fichero | Pares | Fuentes | Sim. media |
|---|---|---|---|
| `pairs.jsonl` | 789 pares de párrafos | El Principito (383) + Pedro Saputo (406) | 0.762 |
| `sentence_pairs.jsonl` | 899 pares de frases | El Principito (443) + Pedro Saputo (456) | 0.770 |

Distribución de tipos de alineado en `pairs.jsonl`: 1:1 (59.8%), **1:2 (36.4%)**, 2:1 (3.8%). El alto porcentaje de 1:2 refleja el patrón de Pedro Saputo, donde un párrafo NORMAL se divide habitualmente en dos párrafos LF más cortos.

### Datos intermedios por fuente (`data/interim/`)

| Fichero | Páginas |
|---|---|
| `el_principito_LF.pages.jsonl` | 82 |
| `el_principito_NORMAL.pages.jsonl` | 99 |
| `pedro_saputo_LF.pages.jsonl` | 542 (3 volúmenes) |
| `pedro_saputo_NORMAL.pages.jsonl` | 237 |

---

## Requisitos

El proyecto está validado con Python 3.12 y PyTorch 2.10. Se recomienda instalar en un entorno conda limpio:

```bash
conda create -n tfg-lf python=3.12
conda activate tfg-lf
pip install -r requirements.txt
```

El fichero `requirements.txt` incluye la variante CPU de PyTorch por defecto. Para aprovechar la aceleración por GPU, reemplaza la línea de `torch` con la variante adecuada a tu versión de CUDA. Consulta [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) para seleccionar el comando correcto. Por ejemplo:

```bash
# CUDA 12.6
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
```

La disponibilidad de GPU puede verificarse con `00_sanity.ipynb`.

---

## Ejecución

Los notebooks deben ejecutarse en orden. Los notebooks 01–04 documentan el prototipo sobre *El Principito*; el notebook 05 genera el dataset de producción:

```bash
# 1. Verificar entorno (GPU/CUDA)
jupyter notebook notebooks/00_sanity.ipynb

# ── Notebooks 01–04: pipeline prototipo sobre El Principito ──
# 2. Extraer texto de los PDFs
jupyter notebook notebooks/01_extract_text.ipynb
# 3. Segmentar en párrafos y frases
jupyter notebook notebooks/02_build_dataset.ipynb
# 4. Alinear pares de párrafos
jupyter notebook notebooks/03_align.ipynb
# 5. Alinear pares de frases
jupyter notebook notebooks/04_align_sentences.ipynb

# ── Notebook 05: dataset de producción (ambas fuentes) ──
# 6. Pipeline modular: El Principito + Pedro Saputo
jupyter notebook notebooks/05_pipeline.ipynb

# ── Notebook 06: entrenamiento del modelo ──
# 7. Fine-tuning mT5-base con LoRA
jupyter notebook notebooks/06_train.ipynb

# ── Notebook 07: evaluación del modelo exportado ──
# 8. Evaluación completa sobre el conjunto de validación
jupyter notebook notebooks/07_evaluate.ipynb
```

> **Nota**: el notebook 05 sobreescribe `pairs.jsonl` y `sentence_pairs.jsonl`. Los notebooks 01–04 generan ficheros adicionales en `data/processed/` que no se sobreescriben.

---

## Descarga del modelo

El modelo exportado (~500 MB) no está incluido en el repositorio. Descárgalo desde Hugging Face Hub y colócalo en la ruta esperada:

```bash
# Con huggingface-cli (incluido en el paquete huggingface_hub)
huggingface-cli download YagoManV/simplificador-lf \
    --local-dir models/exported/simplificador_lf
```

Sin el modelo descargado, el notebook `07_evaluate.ipynb` y el módulo `src/inference/` no funcionarán. Los notebooks `01`–`06` no requieren el modelo.

---

## Referencias

- [Pautas de Lectura Fácil — AENOR UNE 153101:2018](https://www.une.org/encuentra-tu-norma/busca-tu-norma/norma?c=N0059081)
- [Inclusion Europe — Easy-to-Read Guidelines](https://www.inclusion-europe.eu/easy-to-read/)
- Hu et al. (2022) — [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- Xu et al. (2016) — [Optimizing Statistical Machine Translation for Text Simplification](https://aclanthology.org/Q16-1029/) (SARI)
- PyMuPDF: https://pymupdf.readthedocs.io/
