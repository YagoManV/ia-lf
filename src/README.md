# `src/` — Código fuente modular del pipeline LF

Este directorio contiene el código de producción del proyecto, organizado en
capas independientes. Cada capa tiene su propia documentación en el
`README.md` de su subdirectorio.

---

## Arquitectura por capas

```
src/
├── extraction/          # Capa 1 — Extracción de texto de PDF (por fuente)
├── segmentation/        # Capa 2 — Segmentación genérica en párrafos/frases
├── alignment/           # Capa 3 — Alineado semántico y filtrado
├── training/            # Capa 4 — Fine-tuning con LoRA (TrainingConfig, SimplificationDataset, SARI, train_model)
├── inference/           # Capa 5 — Wrapper de inferencia (InferenceConfig, LFSimplifier)
├── pipeline.py          # Orquestador: conecta las capas 1–3
└── io.py                # Utilidades de lectura/escritura JSONL
```

### Principio de diseño

- **La extracción es específica de cada fuente** (`extraction/<fuente>/`): cada libro
  tiene su propio extractor porque cada PDF tiene artefactos distintos (cabeceras,
  bloques laterales, hyphenation…).

- **La segmentación y el alineado son genéricos**: los módulos `segmentation/` y
  `alignment/` no saben nada del libro de origen. Operan sobre texto limpio y
  embeddings.

- **El único punto de contacto entre capas** es el `doc_id` del extractor (se
  propaga como campo `doc` en el JSONL) y el método `paragraph_transform`, que
  permite aplicar transformaciones específicas de la fuente durante la segmentación
  sin contaminar el código genérico.

---

## Flujo de datos

```
PDF  →  [extraction]  →  páginas (PageRecord)
     →  [segmentation]  →  párrafos JSONL  →  frases JSONL
     →  [alignment]  →  embeddings  →  pares alineados
     →  pairs.jsonl + sentence_pairs.jsonl
```

---

## Notas de implementación

Decisiones de diseño no obvias que afectan al comportamiento del sistema:

**`run_pipeline()` es aditivo.** Cada llamada añade pares al `pairs.jsonl` existente sin sobreescribir. Si se reprocesa el dataset desde cero, hay que borrar `data/processed/pairs.jsonl` y `sentence_pairs.jsonl` antes de las llamadas (el notebook 05 lo hace explícitamente).

**Embedder como singleton en Jupyter.** El `Embedder` debe inicializarse una sola vez y pasarse como parámetro a `run_pipeline(..., embedder=embedder)`. Crear una instancia nueva por cada llamada en un mismo kernel provoca `httpx.RuntimeError: Cannot send a request, as the client has been closed`.

**Gestión de VRAM durante el entrenamiento.** `train_model()` devuelve el modelo en CPU tras cada entrenamiento. El código que evalúa configuraciones en secuencia debe mover el modelo a GPU solo durante `generate_lf()` y devolverlo a CPU + llamar a `torch.cuda.empty_cache()` después. Esto permite entrenar tres configuraciones en secuencia con 8 GB de VRAM sin quedarse sin memoria.

**Checkpoint LoRA vs. modelo exportado.** Los checkpoints guardan solo los adaptadores (~14 MB por configuración). La exportación usa `merge_and_unload()` para producir un modelo regular compatible con `transformers` sin necesidad de `peft`.

**Carga diferida en `LFSimplifier`.** El modelo no se carga hasta la primera llamada a `simplify()` o `simplify_batch()`, de modo que crear la instancia al inicio del programa no incurre en el coste de carga (~2 s en GPU). `LFSimplifier.from_project_root(Path("."))` resuelve automáticamente la ruta del modelo exportado.

---

## Cómo añadir una nueva fuente de datos

1. Crear el directorio `src/extraction/<nueva_fuente>/`.
2. Implementar `lf.py` y `normal.py` heredando de `SourceExtractor`.
3. Ajustar `_LF_DELETE_PAGES` / `_NORMAL_DELETE_PAGES` con las páginas no narrativas.
4. Si la edición LF tiene prefijos de personaje en los diálogos, implementar
   `paragraph_transform` en el extractor LF.
5. Ejecutar el pipeline desde un notebook o script:

```python
from pathlib import Path
from src.extraction.<nueva_fuente>.lf import NuevaFuenteLFExtractor
from src.extraction.<nueva_fuente>.normal import NuevaFuenteNormalExtractor
from src.pipeline import PipelineConfig, run_pipeline

stats = run_pipeline(
    lf_extractor=NuevaFuenteLFExtractor(),
    normal_extractor=NuevaFuenteNormalExtractor(),
    lf_pdf_paths=[Path("data/raw/<nueva_fuente>_LF.pdf")],
    normal_pdf_paths=[Path("data/raw/<nueva_fuente>_NORMAL.pdf")],
    output_dir=Path("data/processed"),
    embed_cache_dir=Path("data/interim/embeddings"),
    config=PipelineConfig(),
    source_name="<nueva_fuente>",
)
print(stats)
```

---

## Uso con *El Principito* (fuente actual)

```python
from pathlib import Path
from src.extraction.el_principito.lf import ElPrincipitoLFExtractor
from src.extraction.el_principito.normal import ElPrincipitoNormalExtractor
from src.pipeline import PipelineConfig, run_pipeline

ROOT = Path(".")

run_pipeline(
    lf_extractor=ElPrincipitoLFExtractor(),
    normal_extractor=ElPrincipitoNormalExtractor(),
    lf_pdf_paths=[ROOT / "data/raw/el_principito_LF.pdf"],
    normal_pdf_paths=[ROOT / "data/raw/el_principito_NORMAL.pdf"],
    output_dir=ROOT / "data/processed",
    embed_cache_dir=ROOT / "data/interim/embeddings",
    source_name="el_principito",
)
```
