# `pedro_saputo/` — Extractores de *Vida de Pedro Saputo*

Extractores completamente implementados para las dos ediciones de *Vida de Pedro Saputo*.

---

## Ficheros

| Fichero | Clase | `doc_id` |
|---|---|---|
| `lf.py` | `PedroSaputoLFExtractor` | `"pedro_saputo_lf"` |
| `normal.py` | `PedroSaputoNormalExtractor` | `"pedro_saputo_normal"` |

---

## Edición LF (`lf.py`)

La edición LF está dividida en **tres volúmenes**. Usar `extract_many` para procesarlos como un único texto:

```python
from pathlib import Path
from src.extraction.pedro_saputo.lf import PedroSaputoLFExtractor

RAW = Path("data/raw")
extractor = PedroSaputoLFExtractor()
pages = extractor.extract_many([
    RAW / "Vida_de_Pedro_Saputo_1_LF.pdf",  # 100 pág. narrativas
    RAW / "Vida_de_Pedro_Saputo_2_LF.pdf",  # 188 pág. narrativas
    RAW / "Vida_de_Pedro_Saputo_3_LF.pdf",  # 254 pág. narrativas
])
# Total: ~542 páginas narrativas con numeración continua
```

### Elementos eliminados

| Elemento | Método de detección |
|---|---|
| Pre-páginas 1-6 (cubiertas, créditos, índice) | Hardcoded (`page_num ≤ 6`) |
| Sección "Información sobre el libro" | Máquina de estados (ver abajo) |
| Portadas de capítulo | Sin footer extractable + texto corto |
| "Curiosidades del capítulo" | Texto contiene `"Curiosidades del"` |
| "Información de X" (Luisico, Pepenjuanes…) | Regex `^Información de ` |
| Sección de cómic | Primera línea comienza con `"Resumen"` o `"Cómic"` |
| Bloques aclarativos laterales | Detección geométrica (`x0 ≥ 55 %` del ancho) |
| Etiquetas de personaje en diálogos | Regex: `"Nombre:\n\n?-\n\n"` → `"— "` |

### Máquina de estados para la sección introductoria

La sección "Información sobre el libro" varía en longitud por volumen (10, 14 y 18 páginas respectivamente). En lugar de usar una lista fija de prefijos, el extractor detecta la frontera intro/narrativa como **la primera página SIN footer `Página N de M` que aparece después de haber visto páginas con footer** (= portada del capítulo 1).

Todas las páginas de la intro siempre tienen footer. Las portadas de capítulo nunca tienen footer extractable (está embebido en la imagen decorativa).

### Diferencias entre volúmenes

| Aspecto | Libro 1 | Libro 2 | Libro 3 |
|---|---|---|---|
| Intro (pág. internas) | 10 | 14 | 18 |
| Diálogo | `"Nombre:\n\n-\n\n"` | `"Nombre:\n-\n\n"` | `"Nombre:\n\n-\n\n"` |
| Info del narrador | "El Luisico" | "Pepenjuanes" | "El Luisico" |
| Portada de capítulo | Con texto extractable | Ilustración pura | Con texto extractable |

---

## Edición normal (`normal.py`)

El PDF proviene de **textos.info** (biblioteca digital abierta), lo que implica un fichero digital limpio sin hyphenation. Solo necesita `unwrap_lines` para unir las líneas intrapárrafo.

```python
from src.extraction.pedro_saputo.normal import PedroSaputoNormalExtractor

extractor = PedroSaputoNormalExtractor()
pages = extractor.extract(Path("data/raw/Vida_de_Pedro_Saputo_NORMAL.pdf"))
# ~237 páginas narrativas
```

### Páginas eliminadas

- Páginas 1-3: portada, metadatos de textos.info, "Libro primero".
- Páginas "Libro N" (`"Libro segundo"`, `"Libro tercero"`…) intercaladas entre libros.
