# `el_principito/` — Extractores de *El Principito*

Extractores completamente implementados para las dos ediciones de *El Principito*
que forman el corpus original del proyecto.

---

## Ficheros

| Fichero | Clase | `doc_id` |
|---|---|---|
| `lf.py` | `ElPrincipitoLFExtractor` | `"el_principito_lf"` |
| `normal.py` | `ElPrincipitoNormalExtractor` | `"el_principito_normal"` |

---

## Edición LF (`lf.py`)

La edición LF tiene tres elementos que deben eliminarse antes del alineado:

### 1. Portadas de sección

Páginas con estructura fija `"Parte N:\nTítulo\nSección A\nSección B…"`.
Se detectan por regex y se saltan completamente. Los títulos de sección se
extraen para eliminarlos también cuando aparecen al inicio de la primera
página narrativa de cada sección.

### 2. Bloques aclarativos laterales

Cajas de vocabulario en el margen derecho (p. ej., "Un baobab es…"). Se
detectan geométricamente: `x0 ≥ 55 % del ancho de página` y `ancho ≤ 40 %`.

PyMuPDF a veces agrupa en un mismo bloque líneas de columnas distintas.
`_get_subblocks()` las subdivide agrupando por coordenada `x0` con una
tolerancia de 15 puntos.

### 3. Etiquetas de personaje en diálogos

La edición usa `"principito — texto"` en lugar del estándar `"— texto"`. La
función `remove_dialogue_prefix()` elimina el prefijo mediante regex:

```python
r"^(?:[a-záéíóúñ]+ )*[a-záéíóúñ]+ — "
```

Cubre prefijos de una o varias palabras en minúscula (incluyendo `"hombre de
negocios — "`). Se expone como `paragraph_transform` del extractor y se llama
automáticamente durante la segmentación.

### Páginas eliminadas

```python
_LF_DELETE_PAGES = {1, 2, 3, 4, 5, 6, 96}  # portada, créditos, índice
```

---

## Edición normal (`normal.py`)

Artefactos específicos de esta edición:

| Artefacto | Solución |
|---|---|
| Hyphenation (`"cons-\ntrictora"`) | `fix_hyphenation()` antes del unwrap |
| Line wrapping (saltos intrapárrafo) | `unwrap_lines()` |
| Cabeceras `"El Principito"` / `"Antoine de Saint-Exupéry"` | Regex de eliminación |
| Numeración romana de capítulos (I, II, III…) | Regex `_ROMAN_LINE` |

### Páginas eliminadas

```python
_NORMAL_DELETE_PAGES = {4, 5, 7, 8, 9, 118, 120}  # portada, créditos, índice
```

---

## Uso

```python
from pathlib import Path
from src.extraction.el_principito.lf import ElPrincipitoLFExtractor
from src.extraction.el_principito.normal import ElPrincipitoNormalExtractor

lf_ext = ElPrincipitoLFExtractor()
lf_pages = lf_ext.extract(Path("data/raw/el_principito_LF.pdf"))

normal_ext = ElPrincipitoNormalExtractor()
normal_pages = normal_ext.extract(Path("data/raw/el_principito_NORMAL.pdf"))

print(f"LF: {len(lf_pages)} páginas | NORMAL: {len(normal_pages)} páginas")
```
