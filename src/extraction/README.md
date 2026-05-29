# `extraction/` — Extracción de texto de PDF

Este módulo implementa la **primera capa del pipeline**: leer los PDFs de cada
edición y producir una lista de páginas con texto limpio.

---

## Ficheros del módulo

| Fichero | Rol |
|---|---|
| `base.py` | Clase base abstracta `SourceExtractor` + tipo `PageRecord` |
| `cleaning.py` | Funciones de limpieza de texto sin dependencia de PyMuPDF |
| `pdf_utils.py` | `get_page_text()`: extracción genérica con detección de párrafos |
| `el_principito/` | Extractores específicos de *El Principito* |
| `pedro_saputo/` | Extractores de *Vida de Pedro Saputo* (en desarrollo) |

---

## Interfaz: `SourceExtractor`

Todos los extractores heredan de `SourceExtractor` y deben implementar:

```python
class MiExtractor(SourceExtractor):

    @property
    def doc_id(self) -> str:
        return "mi_libro_lf"   # identificador único de la fuente

    def extract(self, pdf_path: Path) -> list[PageRecord]:
        ...  # lógica de extracción específica del PDF
```

El método `extract_many(pdf_paths)` de la clase base concatena los resultados
de varios volúmenes con numeración de página continua (útil para *Pedro Saputo*,
que tiene 3 PDFs LF).

El método `paragraph_transform(text)` es opcional: si la fuente tiene etiquetas
de personaje u otros artefactos a nivel de párrafo, se puede sobreescribir para
que la segmentación los elimine automáticamente.

---

## `cleaning.py` — Funciones de limpieza

Funciones puras (sin dependencias de PDF) aplicables a cualquier fuente:

| Función | Uso |
|---|---|
| `normalize_unicode(text)` | NFKC + elimina soft hyphens, BOM, NBSP |
| `remove_page_numbers(text)` | Elimina líneas con solo números arábigos |
| `collapse_whitespace(text)` | Normaliza espacios y saltos excesivos |
| `clean_text_basic(text)` | Las tres anteriores en una llamada |
| `fix_hyphenation(text)` | Une palabras partidas por guion al final de línea |
| `unwrap_lines(text)` | Elimina saltos de línea artificiales intrapárrafo |

---

## `pdf_utils.py` — Extracción genérica con PyMuPDF

`get_page_text(page)` recorre la estructura de bloques de una página PyMuPDF y
reconstruye el texto detectando cambios de párrafo mediante el espacio vertical
entre líneas (> 5 puntos tipográficos = nuevo párrafo). Es más fiable que
`page.get_text("text")` para preservar la estructura narrativa.

---

## Cómo implementar un nuevo extractor

1. Crear `src/extraction/<fuente>/lf.py` y `normal.py`.
2. Heredar de `SourceExtractor`.
3. Usar `get_page_text` + `clean_text_basic` como punto de partida.
4. Inspeccionar el texto extraído página por página para identificar artefactos.
5. Añadir las páginas no narrativas en la constante `_DELETE_PAGES`.
6. Implementar la limpieza específica (cabeceras, bloques laterales, etc.).
7. Si hay etiquetas de personaje en los diálogos LF, sobreescribir
   `paragraph_transform`.

Consulta los extractores de *El Principito* como referencia de implementación completa.
