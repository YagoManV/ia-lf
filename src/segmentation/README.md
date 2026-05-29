# `segmentation/` — Segmentación en párrafos y frases

Este módulo implementa la **segunda capa del pipeline**: recibe texto plano
limpio (output de `extraction/`) y lo divide en unidades más pequeñas con
metadatos de trazabilidad.

Es completamente genérico: no hace suposiciones sobre la fuente del texto.

---

## Ficheros

| Fichero | Funciones principales |
|---|---|
| `paragraphs.py` | `split_paragraphs`, `normalize_text`, `build_paragraph_rows` |
| `sentences.py` | `split_sentences`, `build_sentence_rows` |

---

## `paragraphs.py`

### `normalize_text(text)`

Normaliza convenciones tipográficas sin alterar la estructura de párrafos:

- NBSP → espacio ASCII.
- Guiones de diálogo (`—`) seguidos de exactamente un espacio.
- Espacios y tabuladores múltiples colapsados a uno.
- Espacios antes de signos de puntuación eliminados.

### `build_paragraph_rows(raw_text, doc_name, text_transform=None)`

Función principal. Por cada párrafo:

1. `split_paragraphs` — divide por líneas en blanco.
2. `collapse_paragraph_lines` — colapsa saltos intrapárrafo en espacios.
3. `normalize_text` — normalización tipográfica.
4. `text_transform` (opcional) — transformación específica de la fuente
   (p. ej., `remove_dialogue_prefix` para El Principito LF). Se obtiene
   del método `paragraph_transform` del extractor.

**Salida:** lista de dicts `{doc, paragraph_id, text}`.

---

## `sentences.py`

### Regex de segmentación

```python
r'(?<=[.!?])\s+(?=(?:[A-ZÁÉÍÓÚÑ¿¡""""]|—))'
```

Corta donde hay un signo terminal seguido de una mayúscula, signo de apertura
o guión de diálogo. Los delimitadores no se consumen (lookahead + lookbehind).

**Limitación conocida:** no distingue abreviaturas (`"Sr."`, `"Dra."`) de
finales de frase reales. Aceptable para corpus pequeños.

### `build_sentence_rows(paragraph_rows)`

Añade `sentence_id` (índice base 0 dentro del párrafo) a cada frase.

**Salida:** lista de dicts `{doc, paragraph_id, sentence_id, text}`.

---

## Ejemplo de uso

```python
from src.segmentation.paragraphs import build_paragraph_rows
from src.segmentation.sentences import build_sentence_rows
from src.extraction.el_principito.lf import ElPrincipitoLFExtractor, remove_dialogue_prefix

extractor = ElPrincipitoLFExtractor()

# El text_transform se obtiene del extractor directamente
paragraphs = build_paragraph_rows(
    full_text,
    doc_name=extractor.doc_id,
    text_transform=extractor.paragraph_transform,
)
sentences = build_sentence_rows(paragraphs)

print(f"{len(paragraphs)} párrafos, {len(sentences)} frases")
```
