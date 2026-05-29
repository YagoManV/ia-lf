# `alignment/` — Alineado semántico y filtrado

Este módulo implementa la **tercera capa del pipeline**: a partir de los
párrafos y frases segmentados, construye pares paralelos NORMAL ↔ LF mediante
embeddings semánticos y programación dinámica.

---

## Ficheros

| Fichero | Contenido |
|---|---|
| `embedder.py` | Clase `Embedder`: codificación semántica con caché en disco |
| `aligner.py` | `align_paragraphs` (NW estándar) + `align_sentences_in_pair` (NW extendido) |
| `filters.py` | `filter_pairs` + `filter_sentence_pairs` |

---

## `embedder.py` — Clase `Embedder`

Encapsula `sentence-transformers` con caché automático en disco para evitar
recomputar embeddings en ejecuciones repetidas.

```python
embedder = Embedder(
    model_name="paraphrase-multilingual-mpnet-base-v2",
    cache_dir=Path("data/interim/embeddings"),
)

# Codifica y guarda en caché
embs = embedder.encode(texts, cache_key="el_principito_lf_paragraphs")

# Diccionario texto → embedding (útil para frases)
lookup = embedder.encode_lookup(sentence_texts, cache_key="el_principito_sentences")
```

El caché se invalida automáticamente si la lista de textos cambia (el fichero
de textos del caché se compara con la lista actual).

---

## `aligner.py` — Algoritmos de alineado

Ambas funciones usan el mismo DP extendido con tres tipos de correspondencia:

| Tipo | Descripción |
|---|---|
| `1:1` | Una unidad NORMAL ↔ una unidad LF (correspondencia directa) |
| `1:2` | Una unidad NORMAL → dos unidades LF consecutivas (la edición LF divide en dos) |
| `2:1` | Dos unidades NORMAL → una unidad LF (la edición LF condensa en una) |

La similitud de `1:2` y `2:1` se calcula entre un embedding individual y el
embedding medio normalizado de los dos embeddings a combinar.

### `align_paragraphs` — NW extendido (1:1, 1:2, 2:1) a nivel de libro

Construye matrices de similitud coseno globales y encuentra el alineado
monotónico óptimo entre todas las listas de párrafos. Crucial para ediciones
LF con ratio paragráfico muy diferente al de la edición normal (p. ej. Pedro
Saputo, donde la edición LF tiene ~4× más párrafos que la normal): el tipo
`1:2` (un párrafo NORMAL → dos párrafos LF) captura directamente este patrón
sin necesidad de preprocesar ni fusionar párrafos artificialmente.

Con `gap_penalty=0.0` los párrafos sin correspondencia se saltan sin
penalización.

**Complejidad:** O(n_lf × n_normal) en tiempo y espacio.

### `align_sentences_in_pair` — NW extendido (1:1, 1:2, 2:1) a nivel de par

Opera dentro de un par de párrafos ya alineado. Mismos tipos que
`align_paragraphs`, pero aplicados a frases individuales.

---

## `filters.py` — Filtros de calidad

### `filter_pairs(pairs, threshold=0.58)`

Descarta pares de párrafos con similitud coseno inferior al umbral.

### `filter_sentence_pairs(pairs, threshold=0.62, min_words=5)`

Aplica dos filtros en cascada:
1. Similitud < umbral → descartado.
2. **Ambos** lados < `min_words` palabras → descartado (par trivial/copia directa).

Los pares donde solo **un** lado es corto (condensación o expansión real) se conservan.

---

## Umbrales por defecto

Los valores por defecto de `filters.py` (0.6 para ambos umbrales) son un punto de partida conservador. Los notebooks de *El Principito* usaron valores más ajustados obtenidos empíricamente (0.58 para párrafos, 0.62 para frases). Se recomienda ajustar por fuente según el análisis de la distribución de similitudes.

| Umbral | Valor actual en código | Valor empírico El Principito |
|---|---|---|
| `paragraph_threshold` | 0.6 | 0.58 |
| `sentence_threshold` | 0.6 | 0.62 |
| `min_words` | 5 | 5 |

Al añadir nuevos corpus, revisar la distribución de similitudes (histogramas en el notebook 03/04) antes de fijar los umbrales definitivos.
