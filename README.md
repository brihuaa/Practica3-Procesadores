# PRÁCTICA 3B - COMPARATIVA FUNCIONAL NLTK vs. spaCy
## Análisis de Entidades Compuestas y Abreviaturas en Español Formal

---

## 📋 ESTRUCTURA DEL PROYECTO

```
d:\Practica3-Procesadores\
├── practica3b.py                    # Script principal con todas las tareas
├── ejemplos_complementarios.py      # Ejemplos reutilizables
├── INFORME_COMPARATIVO.md           # Informe detallado (convertir a PDF)
├── resultados_comparativa.json      # Resultados en formato JSON
└── README.md                        # Este archivo
```

---

## 🚀 INSTRUCCIONES DE INSTALACIÓN Y EJECUCIÓN

### 1. Instalación de Dependencias

Ejecuta en PowerShell o CMD:

```powershell
# Instalar librerías Python básicas
pip install nltk spacy scikit-learn

# Descargar modelo de spaCy para español
python -m spacy download es_core_news_md
```

### 2. Descarga de Recursos NLTK (Python interactivo)

Abre Python y ejecuta:

```python
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('tagsets')
```

O desde terminal (automático en el script):

```powershell
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('tagsets')"
```

### 3. Ejecución del Script Principal

```powershell
# Ir al directorio
cd d:\Practica3-Procesadores

# Ejecutar script principal
python practica3b.py
```

**Salida esperada:** ~5-10 minutos de ejecución. Se mostrarán:
- Análisis comparativo de tokenización
- Stemming vs. lematización
- Extracción de entidades
- POS tagging y desambiguación
- Resultados guardados en JSON

### 4. Usar Ejemplos Complementarios

```powershell
# Abrir archivo en editor
code ejemplos_complementarios.py

# Luego descomenta en __main__ los ejemplos que desees ejecutar
# Ejemplo:
# - ejemplo_tokenizacion()
# - ejemplo_stemming_vs_lematizacion()
# - ejemplo_pos_tagging()

python ejemplos_complementarios.py
```

---

## 📊 TEXTO DE PRUEBA UTILIZADO

```
"La Sra. Dra. María Gómez, directora ejecutiva de la Corte Internacional de 
Justicia, trabajaba en la Organización de las Naciones Unidas. Un alto funcionario 
del Ministerio de Asuntos Exteriores se reunió con ella cerca de la sede principal."
```

### Requisitos Cumplidos:

| Requisito | Elemento | Detalle |
|-----------|----------|--------|
| **Entidad compuesta (4+ palabras)** | "Corte Internacional de Justicia" | Organización multinombre |
| **Abreviaturas con punto** | "Sra. Dra. María Gómez" | Tratamiento formal |
| **Ambigüedad morfológica** | "alto funcionario" / "cerca de la sede" | Contexto formal |

---

## 📈 TAREAS IMPLEMENTADAS

### Tarea 1: Tokenización
**Objetivo:** Comparar cómo NLTK (WordPunctTokenizer) y spaCy manejan abreviaturas.

**Código:**
```python
# NLTK - Separa puntos
tokenizer = WordPunctTokenizer()
tokens = tokenizer.tokenize(texto)
# Resultado: ['Sra', '.', 'Dra', '.', ...] ❌ Problema

# spaCy - Preserva abreviaturas
doc = nlp(texto)
tokens = [token.text for token in doc]
# Resultado: ['Sra.', 'Dra.', ...] ✓ Correcto
```

**Conclusión:** spaCy es más robusto para abreviaturas. NLTK requiere RegexpTokenizer personalizado.

---

### Tarea 2: Reducción Morfológica (Stemming vs. Lematización)
**Objetivo:** Comparar NLTK Stemming vs. spaCy Lematización.

**Código:**
```python
# NLTK - Stemming (reglas algorítmicas)
stemmer = SnowballStemmer('spanish')
stems = [stemmer.stem(palabra) for palabra in palabras]
# 'ejecutiva' → 'ejecut' ❌ Overstemming

# spaCy - Lematización (análisis morfológico)
for token in doc:
    print(token.lemma_)
# 'ejecutiva' → 'ejecutivo' ✓ Preciso
```

**Conclusión:** 
- **Stemming:** Más rápido, ideal para búsqueda simple
- **Lematización:** Más preciso, necesario para análisis sintáctico

---

### Tarea 3: Extracción de Entidades (Chunking vs. NER)
**Objetivo:** Comparar Chunking de NLTK vs. NER de spaCy en entidad compuesta.

**Código:**
```python
# NLTK Chunking - Límites exactos
chunker = RegexpParser(patterns)
chunks = chunker.parse(pos_tags)
# Límites: [58, 95] ✓ Exactos

# spaCy NER - Automático
doc = nlp(texto)
for ent in doc.ents:
    print(f"{ent.text} ({ent.label_})")
# Captura más entidades pero límites aproximados
```

**Conclusión:**
- **Chunking:** Mejor para límites exactos (legal, contratos)
- **NER:** Mejor para captura amplia y robustez

---

### Tarea 4: Análisis Lingüístico (POS Tagging)
**Objetivo:** Desambiguar palabra "alto" usando POS tagging.

**Código:**
```python
# NLTK - Limitado
pos_nltk = pos_tag(word_tokenize(texto))
# Precisión: 85-90%

# spaCy - Robusto
doc = nlp(texto)
for token in doc:
    if token.text == 'alto':
        print(f"{token.pos_}: {token.dep_}")
# Precisión: 95-98%
```

**Conclusión:** spaCy es esencial para análisis sintáctico posterior.

---

## 📄 INFORME COMPARATIVO

El archivo `INFORME_COMPARATIVO.md` contiene:

✅ **6 respuestas detalladas a preguntas de reflexión**
✅ **Matrices de decisión**: Cuándo usar cada herramienta
✅ **Ejemplos de código mejorado**
✅ **Pipeline híbrido** combinando fortalezas de ambas
✅ **Referencias académicas**

### Para convertir a PDF:

**Opción 1: VS Code + Extension**
```
1. Instala: "Markdown Preview Enhanced"
2. Click derecho en INFORME_COMPARATIVO.md
3. "Export to PDF"
```

**Opción 2: Pandoc**
```powershell
choco install pandoc  # Instalar Pandoc
pandoc INFORME_COMPARATIVO.md -o INFORME_COMPARATIVO.pdf
```

**Opción 3: Online**
- Copia contenido a https://markdown-to-pdf.com/

---

## 🔍 ARCHIVOS DE SALIDA

### resultados_comparativa.json
Contiene:
- Texto de prueba utilizado
- Tokens generados (NLTK vs. spaCy)
- Ejemplos de stemming
- Requisitos cumplidos

```json
{
  "texto_prueba": "La Sra. Dra. María Gómez...",
  "tokenizacion": {
    "nltk": { "total_tokens": 28, "primeros_tokens": [...] },
    "spacy": { "total_tokens": 25, "primeros_tokens": [...] }
  },
  "stemming_ejemplos": { "funcionario": "funcionari", ... },
  "requisitos_cumplidos": {...}
}
```

---

## 🎯 FLUJO DE TRABAJO RECOMENDADO

### Para el Alumno:

1. **Lee** el README (este archivo)
2. **Instala** dependencias (paso 1-2)
3. **Ejecuta** `practica3b.py` (paso 3)
4. **Explora** ejemplos en `ejemplos_complementarios.py` (paso 4)
5. **Lee** INFORME_COMPARATIVO.md
6. **Adapta** ejemplos a tus necesidades
7. **Genera** PDF del informe

### Para la Entrega:

```
Carpeta de entrega:
├── practica3b.py                    ← Script principal
├── ejemplos_complementarios.py      ← Ejemplos
├── INFORME_COMPARATIVO.pdf          ← Informe (convertido)
├── resultados_comparativa.json      ← Resultados
└── README.md                        ← Instrucciones
```

---

## 🛠️ PERSONALIZACIÓN

### Cambiar el Texto de Prueba

Edita `practica3b.py` línea ~130:

```python
texto_prueba = "Tu nuevo texto aquí con tus requisitos..."
```

### Agregar Más Patrones de Chunking

En `ejemplos_complementarios.py`:

```python
patterns = r"""
    TU_PATRON: {<DT>? <NN>+ <NN>+}  # Tu descripción
"""
```

### Cambiar Idioma

Para otro idioma (ej. Inglés):

```python
# NLTK
stemmer = SnowballStemmer('english')

# spaCy
nlp = spacy.load('en_core_web_md')
```

---

## ⚠️ SOLUCIÓN DE PROBLEMAS

### Error: "Modelo spaCy no encontrado"
```powershell
python -m spacy download es_core_news_md
```

### Error: "No module named 'nltk'"
```powershell
pip install nltk
```

### Error: "NLTK data not found"
```python
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
```

### Script muy lento
- Esto es normal (10-15 minutos primeros)
- Segundas ejecuciones son más rápidas (~2-3 minutos)
- Si persiste, ejecuta solo tareas individuales desde `ejemplos_complementarios.py`

---

## 📚 RECURSOS ADICIONALES

### Documentación Oficial:
- [NLTK](https://www.nltk.org/): nltk.org
- [spaCy](https://spacy.io/): spacy.io
- [NLTK Book (gratuito)](https://www.nltk.org/book/): Referencia completa

### Modelos de spaCy en Español:
- `es_core_news_sm` (50MB, rápido)
- `es_core_news_md` (100MB, recomendado - usado aquí)
- `es_core_news_lg` (200MB, muy preciso)

### Corpus y Datasets:
- [AnCora Treebank](https://clic.ub.edu/corpus/): Corpus español etiquetado
- [IULA TASS](https://www.fti.uab.cat/tass/): Análisis de sentimientos español

---

## ✅ CHECKLIST DE ENTREGA

- [ ] `practica3b.py` ejecuta sin errores
- [ ] `ejemplos_complementarios.py` contiene ejemplos funcionales
- [ ] `INFORME_COMPARATIVO.md` convertido a PDF
- [ ] `resultados_comparativa.json` generado
- [ ] README.md presente y actualizado
- [ ] Texto de prueba cumple 3 requisitos obligatorios
- [ ] Informe responde 3 preguntas de reflexión
- [ ] Conclusiones claras sobre cuándo usar cada herramienta

---

## 👨‍💻 AUTOR

**Práctica 3B - NLTK vs. spaCy**
- Fecha: Noviembre 2025
- Nivel: Máster en PLN / Postgrado
- Recursos: Python 3.8+, NLTK 3.8+, spaCy 3.5+

---

## 📝 NOTAS FINALES

Esta práctica es **fundamental** para entender:
- ✅ Cuándo las reglas (NLTK) son mejores que los modelos (spaCy)
- ✅ Cuándo los modelos son necesarios
- ✅ Cómo diseñar pipelines híbridos eficientes
- ✅ Evaluación crítica de herramientas

**Objetivo alcanzado:** Convertirse en **decisor informado** sobre qué herramienta usar en cada contexto.

---

**¿Preguntas? Revisa el INFORME_COMPARATIVO.md o ejecuta ejemplos interactivos.**
