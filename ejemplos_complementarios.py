"""
GUÍA DE USO Y EJEMPLOS COMPLEMENTARIOS
Práctica 3B - NLTK vs. spaCy

Este archivo proporciona ejemplos reutilizables y guía de uso para cada técnica.
"""

# ============================================================================
# 1. TOKENIZACIÓN AVANZADA
# ============================================================================

def ejemplo_tokenizacion():
    """Ejemplos de diferentes estrategias de tokenización"""
    
    import nltk
    from nltk.tokenize import word_tokenize, WordPunctTokenizer, RegexpTokenizer
    
    texto = "La Sra. Dra. María Gómez trabajaba en la Corte Internacional de Justicia."
    
    print("=" * 70)
    print("EJEMPLOS DE TOKENIZACIÓN")
    print("=" * 70)
    
    # 1. word_tokenize (NLTK estándar)
    print("\n1. word_tokenize (más conservador):")
    tokens = word_tokenize(texto)
    print(f"   Tokens: {tokens}")
    
    # 2. WordPunctTokenizer (separa puntuación)
    print("\n2. WordPunctTokenizer (separa todos los puntos):")
    tokenizer = WordPunctTokenizer()
    tokens = tokenizer.tokenize(texto)
    print(f"   Tokens: {tokens}")
    
    # 3. RegexpTokenizer (personalizado para abreviaturas)
    print("\n3. RegexpTokenizer PERSONALIZADO (preserva abreviaturas):")
    regex = r"\b(?:Sra|Sr|Dr|Dra|Prof|Rev|etc)\.|([a-záéíóúñ]+|[A-ZÁÉÍÓÚÑ]+)\b|[.!?;,]"
    tokenizer = RegexpTokenizer(regex)
    tokens = tokenizer.tokenize(texto)
    print(f"   Tokens: {tokens}")
    print(f"   ✓ Nota: 'Sra.' mantenido como unidad")


def ejemplo_spacy_tokenization():
    """Tokenización con spaCy"""
    
    import spacy
    
    nlp = spacy.load('es_core_news_md')
    texto = "La Sra. Dra. María Gómez trabajaba en la Corte Internacional de Justicia."
    
    doc = nlp(texto)
    
    print("\n" + "=" * 70)
    print("TOKENIZACIÓN CON SPACY")
    print("=" * 70)
    
    print(f"\nTokens: {[token.text for token in doc]}")
    print(f"\nDetalles:")
    print(f"{'Token':<15} {'Lemma':<15} {'POS':<10} {'Tag':<10}")
    print("-" * 50)
    for token in doc[:10]:  # Primeros 10
        print(f"{token.text:<15} {token.lemma_:<15} {token.pos_:<10} {token.tag_:<10}")


# ============================================================================
# 2. STEMMING Y LEMATIZACIÓN
# ============================================================================

def ejemplo_stemming_vs_lematizacion():
    """Comparar stemming (NLTK) vs lematización (spaCy)"""
    
    import nltk
    from nltk.stem.snowball import SnowballStemmer
    import spacy
    
    print("\n" + "=" * 70)
    print("STEMMING vs LEMATIZACIÓN")
    print("=" * 70)
    
    # Palabras de prueba
    palabras = [
        'funcionarios', 'directoras', 'ejecutivas', 
        'trabajaban', 'reunieron', 'viajaban',
        'cortes', 'justicia', 'internacional'
    ]
    
    # NLTK Stemming
    print("\nNLTK STEMMING (Snowball):")
    stemmer = SnowballStemmer('spanish')
    print(f"{'Palabra':<15} {'Stem':<15} {'Cambio'}")
    print("-" * 45)
    for palabra in palabras:
        stem = stemmer.stem(palabra)
        cambio = "N/A" if palabra == stem else "Sí"
        print(f"{palabra:<15} {stem:<15} {cambio}")
    
    # spaCy Lematización
    print("\nSPACY LEMATIZACIÓN (Modelo neural):")
    nlp = spacy.load('es_core_news_md')
    print(f"{'Palabra':<15} {'Lema':<15} {'POS':<10}")
    print("-" * 40)
    for palabra in palabras:
        doc = nlp(palabra)
        token = doc[0]
        print(f"{palabra:<15} {token.lemma_:<15} {token.pos_:<10}")


def crear_diccionario_frecuencias():
    """Crear diccionario de frecuencias con stemming/lematización"""
    
    from nltk.stem.snowball import SnowballStemmer
    from collections import Counter
    import spacy
    
    texto = """
    Los funcionarios de la Corte Internacional trabajaban diariamente.
    Las funcionarias directoras ejecutivas se reunieron con los funcionarios.
    El funcionario principal revisó los documentos judiciales.
    """
    
    print("\n" + "=" * 70)
    print("ANÁLISIS DE FRECUENCIAS CON REDUCCIÓN MORFOLÓGICA")
    print("=" * 70)
    
    # Con Stemming
    print("\nCon STEMMING (NLTK):")
    stemmer = SnowballStemmer('spanish')
    from nltk.tokenize import word_tokenize
    tokens = word_tokenize(texto.lower())
    stems = [stemmer.stem(t) for t in tokens if t.isalpha()]
    frecuencias_stem = Counter(stems)
    print(f"Palabras únicas: {len(set(stems))}")
    print(f"Top 5: {frecuencias_stem.most_common(5)}")
    
    # Con Lematización
    print("\nCon LEMATIZACIÓN (spaCy):")
    nlp = spacy.load('es_core_news_md')
    doc = nlp(texto.lower())
    lemmas = [token.lemma_ for token in doc if token.is_alpha]
    frecuencias_lemma = Counter(lemmas)
    print(f"Palabras únicas: {len(set(lemmas))}")
    print(f"Top 5: {frecuencias_lemma.most_common(5)}")


# ============================================================================
# 3. EXTRACCIÓN DE ENTIDADES - CHUNKING
# ============================================================================

def ejemplo_chunking_basico():
    """Ejemplo básico de chunking con NLTK"""
    
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.tag import pos_tag
    from nltk.chunk import RegexpParser
    
    texto = "La Sra. Dra. María Gómez es directora de la Corte Internacional de Justicia."
    
    print("\n" + "=" * 70)
    print("CHUNKING CON NLTK")
    print("=" * 70)
    
    # Step 1: Tokenize
    tokens = word_tokenize(texto)
    print(f"\nTokens: {tokens}")
    
    # Step 2: POS tag
    pos_tags = pos_tag(tokens)
    print(f"\nPOS tags (primeros 10): {pos_tags[:10]}")
    
    # Step 3: Definir patrones de chunks
    patterns = r"""
        NP: {<DT>? <AJ>* <NN>+}              # Sintagma nominal
        PERSON: {<NN>+ <NN>+}                # Nombres de personas
        ORG: {<NN>+ <NN>+ <NN>+ <NN>+}      # Organizaciones (4+ palabras)
    """
    
    # Step 4: Crear chunker y aplicar
    chunker = RegexpParser(patterns)
    chunks = chunker.parse(pos_tags)
    
    print(f"\nChunks extraídos:")
    chunks.pretty_print()
    
    # Acceder a chunks programáticamente
    print(f"\nIterando sobre chunks:")
    for subtree in chunks.subtrees():
        if subtree.label() in ['NP', 'PERSON', 'ORG']:
            entities = [word for word, pos in subtree.leaves()]
            print(f"   [{subtree.label()}] {' '.join(entities)}")


def disenar_chunker_personalizado():
    """Diseñar chunker personalizado para casos de uso específicos"""
    
    from nltk.chunk import RegexpParser
    from nltk.tokenize import word_tokenize
    from nltk.tag import pos_tag
    
    print("\n" + "=" * 70)
    print("DISEÑO DE CHUNKER PERSONALIZADO")
    print("=" * 70)
    
    # Texto desafiante
    textos = [
        "El Ministerio de Asuntos Exteriores se reunió con el Director General.",
        "La Corte Suprema Internacional pronunció su fallo.",
        "La Organización de las Naciones Unidas es importante."
    ]
    
    # Patrones personalizados para español formal
    patterns = r"""
        # Ministerios y organismos (4+ palabras)
        MIN_ORG: {<NN> <ADP> <AJ>* <NN>+ <ADP> <NN>+}
        
        # Órganos judiciales (2-3 palabras)
        COURT: {<AJ>* <NN>+ <AJ>* <NN>+}
        
        # Organizaciones internacionales
        INTORG: {<NN>+ <ADP> <DT>? <AJ>* <NN>+ <ADP> <NN>+}
        
        # Títulos y cargos
        TITLE: {<NN> <AJ>+}
    """
    
    chunker = RegexpParser(patterns)
    
    for texto in textos:
        print(f"\nTexto: {texto}")
        tokens = word_tokenize(texto)
        pos_tags = pos_tag(tokens)
        chunks = chunker.parse(pos_tags)
        
        for subtree in chunks.subtrees():
            if subtree.label() in ['MIN_ORG', 'COURT', 'INTORG', 'TITLE']:
                entities = [word for word, pos in subtree.leaves()]
                print(f"  [{subtree.label()}] {' '.join(entities)}")


# ============================================================================
# 4. NAMED ENTITY RECOGNITION (NER)
# ============================================================================

def ejemplo_ner_spacy():
    """Named Entity Recognition con spaCy"""
    
    import spacy
    
    nlp = spacy.load('es_core_news_md')
    
    textos = [
        "La Sra. Dra. María Gómez trabaja en la Corte Internacional de Justicia.",
        "El Ministerio de Asuntos Exteriores colabora con la ONU.",
        "Alicante es una ciudad importante en España."
    ]
    
    print("\n" + "=" * 70)
    print("NAMED ENTITY RECOGNITION CON SPACY")
    print("=" * 70)
    
    for texto in textos:
        print(f"\nTexto: {texto}")
        doc = nlp(texto)
        
        if doc.ents:
            print(f"{'Entidad':<40} {'Etiqueta':<10} {'Posición'}")
            print("-" * 60)
            for ent in doc.ents:
                print(f"{ent.text:<40} {ent.label_:<10} ({ent.start_char}, {ent.end_char})")
        else:
            print("  (No se detectaron entidades)")


def visualizar_entidades_spacy():
    """Visualizar entidades reconocidas (requiere displacy)"""
    
    import spacy
    from spacy import displacy
    
    nlp = spacy.load('es_core_news_md')
    
    texto = "La Corte Internacional de Justicia se reunió con el Ministerio de Asuntos Exteriores."
    doc = nlp(texto)
    
    print("\n" + "=" * 70)
    print("VISUALIZACIÓN DE ENTIDADES")
    print("=" * 70)
    
    # Generar HTML
    html = displacy.render(doc, style="ent", manual=False)
    print("\nHTML generado (salida en navigador si se ejecuta en Jupyter):")
    print(html[:200] + "...")  # Mostrar primeros 200 chars
    
    # Guardarlo en archivo
    with open('entidades.html', 'w', encoding='utf-8') as f:
        f.write(html)
    print("\nArchivo guardado: entidades.html")


# ============================================================================
# 5. POS TAGGING Y ANÁLISIS LINGÜÍSTICO
# ============================================================================

def ejemplo_pos_tagging():
    """POS tagging con NLTK y spaCy"""
    
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.tag import pos_tag
    import spacy
    
    texto = "Un alto funcionario de la Corte se reunió con directoras ejecutivas."
    
    print("\n" + "=" * 70)
    print("POS TAGGING - NLTK vs SPACY")
    print("=" * 70)
    
    # NLTK
    print("\nNLTK:")
    tokens = word_tokenize(texto)
    nltk_tags = pos_tag(tokens)
    print(f"{'Token':<20} {'Tag NLTK':<10}")
    print("-" * 30)
    for token, tag in nltk_tags[:10]:
        print(f"{token:<20} {tag:<10}")
    
    # spaCy
    print("\nspaCy:")
    nlp = spacy.load('es_core_news_md')
    doc = nlp(texto)
    print(f"{'Token':<20} {'POS':<10} {'Tag':<10} {'Lema':<15}")
    print("-" * 55)
    for token in list(doc)[:10]:
        print(f"{token.text:<20} {token.pos_:<10} {token.tag_:<10} {token.lemma_:<15}")


def analizar_palabra_ambigua():
    """Analizar desambiguación de palabras ambiguas"""
    
    import spacy
    
    nlp = spacy.load('es_core_news_md')
    
    contextos = [
        "Un alto funcionario del Estado.",
        "El edificio es muy alto.",
        "Hizo alto en el camino.",
        "La voz alta se escuchaba.",
    ]
    
    print("\n" + "=" * 70)
    print("ANÁLISIS DE PALABRA AMBIGUA: 'alto'")
    print("=" * 70)
    
    for ctx in contextos:
        doc = nlp(ctx)
        print(f"\nContexto: {ctx}")
        for token in doc:
            if token.text.lower() == 'alto':
                print(f"  → POS: {token.pos_}")
                print(f"  → Tag: {token.tag_}")
                print(f"  → Lema: {token.lemma_}")
                print(f"  → Dependencia: {token.dep_}")
                print(f"  → Depende de: {token.head.text}")


def analizar_dependencias_sintacticas():
    """Análisis de dependencias sintácticas con spaCy"""
    
    import spacy
    
    nlp = spacy.load('es_core_news_md')
    
    texto = "La directora ejecutiva de la Corte se reunió con los funcionarios."
    doc = nlp(texto)
    
    print("\n" + "=" * 70)
    print("ANÁLISIS DE DEPENDENCIAS SINTÁCTICAS")
    print("=" * 70)
    
    print(f"\nTexto: {texto}")
    print(f"\n{'Token':<15} {'POS':<10} {'Dependencia':<15} {'Depende de':<15}")
    print("-" * 55)
    for token in doc:
        print(f"{token.text:<15} {token.pos_:<10} {token.dep_:<15} {token.head.text:<15}")
    
    # Generar árbol ASCII (simple)
    print(f"\nÁrbol de dependencias simplificado:")
    for token in doc:
        if token.head == token:
            # Es raíz
            print(f"  {token.text} (RAÍZ)")
            for child in token.children:
                print(f"    └─ {child.text} ({child.dep_})")


# ============================================================================
# 6. PIPELINE HÍBRIDO
# ============================================================================

class PipelineHibridoNLTKSpacy:
    """Pipeline que combina NLTK y spaCy de forma óptima"""
    
    def __init__(self):
        import nltk
        from nltk.tokenize import RegexpTokenizer
        from nltk.stem.snowball import SnowballStemmer
        import spacy
        
        # NLTK components
        self.tokenizer = RegexpTokenizer(r"\b(?:Sra|Sr|Dr|Dra|Prof)\.|([a-záéíóúñ]+|[A-ZÁÉÍÓÚÑ]+)\b|[.!?;,]")
        self.stemmer = SnowballStemmer('spanish')
        
        # spaCy components
        self.nlp = spacy.load('es_core_news_md')
    
    def procesar(self, texto):
        """Procesar texto con pipeline híbrido"""
        
        # 1. Tokenización personalizada (NLTK)
        tokens = self.tokenizer.tokenize(texto)
        
        # 2. Procesamiento lingüístico (spaCy)
        doc = self.nlp(texto)
        
        # 3. Compilar información
        resultado = {
            'texto_original': texto,
            'tokens': tokens,
            'pos_tags': [(t.text, t.pos_) for t in doc],
            'entidades': [(e.text, e.label_) for e in doc.ents],
            'lemmas': [(t.text, t.lemma_) for t in doc],
            'stems': [(t.text, self.stemmer.stem(t.text.lower())) for t in doc if t.is_alpha],
            'dependencias': [(t.text, t.dep_, t.head.text) for t in doc]
        }
        
        return resultado
    
    def generar_reporte(self, resultado):
        """Generar reporte de análisis"""
        
        print("\n" + "=" * 70)
        print("REPORTE DE ANÁLISIS - PIPELINE HÍBRIDO")
        print("=" * 70)
        
        print(f"\nTexto: {resultado['texto_original']}")
        
        print(f"\n1. TOKENIZACIÓN (NLTK):")
        print(f"   Total tokens: {len(resultado['tokens'])}")
        print(f"   Tokens: {resultado['tokens'][:15]}")
        
        print(f"\n2. POS TAGS (spaCy):")
        print(f"   {'Token':<15} {'POS':<10}")
        for token, pos in resultado['pos_tags'][:10]:
            print(f"   {token:<15} {pos:<10}")
        
        print(f"\n3. ENTIDADES RECONOCIDAS (spaCy NER):")
        if resultado['entidades']:
            for texto_ent, label in resultado['entidades']:
                print(f"   [{label}] {texto_ent}")
        else:
            print("   (Ninguna)")
        
        print(f"\n4. LEMAS (spaCy):")
        print(f"   {'Palabra':<15} {'Lema':<15}")
        for token, lemma in resultado['lemmas'][:8]:
            print(f"   {token:<15} {lemma:<15}")


# ============================================================================
# MAIN - Ejecutar todos los ejemplos
# ============================================================================

if __name__ == "__main__":
    print("""
    GUÍA DE EJEMPLOS - NLTK vs. spaCy
    ==================================
    
    Este script contiene múltiples ejemplos de uso.
    Descomenta las líneas que desees ejecutar.
    """)
    
    # Descomenta para ejecutar:
    
    # ejemplo_tokenizacion()
    # ejemplo_spacy_tokenization()
    # ejemplo_stemming_vs_lematizacion()
    # crear_diccionario_frecuencias()
    # ejemplo_chunking_basico()
    # disenar_chunker_personalizado()
    # ejemplo_ner_spacy()
    # ejemplo_pos_tagging()
    # analizar_palabra_ambigua()
    # analizar_dependencias_sintacticas()
    
    # # Pipeline híbrido
    # pipeline = PipelineHibridoNLTKSpacy()
    # resultado = pipeline.procesar("La Sra. Dra. María Gómez es directora de la Corte.")
    # pipeline.generar_reporte(resultado)
    
    print("✓ Módulo cargado correctamente. Descomenta ejemplos para ejecutarlos.")
