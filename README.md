# Chatbot RAG — Colombia Comparte
**Electiva Machine Learning — 7° Semestre — Ingeniería de Sistemas**

Chatbot inteligente basado en arquitectura RAG (Retrieval-Augmented Generation) que responde preguntas sobre Colombia Comparte usando el modelo Qwen2.5-0.5B-Instruct.

---

## Arquitectura

```
Usuario → Embedding (sentence-transformers) → Búsqueda coseno (FAISS)
       → Contexto recuperado → Prompt → LLM (Qwen) → Respuesta
```

### Componentes
| Archivo | Rol |
|---------|-----|
| `app.py` | Servidor Flask con rutas `/` y `/chat` |
| `rag/embeddings.py` | Genera los embeddings y construye el índice FAISS |
| `rag/retriever.py` | Recupera los chunks más relevantes por similitud del coseno |
| `rag/generator.py` | Genera la respuesta con Qwen2.5-0.5B-Instruct |
| `rag/chatbot.py` | Orquesta el pipeline completo |
| `rag/index.faiss` | Índice vectorial persistido |
| `rag/docs.pkl` | Documentos/chunks guardados |

---

## Instalación

### 1. Instalar dependencias
```bash
pip install flask sentence-transformers faiss-cpu transformers torch numpy
```

### 2. Generar la base de conocimiento (solo la primera vez)
```bash
python3 rag/embeddings.py
```

### 3. Ejecutar el servidor
```bash
python3 app.py
```

### 4. Abrir en el navegador
```
http://127.0.0.1:5000/
```

---

## Stack tecnológico
- **Backend:** Python + Flask
- **Embeddings:** `sentence-transformers` (all-MiniLM-L6-v2)
- **Vector Store:** FAISS (IndexFlatIP — similitud del coseno)
- **LLM:** Qwen/Qwen2.5-0.5B-Instruct (HuggingFace)
- **Frontend:** HTML + CSS + JavaScript vanilla

---

## Cómo funciona el RAG

1. El usuario hace una pregunta en el chat web.
2. La pregunta se convierte en un vector (embedding).
3. FAISS busca los 3 chunks más similares en el índice (similitud del coseno).
4. Los chunks se pasan como contexto al LLM junto con la pregunta.
5. Qwen genera una respuesta basada **únicamente** en ese contexto.
6. Si no hay contexto relevante (score < 0.40), responde con un fallback.

---

## Preguntas de prueba recomendadas

| Tipo | Ejemplo |
|------|---------|
| ✅ Con contexto | ¿Qué es EDIFICA? |
| ✅ Con contexto | ¿Cómo nació Colombia Comparte? |
| ✅ Con contexto | ¿Cuántas familias han sido impactadas? |
| ✅ Con contexto | ¿Quiénes son los fundadores? |
| ⚠️ Sin contexto | ¿Cuánto cuesta el programa? |
| ⚠️ Fuera de dominio | ¿Qué es el clima en Marte? |

---

## Autores
Proyecto final — Electiva Machine Learning  
Colombia Comparte: [colombiacomparte.com](https://colombiacomparte.com)
