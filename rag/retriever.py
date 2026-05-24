from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# ── Cargar modelo y datos ─────────────────────────────────────────────
model = SentenceTransformer('all-MiniLM-L6-v2')

index = faiss.read_index("rag/index.faiss")

with open("rag/docs.pkl", "rb") as f:
    documents = pickle.load(f)

def retrieve_context(query, k=3, threshold=0.40):
    """
    Recupera los k fragmentos más relevantes para el query usando similitud del coseno.

    Args:
        query (str): La pregunta del usuario.
        k (int): Número de fragmentos a recuperar.
        threshold (float): Similitud mínima aceptable (0.0 a 1.0).
                           Fragmentos por debajo se descartan.

    Returns:
        list[str]: Lista de fragmentos relevantes. Vacía si no hay contexto suficiente.
    """
    # Convertir query a vector normalizado (para similitud del coseno)
    query_vec = model.encode([query])
    query_vec = query_vec / np.linalg.norm(query_vec, axis=1, keepdims=True)

    # Buscar los k más cercanos por producto punto (= coseno sobre vectores normalizados)
    scores, indices = index.search(np.array(query_vec), k)

    # Filtrar por umbral de calidad
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if score >= threshold and idx < len(documents):
            results.append(documents[idx])

    return results