from rag.retriever import retrieve_context
from rag.generator import generate_answer

def chatbot(query):
    """
    Pipeline completo del chatbot RAG:
    query → retrieve_context → generate_answer → respuesta
    """
    chunks = retrieve_context(query)

    if not chunks:
        return "No tengo suficiente información para responder esa pregunta con los datos disponibles."

    # Unir los chunks en un solo bloque de contexto para el LLM
    context = "\n\n".join(chunks)

    answer = generate_answer(query, context)

    return answer