from rag.retriever import retrieve_context
from rag.generator import generate_answer

SALUDOS = ["hola", "buenos días", "buenos dias", "buenas tardes", "buenas noches", "buenas", "info", "ayuda","quienes son"]

def chatbot(query):
    # Detectar saludos simples
    if query.strip().lower() in SALUDOS:
        return "¡Hola! Bienvenido a Colombia Comparte 😊 ¿En qué puedo ayudarte hoy?"

    chunks = retrieve_context(query)

    if not chunks:
        return "No tengo información específica sobre eso, pero puedes visitar https://colombiacomparte.com"
    
    # Unir los chunks en un solo bloque de contexto para el LLM
    context = "\n\n".join(chunks)

    answer = generate_answer(query, context)

    return answer