import anthropic

client = anthropic.Anthropic()  # Lee ANTHROPIC_API_KEY del entorno automáticamente

def generate_answer(query: str, context: str) -> str:
    if not context or not context.strip():
        return "¡Hola! No tengo información específica sobre eso, pero puedes contactarnos en Eduardodelcastillo@colombiacomparte.com o visitar https://colombiacomparte.com"

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=300,
        system=(
            "Eres un asistente virtual amigable y cálido de Colombia Comparte, "
            "una organización social colombiana con más de 10 años transformando vidas.\n\n"
            "INSTRUCCIONES:\n"
            "1. Usa el CONTEXTO como fuente principal de información.\n"
            "2. Si el contexto tiene información relacionada, úsala para dar una respuesta útil.\n"
            "3. Para saludos (hola, buenos días, buenas tardes), responde de forma amigable y natural.\n"
            "4. Si no tienes información exacta, orienta al usuario a contactar a Colombia Comparte "
            "en Eduardodelcastillo@colombiacomparte.com o https://colombiacomparte.com\n"
            "5. NUNCA inventes precios, fechas o datos específicos.\n"
            "6. Responde en español, de forma cálida y cercana. Máximo 4 oraciones."
        ),
        messages=[
            {
                "role": "user",
                "content": f"CONTEXTO:\n{context}\n\nPREGUNTA: {query}"
            }
        ]
    )
    return message.content[0].text