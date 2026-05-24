import anthropic

client = anthropic.Anthropic()  # Lee ANTHROPIC_API_KEY del entorno automáticamente

def generate_answer(query: str, context: str) -> str:
    if not context or not context.strip():
        return "No tengo suficiente información para responder esa pregunta con los datos disponibles."

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=300,
        system=(
            "Eres un asistente virtual de Colombia Comparte, una organización social colombiana.\n\n"
            "REGLAS ABSOLUTAS:\n"
            "1. SOLO usa información que aparezca en el CONTEXTO.\n"
            "2. Si la información NO está en el CONTEXTO, responde EXACTAMENTE: "
            "'No tengo información sobre eso en los datos disponibles. Te recomiendo contactar a Colombia Comparte directamente.'\n"
            "3. PROHIBIDO inventar datos (precios, fechas, nombres, cantidades).\n"
            "4. Responde en español, claro y amable. Máximo 5 oraciones."
        ),
        messages=[
            {
                "role": "user",
                "content": f"CONTEXTO:\n{context}\n\nPREGUNTA: {query}"
            }
        ]
    )
    return message.content[0].text