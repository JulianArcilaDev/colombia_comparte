from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# =====================================================
# BASE DE CONOCIMIENTO — Colombia Comparte
# Chunks divididos por tema, sin cortar ideas a la mitad
# =====================================================

documents = [

    # ── CHUNK 1: Qué es Colombia Comparte ──────────────────────────────
    """Colombia Comparte es una organización social autosostenible con más de 10 años de trayectoria.
    Su misión es impulsar el progreso humano y productivo dentro y fuera de la empresa.
    Cree en una verdad profunda: cuando una persona se transforma, su familia cambia.
    Y cuando las familias están bien, las empresas prosperan.
    Promueve el emprendimiento con propósito, el bienestar empresarial, la cultura organizacional,
    el liderazgo humano y la productividad sostenible.
    Cuenta con tres programas principales: EDIFICA, TOP SPEAKERS y NODUS.""",

    # ── CHUNK 2: Historia de Colombia Comparte ─────────────────────────
    """Colombia Comparte nació de una historia real de pérdida, fe y reconstrucción.
    Sus cofundadores, Carolina Ruiz Herrera y Eduardo Del Castillo, vivieron en carne propia
    lo que significa perderlo todo y aún así levantarse.
    Descubrieron algo poderoso: cuando una persona vuelve a sentirse productiva, vuelve a vivir.
    Guiados por Dios y por un profundo deseo de servir, crearon una organización para acompañar
    a quienes enfrentan la llamada pobreza oculta: personas y familias que, a pesar de su esfuerzo,
    vieron quebrarse su estabilidad emocional, económica y profesional.
    Durante 10 años, Colombia Comparte ha acompañado a miles de personas a reencontrar
    su propósito productivo y a reconstruir su vida desde el emprendimiento.""",

    # ── CHUNK 3: A quiénes acompañan (general) ─────────────────────────
    """En Colombia Comparte acompañamos a tres públicos principales:
    primero, a personas y familias en procesos de reconstrucción económica.
    Segundo, a emprendedores que quieren crear o fortalecer su negocio.
    Tercero, a empresas comprometidas con su gente.
    La llamada pobreza oculta o pobreza vergonzante no está en las calles.
    Vive en hogares donde un cambio inesperado —una quiebra, un despido, una enfermedad—
    desordena la vida y la autoestima. A estas familias les damos una oportunidad real
    para volver a levantarse, recuperar su productividad y reconstruir su futuro.""",

    # ── CHUNK 4: EDIFICA — descripción completa ────────────────────────
    """EDIFICA es el Programa de Altos Estudios en Emprendimiento de Colombia Comparte.
    Es el corazón de la organización y ha permitido que más de 1.200 personas y familias
    vuelvan a ser productivas.
    Combina el pilar emocional y el pilar académico para formar emprendedores capaces
    de construir negocios reales y sostenibles.
    A través de EDIFICA, las personas reciben: mentoría, crecimiento personal, estrategia,
    finanzas, marketing, modelo de negocio y acompañamiento real y humano.
    EDIFICA no solo enseña a emprender. Enseña a creer en uno mismo.
    Está dirigido a: familias de colaboradores, comunidades específicas, outplacement,
    prepensionados, personas en transición laboral y familias en procesos de reconstrucción económica.
    Más información en: https://colombiacomparte.com/programa-edifica/""",

    # ── CHUNK 5: TOP SPEAKERS ──────────────────────────────────────────
    """TOP SPEAKERS es uno de los programas de Colombia Comparte enfocado en cultura,
    liderazgo y bienestar dentro de la empresa.
    Reúne conferencistas, autores, líderes, artistas, comediantes, deportistas y expertos
    que llevan a las empresas experiencias que fortalecen liderazgo consciente,
    inspiran propósito, reducen la desconexión emocional, combaten la renuncia silenciosa,
    mejoran el clima organizacional, elevan la motivación y el sentido de pertenencia,
    y conectan bienestar con productividad.
    Cuando las personas se sienten vistas, valoradas e inspiradas, la empresa lo siente en los resultados.
    No es solo inspiración. Es contenido que mueve, alinea y fortalece el compromiso del equipo.
    La cultura se construye desde lo que las personas viven.""",

    # ── CHUNK 6: NODUS ────────────────────────────────────────────────
    """NODUS es el programa de liderazgo con mentalidad emprendedora de Colombia Comparte.
    En entornos exigentes, no basta con liderar. Se necesita criterio, lectura del entorno
    y capacidad de decisión.
    NODUS desarrolla líderes que entienden el negocio, alinean equipos y construyen
    resultados sostenibles.
    No forma líderes operativos. Forma líderes que estructuran productividad.
    La productividad cambia cuando el liderazgo deja de reaccionar y empieza a construir.
    Este programa desarrolla líderes que toman decisiones con criterio,
    leen su entorno y alinean equipos que responden.""",

    # ── CHUNK 7: Impacto y resultados ─────────────────────────────────
    """El impacto de Colombia Comparte en 10 años de trabajo es el siguiente:
    más de 1.200 personas y familias acompañadas en su reconstrucción productiva.
    Más de 70 empresas comprometidas con su gente.
    Más de 65 mentores y voluntarios que han puesto su propósito al servicio.
    10 años transformando vidas y culturas en Colombia y Latinoamérica.
    Se pueden ver casos reales en el canal de YouTube de Colombia Comparte:
    https://www.youtube.com/@colombiacomparte""",

    # ── CHUNK 8: Empresas — qué ofrece Colombia Comparte ─────────────
    """Colombia Comparte apoya a las organizaciones en tres frentes con un mismo resultado:
    empresas más productivas y personas más estables y comprometidas.
    Con NODUS, desarrolla líderes con pensamiento emprendedor.
    Con EDIFICA, acompaña a personas en su realidad, trabajando con familiares de colaboradores,
    procesos de outplacement, prepensionados y comunidades que requieren reactivación productiva.
    A través del emprendimiento estructurado, las personas recuperan dirección, estabilidad y foco,
    lo que impacta directamente la productividad de la empresa.
    Con TOP SPEAKERS, activa conversaciones que las empresas necesitan mediante conferencistas
    y experiencias que conectan con las personas.
    La productividad no se exige. Se diseña. Y se diseña desde estos tres frentes.""",

    # ── CHUNK 9: Acciones y proyectos recientes ───────────────────────
    """Colombia Comparte ha expandido su trabajo a Latinoamérica con proyectos recientes.
    En Ecuador, trabajó con Ecuasal en acompañamiento en procesos de transición familiar
    a través del emprendimiento.
    En colegios como J. J. Casas, realiza formación en mentalidad emprendedora en jóvenes.
    También trabaja con empresas aliadas en talleres, conferencias, procesos de bienestar y liderazgo.
    Colombia Comparte está en expansión hacia toda Latinoamérica.""",

    # ── CHUNK 10: Quiénes somos — el equipo ───────────────────────────
    """El equipo de Colombia Comparte es una comunidad de mentores, coaches, conferencistas
    y aliados que creen en el poder del propósito, la empatía y el servicio.
    Cada miembro aporta su conocimiento y su tiempo para acompañar a emprendedores,
    familias y empresas en su proceso de transformación.
    Los cofundadores son Carolina Ruiz Herrera y Eduardo Del Castillo.
    Para contactar a Colombia Comparte, escribir a: Eduardodelcastillo@colombiacomparte.com
    Sitio web oficial: https://colombiacomparte.com""",

    # ── CHUNK 11: Propósito y valores ─────────────────────────────────
    """Colombia Comparte nació guiado por Dios y por un profundo deseo de servir.
    La organización cree en el poder transformador del emprendimiento y el propósito.
    Su visión es que cuando una persona vuelve a sentirse productiva, vuelve a vivir.
    Trabaja especialmente con personas que enfrentan la pobreza oculta o vergonzante:
    aquellos que, a pesar de su esfuerzo, vieron quebrarse su estabilidad emocional,
    económica y profesional. Colombia Comparte les da una oportunidad real de reconstruirse.
    La organización impulsa emprendimiento con propósito, bienestar empresarial,
    cultura organizacional, liderazgo humano y productividad sostenible.""",

    # ── CHUNK 12: Saludos y presentación del chatbot ──────────────────
    """Hola, buenos días, buenas tardes, buenas noches.
    Soy el asistente virtual de Colombia Comparte.
    Estoy aquí para ayudarte con información sobre nuestros programas,
    servicios, contacto y todo lo relacionado con Colombia Comparte.
    Puedes preguntarme lo que necesites.""",

    # ── CHUNK 13: Quién es el chatbot / qué es esto ───────────────────
    """Soy un asistente virtual creado por Colombia Comparte para responder
    tus preguntas sobre la organización, sus programas EDIFICA, TOP SPEAKERS y NODUS,
    su historia, su equipo y cómo puedes participar o contactarlos.
    No soy un humano, soy una herramienta de ayuda disponible en el sitio web.""",

    # ── CHUNK 14: Contacto y canales oficiales ────────────────────────
    """Para contactar a Colombia Comparte puedes escribir al correo:
    Eduardodelcastillo@colombiacomparte.com
    El sitio web oficial es: https://colombiacomparte.com
    El canal de YouTube es: https://www.youtube.com/@colombiacomparte
    También puedes comunicarte por redes sociales o WhatsApp a través
    de los canales oficiales publicados en el sitio web.""",

    # ── CHUNK 15: Costos y convocatorias ─────────────────────────────
    """La información sobre costos, tarifas y convocatorias de los programas
    de Colombia Comparte depende de cada programa y del momento en que se ofrezca.
    Para conocer precios actualizados o fechas de próximas convocatorias,
    se recomienda contactar directamente a Colombia Comparte por correo o redes sociales.
    Correo: Eduardodelcastillo@colombiacomparte.com
    Sitio web: https://colombiacomparte.com""",

    # ── CHUNK 16: A quién van dirigidos los programas ─────────────────
    """Los programas de Colombia Comparte están dirigidos a personas de todas las edades
    que quieran crecer personal y profesionalmente.
    EDIFICA está dirigido a familias de colaboradores, emprendedores, personas en transición
    laboral, prepensionados y outplacement.
    TOP SPEAKERS está dirigido a empresas que quieren fortalecer su cultura organizacional.
    NODUS está dirigido a líderes empresariales con mentalidad emprendedora.
    No es necesario tener experiencia previa para participar.""",

    # ── CHUNK 17: Agradecimientos y despedidas ────────────────────────
    """Gracias por comunicarte con Colombia Comparte.
    Ha sido un placer ayudarte. Si tienes más preguntas no dudes en escribir.
    Estamos aquí para acompañarte en tu proceso de crecimiento y transformación.
    Recuerda que puedes contactarnos en: Eduardodelcastillo@colombiacomparte.com
    o visitar: https://colombiacomparte.com""",

]

# ── Modelo de embeddings ──────────────────────────────────────────────
print("⏳ Cargando modelo de embeddings...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# ── Generar vectores ──────────────────────────────────────────────────
print("⏳ Generando embeddings para", len(documents), "documentos...")
embeddings = model.encode(documents, show_progress_bar=True)

# ── Normalizar para similitud del coseno ─────────────────────────────
# Normalizar los vectores hace que el producto punto == similitud del coseno
embeddings_normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

# ── Crear índice FAISS con producto punto (= coseno sobre vectores norm.) ──
dimension = embeddings_normalized.shape[1]
index = faiss.IndexFlatIP(dimension)  # IP = Inner Product (coseno con vectores normalizados)
index.add(np.array(embeddings_normalized))

# ── Guardar índice y documentos ──────────────────────────────────────
faiss.write_index(index, "rag/index.faiss")

with open("rag/docs.pkl", "wb") as f:
    pickle.dump(documents, f)

print(f"Base de conocimiento lista: {len(documents)} chunks guardados en index.faiss y docs.pkl")