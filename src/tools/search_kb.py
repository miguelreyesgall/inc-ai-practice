"""
search_kb.py — Tool 2: Búsqueda semántica en la base de conocimiento (pgvector)

Esta herramienta es llamada por los agentes durante el loop ReAct para recuperar
fragmentos técnicos relevantes de la base de conocimiento antes de generar
diagnósticos o recomendaciones.

Expone:
  - TOOL_DEFINITION        → esquema JSON para el tool use de Anthropic
  - ejecutar_tool(input)   → función que ejecuta la búsqueda y retorna el resultado
"""

import json
from typing import Any

from src.rag.retrieval import buscar_chunks, formatear_contexto_rag


# ============================================================
# Definición del tool para la API de Anthropic
# ============================================================

TOOL_DEFINITION = {
    "name": "search_knowledge_base",
    "description": (
        "Busca información técnica relevante en la base de conocimiento industrial "
        "usando búsqueda semántica por similitud vectorial. "
        "La base de conocimiento contiene:\n"
        "  - 'vibraciones': norma ISO 10816, zonas de severidad A/B/C/D, "
        "frecuencias diagnósticas\n"
        "  - 'rodamientos': guía SKF de modos de falla, frecuencias BPFO/BPFI/BSF/FTF, "
        "etapas de deterioro\n"
        "  - 'bombas': manual Grundfos, cavitación, NPSH, desalineación, desequilibrio\n"
        "  - 'energia': ISO 50001, zonas operativas, KPIs de eficiencia, VFD\n"
        "Usa esta herramienta para encontrar criterios técnicos que respalden "
        "el diagnóstico o la recomendación."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Consulta en lenguaje natural o técnico que describe lo que se busca. "
                    "Sé específico para obtener mejores resultados. "
                    "Ejemplos: "
                    "'vibración alta en eje Y con temperatura elevada en rodamiento', "
                    "'síntomas de cavitación en bomba centrífuga', "
                    "'límites de severidad zona C ISO 10816', "
                    "'consumo energético por encima del óptimo VFD'"
                ),
            },
            "categoria": {
                "type": "string",
                "enum": ["vibraciones", "rodamientos", "bombas", "energia"],
                "description": (
                    "Categoría opcional para filtrar la búsqueda. "
                    "Si omites este parámetro, se busca en toda la base de conocimiento. "
                    "Úsalo cuando sepas exactamente qué tipo de documento necesitas."
                ),
            },
            "top_k": {
                "type": "integer",
                "description": (
                    "Número máximo de fragmentos a retornar (default: 3, máximo: 5). "
                    "Usa 3 para diagnósticos generales, 5 para análisis detallados."
                ),
                "default": 3,
                "minimum": 1,
                "maximum": 5,
            },
        },
        "required": ["query"],
    },
}


# ============================================================
# Ejecución del tool
# ============================================================

def ejecutar_tool(tool_input: dict[str, Any]) -> str:
    """
    Ejecuta la búsqueda semántica en pgvector y retorna los resultados
    como string formateado para incluir en el mensaje del agente.

    Args:
        tool_input: Diccionario con:
            - query (str, requerido): texto de búsqueda
            - categoria (str, opcional): filtro de categoría
            - top_k (int, opcional): número de resultados (default: 3)

    Returns:
        String con los fragmentos recuperados formateados, listos para
        ser incluidos como tool_result en el loop ReAct.

    El resultado incluye:
      - Número de fragmentos encontrados
      - Para cada fragmento: fuente, categoría, score de similitud, contenido
      - Mensaje si no se encontraron resultados relevantes
    """
    # Extraer y validar parámetros
    query = tool_input.get("query", "").strip()
    if not query:
        return json.dumps({
            "error": "El parámetro 'query' es requerido y no puede estar vacío.",
            "tipo": "ValidationError",
        }, ensure_ascii=False)

    categoria = tool_input.get("categoria")
    if categoria and categoria not in {"vibraciones", "rodamientos", "bombas", "energia"}:
        return json.dumps({
            "error": (
                f"Categoría '{categoria}' no válida. "
                "Opciones: vibraciones, rodamientos, bombas, energia"
            ),
            "tipo": "ValidationError",
        }, ensure_ascii=False)

    top_k = tool_input.get("top_k", 3)
    if not isinstance(top_k, int) or not (1 <= top_k <= 5):
        top_k = 3  # Valor seguro por defecto

    # Ejecutar búsqueda semántica
    try:
        chunks = buscar_chunks(
            query=query,
            top_k=top_k,
            categoria=categoria,
        )
    except RuntimeError as e:
        return json.dumps({
            "error": f"Error de conexión o embedding: {e}",
            "tipo": "SearchError",
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({
            "error": f"Error inesperado durante la búsqueda: {e}",
            "tipo": "UnexpectedError",
        }, ensure_ascii=False)

    # Sin resultados
    if not chunks:
        filtro_info = f" en categoría '{categoria}'" if categoria else ""
        return (
            f"No se encontraron fragmentos relevantes{filtro_info} "
            f"para la consulta: '{query}'. "
            "Intenta reformular la búsqueda con términos más específicos."
        )

    # Formatear resultados para el agente
    encabezado = (
        f"Se encontraron {len(chunks)} fragmento(s) relevante(s) "
        f"(consulta: '{query}'"
        + (f", categoría: {categoria}" if categoria else "")
        + "):\n\n"
    )

    cuerpo = formatear_contexto_rag(chunks)

    # Metadata de los resultados para trazabilidad
    metadata_resultados = [
        {
            "id":         chunk.id,
            "fuente":     chunk.fuente,
            "categoria":  chunk.categoria,
            "similitud":  round(chunk.similitud, 4),
            "num_tokens": chunk.metadata.get("num_tokens"),
        }
        for chunk in chunks
    ]

    pie = (
        "\n\n---\n"
        "Fuentes recuperadas: "
        + ", ".join(f"{m['fuente']} (sim={m['similitud']:.3f})"
                    for m in metadata_resultados)
    )

    return encabezado + cuerpo + pie
