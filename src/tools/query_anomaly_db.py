"""
query_anomaly_db.py — Tool 1: Consulta de clusters de anomalías en TimescaleDB

Esta herramienta es llamada por el Agente 1 durante el loop ReAct para obtener
los datos completos de un cluster de anomalías antes de generar el diagnóstico.

Expone:
  - TOOL_DEFINITION        → esquema JSON para el tool use de Anthropic
  - ejecutar_tool(input)   → función que ejecuta la consulta y retorna el resultado
"""

import json
from typing import Any

from src.database.timescale import obtener_cluster


# ============================================================
# Definición del tool para la API de Anthropic
# ============================================================

TOOL_DEFINITION = {
    "name": "query_anomaly_db",
    "description": (
        "Consulta la base de datos TimescaleDB para obtener los datos completos "
        "de un cluster de anomalías dado su cluster_id. "
        "Retorna información sobre las variables anómalas, sus pesos, "
        "la jerarquía del activo, duración del evento y cantidad de eventos. "
        "Usa esta herramienta PRIMERO antes de generar cualquier diagnóstico."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "cluster_id": {
                "type": "integer",
                "description": (
                    "Identificador numérico único del cluster de anomalías a consultar. "
                    "Ejemplo: 42"
                ),
            }
        },
        "required": ["cluster_id"],
    },
}


# ============================================================
# Ejecución del tool
# ============================================================

def ejecutar_tool(tool_input: dict[str, Any]) -> str:
    """
    Ejecuta la consulta del cluster de anomalías y retorna el resultado
    como string JSON formateado para incluir en el mensaje del agente.

    Args:
        tool_input: Diccionario con la clave 'cluster_id' (int).

    Returns:
        String JSON con los datos del cluster, o mensaje de error si no existe.

    El resultado se retorna como string porque la API de Anthropic espera
    que el contenido del tool_result sea texto.
    """
    # Validar input
    cluster_id = tool_input.get("cluster_id")
    if cluster_id is None:
        return json.dumps({
            "error": "cluster_id es requerido",
            "tipo": "ValidationError",
        }, ensure_ascii=False)

    if not isinstance(cluster_id, int) or cluster_id <= 0:
        return json.dumps({
            "error": f"cluster_id debe ser un entero positivo, recibido: {cluster_id!r}",
            "tipo": "ValidationError",
        }, ensure_ascii=False)

    # Consultar TimescaleDB
    try:
        cluster = obtener_cluster(cluster_id)
    except RuntimeError as e:
        return json.dumps({
            "error": f"Error de conexión a TimescaleDB: {e}",
            "tipo": "DatabaseError",
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({
            "error": f"Error inesperado al consultar cluster {cluster_id}: {e}",
            "tipo": "UnexpectedError",
        }, ensure_ascii=False)

    # Cluster no encontrado
    if cluster is None:
        return json.dumps({
            "error": f"No se encontró el cluster con cluster_id={cluster_id}",
            "tipo": "NotFound",
            "cluster_id": cluster_id,
        }, ensure_ascii=False)

    # Enriquecer el resultado con contexto adicional para el agente
    resultado = {
        "cluster_id":           cluster["cluster_id"],
        "jerarquia":            cluster["jerarquia"],
        "fecha_inicio":         cluster["fecha_inicio"],
        "fecha_fin":            cluster["fecha_fin"],
        "duracion_minutos":     round(cluster.get("duracion_minutos", 0), 1),
        "cantidad_eventos":     cluster["cantidad_eventos"],
        "variables_moda":       cluster["variables_moda"],
        "porcentaje_ponderado": cluster["porcentaje_ponderado"],
        "ya_procesado":         cluster["procesado"],
        # Contexto interpretativo para ayudar al agente
        "_contexto": _generar_contexto_interpretativo(cluster),
    }

    return json.dumps(resultado, ensure_ascii=False, indent=2)


# ============================================================
# Función auxiliar: contexto interpretativo
# ============================================================

def _generar_contexto_interpretativo(cluster: dict[str, Any]) -> dict[str, Any]:
    """
    Genera información adicional derivada del cluster para facilitar
    el razonamiento del agente. No reemplaza el análisis del LLM —
    solo provee contexto pre-calculado.
    """
    variables = cluster.get("variables_moda", [])
    pesos = cluster.get("porcentaje_ponderado", {})

    # Identificar variable dominante
    variable_dominante = None
    peso_maximo = 0.0
    for var, peso in pesos.items():
        if peso > peso_maximo:
            peso_maximo = peso
            variable_dominante = var

    # Clasificar tipos de variables presentes
    tipos_detectados = []
    vars_lower = [v.lower() for v in variables]

    if any("vibr" in v or "eje_" in v or "accel" in v for v in vars_lower):
        tipos_detectados.append("vibracion")
    if any("temp" in v for v in vars_lower):
        tipos_detectados.append("temperatura")
    if any("pres" in v for v in vars_lower):
        tipos_detectados.append("presion")
    if any("corr" in v or "amp" in v or "kw" in v or "energ" in v for v in vars_lower):
        tipos_detectados.append("electrico_energetico")
    if any("caud" in v or "flujo" in v or "flow" in v for v in vars_lower):
        tipos_detectados.append("caudal")

    # Detectar patrones conocidos basándose en combinación de variables
    patrones_sugeridos = []

    vars_set = set(vars_lower)
    if (any("vibr" in v or "eje_y" in v for v in vars_set)
            and any("temp" in v for v in vars_set)):
        patrones_sugeridos.append("posible_falla_rodamiento (vibracion + temperatura)")

    if (any("pres" in v for v in vars_set)
            and any("vibr" in v for v in vars_set)
            and any("caud" in v or "flujo" in v for v in vars_set)):
        patrones_sugeridos.append("posible_cavitacion (presion + vibracion + caudal)")

    if (any("eje_x" in v or "eje_z" in v or "axial" in v for v in vars_set)
            and any("eje_y" in v or "radial" in v for v in vars_set)):
        patrones_sugeridos.append("posible_desalineacion (vibracion_axial + vibracion_radial)")

    duracion = cluster.get("duracion_minutos", 0)
    clasificacion_duracion = (
        "evento_breve (< 5 min)"    if duracion < 5 else
        "evento_moderado (5-60 min)" if duracion < 60 else
        "evento_prolongado (> 1h)"
    )

    return {
        "variable_dominante":     variable_dominante,
        "peso_variable_dominante": round(peso_maximo, 3),
        "tipos_variables_detectados": tipos_detectados,
        "patrones_sugeridos":     patrones_sugeridos,
        "clasificacion_duracion": clasificacion_duracion,
        "total_variables":        len(variables),
    }
