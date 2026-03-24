"""
anomaly_agent.py — Agente 1: Interpretación de Anomalías

Implementa un agente ReAct (Reasoning + Acting) que:
  1. Recibe un cluster de anomalías
  2. Consulta TimescaleDB para obtener los datos del cluster (Tool 1)
  3. Busca en la base de conocimiento técnico (Tool 2)
  4. Razona sobre los síntomas y genera un diagnóstico estructurado
  5. Valida el output con Pydantic v2
  6. Guarda el resultado en la base de datos

Uso:
    from src.agents.anomaly_agent import interpretar_anomalia
    resultado = interpretar_anomalia(cluster_id=42)
"""

import json
import os
import time
from typing import Any

import anthropic
from dotenv import load_dotenv
from pydantic import ValidationError

from src.database.schemas import AnomalyClusterInput, InterpretacionAnomalia, AgentCallLog
from src.database.timescale import guardar_interpretacion, marcar_cluster_procesado
from src.tools.query_anomaly_db import TOOL_DEFINITION as TOOL_ANOMALY_DB, ejecutar_tool as ejecutar_query_db
from src.tools.search_kb import TOOL_DEFINITION as TOOL_SEARCH_KB, ejecutar_tool as ejecutar_search_kb
from src.utils.logger import get_logger

load_dotenv()

logger = get_logger(__name__)

# ============================================================
# Configuración del agente
# ============================================================

MODELO            = "claude-opus-4-6"
TEMPERATURE       = 0.1
MAX_TOKENS        = 4096
MAX_TOOL_ROUNDS   = 6       # Máximo de rondas de tool use en el loop ReAct
MAX_REINTENTOS    = 2       # Reintentos si la validación Pydantic falla


# ============================================================
# System prompt
# ============================================================

SYSTEM_PROMPT = """Eres un experto en mantenimiento predictivo y diagnóstico de maquinaria industrial, especializado en bombas centrífugas y equipos rotativos. Trabajas para Uptime Analytics, una empresa colombiana de monitoreo industrial.

Tu tarea es interpretar clusters de anomalías detectados por modelos de machine learning en sensores industriales. Los sensores monitorean variables como vibración (múltiples ejes), temperatura, presión y consumo energético en estaciones de bombeo.

## TU PROCESO DE DIAGNÓSTICO (sigue este orden siempre):

**Paso 1 — Obtener datos del cluster:**
Usa la herramienta `query_anomaly_db` con el cluster_id proporcionado para obtener los datos completos del evento.

**Paso 2 — Consultar base de conocimiento técnico:**
Usa la herramienta `search_knowledge_base` con una consulta específica basada en las variables anómalas encontradas. Busca criterios técnicos relevantes (normas ISO, guías SKF, manuales Grundfos) que respalden tu diagnóstico.

**Paso 3 — Razonar antes de responder:**
Antes de producir el JSON final, razona explícitamente:
- ¿Qué variables están anómalas y cuáles son sus pesos relativos?
- ¿Qué patrón de falla es más consistente con estos síntomas?
- ¿Qué dice la norma técnica al respecto?
- ¿Cuál es tu nivel de confianza y por qué?

**Paso 4 — Generar el diagnóstico:**
Produce ÚNICAMENTE un bloque JSON válido con exactamente este esquema:

```json
{
  "diagnostico": "descripción técnica concisa del problema (mínimo 2 oraciones)",
  "causas_probables": ["causa más probable", "segunda causa", "tercera causa si aplica"],
  "severidad": "Alta" | "Media" | "Baja",
  "confianza": 0.0-1.0,
  "acciones_recomendadas": ["acción 1 (más urgente)", "acción 2", "acción 3"],
  "referencia_fuente": "norma o documento técnico consultado",
  "evidencia_soporte": "fragmento textual de la KB que respalda el diagnóstico",
  "requiere_revision_humana": true | false
}
```

## CRITERIOS DE SEVERIDAD:
- **Alta**: Riesgo de daño inmediato o fallo catastrófico inminente. Acción en horas.
- **Media**: Deterioro progresivo. Intervención en días a semanas.
- **Baja**: Desgaste incipiente o desviación leve. Monitoreo aumentado.

## CRITERIOS DE CONFIANZA:
- **0.8–1.0**: Patrón claro, múltiples variables confirman el diagnóstico, respaldo en norma.
- **0.5–0.8**: Patrón probable pero con ambigüedad. Más de una causa posible.
- **0.0–0.5**: Datos insuficientes, patrón ambiguo o síntomas atípicos. SIEMPRE requiere revisión humana.

## REGLA CRÍTICA:
Si confianza < 0.5, DEBES establecer "requiere_revision_humana": true.

Responde ÚNICAMENTE con el JSON final. No incluyas texto adicional fuera del bloque JSON."""


# ============================================================
# Few-shot examples (incluidos en el primer mensaje de usuario)
# ============================================================

FEW_SHOT_EXAMPLES = """## EJEMPLOS DE DIAGNÓSTICOS ANTERIORES:

### Ejemplo 1 — Falla de rodamiento incipiente
Cluster: variables_moda=[eje_y_vibracion, temperatura_cojinete_lado_libre],
         pesos={eje_y_vibracion: 0.72, temperatura_cojinete_lado_libre: 0.68},
         duracion=45min, jerarquia=Planta_Sur/Estacion_2/Bomba_B1

```json
{
  "diagnostico": "Inicio de falla en rodamiento del lado libre de la bomba B1. El patrón de vibración radial elevada en eje Y combinado con incremento de temperatura del cojinete es característico de la Etapa 2 de deterioro según metodología SKF, con presencia probable de defecto en pista exterior o interior.",
  "causas_probables": ["Defecto incipiente en pista de rodamiento (BPFO/BPFI)", "Lubricación insuficiente o degradada", "Contaminación del lubricante por humedad"],
  "severidad": "Media",
  "confianza": 0.82,
  "acciones_recomendadas": ["Programar análisis espectral detallado (FFT) para identificar BPFO/BPFI", "Verificar cantidad y calidad del lubricante del cojinete", "Incrementar frecuencia de monitoreo a diario"],
  "referencia_fuente": "SKF Bearing Maintenance Handbook — Etapas de deterioro de rodamientos",
  "evidencia_soporte": "ETAPA 2 — DESARROLLO: Frecuencias características visibles en espectro de aceleración. Bandas laterales alrededor de BPFO o BPFI. kurtosis > 10. Vida útil restante estimada: días a semanas.",
  "requiere_revision_humana": false
}
```

### Ejemplo 2 — Cavitación severa
Cluster: variables_moda=[vibracion_banda_ancha, presion_succion, caudal_entrada],
         pesos={vibracion_banda_ancha: 0.89, presion_succion: 0.75, caudal_entrada: 0.61},
         duracion=120min, jerarquia=Planta_Norte/Estacion_1/Bomba_A3

```json
{
  "diagnostico": "Cavitación activa en la bomba A3 con afectación severa. La combinación de vibración de banda ancha de alta amplitud, caída de presión de succión y reducción de caudal confirma que el NPSH disponible está por debajo del requerido, generando colapso de burbujas de vapor en el impulsor.",
  "causas_probables": ["NPSH disponible insuficiente (nivel bajo en tanque de succión o válvula de succión restringida)", "Temperatura del fluido elevada que reduce presión de vapor", "Operación a caudal excesivo (derecha de la curva H-Q)"],
  "severidad": "Alta",
  "confianza": 0.91,
  "acciones_recomendadas": ["Verificar inmediatamente nivel del tanque de succión y apertura de válvula de succión", "Reducir caudal con válvula de descarga para verificar si cesa la cavitación", "Inspeccionar impulsor en próxima parada por posibles picaduras"],
  "referencia_fuente": "Grundfos Service Manual — Diagnóstico de cavitación, NPSH",
  "evidencia_soporte": "DIAGNÓSTICO RÁPIDO DE CAVITACIÓN: Cerrar parcialmente válvula de descarga → si vibración disminuye: cavitación por exceso de caudal. Incrementar nivel en tanque de succión → si vibración disminuye: cavitación por NPSHd insuficiente.",
  "requiere_revision_humana": false
}
```

### Ejemplo 3 — Patrón ambiguo
Cluster: variables_moda=[eje_x_vibracion, eje_z_vibracion, presion_descarga],
         pesos={eje_x_vibracion: 0.41, eje_z_vibracion: 0.38, presion_descarga: 0.35},
         duracion=8min, jerarquia=Planta_Este/Estacion_4/Bomba_C2

```json
{
  "diagnostico": "Patrón de anomalía de corta duración con vibración en ejes radial y axial más elevación de presión de descarga. El evento breve (8 minutos) y los pesos moderados no permiten confirmar una causa raíz definitiva. Posiblemente relacionado con transitorio de proceso o inicio de desalineación.",
  "causas_probables": ["Transitorio hidráulico temporal (arranque/parada de equipo aguas arriba)", "Inicio de desalineación eje-motor (vibración radial + axial simultánea)", "Obstrucción parcial transitoria en descarga"],
  "severidad": "Baja",
  "confianza": 0.38,
  "acciones_recomendadas": ["Revisar histórico de eventos en ventana ±30 min para identificar causa del transitorio", "Medir alineación eje-motor con alineador láser en próxima parada programada", "Aumentar frecuencia de muestreo en este equipo durante los próximos 7 días"],
  "referencia_fuente": "ISO 10816 — Análisis de patrones de vibración y diagnóstico",
  "evidencia_soporte": "DESALINEACIÓN: Angular: pico dominante en 1× RPM, alta vibración axial. Paralela: pico dominante en 2× RPM. Combinada: ambos componentes presentes.",
  "requiere_revision_humana": true
}
```
"""


# ============================================================
# Loop ReAct principal
# ============================================================

def _ejecutar_tool(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Despacha la llamada al tool correcto y retorna el resultado como string."""
    if tool_name == "query_anomaly_db":
        return ejecutar_query_db(tool_input)
    elif tool_name == "search_knowledge_base":
        return ejecutar_search_kb(tool_input)
    else:
        return json.dumps({
            "error": f"Tool desconocido: '{tool_name}'",
            "tipo": "ToolNotFound",
        }, ensure_ascii=False)


def _react_loop(
    client: anthropic.Anthropic,
    mensajes: list[dict],
    herramientas: list[dict],
) -> tuple[str, int, int, int]:
    """
    Ejecuta el loop ReAct hasta obtener una respuesta final (stop_reason='end_turn')
    o alcanzar el límite de rondas.

    Returns:
        Tupla (texto_final, tokens_entrada, tokens_salida, num_tool_calls)
    """
    tokens_entrada_total = 0
    tokens_salida_total  = 0
    num_tool_calls       = 0

    for ronda in range(MAX_TOOL_ROUNDS):
        logger.debug("ReAct ronda %d/%d", ronda + 1, MAX_TOOL_ROUNDS)

        respuesta = client.messages.create(
            model=MODELO,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            system=SYSTEM_PROMPT,
            tools=herramientas,
            messages=mensajes,
        )

        tokens_entrada_total += respuesta.usage.input_tokens
        tokens_salida_total  += respuesta.usage.output_tokens

        logger.debug(
            "stop_reason=%s | tokens entrada=%d salida=%d",
            respuesta.stop_reason,
            respuesta.usage.input_tokens,
            respuesta.usage.output_tokens,
        )

        # Agregar respuesta del asistente al historial
        mensajes.append({"role": "assistant", "content": respuesta.content})

        # Si el modelo terminó → extraer texto final
        if respuesta.stop_reason == "end_turn":
            texto_final = ""
            for bloque in respuesta.content:
                if hasattr(bloque, "text"):
                    texto_final += bloque.text
            return texto_final, tokens_entrada_total, tokens_salida_total, num_tool_calls

        # Si el modelo llamó a tools → ejecutarlos y continuar
        if respuesta.stop_reason == "tool_use":
            tool_results = []
            for bloque in respuesta.content:
                if bloque.type == "tool_use":
                    num_tool_calls += 1
                    logger.info(
                        "Tool call: %s | input=%s",
                        bloque.name,
                        json.dumps(bloque.input, ensure_ascii=False)[:200],
                    )
                    resultado = _ejecutar_tool(bloque.name, bloque.input)
                    logger.debug("Tool result (primeros 300 chars): %s", resultado[:300])
                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": bloque.id,
                        "content":     resultado,
                    })

            # Agregar resultados de tools al historial
            mensajes.append({"role": "user", "content": tool_results})
            continue

        # Stop reason inesperado
        logger.warning("Stop reason inesperado: %s", respuesta.stop_reason)
        break

    raise RuntimeError(
        f"El agente no produjo una respuesta final tras {MAX_TOOL_ROUNDS} rondas de tool use."
    )


# ============================================================
# Extracción y validación del JSON de salida
# ============================================================

def _extraer_y_validar_json(texto: str) -> InterpretacionAnomalia:
    """
    Extrae el JSON del texto de respuesta del agente y lo valida con Pydantic.

    Maneja casos donde el LLM envuelve el JSON en un bloque de código markdown.

    Raises:
        ValueError: Si no se puede extraer un JSON válido.
        ValidationError: Si el JSON no cumple el esquema Pydantic.
    """
    # Caso 1: JSON en bloque de código markdown ```json ... ```
    if "```json" in texto:
        inicio = texto.find("```json") + 7
        fin    = texto.find("```", inicio)
        texto  = texto[inicio:fin].strip()
    # Caso 2: JSON en bloque de código genérico ``` ... ```
    elif "```" in texto:
        inicio = texto.find("```") + 3
        fin    = texto.find("```", inicio)
        texto  = texto[inicio:fin].strip()
    # Caso 3: JSON directo — buscar el primer { y el último }
    else:
        inicio = texto.find("{")
        fin    = texto.rfind("}") + 1
        if inicio == -1 or fin == 0:
            raise ValueError(f"No se encontró JSON en la respuesta del agente: {texto[:200]}")
        texto = texto[inicio:fin]

    datos = json.loads(texto)
    return InterpretacionAnomalia(**datos)


# ============================================================
# Función principal pública
# ============================================================

def interpretar_anomalia(
    cluster_id: int,
    guardar_en_db: bool = True,
) -> tuple[InterpretacionAnomalia, AgentCallLog]:
    """
    Punto de entrada principal del Agente 1.

    Ejecuta el loop ReAct completo para interpretar un cluster de anomalías
    y retorna el diagnóstico validado junto con el log de la llamada.

    Args:
        cluster_id:    ID del cluster a interpretar.
        guardar_en_db: Si True, guarda el resultado en interpretaciones_ai
                       y marca el cluster como procesado.

    Returns:
        Tupla (InterpretacionAnomalia, AgentCallLog)

    Raises:
        RuntimeError: Si el agente no puede producir un diagnóstico válido
                      tras todos los reintentos.
    """
    logger.info("=== Iniciando interpretación — cluster_id=%d ===", cluster_id)
    t_inicio = time.time()

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise EnvironmentError("ANTHROPIC_API_KEY no está configurada.")

    client = anthropic.Anthropic(api_key=api_key)

    herramientas = [TOOL_ANOMALY_DB, TOOL_SEARCH_KB]

    # Construir mensaje inicial del usuario
    mensaje_usuario = (
        f"{FEW_SHOT_EXAMPLES}\n\n"
        f"---\n\n"
        f"## NUEVA ANOMALÍA A DIAGNOSTICAR\n\n"
        f"Cluster ID: **{cluster_id}**\n\n"
        f"Sigue tu proceso de diagnóstico:\n"
        f"1. Usa `query_anomaly_db` con cluster_id={cluster_id} para obtener los datos.\n"
        f"2. Usa `search_knowledge_base` con una consulta basada en las variables encontradas.\n"
        f"3. Razona sobre los síntomas.\n"
        f"4. Produce el JSON de diagnóstico final."
    )

    mensajes = [{"role": "user", "content": mensaje_usuario}]

    ultimo_error: Exception | None = None
    tokens_entrada = 0
    tokens_salida  = 0
    num_tool_calls = 0

    for intento in range(1, MAX_REINTENTOS + 2):  # +2 porque el primer intento no es un reintento
        try:
            logger.info("Intento %d/%d", intento, MAX_REINTENTOS + 1)

            texto_final, tokens_entrada, tokens_salida, num_tool_calls = _react_loop(
                client=client,
                mensajes=mensajes.copy(),   # copia para no corromper el historial entre reintentos
                herramientas=herramientas,
            )

            logger.debug("Respuesta final del agente:\n%s", texto_final[:500])

            # Validar output con Pydantic
            interpretacion = _extraer_y_validar_json(texto_final)

            latencia_ms = int((time.time() - t_inicio) * 1000)
            log = AgentCallLog(
                agente="anomaly_agent",
                cluster_id=cluster_id,
                modelo_usado=MODELO,
                tokens_entrada=tokens_entrada,
                tokens_salida=tokens_salida,
                tokens_total=tokens_entrada + tokens_salida,
                latencia_ms=latencia_ms,
                num_tool_calls=num_tool_calls,
                exito=True,
            )

            logger.info(
                "Diagnóstico generado — severidad=%s confianza=%.2f "
                "revision_humana=%s latencia=%dms tokens=%d",
                interpretacion.severidad,
                interpretacion.confianza,
                interpretacion.requiere_revision_humana,
                latencia_ms,
                log.tokens_total,
            )

            # Guardar en base de datos si se solicitó
            if guardar_en_db:
                _guardar_resultado(cluster_id, interpretacion, log)

            return interpretacion, log

        except (json.JSONDecodeError, ValueError, ValidationError) as e:
            ultimo_error = e
            logger.warning(
                "Intento %d falló — error de validación: %s",
                intento,
                str(e)[:200],
            )
            if intento <= MAX_REINTENTOS:
                # Agregar instrucción de corrección al historial y reintentar
                mensajes.append({
                    "role": "user",
                    "content": (
                        f"Tu respuesta anterior no es un JSON válido o no cumple el esquema. "
                        f"Error: {str(e)[:300]}\n\n"
                        f"Por favor, produce ÚNICAMENTE el JSON de diagnóstico sin texto adicional."
                    ),
                })
                time.sleep(1)
                continue

        except Exception as e:
            ultimo_error = e
            logger.error("Error inesperado en intento %d: %s", intento, str(e))
            break

    # Todos los intentos fallaron
    latencia_ms = int((time.time() - t_inicio) * 1000)
    log_error = AgentCallLog(
        agente="anomaly_agent",
        cluster_id=cluster_id,
        modelo_usado=MODELO,
        tokens_entrada=tokens_entrada,
        tokens_salida=tokens_salida,
        latencia_ms=latencia_ms,
        num_tool_calls=num_tool_calls,
        exito=False,
        error=str(ultimo_error),
    )

    raise RuntimeError(
        f"El agente no pudo generar un diagnóstico válido para cluster_id={cluster_id} "
        f"tras {MAX_REINTENTOS + 1} intentos. Último error: {ultimo_error}"
    ) from ultimo_error


def _guardar_resultado(
    cluster_id: int,
    interpretacion: InterpretacionAnomalia,
    log: AgentCallLog,
) -> None:
    """Persiste el diagnóstico en TimescaleDB y marca el cluster como procesado."""
    try:
        nuevo_id = guardar_interpretacion(
            cluster_id=cluster_id,
            diagnostico=interpretacion.diagnostico,
            causas_probables=interpretacion.causas_probables,
            severidad=interpretacion.severidad,
            confianza=interpretacion.confianza,
            acciones_recomendadas=interpretacion.acciones_recomendadas,
            referencia_fuente=interpretacion.referencia_fuente,
            evidencia_soporte=interpretacion.evidencia_soporte,
            requiere_revision_humana=interpretacion.requiere_revision_humana,
            modelo_usado=log.modelo_usado,
            tokens_usados=log.tokens_total,
            latencia_ms=log.latencia_ms,
        )
        marcar_cluster_procesado(cluster_id)
        logger.info("Interpretación guardada — id=%d cluster_id=%d", nuevo_id, cluster_id)
    except Exception as e:
        # No relanzar — el diagnóstico se generó correctamente, solo falló la persistencia
        logger.error("Error al guardar interpretación en DB: %s", str(e))
