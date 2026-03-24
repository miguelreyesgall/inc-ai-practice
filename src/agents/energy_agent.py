"""
energy_agent.py — Agente 2: Recomendaciones de Eficiencia Energética

Implementa un agente ReAct que:
  1. Recibe datos de rendimiento energético de un activo
  2. Busca en la base de conocimiento estándares de eficiencia (Tool 2)
  3. Razona sobre la zona operativa y el exceso de consumo
  4. Genera una recomendación estructurada y validada con Pydantic v2
  5. Guarda el resultado en la base de datos

Uso:
    from src.agents.energy_agent import recomendar_eficiencia
    resultado, log = recomendar_eficiencia(energy_perf_id=7)
"""

import json
import os
import time
from typing import Any

import anthropic
from dotenv import load_dotenv
from pydantic import ValidationError

from src.database.schemas import EnergyPerformanceInput, RecomendacionEnergia, AgentCallLog
from src.database.timescale import guardar_recomendacion_energia, obtener_energy_performance
from src.tools.search_kb import TOOL_DEFINITION as TOOL_SEARCH_KB, ejecutar_tool as ejecutar_search_kb
from src.utils.logger import get_logger

load_dotenv()

logger = get_logger(__name__)

# ============================================================
# Configuración del agente
# ============================================================

MODELO          = "claude-opus-4-6"
TEMPERATURE     = 0.1
MAX_TOKENS      = 4096
MAX_TOOL_ROUNDS = 4      # El agente energético necesita menos rondas que el de anomalías
MAX_REINTENTOS  = 2


# ============================================================
# System prompt
# ============================================================

SYSTEM_PROMPT = """Eres un especialista en eficiencia energética industrial con experiencia en sistemas de bombeo, motores eléctricos y optimización de consumo. Trabajas para Uptime Analytics analizando el desempeño energético de estaciones de bombeo industriales en Colombia.

Tu tarea es analizar datos de rendimiento energético de activos industriales y generar recomendaciones técnicas accionables para mejorar la eficiencia.

## TU PROCESO DE ANÁLISIS (sigue este orden siempre):

**Paso 1 — Consultar base de conocimiento:**
Usa `search_knowledge_base` con una consulta específica sobre la zona operativa y el nivel de ineficiencia detectado. Busca en la categoría 'energia' los criterios técnicos relevantes (ISO 50001, benchmarks industriales, leyes de afinidad VFD).

**Paso 2 — Razonar antes de responder:**
Antes del JSON final, analiza explícitamente:
- ¿Cuál es el exceso de consumo en kWh y en porcentaje?
- ¿La zona operativa corresponde a los criterios técnicos de la norma?
- ¿Cuál es la causa más probable del exceso de consumo?
- ¿Qué medida tiene el mayor ROI para este caso específico?

**Paso 3 — Generar la recomendación:**
Produce ÚNICAMENTE un bloque JSON válido con exactamente este esquema:

```json
{
  "zona_operativa": "eficiente" | "ineficiente" | "critica",
  "consumo_actual": <float kWh>,
  "consumo_optimo": <float kWh>,
  "recomendacion": "recomendación técnica principal (mínimo 2 oraciones, específica y accionable)",
  "impacto_estimado": "estimación cuantitativa del ahorro esperado (kWh/mes, %, COP si posible)",
  "fuente": "norma o documento técnico consultado"
}
```

## CRITERIOS DE ZONA OPERATIVA:
- **eficiente**: consumo_actual ≤ consumo_optimo × 1.10 (hasta 10% por encima del óptimo)
- **ineficiente**: consumo_actual entre 1.10× y 1.30× el consumo_optimo
- **critica**: consumo_actual > 1.30× el consumo_optimo

## TIPOS DE RECOMENDACIÓN POR ZONA:
- **eficiente**: Mantener condiciones. Monitoreo periódico. Oportunidades de mejora incremental.
- **ineficiente**: Auditoría energética. Evaluar VFD. Verificar estado hidráulico.
- **critica**: Intervención urgente. Identificar causa raíz (mecánica, hidráulica o eléctrica).

## CONTEXTO COLOMBIA:
- Tarifa eléctrica industrial referencia: COP 400/kWh (2024)
- Normativa aplicable: RETIE, PROURE, Res. CREG 024/2005
- Factor de potencia mínimo regulado: 0.9

Responde ÚNICAMENTE con el JSON final. No incluyas texto adicional fuera del bloque JSON."""


# ============================================================
# Few-shot examples
# ============================================================

FEW_SHOT_EXAMPLES = """## EJEMPLOS DE RECOMENDACIONES ANTERIORES:

### Ejemplo 1 — Zona ineficiente, candidato a VFD
Datos: jerarquia=Planta_Norte/Estacion_1/Bomba_A1
       consumo_actual=85.4 kWh, consumo_optimo=67.2 kWh
       eficiencia_pct=78.7, zona_operativa=ineficiente

```json
{
  "zona_operativa": "ineficiente",
  "consumo_actual": 85.4,
  "consumo_optimo": 67.2,
  "recomendacion": "El consumo actual supera el óptimo en un 27.1%, indicando operación fuera del BEP o pérdidas hidráulicas por desgaste. Se recomienda instalar variador de frecuencia (VFD) dado que la curva de demanda del sistema presenta variabilidad, y verificar el estado de los anillos de desgaste del impulsor mediante comparación de la curva H-Q real vs. diseño.",
  "impacto_estimado": "Instalación de VFD: ahorro estimado 20-35% del consumo (17-30 kWh por ciclo de medición). Mantenimiento de anillos de desgaste: ahorro adicional 5-10%. Impacto económico estimado: COP 82,000-144,000 por ciclo de medición a tarifa COP 400/kWh.",
  "fuente": "ISO 50001:2018 — Gestión de energía; Hydraulic Institute — Pump Life Cycle Costs"
}
```

### Ejemplo 2 — Zona crítica, falla mecánica correlacionada
Datos: jerarquia=Planta_Sur/Estacion_3/Bomba_C1
       consumo_actual=142.8 kWh, consumo_optimo=98.5 kWh
       eficiencia_pct=69.0, zona_operativa=critica

```json
{
  "zona_operativa": "critica",
  "consumo_actual": 142.8,
  "consumo_optimo": 98.5,
  "recomendacion": "El consumo excede el óptimo en un 45.0%, nivel crítico que sugiere una combinación de ineficiencia hidráulica severa y posible degradación mecánica. Se requiere inspección inmediata del impulsor (holguras de desgaste), verificación de alineación eje-motor y análisis de calidad eléctrica (factor de potencia, armónicos) antes de continuar operación.",
  "impacto_estimado": "Corrección de causa raíz mecánica e hidráulica: ahorro potencial 35-40% del consumo actual (50-57 kWh por ciclo). Impacto económico: COP 240,000-274,000 por ciclo a tarifa COP 400/kWh. ROI del mantenimiento estimado en menos de 3 meses.",
  "fuente": "Estándares de Eficiencia Energética Industrial — Zona Crítica; ISO 50001:2018"
}
```

### Ejemplo 3 — Zona eficiente, optimización incremental
Datos: jerarquia=Planta_Este/Estacion_2/Bomba_B3
       consumo_actual=54.1 kWh, consumo_optimo=51.8 kWh
       eficiencia_pct=95.8, zona_operativa=eficiente

```json
{
  "zona_operativa": "eficiente",
  "consumo_actual": 54.1,
  "consumo_optimo": 51.8,
  "recomendacion": "El equipo opera dentro de la zona eficiente con un exceso de consumo del 4.4%, dentro del margen aceptable de ±10% respecto al óptimo. Se recomienda mantener las condiciones actuales de operación y verificar semestralmente que el punto de operación permanece cerca del BEP. Como oportunidad de mejora incremental, evaluar compensación de reactivos si el factor de potencia es inferior a 0.92.",
  "impacto_estimado": "Compensación de reactivos (si FP < 0.92): ahorro en penalización CREG estimado COP 15,000-25,000/mes. Ahorro energético marginal por optimización de punto de operación: 2-3 kWh por ciclo.",
  "fuente": "ISO 50001:2018 — EnPI y línea base energética; CREG Resolución 024/2005"
}
```
"""


# ============================================================
# Loop ReAct
# ============================================================

def _react_loop(
    client: anthropic.Anthropic,
    mensajes: list[dict],
    herramientas: list[dict],
) -> tuple[str, int, int, int]:
    """
    Ejecuta el loop ReAct del agente energético.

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

        mensajes.append({"role": "assistant", "content": respuesta.content})

        if respuesta.stop_reason == "end_turn":
            texto_final = ""
            for bloque in respuesta.content:
                if hasattr(bloque, "text"):
                    texto_final += bloque.text
            return texto_final, tokens_entrada_total, tokens_salida_total, num_tool_calls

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
                    resultado = ejecutar_search_kb(bloque.input)
                    logger.debug("Tool result (primeros 300 chars): %s", resultado[:300])
                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": bloque.id,
                        "content":     resultado,
                    })
            mensajes.append({"role": "user", "content": tool_results})
            continue

        logger.warning("Stop reason inesperado: %s", respuesta.stop_reason)
        break

    raise RuntimeError(
        f"El agente energético no produjo respuesta final tras {MAX_TOOL_ROUNDS} rondas."
    )


# ============================================================
# Extracción y validación
# ============================================================

def _extraer_y_validar_json(texto: str) -> RecomendacionEnergia:
    """
    Extrae el JSON del texto de respuesta y lo valida con Pydantic.
    Maneja bloques markdown ```json``` y JSON directo.
    """
    if "```json" in texto:
        inicio = texto.find("```json") + 7
        fin    = texto.find("```", inicio)
        texto  = texto[inicio:fin].strip()
    elif "```" in texto:
        inicio = texto.find("```") + 3
        fin    = texto.find("```", inicio)
        texto  = texto[inicio:fin].strip()
    else:
        inicio = texto.find("{")
        fin    = texto.rfind("}") + 1
        if inicio == -1 or fin == 0:
            raise ValueError(f"No se encontró JSON en la respuesta: {texto[:200]}")
        texto = texto[inicio:fin]

    datos = json.loads(texto)
    return RecomendacionEnergia(**datos)


# ============================================================
# Función principal pública — a partir de energy_perf_id
# ============================================================

def recomendar_eficiencia(
    energy_perf_id: int,
    guardar_en_db: bool = True,
) -> tuple[RecomendacionEnergia, AgentCallLog]:
    """
    Genera una recomendación energética a partir de un registro en energy_performance.

    Args:
        energy_perf_id: ID del registro en la tabla energy_performance.
        guardar_en_db:  Si True, guarda el resultado en recomendaciones_energia.

    Returns:
        Tupla (RecomendacionEnergia, AgentCallLog)
    """
    # Obtener datos de la BD
    datos = obtener_energy_performance(energy_perf_id)
    if datos is None:
        raise ValueError(f"No se encontró energy_performance con id={energy_perf_id}")

    entrada = EnergyPerformanceInput(
        jerarquia=datos["jerarquia"],
        fecha_medicion=datos["fecha_medicion"],
        consumo_actual_kwh=datos["consumo_actual_kwh"],
        consumo_optimo_kwh=datos["consumo_optimo_kwh"],
        eficiencia_pct=datos["eficiencia_pct"],
        zona_operativa=datos.get("zona_operativa"),
    )

    return recomendar_eficiencia_desde_input(
        entrada=entrada,
        energy_perf_id=energy_perf_id,
        guardar_en_db=guardar_en_db,
    )


def recomendar_eficiencia_desde_input(
    entrada: EnergyPerformanceInput,
    energy_perf_id: int | None = None,
    guardar_en_db: bool = True,
) -> tuple[RecomendacionEnergia, AgentCallLog]:
    """
    Genera una recomendación energética a partir de un EnergyPerformanceInput.
    Permite invocar el agente directamente desde la interfaz Streamlit
    sin necesidad de que el dato esté en la BD.

    Args:
        entrada:        Datos de rendimiento energético validados con Pydantic.
        energy_perf_id: ID para guardar en BD (None si no aplica).
        guardar_en_db:  Si True y energy_perf_id está definido, guarda el resultado.

    Returns:
        Tupla (RecomendacionEnergia, AgentCallLog)
    """
    logger.info(
        "=== Iniciando análisis energético — jerarquia=%s consumo_actual=%.1f kWh ===",
        entrada.jerarquia,
        entrada.consumo_actual_kwh,
    )
    t_inicio = time.time()

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise EnvironmentError("ANTHROPIC_API_KEY no está configurada.")

    client    = anthropic.Anthropic(api_key=api_key)
    exceso_pct = entrada.exceso_pct

    # Calcular zona si no viene pre-calculada
    if entrada.zona_operativa:
        zona = entrada.zona_operativa
    elif exceso_pct <= 10:
        zona = "eficiente"
    elif exceso_pct <= 30:
        zona = "ineficiente"
    else:
        zona = "critica"

    mensaje_usuario = (
        f"{FEW_SHOT_EXAMPLES}\n\n"
        f"---\n\n"
        f"## NUEVO ANÁLISIS ENERGÉTICO\n\n"
        f"**Activo:** {entrada.jerarquia}\n"
        f"**Fecha de medición:** {entrada.fecha_medicion}\n"
        f"**Consumo actual:** {entrada.consumo_actual_kwh:.2f} kWh\n"
        f"**Consumo óptimo de referencia:** {entrada.consumo_optimo_kwh:.2f} kWh\n"
        f"**Eficiencia del sistema:** {entrada.eficiencia_pct:.1f}%\n"
        f"**Exceso de consumo:** {exceso_pct:.1f}%\n"
        f"**Zona operativa pre-calculada:** {zona}\n\n"
        f"Sigue tu proceso de análisis:\n"
        f"1. Usa `search_knowledge_base` con una consulta sobre zona '{zona}' "
        f"y exceso de consumo del {exceso_pct:.0f}%.\n"
        f"2. Razona sobre la causa más probable y la medida de mayor impacto.\n"
        f"3. Produce el JSON de recomendación final."
    )

    mensajes = [{"role": "user", "content": mensaje_usuario}]

    ultimo_error: Exception | None = None
    tokens_entrada = 0
    tokens_salida  = 0
    num_tool_calls = 0

    for intento in range(1, MAX_REINTENTOS + 2):
        try:
            logger.info("Intento %d/%d", intento, MAX_REINTENTOS + 1)

            texto_final, tokens_entrada, tokens_salida, num_tool_calls = _react_loop(
                client=client,
                mensajes=mensajes.copy(),
                herramientas=[TOOL_SEARCH_KB],
            )

            logger.debug("Respuesta final del agente:\n%s", texto_final[:500])

            recomendacion = _extraer_y_validar_json(texto_final)

            latencia_ms = int((time.time() - t_inicio) * 1000)
            log = AgentCallLog(
                agente="energy_agent",
                cluster_id=None,
                modelo_usado=MODELO,
                tokens_entrada=tokens_entrada,
                tokens_salida=tokens_salida,
                tokens_total=tokens_entrada + tokens_salida,
                latencia_ms=latencia_ms,
                num_tool_calls=num_tool_calls,
                exito=True,
            )

            logger.info(
                "Recomendación generada — zona=%s exceso=%.1f%% latencia=%dms tokens=%d",
                recomendacion.zona_operativa,
                recomendacion.exceso_pct,
                latencia_ms,
                log.tokens_total,
            )

            if guardar_en_db and energy_perf_id is not None:
                _guardar_resultado(energy_perf_id, entrada, recomendacion, log)

            return recomendacion, log

        except (json.JSONDecodeError, ValueError, ValidationError) as e:
            ultimo_error = e
            logger.warning("Intento %d falló — error de validación: %s", intento, str(e)[:200])
            if intento <= MAX_REINTENTOS:
                mensajes.append({
                    "role": "user",
                    "content": (
                        f"Tu respuesta anterior no es un JSON válido o no cumple el esquema. "
                        f"Error: {str(e)[:300]}\n\n"
                        f"Por favor, produce ÚNICAMENTE el JSON de recomendación sin texto adicional."
                    ),
                })
                time.sleep(1)
                continue

        except Exception as e:
            ultimo_error = e
            logger.error("Error inesperado en intento %d: %s", intento, str(e))
            break

    latencia_ms = int((time.time() - t_inicio) * 1000)
    log_error = AgentCallLog(
        agente="energy_agent",
        modelo_usado=MODELO,
        tokens_entrada=tokens_entrada,
        tokens_salida=tokens_salida,
        latencia_ms=latencia_ms,
        num_tool_calls=num_tool_calls,
        exito=False,
        error=str(ultimo_error),
    )

    raise RuntimeError(
        f"El agente energético no pudo generar una recomendación válida "
        f"para {entrada.jerarquia} tras {MAX_REINTENTOS + 1} intentos. "
        f"Último error: {ultimo_error}"
    ) from ultimo_error


def _guardar_resultado(
    energy_perf_id: int,
    entrada: EnergyPerformanceInput,
    recomendacion: RecomendacionEnergia,
    log: AgentCallLog,
) -> None:
    """Persiste la recomendación en TimescaleDB."""
    try:
        nuevo_id = guardar_recomendacion_energia(
            energy_perf_id=energy_perf_id,
            jerarquia=entrada.jerarquia,
            zona_operativa=recomendacion.zona_operativa,
            consumo_actual=recomendacion.consumo_actual,
            consumo_optimo=recomendacion.consumo_optimo,
            recomendacion=recomendacion.recomendacion,
            impacto_estimado=recomendacion.impacto_estimado,
            fuente=recomendacion.fuente,
            modelo_usado=log.modelo_usado,
            tokens_usados=log.tokens_total,
            latencia_ms=log.latencia_ms,
        )
        logger.info(
            "Recomendación guardada — id=%d energy_perf_id=%d",
            nuevo_id,
            energy_perf_id,
        )
    except Exception as e:
        logger.error("Error al guardar recomendación en DB: %s", str(e))
