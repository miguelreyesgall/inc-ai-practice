"""
timescale.py — Conexión y consultas a TimescaleDB

Expone funciones para:
  - Obtener una conexión a TimescaleDB
  - Consultar clusters de anomalías por cluster_id
  - Guardar interpretaciones generadas por el Agente 1
  - Consultar datos de rendimiento energético
  - Guardar recomendaciones del Agente 2
"""

import os
import json
from datetime import datetime
from typing import Any

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Configuración de conexión
# ============================================================

TIMESCALE_CONFIG = {
    "host":     os.getenv("TIMESCALE_HOST", "localhost"),
    "port":     int(os.getenv("TIMESCALE_PORT", 5433)),
    "dbname":   os.getenv("TIMESCALE_DB", "uptime_sensors"),
    "user":     os.getenv("TIMESCALE_USER", "uptime_user"),
    "password": os.getenv("TIMESCALE_PASSWORD", "uptime_pass"),
}


def get_connection() -> psycopg2.extensions.connection:
    """
    Abre y retorna una conexión a TimescaleDB.
    El llamador es responsable de cerrarla con conn.close().

    Raises:
        RuntimeError: Si no se puede establecer la conexión.
    """
    try:
        conn = psycopg2.connect(**TIMESCALE_CONFIG)
        # Usar DictCursor para obtener filas como diccionarios
        return conn
    except psycopg2.OperationalError as e:
        raise RuntimeError(
            f"No se pudo conectar a TimescaleDB "
            f"({TIMESCALE_CONFIG['host']}:{TIMESCALE_CONFIG['port']}): {e}"
        ) from e


# ============================================================
# Consultas — Clusters de anomalías
# ============================================================

def obtener_cluster(cluster_id: int) -> dict[str, Any] | None:
    """
    Consulta un cluster de anomalías por su cluster_id.

    Retorna el registro más reciente si hay múltiples con el mismo cluster_id
    (puede ocurrir si el mismo cluster fue procesado en diferentes períodos).

    Args:
        cluster_id: Identificador del cluster a consultar.

    Returns:
        Diccionario con los datos del cluster, o None si no existe.

    Raises:
        RuntimeError: Si falla la conexión o la consulta.
    """
    sql = """
        SELECT
            id,
            cluster_id,
            jerarquia,
            fecha_inicio,
            fecha_fin,
            cantidad_eventos,
            variables_moda,
            porcentaje_ponderado,
            procesado,
            created_at,
            EXTRACT(EPOCH FROM (fecha_fin - fecha_inicio)) / 60 AS duracion_minutos
        FROM anomaly_clusters
        WHERE cluster_id = %s
        ORDER BY created_at DESC
        LIMIT 1;
    """
    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (cluster_id,))
            fila = cur.fetchone()

        if fila is None:
            return None

        resultado = dict(fila)

        # Convertir datetimes a ISO string para serialización JSON
        for campo in ("fecha_inicio", "fecha_fin", "created_at"):
            if isinstance(resultado.get(campo), datetime):
                resultado[campo] = resultado[campo].isoformat()

        # Convertir duracion_minutos a float
        if resultado.get("duracion_minutos") is not None:
            resultado["duracion_minutos"] = float(resultado["duracion_minutos"])

        # porcentaje_ponderado ya viene como dict desde psycopg2 (JSONB)
        # variables_moda ya viene como list (TEXT[])

        return resultado

    finally:
        conn.close()


def obtener_clusters_sin_procesar(limite: int = 10) -> list[dict[str, Any]]:
    """
    Retorna clusters de anomalías que aún no han sido procesados por el agente.

    Args:
        limite: Máximo de clusters a retornar.

    Returns:
        Lista de diccionarios con los datos de cada cluster.
    """
    sql = """
        SELECT
            id,
            cluster_id,
            jerarquia,
            fecha_inicio,
            fecha_fin,
            cantidad_eventos,
            variables_moda,
            porcentaje_ponderado,
            procesado,
            created_at,
            EXTRACT(EPOCH FROM (fecha_fin - fecha_inicio)) / 60 AS duracion_minutos
        FROM anomaly_clusters
        WHERE procesado = FALSE
        ORDER BY fecha_inicio DESC
        LIMIT %s;
    """
    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (limite,))
            filas = cur.fetchall()

        resultados = []
        for fila in filas:
            r = dict(fila)
            for campo in ("fecha_inicio", "fecha_fin", "created_at"):
                if isinstance(r.get(campo), datetime):
                    r[campo] = r[campo].isoformat()
            if r.get("duracion_minutos") is not None:
                r["duracion_minutos"] = float(r["duracion_minutos"])
            resultados.append(r)

        return resultados

    finally:
        conn.close()


def marcar_cluster_procesado(cluster_id: int) -> None:
    """Marca un cluster como procesado (procesado = TRUE)."""
    sql = "UPDATE anomaly_clusters SET procesado = TRUE WHERE cluster_id = %s;"
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, (cluster_id,))
        conn.commit()
    finally:
        conn.close()


# ============================================================
# Escritura — Interpretaciones del Agente 1
# ============================================================

def guardar_interpretacion(
    cluster_id: int,
    diagnostico: str,
    causas_probables: list[str],
    severidad: str,
    confianza: float,
    acciones_recomendadas: list[str],
    referencia_fuente: str,
    evidencia_soporte: str,
    requiere_revision_humana: bool,
    modelo_usado: str | None = None,
    tokens_usados: int | None = None,
    latencia_ms: int | None = None,
) -> int:
    """
    Inserta una interpretación generada por el Agente 1 en la tabla
    interpretaciones_ai.

    Returns:
        ID del registro insertado.
    """
    sql = """
        INSERT INTO interpretaciones_ai (
            cluster_id,
            diagnostico,
            causas_probables,
            severidad,
            confianza,
            acciones_recomendadas,
            referencia_fuente,
            evidencia_soporte,
            requiere_revision_humana,
            modelo_usado,
            tokens_usados,
            latencia_ms
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        RETURNING id;
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, (
                cluster_id,
                diagnostico,
                causas_probables,        # psycopg2 convierte list → TEXT[]
                severidad,
                confianza,
                acciones_recomendadas,   # psycopg2 convierte list → TEXT[]
                referencia_fuente,
                evidencia_soporte,
                requiere_revision_humana,
                modelo_usado,
                tokens_usados,
                latencia_ms,
            ))
            nuevo_id = cur.fetchone()[0]
        conn.commit()
        return nuevo_id
    finally:
        conn.close()


# ============================================================
# Consultas — Rendimiento energético
# ============================================================

def obtener_energy_performance(energy_perf_id: int) -> dict[str, Any] | None:
    """
    Consulta un registro de rendimiento energético por su ID.

    Returns:
        Diccionario con los datos, o None si no existe.
    """
    sql = """
        SELECT
            id,
            jerarquia,
            fecha_medicion,
            consumo_actual_kwh,
            consumo_optimo_kwh,
            eficiencia_pct,
            zona_operativa,
            procesado,
            created_at
        FROM energy_performance
        WHERE id = %s;
    """
    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (energy_perf_id,))
            fila = cur.fetchone()

        if fila is None:
            return None

        resultado = dict(fila)
        for campo in ("fecha_medicion", "created_at"):
            if isinstance(resultado.get(campo), datetime):
                resultado[campo] = resultado[campo].isoformat()

        return resultado

    finally:
        conn.close()


# ============================================================
# Escritura — Recomendaciones del Agente 2
# ============================================================

def guardar_recomendacion_energia(
    energy_perf_id: int,
    jerarquia: str,
    zona_operativa: str,
    consumo_actual: float,
    consumo_optimo: float,
    recomendacion: str,
    impacto_estimado: str,
    fuente: str,
    modelo_usado: str | None = None,
    tokens_usados: int | None = None,
    latencia_ms: int | None = None,
) -> int:
    """
    Inserta una recomendación generada por el Agente 2 en la tabla
    recomendaciones_energia.

    Returns:
        ID del registro insertado.
    """
    sql = """
        INSERT INTO recomendaciones_energia (
            energy_perf_id,
            jerarquia,
            zona_operativa,
            consumo_actual,
            consumo_optimo,
            recomendacion,
            impacto_estimado,
            fuente,
            modelo_usado,
            tokens_usados,
            latencia_ms
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        RETURNING id;
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, (
                energy_perf_id,
                jerarquia,
                zona_operativa,
                consumo_actual,
                consumo_optimo,
                recomendacion,
                impacto_estimado,
                fuente,
                modelo_usado,
                tokens_usados,
                latencia_ms,
            ))
            nuevo_id = cur.fetchone()[0]
        conn.commit()
        return nuevo_id
    finally:
        conn.close()
