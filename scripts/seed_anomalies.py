"""
seed_anomalies.py — Generación de datos de prueba realistas

Inserta en TimescaleDB:
  - 20 clusters de anomalías en anomaly_clusters
  - 8 registros de rendimiento energético en energy_performance

Los patrones de anomalía simulados son:
  1. Desgaste de rodamiento (vibración eje_y + temperatura)
  2. Cavitación (vibración banda ancha + presión + caudal)
  3. Desalineación (vibración axial + radial)
  4. Desequilibrio de impulsor (vibración 1x RPM)
  5. Holgura mecánica (múltiples armónicas de vibración)
  6. Patrón ambiguo / transitorio (baja confianza esperada)

Uso:
    python scripts/seed_anomalies.py
    python scripts/seed_anomalies.py --reset   # Borra datos existentes primero
"""

import sys
import os
import json
import argparse
import random
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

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

# Semilla aleatoria para reproducibilidad
random.seed(42)

# Fecha base: hace 30 días desde hoy
FECHA_BASE = datetime.now(timezone.utc) - timedelta(days=30)


# ============================================================
# Definición de clusters de anomalías
# ============================================================

def _ts(dias: float, horas: float = 0) -> str:
    """Genera un timestamp ISO a partir de un offset en días/horas desde FECHA_BASE."""
    return (FECHA_BASE + timedelta(days=dias, hours=horas)).isoformat()


# 20 clusters realistas con patrones industriales típicos
ANOMALY_CLUSTERS = [

    # ── PATRÓN 1: Desgaste de rodamiento — 5 casos ─────────────────────────

    {   # Etapa 2 — desarrollo incipiente
        "cluster_id": 1001,
        "jerarquia": "Planta_Norte/Estacion_1/Bomba_A1",
        "fecha_inicio": _ts(0, 8),
        "fecha_fin":    _ts(0, 8.75),
        "cantidad_eventos": 18,
        "variables_moda": ["eje_y_vibracion_mm_s", "temperatura_cojinete_libre_C"],
        "porcentaje_ponderado": {
            "eje_y_vibracion_mm_s":        0.82,
            "temperatura_cojinete_libre_C": 0.71,
        },
    },
    {   # Etapa 3 — falla avanzada, temperatura crítica
        "cluster_id": 1002,
        "jerarquia": "Planta_Norte/Estacion_2/Bomba_A2",
        "fecha_inicio": _ts(1, 14),
        "fecha_fin":    _ts(1, 16.5),
        "cantidad_eventos": 47,
        "variables_moda": [
            "eje_y_vibracion_mm_s",
            "temperatura_cojinete_libre_C",
            "eje_x_vibracion_mm_s",
        ],
        "porcentaje_ponderado": {
            "eje_y_vibracion_mm_s":        0.91,
            "temperatura_cojinete_libre_C": 0.88,
            "eje_x_vibracion_mm_s":        0.64,
        },
    },
    {   # Rodamiento lado accionamiento — desgaste por corriente eléctrica (EDM)
        "cluster_id": 1003,
        "jerarquia": "Planta_Sur/Estacion_1/Bomba_B1",
        "fecha_inicio": _ts(3, 6),
        "fecha_fin":    _ts(3, 7.2),
        "cantidad_eventos": 23,
        "variables_moda": [
            "eje_y_vibracion_mm_s",
            "temperatura_cojinete_accionamiento_C",
            "corriente_motor_A",
        ],
        "porcentaje_ponderado": {
            "eje_y_vibracion_mm_s":                  0.78,
            "temperatura_cojinete_accionamiento_C":   0.73,
            "corriente_motor_A":                      0.52,
        },
    },
    {   # Rodamiento con contaminación — desgaste abrasivo
        "cluster_id": 1004,
        "jerarquia": "Planta_Este/Estacion_3/Bomba_C2",
        "fecha_inicio": _ts(5, 20),
        "fecha_fin":    _ts(5, 21.5),
        "cantidad_eventos": 34,
        "variables_moda": [
            "eje_y_vibracion_mm_s",
            "temperatura_cojinete_libre_C",
            "temperatura_cojinete_accionamiento_C",
        ],
        "porcentaje_ponderado": {
            "eje_y_vibracion_mm_s":                  0.85,
            "temperatura_cojinete_libre_C":           0.79,
            "temperatura_cojinete_accionamiento_C":   0.68,
        },
    },
    {   # Rodamiento — falla inminente (Etapa 4)
        "cluster_id": 1005,
        "jerarquia": "Planta_Oeste/Estacion_2/Bomba_D1",
        "fecha_inicio": _ts(7, 3),
        "fecha_fin":    _ts(7, 6),
        "cantidad_eventos": 89,
        "variables_moda": [
            "eje_y_vibracion_mm_s",
            "eje_x_vibracion_mm_s",
            "temperatura_cojinete_libre_C",
            "temperatura_cojinete_accionamiento_C",
            "vibracion_global_mm_s",
        ],
        "porcentaje_ponderado": {
            "eje_y_vibracion_mm_s":                  0.95,
            "eje_x_vibracion_mm_s":                  0.88,
            "temperatura_cojinete_libre_C":           0.92,
            "temperatura_cojinete_accionamiento_C":   0.87,
            "vibracion_global_mm_s":                  0.83,
        },
    },

    # ── PATRÓN 2: Cavitación — 4 casos ─────────────────────────────────────

    {   # Cavitación moderada — exceso de caudal
        "cluster_id": 1006,
        "jerarquia": "Planta_Norte/Estacion_3/Bomba_A3",
        "fecha_inicio": _ts(2, 10),
        "fecha_fin":    _ts(2, 12),
        "cantidad_eventos": 41,
        "variables_moda": [
            "vibracion_banda_ancha_g",
            "presion_succion_bar",
            "caudal_entrada_m3h",
        ],
        "porcentaje_ponderado": {
            "vibracion_banda_ancha_g": 0.87,
            "presion_succion_bar":     0.76,
            "caudal_entrada_m3h":      0.61,
        },
    },
    {   # Cavitación severa — nivel bajo en tanque
        "cluster_id": 1007,
        "jerarquia": "Planta_Sur/Estacion_2/Bomba_B2",
        "fecha_inicio": _ts(4, 22),
        "fecha_fin":    _ts(5, 2),
        "cantidad_eventos": 76,
        "variables_moda": [
            "vibracion_banda_ancha_g",
            "presion_succion_bar",
            "caudal_salida_m3h",
            "presion_descarga_bar",
        ],
        "porcentaje_ponderado": {
            "vibracion_banda_ancha_g": 0.93,
            "presion_succion_bar":     0.89,
            "caudal_salida_m3h":       0.72,
            "presion_descarga_bar":    0.65,
        },
    },
    {   # Cavitación + temperatura fluido alta
        "cluster_id": 1008,
        "jerarquia": "Planta_Este/Estacion_1/Bomba_C1",
        "fecha_inicio": _ts(8, 7),
        "fecha_fin":    _ts(8, 9),
        "cantidad_eventos": 53,
        "variables_moda": [
            "vibracion_banda_ancha_g",
            "presion_succion_bar",
            "temperatura_fluido_C",
        ],
        "porcentaje_ponderado": {
            "vibracion_banda_ancha_g": 0.84,
            "presion_succion_bar":     0.80,
            "temperatura_fluido_C":    0.68,
        },
    },
    {   # Cavitación leve — detección temprana
        "cluster_id": 1009,
        "jerarquia": "Planta_Oeste/Estacion_1/Bomba_D2",
        "fecha_inicio": _ts(10, 15),
        "fecha_fin":    _ts(10, 15.5),
        "cantidad_eventos": 12,
        "variables_moda": [
            "vibracion_banda_ancha_g",
            "presion_succion_bar",
        ],
        "porcentaje_ponderado": {
            "vibracion_banda_ancha_g": 0.64,
            "presion_succion_bar":     0.58,
        },
    },

    # ── PATRÓN 3: Desalineación — 3 casos ──────────────────────────────────

    {   # Desalineación angular — alta vibración axial
        "cluster_id": 1010,
        "jerarquia": "Planta_Norte/Estacion_2/Bomba_A2",
        "fecha_inicio": _ts(6, 9),
        "fecha_fin":    _ts(6, 11),
        "cantidad_eventos": 38,
        "variables_moda": [
            "eje_z_vibracion_axial_mm_s",
            "eje_y_vibracion_mm_s",
            "eje_x_vibracion_mm_s",
        ],
        "porcentaje_ponderado": {
            "eje_z_vibracion_axial_mm_s": 0.86,
            "eje_y_vibracion_mm_s":       0.72,
            "eje_x_vibracion_mm_s":       0.68,
        },
    },
    {   # Desalineación paralela — 2x RPM dominante
        "cluster_id": 1011,
        "jerarquia": "Planta_Sur/Estacion_3/Bomba_B3",
        "fecha_inicio": _ts(9, 6),
        "fecha_fin":    _ts(9, 8),
        "cantidad_eventos": 29,
        "variables_moda": [
            "eje_y_vibracion_mm_s",
            "eje_x_vibracion_mm_s",
            "vibracion_acoplamiento_mm_s",
        ],
        "porcentaje_ponderado": {
            "eje_y_vibracion_mm_s":        0.81,
            "eje_x_vibracion_mm_s":        0.77,
            "vibracion_acoplamiento_mm_s": 0.69,
        },
    },
    {   # Desalineación combinada + rodamiento (interacción)
        "cluster_id": 1012,
        "jerarquia": "Planta_Este/Estacion_2/Bomba_C3",
        "fecha_inicio": _ts(12, 18),
        "fecha_fin":    _ts(12, 20),
        "cantidad_eventos": 44,
        "variables_moda": [
            "eje_z_vibracion_axial_mm_s",
            "eje_y_vibracion_mm_s",
            "temperatura_cojinete_libre_C",
        ],
        "porcentaje_ponderado": {
            "eje_z_vibracion_axial_mm_s":  0.78,
            "eje_y_vibracion_mm_s":        0.74,
            "temperatura_cojinete_libre_C": 0.61,
        },
    },

    # ── PATRÓN 4: Desequilibrio de impulsor — 3 casos ──────────────────────

    {   # Desequilibrio por depósitos en paletas
        "cluster_id": 1013,
        "jerarquia": "Planta_Oeste/Estacion_3/Bomba_D3",
        "fecha_inicio": _ts(11, 10),
        "fecha_fin":    _ts(11, 12),
        "cantidad_eventos": 31,
        "variables_moda": [
            "eje_y_vibracion_mm_s",
            "eje_x_vibracion_mm_s",
            "vibracion_1x_rpm_mm_s",
        ],
        "porcentaje_ponderado": {
            "eje_y_vibracion_mm_s":   0.84,
            "eje_x_vibracion_mm_s":   0.79,
            "vibracion_1x_rpm_mm_s":  0.88,
        },
    },
    {   # Desequilibrio por desgaste asimétrico del impulsor
        "cluster_id": 1014,
        "jerarquia": "Planta_Norte/Estacion_3/Bomba_A3",
        "fecha_inicio": _ts(14, 7),
        "fecha_fin":    _ts(14, 9),
        "cantidad_eventos": 36,
        "variables_moda": [
            "vibracion_1x_rpm_mm_s",
            "eje_y_vibracion_mm_s",
            "caudal_salida_m3h",
        ],
        "porcentaje_ponderado": {
            "vibracion_1x_rpm_mm_s": 0.91,
            "eje_y_vibracion_mm_s":  0.82,
            "caudal_salida_m3h":     0.55,
        },
    },
    {   # Desequilibrio leve — post mantenimiento
        "cluster_id": 1015,
        "jerarquia": "Planta_Sur/Estacion_1/Bomba_B1",
        "fecha_inicio": _ts(16, 13),
        "fecha_fin":    _ts(16, 13.5),
        "cantidad_eventos": 9,
        "variables_moda": [
            "vibracion_1x_rpm_mm_s",
            "eje_y_vibracion_mm_s",
        ],
        "porcentaje_ponderado": {
            "vibracion_1x_rpm_mm_s": 0.67,
            "eje_y_vibracion_mm_s":  0.61,
        },
    },

    # ── PATRÓN 5: Holgura mecánica — 2 casos ───────────────────────────────

    {   # Holgura en base / pernos sueltos
        "cluster_id": 1016,
        "jerarquia": "Planta_Este/Estacion_3/Bomba_C2",
        "fecha_inicio": _ts(13, 20),
        "fecha_fin":    _ts(13, 22),
        "cantidad_eventos": 27,
        "variables_moda": [
            "eje_y_vibracion_mm_s",
            "eje_x_vibracion_mm_s",
            "vibracion_subarmonica_mm_s",
            "vibracion_global_mm_s",
        ],
        "porcentaje_ponderado": {
            "eje_y_vibracion_mm_s":        0.76,
            "eje_x_vibracion_mm_s":        0.71,
            "vibracion_subarmonica_mm_s":  0.68,
            "vibracion_global_mm_s":       0.65,
        },
    },
    {   # Holgura en cojinete — aro exterior flojo
        "cluster_id": 1017,
        "jerarquia": "Planta_Oeste/Estacion_2/Bomba_D2",
        "fecha_inicio": _ts(18, 5),
        "fecha_fin":    _ts(18, 7),
        "cantidad_eventos": 33,
        "variables_moda": [
            "eje_y_vibracion_mm_s",
            "vibracion_subarmonica_mm_s",
            "temperatura_cojinete_libre_C",
        ],
        "porcentaje_ponderado": {
            "eje_y_vibracion_mm_s":       0.79,
            "vibracion_subarmonica_mm_s": 0.74,
            "temperatura_cojinete_libre_C": 0.57,
        },
    },

    # ── PATRÓN 6: Ambiguos / transitorios — 3 casos (baja confianza esperada)

    {   # Transitorio de proceso — arranque brusco
        "cluster_id": 1018,
        "jerarquia": "Planta_Norte/Estacion_1/Bomba_A1",
        "fecha_inicio": _ts(20, 6),
        "fecha_fin":    _ts(20, 6.13),  # ~8 minutos
        "cantidad_eventos": 7,
        "variables_moda": [
            "corriente_motor_A",
            "eje_y_vibracion_mm_s",
            "presion_descarga_bar",
        ],
        "porcentaje_ponderado": {
            "corriente_motor_A":     0.48,
            "eje_y_vibracion_mm_s":  0.42,
            "presion_descarga_bar":  0.38,
        },
    },
    {   # Multi-causa — vibración + energía + temperatura simultáneos
        "cluster_id": 1019,
        "jerarquia": "Planta_Sur/Estacion_2/Bomba_B2",
        "fecha_inicio": _ts(22, 10),
        "fecha_fin":    _ts(22, 11),
        "cantidad_eventos": 21,
        "variables_moda": [
            "eje_y_vibracion_mm_s",
            "consumo_kw",
            "temperatura_cojinete_libre_C",
            "presion_succion_bar",
        ],
        "porcentaje_ponderado": {
            "eje_y_vibracion_mm_s":        0.55,
            "consumo_kw":                  0.51,
            "temperatura_cojinete_libre_C": 0.49,
            "presion_succion_bar":         0.44,
        },
    },
    {   # Anomalía eléctrica — picos de corriente
        "cluster_id": 1020,
        "jerarquia": "Planta_Este/Estacion_1/Bomba_C1",
        "fecha_inicio": _ts(25, 14),
        "fecha_fin":    _ts(25, 14.33),  # ~20 minutos
        "cantidad_eventos": 14,
        "variables_moda": [
            "corriente_motor_A",
            "tension_motor_V",
            "factor_potencia",
        ],
        "porcentaje_ponderado": {
            "corriente_motor_A": 0.69,
            "tension_motor_V":   0.45,
            "factor_potencia":   0.41,
        },
    },
]


# ============================================================
# Datos de rendimiento energético
# ============================================================

ENERGY_RECORDS = [
    # Zona eficiente
    {
        "jerarquia":          "Planta_Norte/Estacion_1/Bomba_A1",
        "fecha_medicion":     _ts(1, 0),
        "consumo_actual_kwh": 54.1,
        "consumo_optimo_kwh": 51.8,
        "eficiencia_pct":     95.8,
        "zona_operativa":     "eficiente",
    },
    # Zona eficiente — límite superior
    {
        "jerarquia":          "Planta_Norte/Estacion_2/Bomba_A2",
        "fecha_medicion":     _ts(2, 0),
        "consumo_actual_kwh": 67.9,
        "consumo_optimo_kwh": 62.4,
        "eficiencia_pct":     91.9,
        "zona_operativa":     "eficiente",
    },
    # Zona ineficiente — candidato VFD
    {
        "jerarquia":          "Planta_Sur/Estacion_1/Bomba_B1",
        "fecha_medicion":     _ts(3, 0),
        "consumo_actual_kwh": 85.4,
        "consumo_optimo_kwh": 67.2,
        "eficiencia_pct":     78.7,
        "zona_operativa":     "ineficiente",
    },
    # Zona ineficiente — desgaste de anillo de desgaste
    {
        "jerarquia":          "Planta_Sur/Estacion_2/Bomba_B2",
        "fecha_medicion":     _ts(4, 0),
        "consumo_actual_kwh": 93.7,
        "consumo_optimo_kwh": 74.1,
        "eficiencia_pct":     79.1,
        "zona_operativa":     "ineficiente",
    },
    # Zona crítica — falla mecánica correlacionada
    {
        "jerarquia":          "Planta_Este/Estacion_1/Bomba_C1",
        "fecha_medicion":     _ts(5, 0),
        "consumo_actual_kwh": 142.8,
        "consumo_optimo_kwh": 98.5,
        "eficiencia_pct":     69.0,
        "zona_operativa":     "critica",
    },
    # Zona crítica — motor sobredimensionado + sin VFD
    {
        "jerarquia":          "Planta_Este/Estacion_2/Bomba_C2",
        "fecha_medicion":     _ts(6, 0),
        "consumo_actual_kwh": 118.3,
        "consumo_optimo_kwh": 88.6,
        "eficiencia_pct":     74.9,
        "zona_operativa":     "critica",
    },
    # Zona eficiente — post mantenimiento (comparar con C2)
    {
        "jerarquia":          "Planta_Oeste/Estacion_1/Bomba_D1",
        "fecha_medicion":     _ts(7, 0),
        "consumo_actual_kwh": 48.2,
        "consumo_optimo_kwh": 46.5,
        "eficiencia_pct":     96.5,
        "zona_operativa":     "eficiente",
    },
    # Zona ineficiente — operación fuera del BEP
    {
        "jerarquia":          "Planta_Oeste/Estacion_2/Bomba_D2",
        "fecha_medicion":     _ts(8, 0),
        "consumo_actual_kwh": 107.6,
        "consumo_optimo_kwh": 83.9,
        "eficiencia_pct":     78.0,
        "zona_operativa":     "ineficiente",
    },
]


# ============================================================
# Funciones de inserción
# ============================================================

def insertar_cluster(cur, cluster: dict) -> int:
    """Inserta un cluster de anomalías en TimescaleDB. Retorna el ID insertado."""
    sql = """
        INSERT INTO anomaly_clusters (
            cluster_id,
            jerarquia,
            fecha_inicio,
            fecha_fin,
            cantidad_eventos,
            variables_moda,
            porcentaje_ponderado,
            procesado
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, FALSE)
        RETURNING id;
    """
    cur.execute(sql, (
        cluster["cluster_id"],
        cluster["jerarquia"],
        cluster["fecha_inicio"],
        cluster["fecha_fin"],
        cluster["cantidad_eventos"],
        cluster["variables_moda"],
        json.dumps(cluster["porcentaje_ponderado"]),
    ))
    return cur.fetchone()[0]


def insertar_energy_record(cur, record: dict) -> int:
    """Inserta un registro de rendimiento energético. Retorna el ID insertado."""
    sql = """
        INSERT INTO energy_performance (
            jerarquia,
            fecha_medicion,
            consumo_actual_kwh,
            consumo_optimo_kwh,
            eficiencia_pct,
            zona_operativa,
            procesado
        ) VALUES (%s, %s, %s, %s, %s, %s, FALSE)
        RETURNING id;
    """
    cur.execute(sql, (
        record["jerarquia"],
        record["fecha_medicion"],
        record["consumo_actual_kwh"],
        record["consumo_optimo_kwh"],
        record["eficiencia_pct"],
        record["zona_operativa"],
    ))
    return cur.fetchone()[0]


def reset_datos(conn) -> None:
    """Elimina todos los datos de prueba existentes."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM interpretaciones_ai;")
        cur.execute("DELETE FROM anomaly_clusters;")
        cur.execute("DELETE FROM recomendaciones_energia;")
        cur.execute("DELETE FROM energy_performance;")
    conn.commit()
    print("  ✓ Tablas vaciadas.\n")


# ============================================================
# Entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Generación de datos de prueba de anomalías")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Borrar datos existentes antes de insertar",
    )
    args = parser.parse_args()

    print("\nUptime AI — Seed de datos de anomalías y energía")
    print("=" * 55)

    try:
        conn = psycopg2.connect(**TIMESCALE_CONFIG)
        print("✓ Conectado a TimescaleDB\n")
    except psycopg2.OperationalError as e:
        print(f"✗ No se pudo conectar a TimescaleDB: {e}")
        print("  ¿Está corriendo 'docker compose up -d' y se ejecutó setup_db.py?")
        sys.exit(1)

    if args.reset:
        print("Vaciando tablas...")
        reset_datos(conn)

    # Insertar clusters de anomalías
    print("Insertando clusters de anomalías...")
    print("-" * 45)
    clusters_insertados = 0

    with conn.cursor() as cur:
        for cluster in ANOMALY_CLUSTERS:
            try:
                nuevo_id = insertar_cluster(cur, cluster)
                # Clasificar el patrón para mostrar en consola
                vars_lower = [v.lower() for v in cluster["variables_moda"]]
                if any("banda_ancha" in v or "presion_succion" in v for v in vars_lower):
                    patron = "Cavitación"
                elif any("axial" in v for v in vars_lower):
                    patron = "Desalineación"
                elif any("1x_rpm" in v for v in vars_lower):
                    patron = "Desequilibrio"
                elif any("subarmonica" in v for v in vars_lower):
                    patron = "Holgura mecánica"
                elif (any("eje_y" in v for v in vars_lower)
                      and any("temp" in v for v in vars_lower)):
                    patron = "Rodamiento"
                else:
                    patron = "Ambiguo/Eléctrico"

                print(
                    f"  ✓ cluster_id={cluster['cluster_id']:4d} | "
                    f"{cluster['jerarquia']:<40} | "
                    f"{patron:<18} | id={nuevo_id}"
                )
                clusters_insertados += 1
            except Exception as e:
                conn.rollback()
                print(f"  ✗ Error en cluster_id={cluster['cluster_id']}: {e}")
                continue

    conn.commit()
    print(f"\n  Total clusters insertados: {clusters_insertados}/{len(ANOMALY_CLUSTERS)}")

    # Insertar registros energéticos
    print("\nInsertando registros de rendimiento energético...")
    print("-" * 45)
    energy_insertados = 0

    with conn.cursor() as cur:
        for record in ENERGY_RECORDS:
            try:
                nuevo_id = insertar_energy_record(cur, record)
                exceso_pct = (
                    (record["consumo_actual_kwh"] - record["consumo_optimo_kwh"])
                    / record["consumo_optimo_kwh"] * 100
                )
                print(
                    f"  ✓ id={nuevo_id:2d} | {record['jerarquia']:<40} | "
                    f"zona={record['zona_operativa']:<11} | "
                    f"exceso={exceso_pct:+.1f}%"
                )
                energy_insertados += 1
            except Exception as e:
                conn.rollback()
                print(f"  ✗ Error en {record['jerarquia']}: {e}")
                continue

    conn.commit()
    print(f"\n  Total registros energéticos insertados: {energy_insertados}/{len(ENERGY_RECORDS)}")

    # Resumen final
    print("\n" + "=" * 55)
    print("Resumen por patrón de anomalía:")
    print("=" * 55)
    patrones = {
        "Rodamiento":       [1001, 1002, 1003, 1004, 1005],
        "Cavitación":       [1006, 1007, 1008, 1009],
        "Desalineación":    [1010, 1011, 1012],
        "Desequilibrio":    [1013, 1014, 1015],
        "Holgura mecánica": [1016, 1017],
        "Ambiguo":          [1018, 1019, 1020],
    }
    for patron, ids in patrones.items():
        print(f"  {patron:<20} {len(ids):2d} clusters  {ids}")

    print(f"\n  Energéticos:")
    for zona in ["eficiente", "ineficiente", "critica"]:
        count = sum(1 for r in ENERGY_RECORDS if r["zona_operativa"] == zona)
        print(f"    {zona:<12} {count} registros")

    conn.close()
    print("\n✓ Seed completado exitosamente.")
    print("\nPara procesar con los agentes:")
    print("  from src.agents.anomaly_agent import interpretar_anomalia")
    print("  resultado, log = interpretar_anomalia(cluster_id=1001)")


if __name__ == "__main__":
    main()
