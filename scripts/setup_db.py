"""
setup_db.py — Inicialización de esquemas de base de datos

Crea todas las tablas necesarias en:
  - TimescaleDB: anomaly_clusters, interpretaciones_ai, energy_performance, recomendaciones_energia
  - pgvector:    documentos (con extensión vector)

Uso:
    python scripts/setup_db.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import psycopg2
from dotenv import load_dotenv

load_dotenv()


# ============================================================
# Configuración de conexiones desde variables de entorno
# ============================================================

TIMESCALE_CONFIG = {
    "host":     os.getenv("TIMESCALE_HOST", "localhost"),
    "port":     int(os.getenv("TIMESCALE_PORT", 5433)),
    "dbname":   os.getenv("TIMESCALE_DB", "uptime_sensors"),
    "user":     os.getenv("TIMESCALE_USER", "uptime_user"),
    "password": os.getenv("TIMESCALE_PASSWORD", "uptime_pass"),
}

PGVECTOR_CONFIG = {
    "host":     os.getenv("PGVECTOR_HOST", "localhost"),
    "port":     int(os.getenv("PGVECTOR_PORT", 5432)),
    "dbname":   os.getenv("PGVECTOR_DB", "uptime_ai"),
    "user":     os.getenv("PGVECTOR_USER", "uptime_user"),
    "password": os.getenv("PGVECTOR_PASSWORD", "uptime_pass"),
}


# ============================================================
# DDL — TimescaleDB
# ============================================================

TIMESCALE_DDL = [

    # Tabla de clusters de anomalías detectados por los modelos neuronales
    """
    CREATE TABLE IF NOT EXISTS anomaly_clusters (
        id                   SERIAL PRIMARY KEY,
        cluster_id           INTEGER NOT NULL,
        jerarquia            VARCHAR(200) NOT NULL,
        fecha_inicio         TIMESTAMPTZ NOT NULL,
        fecha_fin            TIMESTAMPTZ NOT NULL,
        cantidad_eventos     INTEGER NOT NULL DEFAULT 0,
        variables_moda       TEXT[] NOT NULL DEFAULT '{}',
        porcentaje_ponderado JSONB NOT NULL DEFAULT '{}',
        procesado            BOOLEAN NOT NULL DEFAULT FALSE,
        created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,

    # Convertir a hypertable particionado por tiempo
    """
    SELECT create_hypertable(
        'anomaly_clusters',
        'fecha_inicio',
        if_not_exists => TRUE
    );
    """,

    # Tabla de interpretaciones generadas por el Agente 1
    """
    CREATE TABLE IF NOT EXISTS interpretaciones_ai (
        id                       SERIAL PRIMARY KEY,
        cluster_id               INTEGER NOT NULL,
        diagnostico              TEXT NOT NULL,
        causas_probables         TEXT[] NOT NULL DEFAULT '{}',
        severidad                VARCHAR(20) NOT NULL
                                     CHECK (severidad IN ('Alta', 'Media', 'Baja')),
        confianza                FLOAT NOT NULL
                                     CHECK (confianza >= 0.0 AND confianza <= 1.0),
        acciones_recomendadas    TEXT[] NOT NULL DEFAULT '{}',
        referencia_fuente        TEXT,
        evidencia_soporte        TEXT,
        requiere_revision_humana BOOLEAN NOT NULL DEFAULT FALSE,
        modelo_usado             VARCHAR(100),
        tokens_usados            INTEGER,
        latencia_ms              INTEGER,
        created_at               TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,

    # Índice para consultas frecuentes por cluster
    """
    CREATE INDEX IF NOT EXISTS idx_interpretaciones_cluster_id
        ON interpretaciones_ai (cluster_id);
    """,

    # Índice para filtrar revisiones humanas pendientes
    """
    CREATE INDEX IF NOT EXISTS idx_interpretaciones_revision
        ON interpretaciones_ai (requiere_revision_humana)
        WHERE requiere_revision_humana = TRUE;
    """,

    # Tabla de datos de rendimiento energético (entrada del Agente 2)
    """
    CREATE TABLE IF NOT EXISTS energy_performance (
        id                  SERIAL PRIMARY KEY,
        jerarquia           VARCHAR(200) NOT NULL,
        fecha_medicion      TIMESTAMPTZ NOT NULL,
        consumo_actual_kwh  FLOAT NOT NULL,
        consumo_optimo_kwh  FLOAT NOT NULL,
        eficiencia_pct      FLOAT NOT NULL
                                CHECK (eficiencia_pct >= 0.0 AND eficiencia_pct <= 200.0),
        zona_operativa      VARCHAR(20)
                                CHECK (zona_operativa IN ('eficiente', 'ineficiente', 'critica')),
        procesado           BOOLEAN NOT NULL DEFAULT FALSE,
        created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,

    # Hypertable para energy_performance
    """
    SELECT create_hypertable(
        'energy_performance',
        'fecha_medicion',
        if_not_exists => TRUE
    );
    """,

    # Tabla de recomendaciones generadas por el Agente 2
    """
    CREATE TABLE IF NOT EXISTS recomendaciones_energia (
        id               SERIAL PRIMARY KEY,
        energy_perf_id   INTEGER NOT NULL,
        jerarquia        VARCHAR(200) NOT NULL,
        zona_operativa   VARCHAR(20) NOT NULL,
        consumo_actual   FLOAT NOT NULL,
        consumo_optimo   FLOAT NOT NULL,
        recomendacion    TEXT NOT NULL,
        impacto_estimado TEXT NOT NULL,
        fuente           TEXT,
        modelo_usado     VARCHAR(100),
        tokens_usados    INTEGER,
        latencia_ms      INTEGER,
        created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
]


# ============================================================
# DDL — pgvector (base de conocimiento RAG)
# ============================================================

PGVECTOR_DDL = [

    # Tabla de documentos técnicos embebidos para búsqueda semántica
    """
    CREATE TABLE IF NOT EXISTS documentos (
        id         SERIAL PRIMARY KEY,
        fuente     VARCHAR(200) NOT NULL,
        categoria  VARCHAR(100) NOT NULL,
        contenido  TEXT NOT NULL,
        embedding  vector(1536),
        metadata   JSONB NOT NULL DEFAULT '{}',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,

    # Índice IVFFlat para similitud coseno
    # lists=100 es apropiado para colecciones de hasta ~1M vectores
    """
    CREATE INDEX IF NOT EXISTS idx_documentos_embedding
        ON documentos
        USING ivfflat (embedding vector_cosine_ops)
        WITH (lists = 100);
    """,

    # Índice para filtrar por categoría del documento
    """
    CREATE INDEX IF NOT EXISTS idx_documentos_categoria
        ON documentos (categoria);
    """,
]


# ============================================================
# Funciones de setup
# ============================================================

def run_ddl(conn, statements: list[str], db_name: str) -> None:
    """Ejecuta una lista de sentencias DDL, haciendo commit tras cada una."""
    for stmt in statements:
        stmt_preview = stmt.strip()[:70].replace("\n", " ")
        print(f"  → {stmt_preview}...")
        try:
            with conn.cursor() as cur:
                cur.execute(stmt)
            conn.commit()
        except psycopg2.Error as e:
            conn.rollback()
            print(f"  ✗ Error en {db_name}: [{e.pgcode}] {e.pgerror.strip()}")
            raise
    print(f"  ✓ {db_name}: listo.\n")


def setup_timescaledb() -> None:
    """Habilita TimescaleDB y crea todas las tablas de series de tiempo."""
    print("=" * 55)
    print("Configurando TimescaleDB...")
    print("=" * 55)
    try:
        conn = psycopg2.connect(**TIMESCALE_CONFIG)
    except psycopg2.OperationalError as e:
        print(f"✗ No se pudo conectar a TimescaleDB: {e}")
        print("  ¿Está corriendo 'docker compose up -d'?")
        sys.exit(1)

    # CREATE EXTENSION requiere autocommit
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;")
        print("  → CREATE EXTENSION timescaledb ... OK")
    conn.autocommit = False

    run_ddl(conn, TIMESCALE_DDL, "TimescaleDB")
    conn.close()


def setup_pgvector() -> None:
    """Habilita pgvector y crea la tabla de documentos RAG."""
    print("=" * 55)
    print("Configurando pgvector...")
    print("=" * 55)
    try:
        conn = psycopg2.connect(**PGVECTOR_CONFIG)
    except psycopg2.OperationalError as e:
        print(f"✗ No se pudo conectar a pgvector: {e}")
        print("  ¿Está corriendo 'docker compose up -d'?")
        sys.exit(1)

    # CREATE EXTENSION requiere autocommit
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        print("  → CREATE EXTENSION vector ... OK")
    conn.autocommit = False

    run_ddl(conn, PGVECTOR_DDL, "pgvector")
    conn.close()


def verify_setup() -> None:
    """Imprime las tablas creadas en ambas bases de datos."""
    print("=" * 55)
    print("Verificando tablas creadas...")
    print("=" * 55)

    for label, config in [("TimescaleDB", TIMESCALE_CONFIG), ("pgvector", PGVECTOR_CONFIG)]:
        try:
            conn = psycopg2.connect(**config)
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT table_name
                    FROM information_schema.tables
                    WHERE table_schema = 'public'
                    ORDER BY table_name;
                """)
                tablas = [row[0] for row in cur.fetchall()]
            conn.close()
            print(f"  {label}: {tablas}")
        except Exception as e:
            print(f"  ✗ Error verificando {label}: {e}")

    print("\n✓ Setup completado exitosamente.")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    print("\nUptime AI — Inicialización de bases de datos\n")
    setup_timescaledb()
    setup_pgvector()
    verify_setup()
