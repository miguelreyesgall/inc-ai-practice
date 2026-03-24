"""
retrieval.py — Búsqueda semántica en pgvector

Función principal:
  - buscar_chunks(query, top_k, categoria) → list[DocumentoChunk]

Dado un texto de consulta:
  1. Genera su embedding con OpenAI text-embedding-3-small
  2. Ejecuta búsqueda de similitud coseno en pgvector
  3. Retorna los top-k chunks más relevantes con sus scores

Opcionalmente filtra por categoría (vibraciones, rodamientos, bombas, energia).
"""

import os

import psycopg2
from dotenv import load_dotenv

from src.rag.embeddings import generar_embedding
from src.database.schemas import DocumentoChunk

load_dotenv()

# ============================================================
# Configuración de conexión a pgvector
# ============================================================

PGVECTOR_CONFIG = {
    "host":     os.getenv("PGVECTOR_HOST", "localhost"),
    "port":     int(os.getenv("PGVECTOR_PORT", 5432)),
    "dbname":   os.getenv("PGVECTOR_DB", "uptime_ai"),
    "user":     os.getenv("PGVECTOR_USER", "uptime_user"),
    "password": os.getenv("PGVECTOR_PASSWORD", "uptime_pass"),
}

# Score mínimo de similitud coseno para incluir un resultado
# (1.0 = idéntico, 0.0 = sin relación, < 0.3 = probablemente irrelevante)
SIMILITUD_MINIMA = 0.30


# ============================================================
# Conexión a la base de datos
# ============================================================

def _get_connection() -> psycopg2.extensions.connection:
    """
    Abre y retorna una conexión a pgvector.
    El llamador es responsable de cerrarla.

    Raises:
        RuntimeError: Si no se puede establecer la conexión.
    """
    try:
        return psycopg2.connect(**PGVECTOR_CONFIG)
    except psycopg2.OperationalError as e:
        raise RuntimeError(
            f"No se pudo conectar a pgvector ({PGVECTOR_CONFIG['host']}:"
            f"{PGVECTOR_CONFIG['port']}): {e}"
        ) from e


# ============================================================
# Función principal de búsqueda
# ============================================================

def buscar_chunks(
    query: str,
    top_k: int = 3,
    categoria: str | None = None,
    similitud_minima: float = SIMILITUD_MINIMA,
) -> list[DocumentoChunk]:
    """
    Busca los chunks más relevantes en pgvector para una consulta dada.

    Args:
        query:           Texto de la consulta en lenguaje natural o técnico.
        top_k:           Número máximo de resultados a retornar (default: 3).
        categoria:       Filtrar por categoría: 'vibraciones', 'rodamientos',
                         'bombas', 'energia'. Si None, busca en toda la KB.
        similitud_minima: Score mínimo para incluir un resultado (default: 0.30).

    Returns:
        Lista de DocumentoChunk ordenados por similitud descendente.
        Puede estar vacía si ningún resultado supera similitud_minima.

    Raises:
        ValueError:  Si query está vacío o top_k < 1.
        RuntimeError: Si falla la conexión a pgvector o la generación de embedding.
    """
    if not query or not query.strip():
        raise ValueError("La consulta no puede estar vacía.")
    if top_k < 1:
        raise ValueError(f"top_k debe ser >= 1, recibido: {top_k}")

    # Paso 1: Generar embedding de la consulta
    query_embedding = generar_embedding(query)

    # Paso 2: Buscar en pgvector por similitud coseno
    conn = _get_connection()
    try:
        resultados = _ejecutar_busqueda(
            conn=conn,
            query_embedding=query_embedding,
            top_k=top_k,
            categoria=categoria,
            similitud_minima=similitud_minima,
        )
    finally:
        conn.close()

    return resultados


def _ejecutar_busqueda(
    conn,
    query_embedding: list[float],
    top_k: int,
    categoria: str | None,
    similitud_minima: float,
) -> list[DocumentoChunk]:
    """
    Ejecuta la query SQL de búsqueda vectorial en pgvector.

    La operación <=> calcula la distancia coseno (0 = idéntico, 2 = opuesto).
    Convertimos a similitud: similitud = 1 - distancia_coseno.

    Usa queries parametrizadas para evitar SQL injection.
    """
    # Representación vectorial que acepta pgvector
    embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

    if categoria:
        # Búsqueda filtrada por categoría
        sql = """
            SELECT
                id,
                fuente,
                categoria,
                contenido,
                1 - (embedding <=> %s::vector) AS similitud,
                metadata
            FROM documentos
            WHERE categoria = %s
              AND 1 - (embedding <=> %s::vector) >= %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        params = (
            embedding_str,
            categoria,
            embedding_str,
            similitud_minima,
            embedding_str,
            top_k,
        )
    else:
        # Búsqueda en toda la base de conocimiento
        sql = """
            SELECT
                id,
                fuente,
                categoria,
                contenido,
                1 - (embedding <=> %s::vector) AS similitud,
                metadata
            FROM documentos
            WHERE 1 - (embedding <=> %s::vector) >= %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        params = (
            embedding_str,
            embedding_str,
            similitud_minima,
            embedding_str,
            top_k,
        )

    with conn.cursor() as cur:
        cur.execute(sql, params)
        filas = cur.fetchall()

    chunks = []
    for fila in filas:
        doc_id, fuente, cat, contenido, similitud, metadata = fila
        chunks.append(
            DocumentoChunk(
                id=doc_id,
                fuente=fuente,
                categoria=cat,
                contenido=contenido,
                similitud=float(similitud),
                metadata=metadata or {},
            )
        )

    return chunks


# ============================================================
# Función auxiliar: formatear contexto para el prompt del agente
# ============================================================

def formatear_contexto_rag(chunks: list[DocumentoChunk]) -> str:
    """
    Convierte una lista de DocumentoChunk en un bloque de texto
    estructurado listo para incluir en el prompt del agente.

    Formato de salida:
        --- FUENTE 1 [categoria] (similitud: 0.87) ---
        <contenido del chunk>

        --- FUENTE 2 [categoria] (similitud: 0.74) ---
        <contenido del chunk>
        ...

    Args:
        chunks: Lista de chunks recuperados de pgvector.

    Returns:
        String formateado para insertar en el system/user prompt.
        Retorna string vacío si la lista está vacía.
    """
    if not chunks:
        return "No se encontró información relevante en la base de conocimiento."

    bloques = []
    for i, chunk in enumerate(chunks, start=1):
        bloque = (
            f"--- FUENTE {i} [{chunk.categoria.upper()}] "
            f"(similitud: {chunk.similitud:.3f}) ---\n"
            f"Origen: {chunk.fuente}\n\n"
            f"{chunk.contenido}"
        )
        bloques.append(bloque)

    return "\n\n".join(bloques)
