"""
seed_kb.py — Pipeline de ingestión de la base de conocimiento RAG

Proceso:
  1. Lee los documentos técnicos en data/knowledge_base/
  2. Divide cada documento en chunks de 400 tokens con 50 tokens de solapamiento
  3. Genera embeddings con OpenAI text-embedding-3-small (1536 dimensiones)
  4. Inserta cada chunk en la tabla documentos de pgvector

Uso:
    python scripts/seed_kb.py
    python scripts/seed_kb.py --reset   # Borra documentos existentes antes de insertar
"""

import sys
import os
import json
import time
import argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import psycopg2
import tiktoken
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Configuración
# ============================================================

PGVECTOR_CONFIG = {
    "host":     os.getenv("PGVECTOR_HOST", "localhost"),
    "port":     int(os.getenv("PGVECTOR_PORT", 5432)),
    "dbname":   os.getenv("PGVECTOR_DB", "uptime_ai"),
    "user":     os.getenv("PGVECTOR_USER", "uptime_user"),
    "password": os.getenv("PGVECTOR_PASSWORD", "uptime_pass"),
}

# Parámetros de chunking
CHUNK_SIZE_TOKENS    = 400
CHUNK_OVERLAP_TOKENS = 50
EMBEDDING_MODEL      = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536

# Mapeo archivo → categoría de la base de conocimiento
DOCUMENTOS = [
    {
        "archivo":   "iso_10816_vibraciones.txt",
        "categoria": "vibraciones",
        "fuente":    "ISO 10816 — Evaluación de Vibración Mecánica",
    },
    {
        "archivo":   "skf_rodamientos.txt",
        "categoria": "rodamientos",
        "fuente":    "SKF — Guía de Análisis de Fallas en Rodamientos",
    },
    {
        "archivo":   "grundfos_bombas.txt",
        "categoria": "bombas",
        "fuente":    "Grundfos — Manual Técnico Bombas Centrífugas",
    },
    {
        "archivo":   "eficiencia_energetica.txt",
        "categoria": "energia",
        "fuente":    "Estándares de Eficiencia Energética Industrial",
    },
]

# Directorio de documentos (relativo al script)
KB_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base")


# ============================================================
# Chunking por tokens
# ============================================================

def chunk_texto(texto: str, chunk_size: int, overlap: int) -> list[dict]:
    """
    Divide el texto en chunks de `chunk_size` tokens con `overlap` tokens
    de solapamiento entre chunks consecutivos.

    Retorna lista de dicts con:
      - contenido: texto del chunk
      - chunk_index: índice del chunk (0-based)
      - token_start: posición inicial en tokens
      - token_end: posición final en tokens
    """
    enc = tiktoken.get_encoding("cl100k_base")  # encoding usado por text-embedding-3-small
    tokens = enc.encode(texto)
    total_tokens = len(tokens)

    chunks = []
    start = 0
    chunk_index = 0

    while start < total_tokens:
        end = min(start + chunk_size, total_tokens)
        chunk_tokens = tokens[start:end]
        chunk_texto = enc.decode(chunk_tokens)

        chunks.append({
            "contenido":   chunk_texto,
            "chunk_index": chunk_index,
            "token_start": start,
            "token_end":   end,
            "num_tokens":  len(chunk_tokens),
        })

        chunk_index += 1

        # Avanzar con solapamiento
        start += chunk_size - overlap
        if start >= total_tokens:
            break

    return chunks


# ============================================================
# Generación de embeddings con OpenAI
# ============================================================

def generar_embedding(client: OpenAI, texto: str, max_reintentos: int = 3) -> list[float]:
    """
    Genera el embedding de un texto usando text-embedding-3-small.
    Reintenta hasta `max_reintentos` veces ante errores transitorios.
    """
    for intento in range(1, max_reintentos + 1):
        try:
            respuesta = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texto,
                dimensions=EMBEDDING_DIMENSIONS,
            )
            return respuesta.data[0].embedding
        except Exception as e:
            if intento == max_reintentos:
                raise RuntimeError(
                    f"No se pudo generar embedding tras {max_reintentos} intentos: {e}"
                ) from e
            espera = 2 ** intento  # backoff exponencial: 2s, 4s
            print(f"    ⚠ Error en embedding (intento {intento}/{max_reintentos}): {e}. "
                  f"Reintentando en {espera}s...")
            time.sleep(espera)


# ============================================================
# Inserción en pgvector
# ============================================================

def insertar_chunk(
    cur,
    fuente: str,
    categoria: str,
    contenido: str,
    embedding: list[float],
    metadata: dict,
) -> int:
    """
    Inserta un chunk con su embedding en la tabla documentos.
    Usa query parametrizada para prevenir SQL injection.
    Retorna el ID del registro insertado.
    """
    cur.execute(
        """
        INSERT INTO documentos (fuente, categoria, contenido, embedding, metadata)
        VALUES (%s, %s, %s, %s::vector, %s)
        RETURNING id;
        """,
        (
            fuente,
            categoria,
            contenido,
            str(embedding),          # pgvector acepta representación de lista como string
            json.dumps(metadata),
        ),
    )
    return cur.fetchone()[0]


# ============================================================
# Pipeline principal
# ============================================================

def procesar_documento(
    conn,
    client: OpenAI,
    doc_config: dict,
    verbose: bool = True,
) -> dict:
    """
    Procesa un documento completo:
      1. Lee el archivo
      2. Genera chunks
      3. Genera embeddings
      4. Inserta en pgvector

    Retorna estadísticas del procesamiento.
    """
    ruta = os.path.join(KB_DIR, doc_config["archivo"])

    if not os.path.exists(ruta):
        print(f"  ✗ Archivo no encontrado: {ruta}")
        return {"archivo": doc_config["archivo"], "chunks": 0, "error": "archivo no encontrado"}

    with open(ruta, "r", encoding="utf-8") as f:
        texto = f.read()

    if verbose:
        print(f"\n  Procesando: {doc_config['archivo']}")
        print(f"  Categoría:  {doc_config['categoria']}")
        print(f"  Tamaño:     {len(texto):,} caracteres")

    # Generar chunks
    chunks = chunk_texto(texto, CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS)
    if verbose:
        print(f"  Chunks generados: {len(chunks)}")

    insertados = 0
    errores = 0

    with conn.cursor() as cur:
        for i, chunk in enumerate(chunks):
            try:
                # Generar embedding para este chunk
                embedding = generar_embedding(client, chunk["contenido"])

                # Metadata enriquecida para recuperación y trazabilidad
                metadata = {
                    "archivo":     doc_config["archivo"],
                    "categoria":   doc_config["categoria"],
                    "chunk_index": chunk["chunk_index"],
                    "token_start": chunk["token_start"],
                    "token_end":   chunk["token_end"],
                    "num_tokens":  chunk["num_tokens"],
                }

                doc_id = insertar_chunk(
                    cur=cur,
                    fuente=doc_config["fuente"],
                    categoria=doc_config["categoria"],
                    contenido=chunk["contenido"],
                    embedding=embedding,
                    metadata=metadata,
                )

                insertados += 1

                if verbose:
                    print(f"    [{i+1:02d}/{len(chunks):02d}] chunk_index={chunk['chunk_index']} "
                          f"tokens={chunk['num_tokens']} → id={doc_id}")

                # Pausa breve para respetar rate limits de OpenAI (3,000 RPM en tier 1)
                time.sleep(0.02)

            except Exception as e:
                errores += 1
                print(f"    ✗ Error procesando chunk {i}: {e}")
                conn.rollback()
                continue

        conn.commit()

    return {
        "archivo":   doc_config["archivo"],
        "categoria": doc_config["categoria"],
        "chunks":    len(chunks),
        "insertados": insertados,
        "errores":   errores,
    }


def reset_documentos(conn) -> None:
    """Elimina todos los documentos existentes en pgvector (para re-ingestión limpia)."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM documentos;")
    conn.commit()
    print("  ✓ Tabla documentos vaciada.\n")


def verificar_ingestión(conn) -> None:
    """Muestra un resumen de los documentos insertados por categoría."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT categoria, COUNT(*) as chunks, MIN(created_at) as primera_insercion
            FROM documentos
            GROUP BY categoria
            ORDER BY categoria;
        """)
        rows = cur.fetchall()

    print("\n" + "=" * 55)
    print("Resumen de la base de conocimiento:")
    print("=" * 55)
    print(f"  {'Categoría':<20} {'Chunks':>8}")
    print(f"  {'-'*20} {'-'*8}")
    total = 0
    for row in rows:
        print(f"  {row[0]:<20} {row[1]:>8}")
        total += row[1]
    print(f"  {'TOTAL':<20} {total:>8}")


# ============================================================
# Entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Ingestión de base de conocimiento RAG")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Borrar documentos existentes antes de insertar",
    )
    args = parser.parse_args()

    print("\nUptime AI — Ingestión de Base de Conocimiento RAG")
    print("=" * 55)

    # Verificar API key de OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_key_here":
        print("✗ OPENAI_API_KEY no configurada. Revisa tu archivo .env")
        sys.exit(1)

    # Inicializar cliente OpenAI
    client = OpenAI(api_key=api_key)

    # Conectar a pgvector
    try:
        conn = psycopg2.connect(**PGVECTOR_CONFIG)
        print("✓ Conectado a pgvector\n")
    except psycopg2.OperationalError as e:
        print(f"✗ No se pudo conectar a pgvector: {e}")
        print("  ¿Está corriendo 'docker compose up -d' y se ejecutó setup_db.py?")
        sys.exit(1)

    # Resetear si se solicitó
    if args.reset:
        print("Vaciando tabla documentos...")
        reset_documentos(conn)

    # Procesar cada documento
    resultados = []
    for doc_config in DOCUMENTOS:
        resultado = procesar_documento(conn, client, doc_config)
        resultados.append(resultado)

    # Mostrar resumen final
    print("\n" + "=" * 55)
    print("Resultado por documento:")
    print("=" * 55)
    for r in resultados:
        estado = "✓" if r.get("errores", 0) == 0 else "⚠"
        print(f"  {estado} {r['archivo']:<40} "
              f"{r.get('insertados', 0)}/{r.get('chunks', 0)} chunks")

    verificar_ingestión(conn)
    conn.close()
    print("\n✓ Ingestión completada.")


if __name__ == "__main__":
    main()
