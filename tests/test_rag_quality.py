"""
test_rag_quality.py — Pruebas de calidad del pipeline RAG

Valida que la recuperación semántica retorna chunks relevantes
para consultas industriales típicas.

IMPORTANTE: Requiere pgvector corriendo y la KB ya ingestada:
    docker compose up -d
    python scripts/setup_db.py
    python scripts/seed_kb.py

Ejecutar:
    pytest tests/test_rag_quality.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from dotenv import load_dotenv

load_dotenv()


def verificar_env():
    """Omite la prueba si las variables de entorno no están configuradas."""
    if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") == "your_key_here":
        pytest.skip("OPENAI_API_KEY no configurada")
    pghost = os.getenv("PGVECTOR_HOST", "localhost")
    pgport = os.getenv("PGVECTOR_PORT", "5432")
    try:
        import psycopg2
        conn = psycopg2.connect(
            host=pghost, port=int(pgport),
            dbname=os.getenv("PGVECTOR_DB", "uptime_ai"),
            user=os.getenv("PGVECTOR_USER", "uptime_user"),
            password=os.getenv("PGVECTOR_PASSWORD", "uptime_pass"),
            connect_timeout=3,
        )
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documentos;")
            count = cur.fetchone()[0]
        conn.close()
        if count == 0:
            pytest.skip("La tabla documentos está vacía — ejecuta seed_kb.py primero")
    except Exception as e:
        pytest.skip(f"No se puede conectar a pgvector: {e}")


# ============================================================
# Casos de prueba de relevancia semántica
# ============================================================

# Cada caso define: query, categoria esperada, palabras clave esperadas en el resultado
CASOS_RELEVANCIA = [
    {
        "query": "vibración alta en eje Y con temperatura elevada en cojinete",
        "categoria_esperada": None,  # busca en toda la KB
        "palabras_clave": ["rodamiento", "cojinete", "temperatura", "vibr"],
        "similitud_minima_esperada": 0.45,
    },
    {
        "query": "límites de severidad zona C ISO 10816 vibración mm/s",
        "categoria_esperada": "vibraciones",
        "palabras_clave": ["Zona C", "4.5", "7.1", "mm/s"],
        "similitud_minima_esperada": 0.55,
    },
    {
        "query": "síntomas de cavitación en bomba centrífuga NPSH",
        "categoria_esperada": "bombas",
        "palabras_clave": ["cavitación", "NPSH", "succión", "presión"],
        "similitud_minima_esperada": 0.50,
    },
    {
        "query": "frecuencia BPFO defecto pista exterior rodamiento",
        "categoria_esperada": "rodamientos",
        "palabras_clave": ["BPFO", "pista exterior", "frecuencia"],
        "similitud_minima_esperada": 0.50,
    },
    {
        "query": "eficiencia energética VFD variador frecuencia ahorro consumo",
        "categoria_esperada": "energia",
        "palabras_clave": ["VFD", "eficiencia", "consumo", "ahorro"],
        "similitud_minima_esperada": 0.45,
    },
    {
        "query": "desalineación angular vibración axial 1x 2x RPM",
        "categoria_esperada": "vibraciones",
        "palabras_clave": ["desalineación", "axial", "RPM"],
        "similitud_minima_esperada": 0.45,
    },
    {
        "query": "zona crítica consumo energético 30% por encima del óptimo",
        "categoria_esperada": "energia",
        "palabras_clave": ["crítica", "consumo", "óptimo"],
        "similitud_minima_esperada": 0.40,
    },
    {
        "query": "etapas de deterioro de rodamiento kurtosis fase avanzada",
        "categoria_esperada": "rodamientos",
        "palabras_clave": ["kurtosis", "deterioro", "etapa", "rodamiento"],
        "similitud_minima_esperada": 0.45,
    },
]


class TestRAGRelevancia:

    @pytest.mark.parametrize("caso", CASOS_RELEVANCIA, ids=[c["query"][:50] for c in CASOS_RELEVANCIA])
    def test_retorna_resultados(self, caso):
        """La búsqueda debe retornar al menos 1 resultado para consultas técnicas."""
        verificar_env()
        from src.rag.retrieval import buscar_chunks

        chunks = buscar_chunks(
            query=caso["query"],
            top_k=3,
            categoria=caso["categoria_esperada"],
            similitud_minima=0.20,  # umbral bajo para este test
        )
        assert len(chunks) >= 1, (
            f"Búsqueda no retornó resultados para: '{caso['query']}'"
        )

    @pytest.mark.parametrize("caso", CASOS_RELEVANCIA, ids=[c["query"][:50] for c in CASOS_RELEVANCIA])
    def test_similitud_minima_alcanzada(self, caso):
        """El primer resultado debe superar el umbral mínimo de similitud esperado."""
        verificar_env()
        from src.rag.retrieval import buscar_chunks

        chunks = buscar_chunks(
            query=caso["query"],
            top_k=3,
            categoria=caso["categoria_esperada"],
            similitud_minima=0.20,
        )
        assert len(chunks) >= 1
        mejor_similitud = chunks[0].similitud
        assert mejor_similitud >= caso["similitud_minima_esperada"], (
            f"Similitud {mejor_similitud:.3f} < {caso['similitud_minima_esperada']} "
            f"para query: '{caso['query']}'"
        )

    @pytest.mark.parametrize("caso", CASOS_RELEVANCIA, ids=[c["query"][:50] for c in CASOS_RELEVANCIA])
    def test_contenido_contiene_palabras_clave(self, caso):
        """Al menos uno de los chunks debe contener alguna de las palabras clave esperadas."""
        verificar_env()
        from src.rag.retrieval import buscar_chunks

        chunks = buscar_chunks(
            query=caso["query"],
            top_k=3,
            categoria=caso["categoria_esperada"],
            similitud_minima=0.20,
        )
        assert len(chunks) >= 1

        contenido_total = " ".join(c.contenido.lower() for c in chunks)
        palabras_encontradas = [
            kw for kw in caso["palabras_clave"]
            if kw.lower() in contenido_total
        ]
        assert len(palabras_encontradas) >= 1, (
            f"Ninguna palabra clave encontrada en el resultado.\n"
            f"Query: '{caso['query']}'\n"
            f"Palabras buscadas: {caso['palabras_clave']}\n"
            f"Contenido (primeros 500 chars): {contenido_total[:500]}"
        )

    @pytest.mark.parametrize("caso", CASOS_RELEVANCIA, ids=[c["query"][:50] for c in CASOS_RELEVANCIA])
    def test_resultados_ordenados_por_similitud(self, caso):
        """Los resultados deben estar ordenados de mayor a menor similitud."""
        verificar_env()
        from src.rag.retrieval import buscar_chunks

        chunks = buscar_chunks(query=caso["query"], top_k=3, similitud_minima=0.20)
        if len(chunks) < 2:
            pytest.skip("Solo un resultado — no se puede verificar orden")

        for i in range(len(chunks) - 1):
            assert chunks[i].similitud >= chunks[i + 1].similitud, (
                f"Resultados no ordenados: chunk[{i}].similitud={chunks[i].similitud:.3f} "
                f"< chunk[{i+1}].similitud={chunks[i+1].similitud:.3f}"
            )

    def test_filtro_por_categoria_funciona(self):
        """El filtro por categoría debe retornar solo chunks de esa categoría."""
        verificar_env()
        from src.rag.retrieval import buscar_chunks

        for categoria in ["vibraciones", "rodamientos", "bombas", "energia"]:
            chunks = buscar_chunks(
                query="vibración temperatura presión eficiencia",
                top_k=5,
                categoria=categoria,
                similitud_minima=0.10,
            )
            for chunk in chunks:
                assert chunk.categoria == categoria, (
                    f"Chunk de categoría '{chunk.categoria}' retornado "
                    f"cuando se filtró por '{categoria}'"
                )

    def test_query_vacia_lanza_error(self):
        """Una query vacía debe lanzar ValueError."""
        verificar_env()
        from src.rag.retrieval import buscar_chunks

        with pytest.raises(ValueError, match="vacía"):
            buscar_chunks(query="")

        with pytest.raises(ValueError, match="vacía"):
            buscar_chunks(query="   ")

    def test_top_k_invalido_lanza_error(self):
        """top_k < 1 debe lanzar ValueError."""
        verificar_env()
        from src.rag.retrieval import buscar_chunks

        with pytest.raises(ValueError):
            buscar_chunks(query="vibración", top_k=0)

    def test_top_k_respetado(self):
        """El número de resultados no debe superar top_k."""
        verificar_env()
        from src.rag.retrieval import buscar_chunks

        for top_k in [1, 2, 3]:
            chunks = buscar_chunks(
                query="vibración temperatura rodamiento",
                top_k=top_k,
                similitud_minima=0.10,
            )
            assert len(chunks) <= top_k, (
                f"Se retornaron {len(chunks)} chunks pero top_k={top_k}"
            )

    def test_formatear_contexto_rag(self):
        """formatear_contexto_rag debe producir texto estructurado no vacío."""
        verificar_env()
        from src.rag.retrieval import buscar_chunks, formatear_contexto_rag
        from src.database.schemas import DocumentoChunk

        # Prueba con chunks sintéticos (sin llamada a la BD)
        chunks = [
            DocumentoChunk(
                id=1, fuente="ISO 10816", categoria="vibraciones",
                contenido="Zona C: vibración 4.5–7.1 mm/s RMS.", similitud=0.87,
            ),
            DocumentoChunk(
                id=2, fuente="SKF Handbook", categoria="rodamientos",
                contenido="BPFO indica defecto en pista exterior.", similitud=0.72,
            ),
        ]
        contexto = formatear_contexto_rag(chunks)

        assert "FUENTE 1" in contexto
        assert "FUENTE 2" in contexto
        assert "VIBRACIONES" in contexto
        assert "0.870" in contexto
        assert "ISO 10816" in contexto

    def test_formatear_contexto_sin_chunks(self):
        """formatear_contexto_rag con lista vacía debe retornar mensaje informativo."""
        from src.rag.retrieval import formatear_contexto_rag

        resultado = formatear_contexto_rag([])
        assert "No se encontró" in resultado or len(resultado) > 0
