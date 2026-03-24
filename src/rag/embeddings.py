"""
embeddings.py — Generación de embeddings con OpenAI text-embedding-3-small

Expone una función principal:
  - generar_embedding(texto) → list[float]

Maneja reintentos con backoff exponencial ante errores de rate limit o red.
"""

import os
import time

from openai import OpenAI, RateLimitError, APITimeoutError, APIConnectionError
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Configuración
# ============================================================

EMBEDDING_MODEL      = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
MAX_REINTENTOS       = 3

# Cliente OpenAI — se instancia una sola vez (reutilizable)
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Retorna el cliente OpenAI, inicializándolo si es necesario."""
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key == "your_key_here":
            raise EnvironmentError(
                "OPENAI_API_KEY no está configurada. Revisa tu archivo .env"
            )
        _client = OpenAI(api_key=api_key)
    return _client


# ============================================================
# Función principal
# ============================================================

def generar_embedding(texto: str) -> list[float]:
    """
    Genera el vector de embedding para un texto dado usando
    text-embedding-3-small (1536 dimensiones).

    Reintenta automáticamente ante errores transitorios con backoff exponencial:
      - Intento 1: inmediato
      - Intento 2: espera 2s
      - Intento 3: espera 4s

    Args:
        texto: Texto a embeber. No debe estar vacío.

    Returns:
        Lista de 1536 floats representando el embedding.

    Raises:
        ValueError: Si el texto está vacío.
        RuntimeError: Si todos los reintentos fallan.
    """
    if not texto or not texto.strip():
        raise ValueError("El texto para generar embedding no puede estar vacío.")

    client = _get_client()
    ultimo_error: Exception | None = None

    for intento in range(1, MAX_REINTENTOS + 1):
        try:
            respuesta = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texto.strip(),
                dimensions=EMBEDDING_DIMENSIONS,
            )
            return respuesta.data[0].embedding

        except RateLimitError as e:
            ultimo_error = e
            espera = 2 ** intento
            print(f"  ⚠ Rate limit OpenAI (intento {intento}/{MAX_REINTENTOS}). "
                  f"Esperando {espera}s...")
            time.sleep(espera)

        except (APITimeoutError, APIConnectionError) as e:
            ultimo_error = e
            espera = 2 ** intento
            print(f"  ⚠ Error de conexión OpenAI (intento {intento}/{MAX_REINTENTOS}): {e}. "
                  f"Esperando {espera}s...")
            time.sleep(espera)

        except Exception as e:
            # Error no retriable — fallar inmediatamente
            raise RuntimeError(f"Error inesperado al generar embedding: {e}") from e

    raise RuntimeError(
        f"No se pudo generar embedding tras {MAX_REINTENTOS} intentos. "
        f"Último error: {ultimo_error}"
    )


def generar_embeddings_batch(textos: list[str]) -> list[list[float]]:
    """
    Genera embeddings para una lista de textos en una sola llamada API.
    Más eficiente que llamar generar_embedding() en un loop para muchos textos.

    Args:
        textos: Lista de textos. Máximo 2048 inputs por llamada (límite OpenAI).

    Returns:
        Lista de embeddings en el mismo orden que los textos de entrada.
    """
    if not textos:
        return []

    if len(textos) > 2048:
        raise ValueError(
            f"El batch no puede superar 2048 textos. Recibidos: {len(textos)}"
        )

    client = _get_client()
    ultimo_error: Exception | None = None

    for intento in range(1, MAX_REINTENTOS + 1):
        try:
            respuesta = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=[t.strip() for t in textos],
                dimensions=EMBEDDING_DIMENSIONS,
            )
            # La API retorna los embeddings en el mismo orden que el input
            return [item.embedding for item in sorted(respuesta.data, key=lambda x: x.index)]

        except RateLimitError as e:
            ultimo_error = e
            espera = 2 ** intento
            time.sleep(espera)

        except (APITimeoutError, APIConnectionError) as e:
            ultimo_error = e
            espera = 2 ** intento
            time.sleep(espera)

        except Exception as e:
            raise RuntimeError(f"Error inesperado en batch embeddings: {e}") from e

    raise RuntimeError(
        f"No se pudo generar batch de embeddings tras {MAX_REINTENTOS} intentos. "
        f"Último error: {ultimo_error}"
    )
