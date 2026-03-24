"""
logger.py — Configuración de logging centralizado

Uso:
    from src.utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Procesando cluster %d", cluster_id)
"""

import logging
import os
import sys
from dotenv import load_dotenv

load_dotenv()


def get_logger(nombre: str) -> logging.Logger:
    """
    Retorna un logger configurado con el nivel definido en LOG_LEVEL (.env).
    Si el logger ya fue configurado, lo retorna directamente sin duplicar handlers.
    """
    logger = logging.getLogger(nombre)

    # Evitar agregar handlers duplicados si ya fue configurado
    if logger.handlers:
        return logger

    nivel_str = os.getenv("LOG_LEVEL", "INFO").upper()
    nivel = getattr(logging, nivel_str, logging.INFO)
    logger.setLevel(nivel)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(nivel)

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False

    return logger
