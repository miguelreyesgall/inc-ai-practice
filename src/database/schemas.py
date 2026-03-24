"""
schemas.py — Modelos Pydantic v2 para entradas y salidas del sistema

Modelos definidos:
  Entradas:
    - AnomalyClusterInput    → datos de un cluster de anomalías (entrada Agente 1)
    - EnergyPerformanceInput → datos de rendimiento energético (entrada Agente 2)

  Salidas:
    - InterpretacionAnomalia → diagnóstico estructurado del Agente 1
    - RecomendacionEnergia   → recomendación estructurada del Agente 2

  RAG:
    - DocumentoChunk         → chunk recuperado de pgvector con score de similitud

  Logging:
    - AgentCallLog           → registro de cada llamada al agente (latencia, tokens)
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


# ============================================================
# Entradas — Agente 1: Interpretación de Anomalías
# ============================================================

class AnomalyClusterInput(BaseModel):
    """
    Representa un cluster de anomalías detectado por los modelos neuronales.
    Es la entrada principal del Agente 1.
    """

    cluster_id: int = Field(
        ...,
        description="Identificador único del cluster de anomalías",
        gt=0,
    )
    jerarquia: str = Field(
        ...,
        description="Ruta jerárquica del activo, ej: 'Planta_Norte/Estacion_3/Bomba_B2'",
        min_length=3,
        max_length=200,
    )
    fecha_inicio: datetime = Field(
        ...,
        description="Timestamp de inicio del evento de anomalía",
    )
    fecha_fin: datetime = Field(
        ...,
        description="Timestamp de fin del evento de anomalía",
    )
    cantidad_eventos: int = Field(
        ...,
        description="Número de eventos individuales que componen el cluster",
        ge=1,
    )
    variables_moda: list[str] = Field(
        ...,
        description="Variables con mayor frecuencia de aparición en el cluster",
        min_length=1,
    )
    porcentaje_ponderado: dict[str, float] = Field(
        ...,
        description="Peso relativo de cada variable en el cluster (0.0–1.0)",
    )

    @field_validator("porcentaje_ponderado")
    @classmethod
    def validar_pesos(cls, v: dict[str, float]) -> dict[str, float]:
        """Todos los pesos deben estar entre 0.0 y 1.0."""
        for variable, peso in v.items():
            if not (0.0 <= peso <= 1.0):
                raise ValueError(
                    f"El peso de '{variable}' debe estar entre 0.0 y 1.0, recibido: {peso}"
                )
        return v

    @model_validator(mode="after")
    def validar_fechas(self) -> AnomalyClusterInput:
        """fecha_fin debe ser posterior a fecha_inicio."""
        if self.fecha_fin <= self.fecha_inicio:
            raise ValueError("fecha_fin debe ser posterior a fecha_inicio")
        return self

    @property
    def duracion_minutos(self) -> float:
        """Duración del evento en minutos."""
        delta = self.fecha_fin - self.fecha_inicio
        return delta.total_seconds() / 60


# ============================================================
# Entradas — Agente 2: Eficiencia Energética
# ============================================================

class EnergyPerformanceInput(BaseModel):
    """
    Datos de rendimiento energético de un activo industrial.
    Es la entrada principal del Agente 2.
    """

    jerarquia: str = Field(
        ...,
        description="Ruta jerárquica del activo",
        min_length=3,
        max_length=200,
    )
    fecha_medicion: datetime = Field(
        ...,
        description="Timestamp de la medición energética",
    )
    consumo_actual_kwh: float = Field(
        ...,
        description="Consumo eléctrico actual medido (kWh)",
        gt=0,
    )
    consumo_optimo_kwh: float = Field(
        ...,
        description="Consumo eléctrico óptimo de referencia (kWh)",
        gt=0,
    )
    eficiencia_pct: float = Field(
        ...,
        description="Eficiencia del sistema como porcentaje (0–200)",
        ge=0.0,
        le=200.0,
    )
    zona_operativa: str | None = Field(
        default=None,
        description="Zona operativa pre-calculada: eficiente, ineficiente, critica",
    )
    metadata_adicional: dict[str, Any] = Field(
        default_factory=dict,
        description="Datos adicionales del proceso (caudal, presión, temperatura, etc.)",
    )

    @field_validator("zona_operativa")
    @classmethod
    def validar_zona(cls, v: str | None) -> str | None:
        zonas_validas = {"eficiente", "ineficiente", "critica", None}
        if v not in zonas_validas:
            raise ValueError(f"zona_operativa debe ser uno de {zonas_validas}, recibido: '{v}'")
        return v

    @property
    def exceso_pct(self) -> float:
        """Porcentaje de consumo por encima del óptimo."""
        return ((self.consumo_actual_kwh - self.consumo_optimo_kwh)
                / self.consumo_optimo_kwh * 100)


# ============================================================
# Salidas — Agente 1: Interpretación de Anomalías
# ============================================================

class InterpretacionAnomalia(BaseModel):
    """
    Diagnóstico estructurado generado por el Agente 1.
    Este es el output que se valida con Pydantic y se guarda en la BD.
    """

    diagnostico: str = Field(
        ...,
        description="Descripción técnica del diagnóstico principal de la anomalía",
        min_length=10,
    )
    causas_probables: list[str] = Field(
        ...,
        description="Lista de causas raíz probables en orden de probabilidad descendente",
        min_length=1,
    )
    severidad: str = Field(
        ...,
        description="Nivel de severidad de la anomalía",
    )
    confianza: float = Field(
        ...,
        description="Nivel de confianza del diagnóstico entre 0.0 y 1.0",
        ge=0.0,
        le=1.0,
    )
    acciones_recomendadas: list[str] = Field(
        ...,
        description="Acciones de mantenimiento recomendadas en orden de prioridad",
        min_length=1,
    )
    referencia_fuente: str = Field(
        ...,
        description="Documento o norma técnica que respalda el diagnóstico",
    )
    evidencia_soporte: str = Field(
        ...,
        description="Fragmento del contexto RAG que sustenta el diagnóstico",
    )
    requiere_revision_humana: bool = Field(
        ...,
        description="True si el diagnóstico debe ser revisado por un analista senior",
    )

    @field_validator("severidad")
    @classmethod
    def validar_severidad(cls, v: str) -> str:
        opciones = {"Alta", "Media", "Baja"}
        if v not in opciones:
            raise ValueError(f"severidad debe ser una de {opciones}, recibido: '{v}'")
        return v

    @model_validator(mode="after")
    def aplicar_regla_confianza(self) -> InterpretacionAnomalia:
        """
        Regla de negocio: si confianza < 0.5, requiere_revision_humana debe ser True.
        Esta validación garantiza la regla incluso si el LLM no la aplicó correctamente.
        """
        if self.confianza < 0.5:
            self.requiere_revision_humana = True
        return self


# ============================================================
# Salidas — Agente 2: Recomendaciones Energéticas
# ============================================================

class RecomendacionEnergia(BaseModel):
    """
    Recomendación energética estructurada generada por el Agente 2.
    """

    zona_operativa: str = Field(
        ...,
        description="Zona operativa diagnosticada: eficiente, ineficiente, critica",
    )
    consumo_actual: float = Field(
        ...,
        description="Consumo eléctrico actual (kWh)",
        gt=0,
    )
    consumo_optimo: float = Field(
        ...,
        description="Consumo eléctrico óptimo de referencia (kWh)",
        gt=0,
    )
    recomendacion: str = Field(
        ...,
        description="Recomendación técnica principal para mejorar la eficiencia",
        min_length=10,
    )
    impacto_estimado: str = Field(
        ...,
        description="Estimación del ahorro o mejora esperada si se implementa la recomendación",
    )
    fuente: str = Field(
        ...,
        description="Documento o estándar técnico que respalda la recomendación",
    )

    @field_validator("zona_operativa")
    @classmethod
    def validar_zona(cls, v: str) -> str:
        opciones = {"eficiente", "ineficiente", "critica"}
        if v not in opciones:
            raise ValueError(f"zona_operativa debe ser una de {opciones}, recibido: '{v}'")
        return v

    @property
    def exceso_kwh(self) -> float:
        """kWh consumidos por encima del óptimo."""
        return self.consumo_actual - self.consumo_optimo

    @property
    def exceso_pct(self) -> float:
        """Porcentaje de consumo por encima del óptimo."""
        return (self.exceso_kwh / self.consumo_optimo) * 100


# ============================================================
# RAG — Chunks recuperados de pgvector
# ============================================================

class DocumentoChunk(BaseModel):
    """
    Representa un chunk recuperado de pgvector durante la búsqueda semántica.
    Incluye el score de similitud coseno.
    """

    id: int = Field(..., description="ID del registro en la tabla documentos")
    fuente: str = Field(..., description="Nombre del documento fuente")
    categoria: str = Field(..., description="Categoría técnica del chunk")
    contenido: str = Field(..., description="Texto del chunk")
    similitud: float = Field(
        ...,
        description="Score de similitud coseno respecto a la query (0.0–1.0)",
        ge=0.0,
        le=1.0,
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata del chunk (chunk_index, num_tokens, etc.)",
    )

    def __str__(self) -> str:
        return (
            f"[{self.categoria.upper()} | sim={self.similitud:.3f}] "
            f"{self.fuente}\n{self.contenido}"
        )


# ============================================================
# Logging — Registro de llamadas al agente
# ============================================================

class AgentCallLog(BaseModel):
    """
    Registro estructurado de cada llamada a un agente.
    Se usa para trazabilidad, métricas y auditoría.
    """

    agente: str = Field(
        ...,
        description="Nombre del agente: 'anomaly_agent' o 'energy_agent'",
    )
    cluster_id: int | None = Field(
        default=None,
        description="ID del cluster procesado (para el agente de anomalías)",
    )
    modelo_usado: str = Field(
        ...,
        description="Identificador del modelo Claude utilizado",
    )
    tokens_entrada: int = Field(
        default=0,
        description="Tokens en el prompt de entrada",
        ge=0,
    )
    tokens_salida: int = Field(
        default=0,
        description="Tokens generados en la respuesta",
        ge=0,
    )
    tokens_total: int = Field(
        default=0,
        description="Total de tokens usados en la llamada",
        ge=0,
    )
    latencia_ms: int = Field(
        default=0,
        description="Latencia total de la llamada en milisegundos",
        ge=0,
    )
    num_tool_calls: int = Field(
        default=0,
        description="Número de tool calls realizadas durante el ReAct loop",
        ge=0,
    )
    exito: bool = Field(
        ...,
        description="True si el agente completó exitosamente y el output pasó validación",
    )
    error: str | None = Field(
        default=None,
        description="Mensaje de error si exito=False",
    )
    timestamp: datetime = Field(
        default_factory=datetime.now,
        description="Timestamp de la llamada",
    )

    @model_validator(mode="after")
    def calcular_tokens_total(self) -> AgentCallLog:
        """Si tokens_total no se provee, lo calcula como suma de entrada + salida."""
        if self.tokens_total == 0 and (self.tokens_entrada > 0 or self.tokens_salida > 0):
            self.tokens_total = self.tokens_entrada + self.tokens_salida
        return self
