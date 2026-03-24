"""
test_agent_output.py — Pruebas unitarias de esquemas Pydantic y lógica de negocio

Estas pruebas NO realizan llamadas a la API — solo validan la lógica
de validación, transformación y reglas de negocio de los modelos Pydantic.

Ejecutar:
    pytest tests/test_agent_output.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from datetime import datetime, timezone, timedelta
from pydantic import ValidationError

from src.database.schemas import (
    AnomalyClusterInput,
    EnergyPerformanceInput,
    InterpretacionAnomalia,
    RecomendacionEnergia,
    DocumentoChunk,
    AgentCallLog,
)


# ============================================================
# AnomalyClusterInput
# ============================================================

class TestAnomalyClusterInput:

    def _cluster_valido(self, **kwargs):
        base = {
            "cluster_id": 1001,
            "jerarquia": "Planta_Norte/Estacion_1/Bomba_A1",
            "fecha_inicio": datetime(2024, 1, 1, 8, 0, tzinfo=timezone.utc),
            "fecha_fin":    datetime(2024, 1, 1, 9, 0, tzinfo=timezone.utc),
            "cantidad_eventos": 10,
            "variables_moda": ["eje_y_vibracion", "temperatura_cojinete"],
            "porcentaje_ponderado": {"eje_y_vibracion": 0.82, "temperatura_cojinete": 0.71},
        }
        base.update(kwargs)
        return AnomalyClusterInput(**base)

    def test_instancia_valida(self):
        cluster = self._cluster_valido()
        assert cluster.cluster_id == 1001
        assert cluster.duracion_minutos == 60.0

    def test_duracion_minutos_calculada(self):
        cluster = self._cluster_valido(
            fecha_inicio=datetime(2024, 1, 1, 8, 0, tzinfo=timezone.utc),
            fecha_fin=datetime(2024, 1, 1, 8, 30, tzinfo=timezone.utc),
        )
        assert cluster.duracion_minutos == 30.0

    def test_cluster_id_debe_ser_positivo(self):
        with pytest.raises(ValidationError):
            self._cluster_valido(cluster_id=0)
        with pytest.raises(ValidationError):
            self._cluster_valido(cluster_id=-1)

    def test_fechas_invalidas_rechazadas(self):
        """fecha_fin debe ser posterior a fecha_inicio."""
        with pytest.raises(ValidationError):
            self._cluster_valido(
                fecha_inicio=datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc),
                fecha_fin=datetime(2024, 1, 1, 8, 0, tzinfo=timezone.utc),
            )

    def test_pesos_fuera_de_rango_rechazados(self):
        """Los pesos de porcentaje_ponderado deben estar entre 0.0 y 1.0."""
        with pytest.raises(ValidationError):
            self._cluster_valido(
                porcentaje_ponderado={"eje_y_vibracion": 1.5}  # > 1.0
            )
        with pytest.raises(ValidationError):
            self._cluster_valido(
                porcentaje_ponderado={"eje_y_vibracion": -0.1}  # < 0.0
            )

    def test_variables_moda_no_puede_estar_vacio(self):
        with pytest.raises(ValidationError):
            self._cluster_valido(variables_moda=[])


# ============================================================
# EnergyPerformanceInput
# ============================================================

class TestEnergyPerformanceInput:

    def _entrada_valida(self, **kwargs):
        base = {
            "jerarquia": "Planta_Sur/Estacion_1/Bomba_B1",
            "fecha_medicion": datetime(2024, 3, 1, tzinfo=timezone.utc),
            "consumo_actual_kwh": 85.4,
            "consumo_optimo_kwh": 67.2,
            "eficiencia_pct": 78.7,
            "zona_operativa": "ineficiente",
        }
        base.update(kwargs)
        return EnergyPerformanceInput(**base)

    def test_instancia_valida(self):
        entrada = self._entrada_valida()
        assert entrada.consumo_actual_kwh == 85.4

    def test_exceso_pct_calculado(self):
        entrada = self._entrada_valida(
            consumo_actual_kwh=100.0,
            consumo_optimo_kwh=80.0,
        )
        assert abs(entrada.exceso_pct - 25.0) < 0.01

    def test_zona_invalida_rechazada(self):
        with pytest.raises(ValidationError):
            self._entrada_valida(zona_operativa="malo")

    def test_zona_none_es_valida(self):
        entrada = self._entrada_valida(zona_operativa=None)
        assert entrada.zona_operativa is None

    def test_consumo_negativo_rechazado(self):
        with pytest.raises(ValidationError):
            self._entrada_valida(consumo_actual_kwh=-10.0)
        with pytest.raises(ValidationError):
            self._entrada_valida(consumo_optimo_kwh=0.0)

    def test_eficiencia_fuera_de_rango_rechazada(self):
        with pytest.raises(ValidationError):
            self._entrada_valida(eficiencia_pct=-1.0)
        with pytest.raises(ValidationError):
            self._entrada_valida(eficiencia_pct=201.0)


# ============================================================
# InterpretacionAnomalia
# ============================================================

class TestInterpretacionAnomalia:

    def _interpretacion_valida(self, **kwargs):
        base = {
            "diagnostico": "Falla incipiente en rodamiento del lado libre.",
            "causas_probables": ["Defecto en pista exterior (BPFO)", "Lubricación degradada"],
            "severidad": "Media",
            "confianza": 0.82,
            "acciones_recomendadas": ["Análisis espectral FFT", "Verificar lubricante"],
            "referencia_fuente": "SKF Bearing Maintenance Handbook",
            "evidencia_soporte": "Etapa 2: frecuencias características visibles.",
            "requiere_revision_humana": False,
        }
        base.update(kwargs)
        return InterpretacionAnomalia(**base)

    def test_instancia_valida(self):
        interp = self._interpretacion_valida()
        assert interp.severidad == "Media"
        assert interp.confianza == 0.82
        assert interp.requiere_revision_humana is False

    def test_severidad_invalida_rechazada(self):
        with pytest.raises(ValidationError):
            self._interpretacion_valida(severidad="Crítica")  # con tilde — inválido
        with pytest.raises(ValidationError):
            self._interpretacion_valida(severidad="alta")    # minúscula — inválido

    def test_confianza_fuera_de_rango_rechazada(self):
        with pytest.raises(ValidationError):
            self._interpretacion_valida(confianza=1.1)
        with pytest.raises(ValidationError):
            self._interpretacion_valida(confianza=-0.1)

    def test_regla_confianza_baja_fuerza_revision(self):
        """
        REGLA CRÍTICA: Si confianza < 0.5, Pydantic debe forzar
        requiere_revision_humana = True incluso si se pasó False.
        """
        interp = self._interpretacion_valida(
            confianza=0.35,
            requiere_revision_humana=False,  # el agente se equivocó — Pydantic debe corregir
        )
        assert interp.requiere_revision_humana is True, (
            "La regla de negocio no se aplicó: confianza=0.35 < 0.5 "
            "pero requiere_revision_humana=False"
        )

    def test_regla_confianza_exactamente_05(self):
        """Confianza exactamente 0.5 NO debe forzar revisión."""
        interp = self._interpretacion_valida(
            confianza=0.5,
            requiere_revision_humana=False,
        )
        assert interp.requiere_revision_humana is False

    @pytest.mark.parametrize("confianza", [0.0, 0.1, 0.25, 0.49])
    def test_regla_revision_multiples_valores(self, confianza):
        """Verificar la regla para múltiples valores de confianza baja."""
        interp = self._interpretacion_valida(
            confianza=confianza,
            requiere_revision_humana=False,
        )
        assert interp.requiere_revision_humana is True

    @pytest.mark.parametrize("confianza", [0.5, 0.6, 0.75, 0.9, 1.0])
    def test_confianza_alta_no_fuerza_revision(self, confianza):
        """Confianza >= 0.5 no debe forzar requiere_revision_humana."""
        interp = self._interpretacion_valida(
            confianza=confianza,
            requiere_revision_humana=False,
        )
        assert interp.requiere_revision_humana is False

    def test_causas_probables_no_vacio(self):
        with pytest.raises(ValidationError):
            self._interpretacion_valida(causas_probables=[])

    def test_diagnostico_muy_corto_rechazado(self):
        with pytest.raises(ValidationError):
            self._interpretacion_valida(diagnostico="corto")  # < 10 chars


# ============================================================
# RecomendacionEnergia
# ============================================================

class TestRecomendacionEnergia:

    def _recomendacion_valida(self, **kwargs):
        base = {
            "zona_operativa": "ineficiente",
            "consumo_actual": 85.4,
            "consumo_optimo": 67.2,
            "recomendacion": "Instalar VFD y verificar anillos de desgaste del impulsor.",
            "impacto_estimado": "Ahorro estimado 20-35% del consumo energético.",
            "fuente": "ISO 50001:2018",
        }
        base.update(kwargs)
        return RecomendacionEnergia(**base)

    def test_instancia_valida(self):
        rec = self._recomendacion_valida()
        assert rec.zona_operativa == "ineficiente"

    def test_exceso_calculado(self):
        rec = self._recomendacion_valida(consumo_actual=100.0, consumo_optimo=80.0)
        assert abs(rec.exceso_kwh - 20.0) < 0.01
        assert abs(rec.exceso_pct - 25.0) < 0.01

    def test_zona_invalida_rechazada(self):
        with pytest.raises(ValidationError):
            self._recomendacion_valida(zona_operativa="Alta")
        with pytest.raises(ValidationError):
            self._recomendacion_valida(zona_operativa="normal")

    @pytest.mark.parametrize("zona", ["eficiente", "ineficiente", "critica"])
    def test_zonas_validas_aceptadas(self, zona):
        rec = self._recomendacion_valida(zona_operativa=zona)
        assert rec.zona_operativa == zona

    def test_consumos_negativos_rechazados(self):
        with pytest.raises(ValidationError):
            self._recomendacion_valida(consumo_actual=0.0)
        with pytest.raises(ValidationError):
            self._recomendacion_valida(consumo_optimo=-5.0)


# ============================================================
# DocumentoChunk
# ============================================================

class TestDocumentoChunk:

    def test_instancia_valida(self):
        chunk = DocumentoChunk(
            id=1,
            fuente="ISO 10816",
            categoria="vibraciones",
            contenido="Zona C: vibración 4.5–7.1 mm/s RMS.",
            similitud=0.87,
        )
        assert chunk.similitud == 0.87

    def test_similitud_fuera_de_rango_rechazada(self):
        with pytest.raises(ValidationError):
            DocumentoChunk(
                id=1, fuente="x", categoria="y",
                contenido="texto", similitud=1.1,
            )

    def test_str_formateado(self):
        chunk = DocumentoChunk(
            id=1,
            fuente="ISO 10816",
            categoria="vibraciones",
            contenido="Zona C: vibración 4.5–7.1 mm/s RMS.",
            similitud=0.87,
        )
        texto = str(chunk)
        assert "VIBRACIONES" in texto
        assert "0.87" in texto
        assert "ISO 10816" in texto


# ============================================================
# AgentCallLog
# ============================================================

class TestAgentCallLog:

    def test_tokens_total_auto_calculado(self):
        """Si tokens_total=0, debe calcularse como entrada + salida."""
        log = AgentCallLog(
            agente="anomaly_agent",
            cluster_id=1001,
            modelo_usado="claude-opus-4-6",
            tokens_entrada=1500,
            tokens_salida=300,
            tokens_total=0,
            latencia_ms=5000,
            exito=True,
        )
        assert log.tokens_total == 1800

    def test_exito_false_con_error(self):
        log = AgentCallLog(
            agente="anomaly_agent",
            modelo_usado="claude-opus-4-6",
            latencia_ms=1000,
            exito=False,
            error="Timeout de la API",
        )
        assert log.exito is False
        assert log.error == "Timeout de la API"

    def test_timestamp_auto_generado(self):
        log = AgentCallLog(
            agente="energy_agent",
            modelo_usado="claude-opus-4-6",
            latencia_ms=3000,
            exito=True,
        )
        assert log.timestamp is not None
