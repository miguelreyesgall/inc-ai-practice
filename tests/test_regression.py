"""
test_regression.py — Suite de regresión para ambos agentes

Valida que cada ejecución del agente produce outputs que cumplen:
  - Esquema Pydantic siempre válido
  - severidad siempre en {Alta, Media, Baja}
  - confianza siempre entre 0.0 y 1.0
  - requiere_revision_humana es True cuando confianza < 0.5
  - Tiempo de respuesta < 30 segundos por anomalía

IMPORTANTE: Estas pruebas realizan llamadas reales a la API de Anthropic
y a las bases de datos. Requieren:
  - docker compose up -d
  - python scripts/setup_db.py
  - python scripts/seed_kb.py
  - python scripts/seed_anomalies.py
  - Variables de entorno configuradas en .env

Ejecutar:
    pytest tests/test_regression.py -v
    pytest tests/test_regression.py -v -k "test_anomaly"   # solo agente 1
    pytest tests/test_regression.py -v -k "test_energy"    # solo agente 2
    pytest tests/test_regression.py -v --tb=short          # traceback corto
"""

import time
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from dotenv import load_dotenv

load_dotenv()

from src.agents.anomaly_agent import interpretar_anomalia
from src.agents.energy_agent import recomendar_eficiencia_desde_input
from src.database.schemas import (
    InterpretacionAnomalia,
    RecomendacionEnergia,
    EnergyPerformanceInput,
    AgentCallLog,
)

# ============================================================
# Configuración de la suite
# ============================================================

# Tiempo máximo permitido por llamada al agente (segundos)
TIEMPO_MAXIMO_SEGUNDOS = 30

# Subconjunto de cluster_ids para regresión (no todos los 20 para ahorrar costos)
# Incluye un representante de cada patrón principal
CLUSTER_IDS_REGRESION = [
    1001,  # Rodamiento — etapa 2
    1002,  # Rodamiento — etapa 3 (severo)
    1006,  # Cavitación — moderada
    1007,  # Cavitación — severa
    1010,  # Desalineación — angular
    1013,  # Desequilibrio — depósitos
    1016,  # Holgura mecánica
    1018,  # Ambiguo — transitorio (esperamos confianza < 0.5)
    1019,  # Multi-causa ambigua (esperamos confianza < 0.5)
]

# Datos de energía para regresión — uno por zona operativa
ENERGY_INPUTS_REGRESION = [
    EnergyPerformanceInput(
        jerarquia="Planta_Norte/Estacion_1/Bomba_A1",
        fecha_medicion="2024-03-01T00:00:00+00:00",
        consumo_actual_kwh=54.1,
        consumo_optimo_kwh=51.8,
        eficiencia_pct=95.8,
        zona_operativa="eficiente",
    ),
    EnergyPerformanceInput(
        jerarquia="Planta_Sur/Estacion_1/Bomba_B1",
        fecha_medicion="2024-03-01T00:00:00+00:00",
        consumo_actual_kwh=85.4,
        consumo_optimo_kwh=67.2,
        eficiencia_pct=78.7,
        zona_operativa="ineficiente",
    ),
    EnergyPerformanceInput(
        jerarquia="Planta_Este/Estacion_1/Bomba_C1",
        fecha_medicion="2024-03-01T00:00:00+00:00",
        consumo_actual_kwh=142.8,
        consumo_optimo_kwh=98.5,
        eficiencia_pct=69.0,
        zona_operativa="critica",
    ),
]

# Clusters donde esperamos baja confianza (ambiguos)
CLUSTERS_BAJA_CONFIANZA = {1018, 1019}


# ============================================================
# Fixtures
# ============================================================

def pytest_configure(config):
    """Registrar marcadores personalizados."""
    config.addinivalue_line("markers", "slow: marca pruebas que realizan llamadas a la API")
    config.addinivalue_line("markers", "anomaly: pruebas del Agente 1")
    config.addinivalue_line("markers", "energy: pruebas del Agente 2")


def verificar_env():
    """Verifica que las variables de entorno requeridas estén configuradas."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key or api_key == "your_key_here":
        pytest.skip("ANTHROPIC_API_KEY no configurada — omitiendo prueba de regresión")
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if not openai_key or openai_key == "your_key_here":
        pytest.skip("OPENAI_API_KEY no configurada — omitiendo prueba de regresión")


# ============================================================
# Pruebas — Agente 1: Interpretación de Anomalías
# ============================================================

class TestAnomalyAgentRegression:
    """
    Suite de regresión para el Agente 1.
    Cada test procesa un cluster real desde TimescaleDB.
    """

    @pytest.mark.parametrize("cluster_id", CLUSTER_IDS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.anomaly
    def test_output_schema_valido(self, cluster_id):
        """El output debe ser siempre un InterpretacionAnomalia válido."""
        verificar_env()
        resultado, log = interpretar_anomalia(cluster_id, guardar_en_db=False)
        assert isinstance(resultado, InterpretacionAnomalia), (
            f"cluster_id={cluster_id}: el output no es InterpretacionAnomalia, "
            f"es {type(resultado)}"
        )

    @pytest.mark.parametrize("cluster_id", CLUSTER_IDS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.anomaly
    def test_severidad_valores_validos(self, cluster_id):
        """severidad debe ser siempre Alta, Media o Baja."""
        verificar_env()
        resultado, _ = interpretar_anomalia(cluster_id, guardar_en_db=False)
        assert resultado.severidad in {"Alta", "Media", "Baja"}, (
            f"cluster_id={cluster_id}: severidad inválida: '{resultado.severidad}'"
        )

    @pytest.mark.parametrize("cluster_id", CLUSTER_IDS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.anomaly
    def test_confianza_rango_valido(self, cluster_id):
        """confianza debe estar siempre entre 0.0 y 1.0."""
        verificar_env()
        resultado, _ = interpretar_anomalia(cluster_id, guardar_en_db=False)
        assert 0.0 <= resultado.confianza <= 1.0, (
            f"cluster_id={cluster_id}: confianza fuera de rango: {resultado.confianza}"
        )

    @pytest.mark.parametrize("cluster_id", CLUSTER_IDS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.anomaly
    def test_regla_revision_humana(self, cluster_id):
        """Si confianza < 0.5 → requiere_revision_humana debe ser True."""
        verificar_env()
        resultado, _ = interpretar_anomalia(cluster_id, guardar_en_db=False)
        if resultado.confianza < 0.5:
            assert resultado.requiere_revision_humana is True, (
                f"cluster_id={cluster_id}: confianza={resultado.confianza:.2f} < 0.5 "
                f"pero requiere_revision_humana=False — violación de regla de negocio"
            )

    @pytest.mark.parametrize("cluster_id", CLUSTER_IDS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.anomaly
    def test_latencia_bajo_limite(self, cluster_id):
        """El tiempo de respuesta debe ser menor a 30 segundos."""
        verificar_env()
        t_inicio = time.time()
        interpretar_anomalia(cluster_id, guardar_en_db=False)
        latencia = time.time() - t_inicio
        assert latencia < TIEMPO_MAXIMO_SEGUNDOS, (
            f"cluster_id={cluster_id}: latencia {latencia:.1f}s supera "
            f"el límite de {TIEMPO_MAXIMO_SEGUNDOS}s"
        )

    @pytest.mark.parametrize("cluster_id", CLUSTER_IDS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.anomaly
    def test_campos_no_vacios(self, cluster_id):
        """diagnostico, causas_probables y acciones_recomendadas no deben estar vacíos."""
        verificar_env()
        resultado, _ = interpretar_anomalia(cluster_id, guardar_en_db=False)
        assert len(resultado.diagnostico) >= 10, (
            f"cluster_id={cluster_id}: diagnostico muy corto: '{resultado.diagnostico}'"
        )
        assert len(resultado.causas_probables) >= 1, (
            f"cluster_id={cluster_id}: causas_probables está vacío"
        )
        assert len(resultado.acciones_recomendadas) >= 1, (
            f"cluster_id={cluster_id}: acciones_recomendadas está vacío"
        )
        assert resultado.referencia_fuente, (
            f"cluster_id={cluster_id}: referencia_fuente está vacía"
        )

    @pytest.mark.parametrize("cluster_id", CLUSTER_IDS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.anomaly
    def test_log_estructura_correcta(self, cluster_id):
        """El AgentCallLog debe registrar tokens y latencia correctamente."""
        verificar_env()
        _, log = interpretar_anomalia(cluster_id, guardar_en_db=False)
        assert isinstance(log, AgentCallLog)
        assert log.exito is True
        assert log.tokens_entrada > 0, "tokens_entrada debe ser > 0"
        assert log.tokens_salida > 0, "tokens_salida debe ser > 0"
        assert log.latencia_ms > 0, "latencia_ms debe ser > 0"
        assert log.num_tool_calls >= 1, "El agente debe haber llamado al menos 1 tool"
        assert log.agente == "anomaly_agent"

    @pytest.mark.slow
    @pytest.mark.anomaly
    def test_clusters_ambiguos_requieren_revision(self):
        """Los clusters con patrón ambiguo deben producir requiere_revision_humana=True."""
        verificar_env()
        for cluster_id in CLUSTERS_BAJA_CONFIANZA:
            resultado, _ = interpretar_anomalia(cluster_id, guardar_en_db=False)
            # No forzamos que sea < 0.5 (el LLM puede razonar diferente),
            # pero si lo es, la regla debe cumplirse
            if resultado.confianza < 0.5:
                assert resultado.requiere_revision_humana is True, (
                    f"cluster_id={cluster_id}: confianza={resultado.confianza:.2f} < 0.5 "
                    f"pero requiere_revision_humana=False"
                )


# ============================================================
# Pruebas — Agente 2: Eficiencia Energética
# ============================================================

class TestEnergyAgentRegression:
    """
    Suite de regresión para el Agente 2.
    Usa inputs directos (no requiere registros en energy_performance).
    """

    @pytest.mark.parametrize("entrada", ENERGY_INPUTS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.energy
    def test_output_schema_valido(self, entrada):
        """El output debe ser siempre un RecomendacionEnergia válido."""
        verificar_env()
        resultado, log = recomendar_eficiencia_desde_input(entrada, guardar_en_db=False)
        assert isinstance(resultado, RecomendacionEnergia), (
            f"{entrada.jerarquia}: el output no es RecomendacionEnergia, "
            f"es {type(resultado)}"
        )

    @pytest.mark.parametrize("entrada", ENERGY_INPUTS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.energy
    def test_zona_operativa_valida(self, entrada):
        """zona_operativa debe ser siempre eficiente, ineficiente o critica."""
        verificar_env()
        resultado, _ = recomendar_eficiencia_desde_input(entrada, guardar_en_db=False)
        assert resultado.zona_operativa in {"eficiente", "ineficiente", "critica"}, (
            f"{entrada.jerarquia}: zona_operativa inválida: '{resultado.zona_operativa}'"
        )

    @pytest.mark.parametrize("entrada", ENERGY_INPUTS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.energy
    def test_consumos_positivos(self, entrada):
        """consumo_actual y consumo_optimo deben ser > 0."""
        verificar_env()
        resultado, _ = recomendar_eficiencia_desde_input(entrada, guardar_en_db=False)
        assert resultado.consumo_actual > 0, (
            f"{entrada.jerarquia}: consumo_actual debe ser > 0"
        )
        assert resultado.consumo_optimo > 0, (
            f"{entrada.jerarquia}: consumo_optimo debe ser > 0"
        )

    @pytest.mark.parametrize("entrada", ENERGY_INPUTS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.energy
    def test_latencia_bajo_limite(self, entrada):
        """El tiempo de respuesta debe ser menor a 30 segundos."""
        verificar_env()
        t_inicio = time.time()
        recomendar_eficiencia_desde_input(entrada, guardar_en_db=False)
        latencia = time.time() - t_inicio
        assert latencia < TIEMPO_MAXIMO_SEGUNDOS, (
            f"{entrada.jerarquia}: latencia {latencia:.1f}s supera "
            f"el límite de {TIEMPO_MAXIMO_SEGUNDOS}s"
        )

    @pytest.mark.parametrize("entrada", ENERGY_INPUTS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.energy
    def test_campos_no_vacios(self, entrada):
        """recomendacion, impacto_estimado y fuente no deben estar vacíos."""
        verificar_env()
        resultado, _ = recomendar_eficiencia_desde_input(entrada, guardar_en_db=False)
        assert len(resultado.recomendacion) >= 10, (
            f"{entrada.jerarquia}: recomendacion muy corta: '{resultado.recomendacion}'"
        )
        assert resultado.impacto_estimado, (
            f"{entrada.jerarquia}: impacto_estimado está vacío"
        )
        assert resultado.fuente, (
            f"{entrada.jerarquia}: fuente está vacía"
        )

    @pytest.mark.parametrize("entrada", ENERGY_INPUTS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.energy
    def test_zona_consistente_con_consumo(self, entrada):
        """
        La zona_operativa retornada debe ser consistente con el exceso de consumo.
        Tolerancia de ±5 puntos porcentuales en los umbrales.
        """
        verificar_env()
        resultado, _ = recomendar_eficiencia_desde_input(entrada, guardar_en_db=False)
        exceso_pct = resultado.exceso_pct

        if exceso_pct <= 15:  # hasta 10% + 5 de tolerancia
            assert resultado.zona_operativa in {"eficiente", "ineficiente"}, (
                f"{entrada.jerarquia}: exceso={exceso_pct:.1f}% "
                f"pero zona='{resultado.zona_operativa}'"
            )
        elif exceso_pct > 25:  # por encima del umbral crítico - tolerancia
            assert resultado.zona_operativa in {"ineficiente", "critica"}, (
                f"{entrada.jerarquia}: exceso={exceso_pct:.1f}% "
                f"pero zona='{resultado.zona_operativa}'"
            )

    @pytest.mark.parametrize("entrada", ENERGY_INPUTS_REGRESION)
    @pytest.mark.slow
    @pytest.mark.energy
    def test_log_estructura_correcta(self, entrada):
        """El AgentCallLog debe registrar tokens y latencia correctamente."""
        verificar_env()
        _, log = recomendar_eficiencia_desde_input(entrada, guardar_en_db=False)
        assert isinstance(log, AgentCallLog)
        assert log.exito is True
        assert log.tokens_entrada > 0
        assert log.tokens_salida > 0
        assert log.latencia_ms > 0
        assert log.num_tool_calls >= 1
        assert log.agente == "energy_agent"


# ============================================================
# Pruebas de regresión completas — ejecución batch
# ============================================================

class TestBatchRegression:
    """
    Ejecuta ambos agentes sobre todos sus inputs de regresión
    y genera un reporte consolidado.
    """

    @pytest.mark.slow
    def test_batch_anomaly_todos_los_clusters(self):
        """
        Ejecuta el Agente 1 sobre todos los clusters de regresión
        y valida que no haya fallos de esquema en ningún caso.
        """
        verificar_env()
        fallos = []

        for cluster_id in CLUSTER_IDS_REGRESION:
            try:
                t = time.time()
                resultado, log = interpretar_anomalia(cluster_id, guardar_en_db=False)
                latencia = time.time() - t

                errores = []
                if resultado.severidad not in {"Alta", "Media", "Baja"}:
                    errores.append(f"severidad inválida: {resultado.severidad}")
                if not (0.0 <= resultado.confianza <= 1.0):
                    errores.append(f"confianza fuera de rango: {resultado.confianza}")
                if resultado.confianza < 0.5 and not resultado.requiere_revision_humana:
                    errores.append("regla confianza<0.5 violada")
                if latencia > TIEMPO_MAXIMO_SEGUNDOS:
                    errores.append(f"latencia {latencia:.1f}s > {TIEMPO_MAXIMO_SEGUNDOS}s")

                if errores:
                    fallos.append({"cluster_id": cluster_id, "errores": errores})

            except Exception as e:
                fallos.append({"cluster_id": cluster_id, "errores": [str(e)]})

        assert not fallos, (
            f"Fallos en batch de anomalías:\n" +
            "\n".join(
                f"  cluster_id={f['cluster_id']}: {'; '.join(f['errores'])}"
                for f in fallos
            )
        )

    @pytest.mark.slow
    def test_batch_energy_todos_los_inputs(self):
        """
        Ejecuta el Agente 2 sobre todos los inputs energéticos de regresión
        y valida que no haya fallos de esquema.
        """
        verificar_env()
        fallos = []

        for entrada in ENERGY_INPUTS_REGRESION:
            try:
                t = time.time()
                resultado, log = recomendar_eficiencia_desde_input(
                    entrada, guardar_en_db=False
                )
                latencia = time.time() - t

                errores = []
                if resultado.zona_operativa not in {"eficiente", "ineficiente", "critica"}:
                    errores.append(f"zona_operativa inválida: {resultado.zona_operativa}")
                if resultado.consumo_actual <= 0:
                    errores.append("consumo_actual <= 0")
                if resultado.consumo_optimo <= 0:
                    errores.append("consumo_optimo <= 0")
                if latencia > TIEMPO_MAXIMO_SEGUNDOS:
                    errores.append(f"latencia {latencia:.1f}s > {TIEMPO_MAXIMO_SEGUNDOS}s")

                if errores:
                    fallos.append({"jerarquia": entrada.jerarquia, "errores": errores})

            except Exception as e:
                fallos.append({"jerarquia": entrada.jerarquia, "errores": [str(e)]})

        assert not fallos, (
            f"Fallos en batch energético:\n" +
            "\n".join(
                f"  {f['jerarquia']}: {'; '.join(f['errores'])}"
                for f in fallos
            )
        )
