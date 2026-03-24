# Uptime AI — Sistema de Interpretación de Anomalías Industriales

Sistema MVP que automatiza la interpretación de anomalías en equipos industriales
(bombas centrífugas y equipos rotativos) usando LLMs, RAG y agentes con tool use.

Desarrollado como práctica de arquitectura Agentic RAG para Uptime Analytics —
empresa colombiana de monitoreo predictivo industrial.

---

## Arquitectura del sistema

```
Sensores industriales (vibración, temperatura, presión, energía)
        │
        ▼
TimescaleDB ─── 600 variables/min ─── 117 modelos neuronales
        │                                       │
        │                              Detección de anomalías
        │                                       │
        ▼                                       ▼
anomaly_clusters ◄──────────────── Clusters de anomalías
        │
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│                    AGENTE 1                             │
│           Interpretación de Anomalías                   │
│                                                         │
│   Tool 1: query_anomaly_db ──► TimescaleDB              │
│   Tool 2: search_knowledge_base ──► pgvector (RAG)      │
│                                                         │
│   Loop ReAct:                                           │
│   Razonar → Llamar tool → Recibir resultado → Razonar   │
│                                                         │
│   Salida: InterpretacionAnomalia (Pydantic v2)          │
└─────────────────────────────────────────────────────────┘
        │
        ▼
interpretaciones_ai (TimescaleDB)
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│                    AGENTE 2                             │
│           Recomendaciones de Eficiencia Energética      │
│                                                         │
│   Tool 2: search_knowledge_base ──► pgvector (RAG)      │
│                                                         │
│   Salida: RecomendacionEnergia (Pydantic v2)            │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────┐
│   Streamlit     │  ◄── Interfaz para analistas
│   (app.py)      │       - Gráfico de variables
│                 │       - Badge de severidad
│                 │       - Chat RAG en tiempo real
└─────────────────┘

Base de conocimiento RAG (pgvector):
  ISO 10816 vibraciones ──┐
  SKF rodamientos ────────┤── chunking 400 tok/50 overlap
  Grundfos bombas ────────┤── OpenAI text-embedding-3-small
  Eficiencia energética ──┘── vector(1536) + ivfflat coseno
```

---

## Tech stack

| Componente | Tecnología |
|---|---|
| LLM | Claude Opus 4.6 (Anthropic API) |
| Embeddings | OpenAI text-embedding-3-small (1536 dims) |
| Vector DB | pgvector sobre PostgreSQL 16 |
| Time Series DB | TimescaleDB sobre PostgreSQL 16 |
| Orquestación | n8n |
| Interfaz | Streamlit + Plotly |
| Lenguaje | Python 3.11 |
| Validación | Pydantic v2 |
| Infraestructura | Docker + Docker Compose |

---

## Estructura del proyecto

```
uptime-ai-practice/
├── .env.example                 # Variables de entorno requeridas
├── .gitignore
├── docker-compose.yml           # TimescaleDB + pgvector + n8n
├── requirements.txt
├── README.md
├── app.py                       # Interfaz Streamlit
│
├── src/
│   ├── agents/
│   │   ├── anomaly_agent.py     # Agente 1: loop ReAct + tool use
│   │   └── energy_agent.py      # Agente 2: recomendaciones energéticas
│   ├── rag/
│   │   ├── embeddings.py        # OpenAI embeddings con retry
│   │   ├── retrieval.py         # Búsqueda semántica en pgvector
│   │   └── ingestion.py         # Chunking + inserción en KB
│   ├── database/
│   │   ├── timescale.py         # Conexión y queries a TimescaleDB
│   │   └── schemas.py           # Modelos Pydantic v2
│   ├── tools/
│   │   ├── query_anomaly_db.py  # Tool 1: consulta de clusters
│   │   └── search_kb.py         # Tool 2: búsqueda en KB
│   └── utils/
│       └── logger.py            # Logger centralizado
│
├── data/
│   └── knowledge_base/
│       ├── iso_10816_vibraciones.txt
│       ├── skf_rodamientos.txt
│       ├── grundfos_bombas.txt
│       └── eficiencia_energetica.txt
│
├── scripts/
│   ├── setup_db.py              # Crear tablas en ambas BDs
│   ├── seed_kb.py               # Ingestar documentos técnicos
│   └── seed_anomalies.py        # Generar datos de prueba
│
└── tests/
    ├── test_agent_output.py     # Pruebas unitarias Pydantic (sin API)
    ├── test_rag_quality.py      # Calidad de recuperación semántica
    └── test_regression.py       # Regresión end-to-end con API real
```

---

## Setup paso a paso

### Prerrequisitos

- Python 3.11+
- Docker Desktop
- Git

### 1. Clonar e instalar dependencias

```bash
git clone <tu-repositorio>
cd uptime-ai-practice

python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 2. Configurar variables de entorno

```bash
cp .env.example .env
```

Editar `.env` con tus API keys reales:

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

Las demás variables pueden dejarse con sus valores por defecto para desarrollo local.

### 3. Levantar la infraestructura Docker

```bash
docker compose up -d
```

Verificar que los 3 servicios están corriendo:

```bash
docker compose ps
```

Esperar ~20 segundos para que las bases de datos terminen de inicializarse.

### 4. Crear las tablas en las bases de datos

```bash
python scripts/setup_db.py
```

Salida esperada:
```
Uptime AI — Inicialización de bases de datos

=======================================================
Configurando TimescaleDB...
=======================================================
  → CREATE EXTENSION timescaledb ... OK
  → CREATE TABLE IF NOT EXISTS anomaly_clusters ... OK
  ✓ TimescaleDB: listo.

=======================================================
Configurando pgvector...
=======================================================
  → CREATE EXTENSION vector ... OK
  → CREATE TABLE IF NOT EXISTS documentos ... OK
  ✓ pgvector: listo.
```

### 5. Ingestar la base de conocimiento técnico

```bash
python scripts/seed_kb.py
```

Este paso:
- Lee los 4 documentos en `data/knowledge_base/`
- Los divide en chunks de 400 tokens con 50 de solapamiento
- Genera embeddings con OpenAI (aprox. 60–80 chunks en total)
- Los inserta en pgvector

```bash
# Para re-ingestar limpio:
python scripts/seed_kb.py --reset
```

### 6. Generar datos de prueba

```bash
python scripts/seed_anomalies.py
```

Inserta 20 clusters de anomalías y 8 registros energéticos realistas en TimescaleDB.

```bash
# Para limpiar y re-generar:
python scripts/seed_anomalies.py --reset
```

### 7. Iniciar la interfaz Streamlit

```bash
streamlit run app.py
```

Abrir en el navegador: `http://localhost:8501`

---

## Uso de la interfaz

### Tab "Anomalías"
1. Seleccionar un cluster del dropdown (● = pendiente, ✓ = ya procesado)
2. Ver el gráfico de variables anómalas con sus pesos
3. Presionar **Analizar con IA** → el Agente 1 ejecuta el loop ReAct
4. Ver el diagnóstico con badge de severidad, causas y acciones recomendadas
5. Si aparece el banner amarillo de advertencia → revisión humana requerida

### Tab "Eficiencia Energética"
1. Seleccionar un registro energético
2. Ver el gráfico comparativo consumo actual vs óptimo
3. Presionar **Analizar eficiencia con IA** → el Agente 2 genera la recomendación
4. Ver zona operativa, recomendación técnica e impacto estimado en COP

### Tab "Chat"
- Hacer preguntas en lenguaje natural sobre mantenimiento industrial
- El sistema recupera contexto de la KB (RAG) antes de responder
- Usar las preguntas sugeridas como punto de partida

---

## Invocar los agentes desde código

```python
# Agente 1 — Interpretación de anomalías
from src.agents.anomaly_agent import interpretar_anomalia

resultado, log = interpretar_anomalia(cluster_id=1001)
print(resultado.diagnostico)
print(resultado.severidad)          # "Alta" | "Media" | "Baja"
print(resultado.confianza)          # 0.0 – 1.0
print(resultado.requiere_revision_humana)

# Agente 2 — Eficiencia energética (desde BD)
from src.agents.energy_agent import recomendar_eficiencia

rec, log = recomendar_eficiencia(energy_perf_id=3)
print(rec.zona_operativa)           # "eficiente" | "ineficiente" | "critica"
print(rec.recomendacion)
print(rec.impacto_estimado)

# Agente 2 — Desde input directo
from src.agents.energy_agent import recomendar_eficiencia_desde_input
from src.database.schemas import EnergyPerformanceInput
from datetime import datetime, timezone

entrada = EnergyPerformanceInput(
    jerarquia="Planta_Norte/Estacion_1/Bomba_A1",
    fecha_medicion=datetime.now(timezone.utc),
    consumo_actual_kwh=85.4,
    consumo_optimo_kwh=67.2,
    eficiencia_pct=78.7,
)
rec, log = recomendar_eficiencia_desde_input(entrada, guardar_en_db=False)

# Búsqueda RAG directa
from src.rag.retrieval import buscar_chunks, formatear_contexto_rag

chunks = buscar_chunks(
    query="vibración alta eje Y temperatura cojinete",
    top_k=3,
    categoria="rodamientos",   # opcional
)
contexto = formatear_contexto_rag(chunks)
print(contexto)
```

---

## Ejecutar las pruebas

### Pruebas unitarias (sin API — rápidas)

```bash
pytest tests/test_agent_output.py -v
```

Valida la lógica Pydantic, reglas de negocio y esquemas sin hacer llamadas a la API.
Incluye el test crítico: `confianza < 0.5 → requiere_revision_humana = True`.

### Pruebas de calidad RAG (requiere pgvector + OpenAI)

```bash
pytest tests/test_rag_quality.py -v
```

Verifica que la búsqueda semántica retorna chunks relevantes para 8 consultas
industriales típicas, con umbrales de similitud y verificación de palabras clave.

### Suite de regresión completa (requiere API de Anthropic + infraestructura)

```bash
# Todos los tests de regresión
pytest tests/test_regression.py -v

# Solo Agente 1
pytest tests/test_regression.py -v -k "anomaly"

# Solo Agente 2
pytest tests/test_regression.py -v -k "energy"

# Batch completo (todos los clusters + inputs energéticos)
pytest tests/test_regression.py -v -k "batch"

# Traceback corto
pytest tests/test_regression.py -v --tb=short
```

Los tests de regresión validan:
- Esquema Pydantic siempre válido
- `severidad` siempre en `{Alta, Media, Baja}`
- `confianza` siempre en `[0.0, 1.0]`
- `requiere_revision_humana = True` cuando `confianza < 0.5`
- Latencia < 30 segundos por llamada

---

## Decisiones de arquitectura

### ¿Por qué RAG en lugar de fine-tuning?

**RAG** permite actualizar el conocimiento técnico sin reentrenar el modelo:
- Las normas ISO y manuales técnicos cambian periódicamente
- Agregar una nueva categoría requiere solo ingestar el documento (`seed_kb.py --reset`)
- Fine-tuning costaría miles de dólares y semanas de tiempo para cada actualización
- RAG provee trazabilidad: cada diagnóstico cita la fuente exacta del chunk recuperado
- El costo de embeddings (OpenAI) es marginal vs el costo de fine-tuning

### ¿Por qué Claude en lugar de GPT-4?

| Criterio | Claude Opus 4.6 | GPT-4o |
|---|---|---|
| Ventana de contexto | 200K tokens | 128K tokens |
| Seguimiento de instrucciones | Superior en prompts complejos | Bueno |
| Tool use / function calling | Nativo, robusto | Nativo |
| Razonamiento técnico | Excelente | Excelente |
| Costos en producción | Competitivo | Similar |
| Integración | SDK oficial Python | SDK oficial Python |

La ventana de 200K tokens permite incluir documentos técnicos completos sin truncar,
lo cual es crítico cuando los patrones diagnósticos requieren contexto extenso.

### ¿Por qué pgvector en lugar de Pinecone o Weaviate?

| Criterio | pgvector (self-hosted) | Pinecone / Weaviate |
|---|---|---|
| Costo | $0 (infraestructura propia) | $70–500+/mes |
| Latencia | < 10ms (red local) | 50–200ms (API externa) |
| Privacidad | Datos en infraestructura propia | Datos en cloud externo |
| SQL + Vector | Queries combinadas nativas | Requiere JOIN externo |
| Dependencias | Solo PostgreSQL | Servicio externo adicional |
| Escala para KB técnica | Suficiente (< 10K documentos) | Necesario para millones |

Para una base de conocimiento técnica de tamaño fijo (< 10K chunks), pgvector
es la opción correcta: cero costo, cero latencia de red y permite combinar
búsqueda semántica con filtros SQL en una sola query.

### ¿Por qué el patrón ReAct?

El patrón ReAct (Reasoning + Acting) permite al agente:
1. **Razonar** antes de actuar — identifica qué información necesita
2. **Actuar** — llama las tools correctas en el orden correcto
3. **Observar** — incorpora el resultado al razonamiento
4. **Iterar** — puede hacer múltiples búsquedas si la primera no es suficiente

Alternativa (RAG simple sin tool use): el agente recibe todo el contexto de una vez,
sin posibilidad de recuperar información adicional si el primer resultado no es suficiente.
ReAct produce diagnósticos más precisos al costo de mayor latencia.

---

## Variables de entorno de referencia

| Variable | Descripción | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | API key de Anthropic | — (requerida) |
| `OPENAI_API_KEY` | API key de OpenAI para embeddings | — (requerida) |
| `TIMESCALE_HOST` | Host de TimescaleDB | `localhost` |
| `TIMESCALE_PORT` | Puerto de TimescaleDB | `5433` |
| `TIMESCALE_DB` | Nombre de la base de datos | `uptime_sensors` |
| `TIMESCALE_USER` | Usuario de TimescaleDB | `uptime_user` |
| `TIMESCALE_PASSWORD` | Contraseña de TimescaleDB | `uptime_pass` |
| `PGVECTOR_HOST` | Host de pgvector | `localhost` |
| `PGVECTOR_PORT` | Puerto de pgvector | `5432` |
| `PGVECTOR_DB` | Nombre de la base de datos | `uptime_ai` |
| `PGVECTOR_USER` | Usuario de pgvector | `uptime_user` |
| `PGVECTOR_PASSWORD` | Contraseña de pgvector | `uptime_pass` |
| `LOG_LEVEL` | Nivel de logging | `DEBUG` |

---

## Flujo completo de ejecución

```
docker compose up -d
    └─► TimescaleDB :5433 + pgvector :5432 + n8n :5678

python scripts/setup_db.py
    └─► Crea tablas: anomaly_clusters, interpretaciones_ai,
                     energy_performance, recomendaciones_energia,
                     documentos (pgvector)

python scripts/seed_kb.py
    └─► Lee 4 docs técnicos → chunk(400t/50t) → embed → pgvector
        (ISO 10816, SKF, Grundfos, Eficiencia Energética)

python scripts/seed_anomalies.py
    └─► Inserta 20 clusters + 8 registros energéticos en TimescaleDB

streamlit run app.py
    └─► http://localhost:8501
        ├── Tab Anomalías → Agente 1 → interpretar_anomalia(cluster_id)
        ├── Tab Energía  → Agente 2 → recomendar_eficiencia(energy_perf_id)
        └── Tab Chat     → RAG + Claude directo
```

---

## Créditos y referencias técnicas

- [Anthropic API — Tool use](https://docs.anthropic.com/en/docs/tool-use)
- [pgvector — Vector similarity search](https://github.com/pgvector/pgvector)
- [TimescaleDB — Time series PostgreSQL](https://www.timescale.com/)
- ISO 10816-3:2009 — Evaluación de vibración mecánica
- ISO 15243:2017 — Modos de falla en rodamientos
- SKF Bearing Maintenance Handbook
- Grundfos Service Manual — Bombas centrífugas
- ISO 50001:2018 — Sistemas de gestión de la energía
- UPME Colombia — Guía de eficiencia energética en sistemas de bombeo
