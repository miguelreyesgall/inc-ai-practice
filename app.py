"""
app.py — Interfaz Streamlit para el sistema de interpretación de anomalías

Estructura:
  - Panel izquierdo:  selector de cluster + gráfico de variables ponderadas
  - Panel derecho:    diagnóstico del Agente 1 con badge de severidad
  - Pestaña energía:  análisis del Agente 2
  - Chat inferior:    conversación en lenguaje natural con ambos agentes

Ejecutar:
    streamlit run app.py
"""

import os
import sys
import json
import time
from datetime import datetime

import streamlit as st
import plotly.graph_objects as go
from dotenv import load_dotenv

load_dotenv()

# Agregar src/ al path para imports locales
sys.path.insert(0, os.path.dirname(__file__))

# ============================================================
# Configuración de la página
# ============================================================

st.set_page_config(
    page_title="Uptime AI — Interpretación de Anomalías",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS personalizado
# ============================================================

st.markdown("""
<style>
    /* Badge de severidad */
    .badge-alta    { background:#dc3545; color:white; padding:4px 12px;
                     border-radius:12px; font-weight:700; font-size:14px; }
    .badge-media   { background:#fd7e14; color:white; padding:4px 12px;
                     border-radius:12px; font-weight:700; font-size:14px; }
    .badge-baja    { background:#198754; color:white; padding:4px 12px;
                     border-radius:12px; font-weight:700; font-size:14px; }
    .badge-critica { background:#7b2d8b; color:white; padding:4px 12px;
                     border-radius:12px; font-weight:700; font-size:14px; }
    .badge-ineficiente { background:#fd7e14; color:white; padding:4px 12px;
                          border-radius:12px; font-weight:700; font-size:14px; }
    .badge-eficiente   { background:#198754; color:white; padding:4px 12px;
                          border-radius:12px; font-weight:700; font-size:14px; }

    /* Tarjeta de métrica */
    .metric-card { background:#f8f9fa; border-radius:8px;
                   padding:12px 16px; margin:4px 0; border-left:4px solid #0d6efd; }

    /* Mensajes de chat */
    .chat-user     { background:#e3f2fd; border-radius:8px;
                     padding:8px 12px; margin:4px 0; }
    .chat-assistant { background:#f1f8e9; border-radius:8px;
                      padding:8px 12px; margin:4px 0; }

    /* Separador con color */
    hr { border-top: 1px solid #dee2e6; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Funciones auxiliares de carga de datos
# ============================================================

@st.cache_data(ttl=60)
def cargar_clusters_disponibles() -> list[dict]:
    """Carga los clusters de anomalías desde TimescaleDB (cacheado 60s)."""
    try:
        from src.database.timescale import get_connection
        conn = get_connection()
        import psycopg2.extras
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT cluster_id, jerarquia, fecha_inicio, fecha_fin,
                       cantidad_eventos, variables_moda, procesado
                FROM anomaly_clusters
                ORDER BY fecha_inicio DESC
                LIMIT 50;
            """)
            rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        st.warning(f"No se pudo conectar a TimescaleDB: {e}")
        return []


@st.cache_data(ttl=60)
def cargar_cluster_detalle(cluster_id: int) -> dict | None:
    """Carga el detalle completo de un cluster específico."""
    try:
        from src.database.timescale import obtener_cluster
        return obtener_cluster(cluster_id)
    except Exception as e:
        st.error(f"Error cargando cluster {cluster_id}: {e}")
        return None


@st.cache_data(ttl=60)
def cargar_energy_records() -> list[dict]:
    """Carga los registros de rendimiento energético."""
    try:
        from src.database.timescale import get_connection
        conn = get_connection()
        import psycopg2.extras
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT id, jerarquia, fecha_medicion,
                       consumo_actual_kwh, consumo_optimo_kwh,
                       eficiencia_pct, zona_operativa, procesado
                FROM energy_performance
                ORDER BY fecha_medicion DESC
                LIMIT 20;
            """)
            rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        st.warning(f"No se pudo cargar registros energéticos: {e}")
        return []


# ============================================================
# Funciones de visualización
# ============================================================

def grafico_variables_ponderadas(
    pesos: dict[str, float],
    severidad: str | None = None,
) -> go.Figure:
    """
    Gráfico de barras horizontales con los pesos de variables anómalas,
    coloreadas según severidad.
    """
    color_map = {
        "Alta":  "#dc3545",
        "Media": "#fd7e14",
        "Baja":  "#198754",
        None:    "#0d6efd",
    }
    color = color_map.get(severidad, "#0d6efd")

    # Ordenar de mayor a menor peso
    items = sorted(pesos.items(), key=lambda x: x[1], reverse=True)
    variables = [item[0].replace("_", " ") for item in items]
    valores   = [item[1] for item in items]

    fig = go.Figure(go.Bar(
        x=valores,
        y=variables,
        orientation="h",
        marker=dict(
            color=valores,
            colorscale=[[0, "#ffe0e0"], [1, color]],
            showscale=False,
        ),
        text=[f"{v:.0%}" for v in valores],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Peso: %{x:.3f}<extra></extra>",
    ))

    fig.update_layout(
        margin=dict(l=0, r=40, t=10, b=0),
        xaxis=dict(range=[0, 1.15], title="Peso relativo", tickformat=".0%"),
        yaxis=dict(title=""),
        height=max(200, len(variables) * 45),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=12),
    )
    return fig


def badge_severidad(severidad: str) -> str:
    return f'<span class="badge-{severidad.lower()}">{severidad}</span>'


def badge_zona(zona: str) -> str:
    return f'<span class="badge-{zona.lower()}">{zona.upper()}</span>'


def barra_confianza(confianza: float) -> None:
    """Muestra la confianza como una barra de progreso con color."""
    color = "#198754" if confianza >= 0.7 else "#fd7e14" if confianza >= 0.5 else "#dc3545"
    st.markdown(f"""
    <div style="background:#e9ecef; border-radius:8px; height:12px; margin:4px 0;">
        <div style="background:{color}; width:{confianza*100:.0f}%; height:12px;
                    border-radius:8px; transition:width 0.5s;"></div>
    </div>
    <small style="color:#6c757d;">{confianza:.0%} de confianza</small>
    """, unsafe_allow_html=True)


# ============================================================
# Inicialización del estado de sesión
# ============================================================

if "historial_chat" not in st.session_state:
    st.session_state.historial_chat = []
if "ultimo_diagnostico" not in st.session_state:
    st.session_state.ultimo_diagnostico = None
if "ultimo_cluster" not in st.session_state:
    st.session_state.ultimo_cluster = None
if "ultima_recomendacion" not in st.session_state:
    st.session_state.ultima_recomendacion = None


# ============================================================
# Sidebar — Configuración y estado del sistema
# ============================================================

with st.sidebar:
    st.title("⚙️ Uptime AI")
    st.caption("Sistema de interpretación de anomalías industriales")
    st.divider()

    st.subheader("Estado del sistema")
    # Verificar conexiones
    try:
        from src.database.timescale import get_connection
        conn = get_connection()
        conn.close()
        st.success("✓ TimescaleDB conectado")
    except Exception:
        st.error("✗ TimescaleDB sin conexión")

    try:
        import psycopg2
        conn = psycopg2.connect(
            host=os.getenv("PGVECTOR_HOST", "localhost"),
            port=int(os.getenv("PGVECTOR_PORT", 5432)),
            dbname=os.getenv("PGVECTOR_DB", "uptime_ai"),
            user=os.getenv("PGVECTOR_USER", "uptime_user"),
            password=os.getenv("PGVECTOR_PASSWORD", "uptime_pass"),
            connect_timeout=2,
        )
        conn.close()
        st.success("✓ pgvector conectado")
    except Exception:
        st.error("✗ pgvector sin conexión")

    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    if anthropic_key and anthropic_key != "your_key_here":
        st.success("✓ Anthropic API configurada")
    else:
        st.error("✗ ANTHROPIC_API_KEY no configurada")

    st.divider()
    st.caption("Modelo: claude-opus-4-6 | Temp: 0.1")
    st.caption(f"Uptime Analytics © {datetime.now().year}")


# ============================================================
# Título principal
# ============================================================

st.title("Sistema de Interpretación de Anomalías Industriales")
st.caption("Powered by Claude Opus 4.6 + RAG | Uptime Analytics")

# ============================================================
# Pestañas principales
# ============================================================

tab_anomalias, tab_energia, tab_chat = st.tabs([
    "🔍 Anomalías",
    "⚡ Eficiencia Energética",
    "💬 Chat con el Agente",
])


# ============================================================
# TAB 1 — Análisis de Anomalías
# ============================================================

with tab_anomalias:
    col_izq, col_der = st.columns([1, 1.4], gap="large")

    # ── Panel izquierdo: selección y datos del cluster ──────────────────────
    with col_izq:
        st.subheader("Cluster de Anomalías")

        clusters = cargar_clusters_disponibles()

        if not clusters:
            st.info("No hay clusters disponibles. Ejecuta `python scripts/seed_anomalies.py`")
        else:
            # Selector de cluster
            opciones = {
                f"#{c['cluster_id']} — {c['jerarquia'].split('/')[-1]} "
                f"({'✓' if c['procesado'] else '●'})"
                : c["cluster_id"]
                for c in clusters
            }
            seleccion = st.selectbox(
                "Seleccionar cluster",
                options=list(opciones.keys()),
                help="✓ = ya procesado por el agente | ● = pendiente",
            )
            cluster_id_sel = opciones[seleccion]

            # Cargar detalle
            cluster = cargar_cluster_detalle(cluster_id_sel)

            if cluster:
                st.session_state.ultimo_cluster = cluster

                # Métricas del cluster
                c1, c2 = st.columns(2)
                with c1:
                    st.metric("Cluster ID", cluster["cluster_id"])
                    st.metric("Eventos", cluster["cantidad_eventos"])
                with c2:
                    duracion = cluster.get("duracion_minutos", 0)
                    st.metric("Duración", f"{duracion:.1f} min")
                    estado = "Procesado ✓" if cluster["procesado"] else "Pendiente"
                    st.metric("Estado", estado)

                st.markdown(f"**Activo:** `{cluster['jerarquia']}`")
                st.markdown(f"**Inicio:** {cluster['fecha_inicio'][:19].replace('T', ' ')}")
                st.markdown(f"**Fin:** {cluster['fecha_fin'][:19].replace('T', ' ')}")

                # Variables anómalas
                st.markdown("**Variables anómalas (top por peso):**")
                pesos = cluster.get("porcentaje_ponderado", {})

                # Severidad del último diagnóstico si existe
                sev_actual = None
                if st.session_state.ultimo_diagnostico:
                    sev_actual = st.session_state.ultimo_diagnostico.severidad

                if pesos:
                    fig = grafico_variables_ponderadas(pesos, sev_actual)
                    st.plotly_chart(fig, use_container_width=True, key="chart_anomaly")
                else:
                    st.info("No hay datos de pesos para este cluster.")

                st.divider()

                # Botón de análisis
                analizar = st.button(
                    "🤖 Analizar con IA",
                    type="primary",
                    use_container_width=True,
                    help="Ejecuta el Agente 1 para interpretar este cluster",
                )

                if analizar:
                    with st.spinner("El agente está analizando la anomalía... (puede tomar 15-30s)"):
                        try:
                            from src.agents.anomaly_agent import interpretar_anomalia
                            t_inicio = time.time()
                            resultado, log = interpretar_anomalia(
                                cluster_id=cluster_id_sel,
                                guardar_en_db=True,
                            )
                            latencia = time.time() - t_inicio
                            st.session_state.ultimo_diagnostico = resultado
                            st.session_state.ultimo_log = log
                            # Limpiar caché para reflejar el cambio de estado
                            cargar_clusters_disponibles.clear()
                            cargar_cluster_detalle.clear()
                            st.success(f"✓ Análisis completado en {latencia:.1f}s")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error durante el análisis: {e}")

    # ── Panel derecho: resultado del diagnóstico ────────────────────────────
    with col_der:
        st.subheader("Diagnóstico del Agente")

        diag = st.session_state.ultimo_diagnostico

        if diag is None:
            st.info(
                "Selecciona un cluster y presiona **Analizar con IA** "
                "para generar el diagnóstico."
            )
        else:
            # Banner de revisión humana requerida
            if diag.requiere_revision_humana:
                st.warning(
                    "⚠️ **Revisión humana requerida** — "
                    "La confianza del diagnóstico es baja. "
                    "Un analista senior debe validar este resultado antes de actuar.",
                    icon="⚠️",
                )

            # Severidad y confianza
            col_sv, col_cf = st.columns([1, 1])
            with col_sv:
                st.markdown("**Severidad**")
                st.markdown(badge_severidad(diag.severidad), unsafe_allow_html=True)
            with col_cf:
                st.markdown("**Confianza**")
                barra_confianza(diag.confianza)

            st.divider()

            # Diagnóstico
            st.markdown("**📋 Diagnóstico**")
            st.info(diag.diagnostico)

            # Causas probables
            st.markdown("**🔎 Causas probables**")
            for i, causa in enumerate(diag.causas_probables, 1):
                st.markdown(f"{i}. {causa}")

            st.divider()

            # Acciones recomendadas
            st.markdown("**🔧 Acciones recomendadas**")
            for i, accion in enumerate(diag.acciones_recomendadas, 1):
                prioridad = "🔴" if i == 1 else "🟡" if i == 2 else "🟢"
                st.markdown(f"{prioridad} {accion}")

            st.divider()

            # Fuente y evidencia
            with st.expander("📚 Fuente técnica y evidencia de soporte"):
                st.markdown(f"**Fuente:** {diag.referencia_fuente}")
                st.markdown("**Evidencia:**")
                st.markdown(f"> {diag.evidencia_soporte}")

            # Log del agente
            if hasattr(st.session_state, "ultimo_log"):
                log = st.session_state.ultimo_log
                with st.expander("📊 Métricas del agente"):
                    mc1, mc2, mc3 = st.columns(3)
                    mc1.metric("Tokens usados", f"{log.tokens_total:,}")
                    mc2.metric("Latencia", f"{log.latencia_ms:,} ms")
                    mc3.metric("Tool calls", log.num_tool_calls)


# ============================================================
# TAB 2 — Eficiencia Energética
# ============================================================

with tab_energia:
    st.subheader("Análisis de Eficiencia Energética")

    energy_records = cargar_energy_records()

    if not energy_records:
        st.info("No hay registros energéticos. Ejecuta `python scripts/seed_anomalies.py`")
    else:
        col_e_izq, col_e_der = st.columns([1, 1.4], gap="large")

        with col_e_izq:
            # Selector de registro energético
            opciones_e = {
                f"#{r['id']} — {r['jerarquia'].split('/')[-1]} "
                f"[{r['zona_operativa'] or 'sin zona'}]"
                : r
                for r in energy_records
            }
            sel_e = st.selectbox(
                "Seleccionar registro energético",
                options=list(opciones_e.keys()),
            )
            record = opciones_e[sel_e]

            # Métricas del registro
            exceso = (
                (record["consumo_actual_kwh"] - record["consumo_optimo_kwh"])
                / record["consumo_optimo_kwh"] * 100
            )
            zona = record.get("zona_operativa") or "sin zona"

            st.markdown(f"**Activo:** `{record['jerarquia']}`")
            st.markdown(f"**Zona:** {badge_zona(zona)}", unsafe_allow_html=True)

            ec1, ec2 = st.columns(2)
            ec1.metric(
                "Consumo actual",
                f"{record['consumo_actual_kwh']:.1f} kWh",
                delta=f"+{exceso:.1f}% vs óptimo",
                delta_color="inverse",
            )
            ec2.metric("Consumo óptimo", f"{record['consumo_optimo_kwh']:.1f} kWh")
            st.metric("Eficiencia del sistema", f"{record['eficiencia_pct']:.1f}%")

            # Gráfico comparativo consumo
            fig_e = go.Figure()
            fig_e.add_bar(
                x=["Consumo actual", "Consumo óptimo"],
                y=[record["consumo_actual_kwh"], record["consumo_optimo_kwh"]],
                marker_color=["#dc3545" if exceso > 30 else "#fd7e14" if exceso > 10 else "#198754",
                               "#198754"],
                text=[f"{record['consumo_actual_kwh']:.1f}", f"{record['consumo_optimo_kwh']:.1f}"],
                textposition="outside",
            )
            fig_e.update_layout(
                yaxis_title="kWh",
                margin=dict(l=0, r=10, t=20, b=0),
                height=250,
                plot_bgcolor="white",
                showlegend=False,
            )
            st.plotly_chart(fig_e, use_container_width=True, key="chart_energy")

            # Botón de análisis
            analizar_e = st.button(
                "⚡ Analizar eficiencia con IA",
                type="primary",
                use_container_width=True,
            )

            if analizar_e:
                with st.spinner("El agente está analizando el perfil energético..."):
                    try:
                        from src.agents.energy_agent import recomendar_eficiencia
                        resultado_e, log_e = recomendar_eficiencia(
                            energy_perf_id=record["id"],
                            guardar_en_db=True,
                        )
                        st.session_state.ultima_recomendacion = resultado_e
                        st.session_state.ultimo_log_energia = log_e
                        cargar_energy_records.clear()
                        st.success("✓ Análisis energético completado")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error durante el análisis energético: {e}")

        with col_e_der:
            st.subheader("Recomendación del Agente")
            rec = st.session_state.ultima_recomendacion

            if rec is None:
                st.info("Selecciona un registro y presiona **Analizar eficiencia con IA**.")
            else:
                # Zona operativa
                st.markdown("**Zona operativa diagnosticada:**")
                st.markdown(badge_zona(rec.zona_operativa), unsafe_allow_html=True)
                st.markdown("")

                # Consumos
                rc1, rc2, rc3 = st.columns(3)
                rc1.metric("Consumo actual", f"{rec.consumo_actual:.1f} kWh")
                rc2.metric("Consumo óptimo", f"{rec.consumo_optimo:.1f} kWh")
                rc3.metric(
                    "Exceso",
                    f"{rec.exceso_pct:.1f}%",
                    delta=f"{rec.exceso_kwh:.1f} kWh extra",
                    delta_color="inverse",
                )

                st.divider()

                # Recomendación
                st.markdown("**💡 Recomendación técnica**")
                st.info(rec.recomendacion)

                # Impacto estimado
                st.markdown("**📈 Impacto estimado**")
                st.success(rec.impacto_estimado)

                # Fuente
                with st.expander("📚 Fuente técnica"):
                    st.markdown(f"**Fuente:** {rec.fuente}")

                # Métricas del agente
                if hasattr(st.session_state, "ultimo_log_energia"):
                    log_e = st.session_state.ultimo_log_energia
                    with st.expander("📊 Métricas del agente"):
                        me1, me2, me3 = st.columns(3)
                        me1.metric("Tokens usados", f"{log_e.tokens_total:,}")
                        me2.metric("Latencia", f"{log_e.latencia_ms:,} ms")
                        me3.metric("Tool calls", log_e.num_tool_calls)


# ============================================================
# TAB 3 — Chat con el Agente
# ============================================================

with tab_chat:
    st.subheader("Chat con el Agente de Análisis")
    st.caption(
        "Haz preguntas en lenguaje natural sobre anomalías industriales, "
        "vibración, rodamientos, cavitación, eficiencia energética y más."
    )

    # Mostrar historial de mensajes
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.historial_chat:
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant", avatar="⚙️"):
                    st.markdown(msg["content"])

    # Input del usuario
    if prompt := st.chat_input("Ej: ¿Qué indica una vibración alta en eje Y con temperatura elevada?"):
        # Agregar mensaje del usuario al historial
        st.session_state.historial_chat.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        # Generar respuesta usando búsqueda RAG + Claude
        with st.chat_message("assistant", avatar="⚙️"):
            with st.spinner("Consultando base de conocimiento..."):
                try:
                    from src.rag.retrieval import buscar_chunks, formatear_contexto_rag
                    import anthropic

                    # Buscar contexto relevante en la KB
                    chunks = buscar_chunks(query=prompt, top_k=3, similitud_minima=0.25)
                    contexto_rag = formatear_contexto_rag(chunks)

                    # Construir historial para la API de Anthropic
                    mensajes_api = []
                    for m in st.session_state.historial_chat[:-1]:  # excluir el último (ya agregado)
                        mensajes_api.append({"role": m["role"], "content": m["content"]})

                    # Agregar el mensaje actual con contexto RAG
                    mensajes_api.append({
                        "role": "user",
                        "content": (
                            f"{prompt}\n\n"
                            f"---\n"
                            f"**Contexto técnico recuperado de la base de conocimiento:**\n\n"
                            f"{contexto_rag}"
                        ),
                    })

                    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
                    respuesta = client.messages.create(
                        model="claude-opus-4-6",
                        max_tokens=1024,
                        temperature=0.1,
                        system=(
                            "Eres un experto en mantenimiento predictivo industrial para Uptime Analytics. "
                            "Responde en español de forma técnica pero clara. "
                            "Basa tus respuestas en el contexto técnico proporcionado cuando sea relevante. "
                            "Si el contexto no es suficiente, indícalo claramente."
                        ),
                        messages=mensajes_api,
                    )

                    respuesta_texto = respuesta.content[0].text

                    # Agregar fuentes si se usaron chunks relevantes
                    if chunks and chunks[0].similitud > 0.40:
                        fuentes = list({c.fuente for c in chunks})
                        respuesta_texto += (
                            f"\n\n---\n*Fuentes consultadas: {', '.join(fuentes)}*"
                        )

                    st.markdown(respuesta_texto)
                    st.session_state.historial_chat.append({
                        "role": "assistant",
                        "content": respuesta_texto,
                    })

                except Exception as e:
                    error_msg = f"Error al generar respuesta: {e}"
                    st.error(error_msg)
                    st.session_state.historial_chat.append({
                        "role": "assistant",
                        "content": error_msg,
                    })

    # Botones de control del chat
    col_chat1, col_chat2 = st.columns([1, 4])
    with col_chat1:
        if st.button("🗑️ Limpiar chat"):
            st.session_state.historial_chat = []
            st.rerun()

    # Sugerencias de preguntas
    if not st.session_state.historial_chat:
        st.divider()
        st.markdown("**Preguntas sugeridas:**")
        sugerencias = [
            "¿Qué indica vibración alta en eje Y con temperatura elevada en el cojinete?",
            "Explica las zonas de severidad de la norma ISO 10816",
            "¿Cuáles son las causas de cavitación en una bomba centrífuga?",
            "¿Qué es el NPSH y por qué es importante?",
            "¿Cómo afecta un VFD a la eficiencia energética de un sistema de bombeo?",
            "Describe las etapas de deterioro de un rodamiento según SKF",
        ]
        cols_sug = st.columns(2)
        for i, sug in enumerate(sugerencias):
            with cols_sug[i % 2]:
                if st.button(sug, key=f"sug_{i}", use_container_width=True):
                    st.session_state.historial_chat.append({"role": "user", "content": sug})
                    st.rerun()
