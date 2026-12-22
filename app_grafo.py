from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset_logs_enriquecido.csv"
ALERTAS = BASE / "anomalias_priorizadas.csv"

COLORES = {
    "Usuario": "#336B87",
    "IP": "#9C7956",
    "Acción": "#A05C43",
}


@st.cache_data
def cargar_datos() -> pd.DataFrame:
    logs = pd.read_csv(
        DATASET,
        parse_dates=["fecha_original", "fecha_analisis"],
        low_memory=False,
    )
    if ALERTAS.exists():
        alertas = pd.read_csv(ALERTAS, low_memory=False)
        columnas = [
            "evento_id",
            "score_anomalia",
            "error_reconstruccion",
            "anomalia_baseline",
            "anomalia_autoencoder",
            "acuerdo_modelos",
            "riesgo_puntos",
            "nivel_riesgo",
            "motivos",
        ]
        disponibles = [col for col in columnas if col in alertas.columns]
        logs = logs.merge(alertas[disponibles], on="evento_id", how="left")

    logs["nivel_riesgo"] = logs.get("nivel_riesgo", pd.Series(index=logs.index)).fillna(
        "SIN ALERTA"
    )
    logs["motivos"] = logs.get("motivos", pd.Series(index=logs.index)).fillna("")
    logs["es_login"] = logs["Accion"].isin(["LOGIN_SUCCESS", "LOGIN_FAILURE"])
    return logs


def tabla_compatible(datos: pd.DataFrame) -> pd.DataFrame:
    """Evita LargeUtf8, no soportado por el frontend de esta versión de Streamlit."""
    salida = datos.copy()
    columnas_texto = salida.select_dtypes(include=["string", "object", "category"]).columns
    for columna in columnas_texto:
        salida[columna] = salida[columna].astype(object)
    return salida


def construir_grafo(datos: pd.DataFrame, columna_ip: str, limite: int) -> nx.Graph:
    if len(datos) > limite:
        datos = datos.sort_values("fecha_analisis", ascending=False).head(limite)

    grafo = nx.Graph()
    for row in datos.itertuples(index=False):
        usuario = f"U::{row.Usuario}"
        ip_value = getattr(row, columna_ip)
        ip_text = "IP no registrada" if pd.isna(ip_value) or not str(ip_value).strip() else str(ip_value)
        ip = f"IP::{ip_text}"
        accion = f"A::{row.Accion}"

        grafo.add_node(usuario, tipo="Usuario", etiqueta=str(row.Usuario))
        grafo.add_node(ip, tipo="IP", etiqueta=ip_text)
        grafo.add_node(accion, tipo="Acción", etiqueta=str(row.Accion))

        if grafo.has_edge(usuario, ip):
            grafo[usuario][ip]["peso"] += 1
        else:
            grafo.add_edge(usuario, ip, peso=1, relacion="utiliza")

        if grafo.has_edge(ip, accion):
            grafo[ip][accion]["peso"] += 1
        else:
            grafo.add_edge(ip, accion, peso=1, relacion="ejecuta")
    return grafo


def figura_grafo(grafo: nx.Graph) -> go.Figure:
    if grafo.number_of_nodes() == 0:
        return go.Figure().update_layout(
            title="No hay eventos que coincidan con los filtros",
            xaxis={"visible": False},
            yaxis={"visible": False},
        )

    separacion = 1.6 / np.sqrt(max(grafo.number_of_nodes(), 2))
    posiciones = nx.spring_layout(grafo, seed=42, k=separacion, iterations=80)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for origen, destino in grafo.edges():
        x0, y0 = posiciones[origen]
        x1, y1 = posiciones[destino]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    aristas = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line={"width": 0.7, "color": "#B8C0CC"},
        hoverinfo="none",
        name="Relaciones",
    )

    trazas = [aristas]
    for tipo in ["Usuario", "IP", "Acción"]:
        nodos = [n for n, datos in grafo.nodes(data=True) if datos["tipo"] == tipo]
        x = [posiciones[n][0] for n in nodos]
        y = [posiciones[n][1] for n in nodos]
        etiquetas = [grafo.nodes[n]["etiqueta"] for n in nodos]
        grados = [grafo.degree(n) for n in nodos]
        actividad = [sum(grafo[n][v].get("peso", 1) for v in grafo.neighbors(n)) for n in nodos]
        hover = [
            f"{tipo}: {etiqueta}<br>Relaciones: {grado}<br>Eventos asociados: {eventos}"
            for etiqueta, grado, eventos in zip(etiquetas, grados, actividad)
        ]
        trazas.append(
            go.Scatter(
                x=x,
                y=y,
                mode="markers+text" if len(nodos) <= 15 else "markers",
                text=etiquetas if len(nodos) <= 15 else None,
                textposition="top center",
                hovertext=hover,
                hoverinfo="text",
                name=tipo,
                marker={
                    "size": [min(30, 10 + 2 * np.sqrt(valor)) for valor in actividad],
                    "color": COLORES[tipo],
                    "line": {"width": 1, "color": "white"},
                },
            )
        )

    return go.Figure(data=trazas).update_layout(
        title="Grafo Usuario → IP → Acción",
        height=680,
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
        paper_bgcolor="white",
        plot_bgcolor="white",
        hovermode="closest",
        legend={"orientation": "h", "y": 1.03, "x": 0},
        xaxis={"visible": False},
        yaxis={"visible": False},
    )


st.set_page_config(page_title="Análisis relacional de logs", layout="wide")
st.title("Análisis relacional de logs de seguridad")
st.caption(
    "Exploración de usuarios, direcciones IP, acciones, inicios de sesión y alertas. "
    "Las IP de análisis son sintéticas y no representan ubicaciones reales."
)

if not DATASET.exists():
    st.error("No se encontró dataset_logs_enriquecido.csv. Ejecuta preparar_dataset_eda.py.")
    st.stop()

df = cargar_datos()

with st.sidebar:
    st.header("Filtros")
    st.info(
        "Para comenzar, selecciona un usuario o activa una vista rápida. "
        "Después abre la pestaña Grafo relacional."
    )
    fecha_min = df["fecha_analisis"].min().date()
    fecha_max = df["fecha_analisis"].max().date()
    rango_fecha = st.date_input(
        "Periodo",
        value=(fecha_min, fecha_max),
        min_value=fecha_min,
        max_value=fecha_max,
    )
    roles = st.multiselect("Roles", sorted(df["Rol"].dropna().unique()))
    usuarios = st.multiselect("Usuarios", sorted(df["Usuario"].dropna().unique()))
    usuario_foco = st.selectbox(
        "Usuario destacado",
        ["Todos los usuarios"] + sorted(df["Usuario"].dropna().unique().tolist()),
        help="Reduce el grafo a un solo usuario para facilitar su interpretación.",
    )
    acciones = st.multiselect("Acciones", sorted(df["Accion"].dropna().unique()))
    riesgos = st.multiselect(
        "Nivel de riesgo",
        ["ALTO", "MEDIO", "BAJO", "SIN ALERTA"],
    )
    vista_rapida = st.radio(
        "Vista rápida",
        ["Todos los eventos", "Solo inicios de sesión", "Solo alertas"],
    )
    tipo_ip = st.radio(
        "Dirección IP",
        ["IP de análisis", "IP original"],
        help="La IP original contiene principalmente localhost; la IP de análisis permite explorar relaciones.",
    )
    limite = st.slider("Eventos máximos en el grafo", 50, 1000, 250, 50)

filtrado = df.copy()
if len(rango_fecha) == 2:
    inicio, fin = rango_fecha
    filtrado = filtrado[
        filtrado["fecha_analisis"].dt.date.between(inicio, fin)
    ]
if roles:
    filtrado = filtrado[filtrado["Rol"].isin(roles)]
if usuarios:
    filtrado = filtrado[filtrado["Usuario"].isin(usuarios)]
if usuario_foco != "Todos los usuarios":
    filtrado = filtrado[filtrado["Usuario"].eq(usuario_foco)]
if acciones:
    filtrado = filtrado[filtrado["Accion"].isin(acciones)]
if riesgos:
    filtrado = filtrado[filtrado["nivel_riesgo"].isin(riesgos)]
if vista_rapida == "Solo inicios de sesión":
    filtrado = filtrado[filtrado["es_login"]]
elif vista_rapida == "Solo alertas":
    filtrado = filtrado[filtrado["nivel_riesgo"].ne("SIN ALERTA")]

login_ok = int(filtrado["Accion"].eq("LOGIN_SUCCESS").sum())
login_fail = int(filtrado["Accion"].eq("LOGIN_FAILURE").sum())
alertas = int(filtrado["nivel_riesgo"].ne("SIN ALERTA").sum())
tasa_fallos = login_fail / (login_ok + login_fail) if login_ok + login_fail else 0

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Eventos", f"{len(filtrado):,}")
k2.metric("Usuarios", filtrado["Usuario"].nunique())
k3.metric("IP", filtrado["ip_analisis"].nunique())
k4.metric("Login exitosos", f"{login_ok:,}")
k5.metric("Login fallidos", f"{login_fail:,}")
k6.metric("Tasa de fallos", f"{tasa_fallos:.1%}")

columna_ip = "ip_analisis" if tipo_ip == "IP de análisis" else "ip_original"
grafo = construir_grafo(filtrado, columna_ip, limite)

tab_resumen, tab_modelos, tab_grafo, tab_login, tab_alertas, tab_eventos = st.tabs(
    ["Resumen", "Modelos", "Grafo relacional", "Inicios de sesión", "Alertas", "Eventos"]
)

with tab_resumen:
    st.subheader("Resumen de la selección")
    if filtrado.empty:
        st.warning("No hay eventos que coincidan con los filtros seleccionados.")
    else:
        izquierda, derecha = st.columns(2)
        with izquierda:
            diario = (
                filtrado.assign(fecha=filtrado["fecha_analisis"].dt.date)
                .groupby("fecha")
                .size()
                .reset_index(name="eventos")
            )
            st.plotly_chart(
                go.Figure(
                    go.Scatter(
                        x=diario["fecha"].tolist(),
                        y=diario["eventos"].tolist(),
                        mode="lines",
                        line={"color": "#336B87", "width": 2},
                        fill="tozeroy",
                    )
                ).update_layout(
                    title="Actividad a lo largo del tiempo",
                    height=340,
                    xaxis_title="Fecha",
                    yaxis_title="Eventos",
                    margin={"l": 20, "r": 10, "t": 50, "b": 20},
                ),
                use_container_width=True,
            )
        with derecha:
            top_acciones = filtrado["Accion"].value_counts().head(10).sort_values()
            st.plotly_chart(
                go.Figure(
                    go.Bar(
                        x=top_acciones.values.tolist(),
                        y=top_acciones.index.tolist(),
                        orientation="h",
                        marker_color="#9C7956",
                    )
                ).update_layout(
                    title="Acciones más frecuentes",
                    height=340,
                    xaxis_title="Eventos",
                    yaxis_title="",
                    margin={"l": 20, "r": 10, "t": 50, "b": 20},
                ),
                use_container_width=True,
            )

        izquierda, derecha = st.columns([1, 2])
        with izquierda:
            conteo_riesgo = (
                filtrado[filtrado["nivel_riesgo"].ne("SIN ALERTA")]["nivel_riesgo"]
                .value_counts()
                .reindex(["ALTO", "MEDIO", "BAJO"], fill_value=0)
            )
            st.plotly_chart(
                go.Figure(
                    go.Bar(
                        x=conteo_riesgo.index.tolist(),
                        y=conteo_riesgo.values.tolist(),
                        marker_color=["#B42318", "#F79009", "#336B87"],
                    )
                ).update_layout(
                    title="Alertas por riesgo",
                    height=310,
                    xaxis_title="Nivel",
                    yaxis_title="Alertas",
                    margin={"l": 20, "r": 10, "t": 50, "b": 20},
                ),
                use_container_width=True,
            )
        with derecha:
            st.markdown("#### Cómo interpretar los resultados")
            st.markdown(
                "- **Alto:** acción sensible y poco frecuente, o coincidencia de señales fuertes.\n"
                "- **Medio:** comportamiento inusual que conviene revisar.\n"
                "- **Bajo:** desviación estadística con menor prioridad.\n"
                "- **Coincidencia:** Isolation Forest y el autoencoder detectaron el mismo evento."
            )
            st.warning(
                "Una alerta es un evento inusual, no la confirmación de un ataque. "
                "La decisión final requiere revisión humana."
            )

with tab_modelos:
    st.subheader("Cómo intervienen los modelos")
    st.info(
        "Los modelos identifican comportamientos estadísticamente inusuales. "
        "No clasifican delitos ni confirman ataques."
    )

    aislamiento = int(df.get("anomalia_baseline", pd.Series(False, index=df.index)).fillna(False).sum())
    neuronal = int(df.get("anomalia_autoencoder", pd.Series(False, index=df.index)).fillna(False).sum())
    coincidencias = int(df.get("acuerdo_modelos", pd.Series(False, index=df.index)).fillna(False).sum())

    col_if, col_ae = st.columns(2)
    with col_if:
        st.markdown("### Isolation Forest")
        st.markdown(
            "**Función:** modelo tradicional de referencia.\n\n"
            "Divide los datos repetidamente y considera más anómalos los eventos "
            "que resultan fáciles de aislar."
        )
        st.markdown(
            "**Configuración**\n\n"
            "- 300 árboles.\n"
            "- Contaminación esperada: 3 %.\n"
            "- Semilla: 42."
        )
        st.metric("Alertas de Isolation Forest", aislamiento)
        st.caption("Idea para recordar: Isolation Forest separa.")

    with col_ae:
        st.markdown("### Autoencoder neuronal")
        st.markdown(
            "**Función:** red neuronal principal.\n\n"
            "Aprende a reconstruir los patrones del periodo inicial. Un error de "
            "reconstrucción alto indica que el evento se aparta de lo aprendido."
        )
        st.markdown(
            "**Configuración**\n\n"
            "- Capas ocultas: 24–8–24.\n"
            "- Entrenamiento temporal: 70 %.\n"
            "- Umbral: percentil 97.\n"
            "- 96 iteraciones."
        )
        st.metric("Alertas del autoencoder", neuronal)
        st.caption("Idea para recordar: el autoencoder reconstruye.")

    st.divider()
    izquierda, derecha = st.columns([1, 1])
    with izquierda:
        st.markdown("### Información que reciben")
        st.markdown(
            "- Hora representada de forma cíclica.\n"
            "- Día de la semana.\n"
            "- Frecuencia del usuario y de la acción.\n"
            "- Indicadores de login fallido y acción sensible.\n"
            "- Rol y tipo de acción."
        )
        st.caption(
            "Las IP sintéticas no se introducen directamente como señal principal "
            "del autoencoder para evitar patrones artificiales."
        )
    with derecha:
        st.markdown("### Por qué se comparan")
        comparacion_modelos = pd.DataFrame(
            {
                "Resultado": ["Isolation Forest", "Autoencoder", "Coincidencia", "Unión"],
                "Eventos": [aislamiento, neuronal, coincidencias, aislamiento + neuronal - coincidencias],
            }
        )
        st.dataframe(
            tabla_compatible(comparacion_modelos),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown(
            "Las coincidencias reciben mayor prioridad porque dos métodos diferentes "
            "consideraron inusual el mismo evento. Esto no confirma un ataque."
        )

    with st.expander("Papel del análisis relacional"):
        st.markdown(
            "El grafo conecta **Usuario → IP → Acción**. Ayuda a observar relaciones "
            "y frecuencias que no aparecen en un evento aislado. En esta versión, el "
            "grafo complementa la interpretación de los modelos.\n\n"
            "**Frase para la exposición:** Isolation Forest separa, el autoencoder "
            "reconstruye y el grafo relaciona."
        )

    with st.expander("Preguntas frecuentes para la sustentación"):
        st.markdown(
            "**¿Cuál modelo fue mejor?** No se puede determinar sin etiquetas reales.\n\n"
            "**¿Por qué no se calculó F1?** No existe una etiqueta verificada con la cual comparar.\n\n"
            "**¿Por qué usar un autoencoder?** Permite aplicar una red neuronal sin etiquetas de ataque.\n\n"
            "**¿Qué significa una coincidencia?** Ambos métodos marcaron el evento y debe revisarse primero."
        )

with tab_grafo:
    with st.expander("Cómo leer el grafo", expanded=True):
        st.markdown(
            "- **Azul:** usuarios.\n"
            "- **Marrón:** direcciones IP.\n"
            "- **Rojo:** acciones ejecutadas.\n"
            "- Una línea indica que existe una relación observada entre los elementos.\n"
            "- Para un resultado claro, selecciona un **Usuario destacado** en el panel izquierdo."
        )
    st.plotly_chart(figura_grafo(grafo), use_container_width=True)
    st.caption(
        f"El grafo muestra {grafo.number_of_nodes()} nodos y "
        f"{grafo.number_of_edges()} relaciones usando hasta {limite} eventos recientes."
    )

with tab_login:
    login = filtrado[filtrado["es_login"]].copy()
    c1, c2 = st.columns([1, 2])
    with c1:
        resumen_login = pd.DataFrame(
            {"Resultado": ["Exitoso", "Fallido"], "Eventos": [login_ok, login_fail]}
        )
        st.plotly_chart(
            go.Figure(
                go.Bar(
                    x=resumen_login["Resultado"],
                    y=resumen_login["Eventos"],
                    marker_color=["#336B87", "#A05C43"],
                )
            ).update_layout(height=360, title="Resultado de los inicios de sesión"),
            use_container_width=True,
        )
    with c2:
        por_usuario = (
            login.groupby(["Usuario", "Accion"]).size().unstack(fill_value=0)
            .sort_values("LOGIN_FAILURE" if "LOGIN_FAILURE" in login["Accion"].unique() else login["Accion"].iloc[0], ascending=False)
            .reset_index()
        ) if not login.empty else pd.DataFrame()
        st.subheader("Inicios de sesión por usuario")
        st.dataframe(
            tabla_compatible(por_usuario),
            use_container_width=True,
            hide_index=True,
        )

with tab_alertas:
    st.metric("Alertas en la selección", alertas)
    alertas_df = filtrado[filtrado["nivel_riesgo"].ne("SIN ALERTA")].copy()
    orden_riesgo = pd.CategoricalDtype(["ALTO", "MEDIO", "BAJO"], ordered=True)
    if not alertas_df.empty:
        alertas_df["nivel_riesgo"] = alertas_df["nivel_riesgo"].astype(orden_riesgo)
        alertas_df = alertas_df.sort_values(
            ["nivel_riesgo", "riesgo_puntos"], ascending=[True, False]
        )
    columnas_alertas = [
        "evento_id",
        "fecha_analisis",
        "Usuario",
        "Rol",
        "Accion",
        columna_ip,
        "nivel_riesgo",
        "riesgo_puntos",
        "motivos",
    ]
    columnas_alertas = [c for c in columnas_alertas if c in alertas_df.columns]
    st.dataframe(
        tabla_compatible(alertas_df[columnas_alertas]),
        use_container_width=True,
        hide_index=True,
    )

with tab_eventos:
    columnas_eventos = [
        "evento_id",
        "fecha_original",
        "fecha_analisis",
        "Usuario",
        "Rol",
        "Accion",
        "Entidad",
        columna_ip,
        "nivel_riesgo",
    ]
    st.dataframe(
        tabla_compatible(
            filtrado[columnas_eventos].sort_values("fecha_analisis", ascending=False)
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Descargar selección en CSV",
        filtrado[columnas_eventos].to_csv(index=False).encode("utf-8-sig"),
        file_name="eventos_filtrados.csv",
        mime="text/csv",
    )

