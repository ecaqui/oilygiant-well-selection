"""
app.py — Interfaz interactiva del proyecto OilyGiant, desplegable en Streamlit.

Patrón de producción: la app NO depende de artefactos (.joblib, .csv) subidos
a mano al repositorio. En su lugar, ejecuta el pipeline completo (la misma
lógica de `run.py`, vía `ejecutar_pipeline()`) una sola vez por instancia
desplegada, gracias a `st.cache_resource`. El resultado (modelos entrenados +
reportes) queda cacheado en memoria y se sirve a todos los usuarios
subsiguientes sin recalcular — hasta que alguien pulsa "Recalcular" o la
instancia se reinicia.

Esto significa que el repositorio solo necesita `input/*.csv` (los datos
crudos) para funcionar: nada generado se versiona, todo es reproducible desde
cero con un solo comando.

Para correrla localmente:
    streamlit run app.py
"""

import plotly.graph_objects as go
import streamlit as st

import params
from run import ejecutar_pipeline

st.set_page_config(
    page_title="OilyGiant — Selección de región",
    page_icon="🛢️",
    layout="wide",
)

NOMBRES_LEGIBLES = {"region_0": "Región 0", "region_1": "Región 1", "region_2": "Región 2"}


@st.cache_resource(show_spinner="Entrenando modelos y calculando riesgo (solo ocurre una vez por despliegue)...")
def cargar_resultados_pipeline():
    """
    Ejecuta el pipeline completo una sola vez por proceso de la app y cachea
    el resultado en memoria (modelos entrenados + reportes). No escribe nada
    en disco (`guardar_en_disco=False`): en Streamlit Cloud el filesystem es
    efímero, así que no tiene sentido depender de persistencia en disco.
    """
    return ejecutar_pipeline(guardar_en_disco=False)


# =============================================================================
# SIDEBAR
# =============================================================================

st.sidebar.title("🛢️ OilyGiant")
st.sidebar.caption("Selección de región para nuevos pozos petroleros")
seccion = st.sidebar.radio(
    "Sección",
    ["📊 Dashboard de decisión", "🔮 Predicción individual", "ℹ️ Metodología"],
)

st.sidebar.divider()
st.sidebar.markdown(
    f"""
    **Parámetros del negocio**
    - Presupuesto: ${params.PRESUPUESTO_TOTAL_USD:,.0f}
    - Pozos a desarrollar: {params.NUM_POZOS_A_DESARROLLAR}
    - Puntos en estudio: {params.NUM_POZOS_EN_ESTUDIO}
    - Ingreso/unidad: ${params.INGRESO_POR_UNIDAD_USD:,.0f}
    - Riesgo máximo aceptado: {params.RIESGO_PERDIDA_MAXIMO_PCT}%
    """
)

st.sidebar.divider()
if st.sidebar.button("🔄 Recalcular pipeline"):
    cargar_resultados_pipeline.clear()
    st.rerun()

try:
    pipeline = cargar_resultados_pipeline()
except FileNotFoundError as e:
    st.error(
        f"No se encontraron los datos de entrada: {e}\n\n"
        "Asegúrate de que `input/geo_data_0.csv`, `geo_data_1.csv` y "
        "`geo_data_2.csv` existan en el repositorio desplegado."
    )
    st.stop()

reporte_modelos = pipeline["reporte_modelos"]
reporte_riesgo = pipeline["reporte_riesgo"]
recomendacion = pipeline["recomendacion"]
modelos = pipeline["modelos"]

# =============================================================================
# SECCIÓN 1: DASHBOARD DE DECISIÓN
# =============================================================================

if seccion == "📊 Dashboard de decisión":
    st.title("Dashboard de decisión de inversión")

    region_recomendada = recomendacion["region_recomendada"]
    st.success(
        f"**Región recomendada: {NOMBRES_LEGIBLES[region_recomendada]}** — "
        f"beneficio promedio esperado: ${recomendacion['beneficio_promedio']:,.0f} USD, "
        f"riesgo de pérdida: {recomendacion['riesgo_perdida_pct']:.2f}%"
    )

    col1, col2, col3 = st.columns(3)
    for col, (_, fila) in zip([col1, col2, col3], reporte_riesgo.iterrows()):
        with col:
            es_recomendada = fila["region"] == region_recomendada
            es_valida = fila["riesgo_perdida_pct"] < params.RIESGO_PERDIDA_MAXIMO_PCT
            titulo = NOMBRES_LEGIBLES[fila["region"]]
            if es_recomendada:
                titulo += " ⭐"
            st.metric(
                titulo,
                f"${fila['beneficio_promedio']:,.0f}",
                delta=f"Riesgo: {fila['riesgo_perdida_pct']:.1f}%",
                delta_color="normal" if es_valida else "inverse",
            )
            if not es_valida:
                st.caption(f"⚠️ Excede el riesgo máximo ({params.RIESGO_PERDIDA_MAXIMO_PCT}%)")

    st.divider()

    # Gráfico de beneficio promedio con intervalo de confianza
    st.subheader("Beneficio esperado por región (intervalo de confianza 95%)")
    fig = go.Figure()
    for _, fila in reporte_riesgo.iterrows():
        color = "#2ca02c" if fila["region"] == region_recomendada else "#7f7f7f"
        fig.add_trace(
            go.Scatter(
                x=[NOMBRES_LEGIBLES[fila["region"]]],
                y=[fila["beneficio_promedio"]],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[fila["ic_superior_95"] - fila["beneficio_promedio"]],
                    arrayminus=[fila["beneficio_promedio"] - fila["ic_inferior_95"]],
                ),
                mode="markers",
                marker=dict(size=16, color=color),
                name=NOMBRES_LEGIBLES[fila["region"]],
                showlegend=False,
            )
        )
    fig.add_hline(y=0, line_dash="dash", line_color="red", annotation_text="punto de equilibrio")
    fig.update_layout(yaxis_title="Beneficio (USD)", height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Reporte de modelos (RMSE)")
        df_show = reporte_modelos.copy()
        df_show["region"] = df_show["region"].map(NOMBRES_LEGIBLES)
        st.dataframe(df_show.set_index("region"), use_container_width=True)
    with col_b:
        st.subheader("Reporte de riesgo (bootstrap)")
        df_show = reporte_riesgo.copy()
        df_show["region"] = df_show["region"].map(NOMBRES_LEGIBLES)
        st.dataframe(df_show.set_index("region"), use_container_width=True)

# =============================================================================
# SECCIÓN 2: PREDICCIÓN INDIVIDUAL
# =============================================================================

elif seccion == "🔮 Predicción individual":
    st.title("Predicción de reservas para un pozo nuevo")
    st.caption(
        "Ingresa las características geológicas de un pozo no explorado para "
        "estimar su volumen de reservas, usando el modelo ya entrenado de cada región."
    )

    region_elegida = st.selectbox(
        "Región", options=list(params.RUTAS_DATOS.keys()), format_func=lambda x: NOMBRES_LEGIBLES[x]
    )

    col1, col2, col3 = st.columns(3)
    f0 = col1.number_input("f0", value=0.0, format="%.4f")
    f1 = col2.number_input("f1", value=0.0, format="%.4f")
    f2 = col3.number_input("f2", value=0.0, format="%.4f")

    if st.button("Predecir volumen de reservas", type="primary"):
        modelo = modelos[region_elegida]
        prediccion = modelo.predict([[f0, f1, f2]])[0]

        st.metric("Volumen de reservas estimado", f"{prediccion:.2f} mil barriles")

        if prediccion >= params.VOLUMEN_MINIMO_RENTABLE:
            st.success(
                f"Por encima del punto de equilibrio "
                f"({params.VOLUMEN_MINIMO_RENTABLE:.1f} mil barriles) si se desarrolla "
                f"como parte del top 200 de un estudio de 500 pozos."
            )
        else:
            st.info(
                f"Por debajo del punto de equilibrio individual "
                f"({params.VOLUMEN_MINIMO_RENTABLE:.1f} mil barriles). Recuerda que la "
                f"decisión de negocio se toma sobre el promedio del top 200, no pozo a pozo."
            )

# =============================================================================
# SECCIÓN 3: METODOLOGÍA
# =============================================================================

else:
    st.title("Metodología")
    st.markdown(
        """
        **1. Modelo:** regresión lineal, una por región, entrenada con split 75/25.

        **2. Selección de pozos:** de un estudio de 500 puntos, se seleccionan los
        200 con mayor volumen *predicho*. El ingreso se calcula con el volumen
        *real* de esos pozos (evita el sesgo de selección / winner's curse).

        **3. Evaluación de riesgo:** *bootstrapping* con 1000 muestras de 500
        pozos (con reemplazo), replicando la selección del top 200 en cada
        simulación. De ahí se obtiene la distribución de ganancia.

        **4. Regla de decisión:** se descartan regiones con riesgo de pérdida
        ≥ 2.5%. Entre las restantes, se recomienda la de mayor beneficio promedio.

        ---
        Código fuente completo y reproducible en el repositorio de GitHub.
        """
    )
