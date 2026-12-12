"""
Pronóstico de la demanda eléctrica del SEIN con redes neuronales
Aplicación Streamlit — Proyecto Final, Ciencia de Datos I

Ejecutar con:  streamlit run app.py

La app usa los archivos que genera el proyecto:
  data/sein_preparado.csv          (Notebook 1)
  modelos/*.keras                  (Notebook 2)
  modelos/escaladores.joblib       (Notebook 2)
  modelos/configuracion.json       (Notebook 2)
  resultados/*.csv                 (Notebook 2)
"""

import json
import os
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # oculta mensajes técnicos de TensorFlow

import holidays
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------------------
# Configuración general
# ---------------------------------------------------------------------------
BASE = Path(__file__).parent
RUTA_DATOS = BASE / "data" / "sein_preparado.csv"
RUTA_MODELOS = BASE / "modelos"
RUTA_RESULTADOS = BASE / "resultados"

st.set_page_config(
    page_title="Pronóstico de demanda eléctrica · SEIN",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta (validada para daltonismo): azul = univariado / pronóstico,
# naranja = multivariado, gris = referencias, tinta oscura = valores reales.
C_REAL = "#191919"
C_AZUL = "#257de0"
C_AZUL_SUAVE = "#cce3fd"
C_NARANJA = "#f47230"
C_GRIS = "#9c9c9c"
C_GRIS_OSCURO = "#666666"
C_VIOLETA = "#6a4ce2"   # feriados
C_VERDE = "#00b894"

TIPOS = ["MLP", "RNN", "LSTM", "GRU"]
ENFOQUES = ["Univariado", "Multivariado"]
DIAS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MESES_ES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Set", "Oct", "Nov", "Dic"]
COLUMNAS_CRUDAS = ["fecha", "demanda_mw_prom", "temp_lima_c", "humedad_lima_pct", "radiacion_solar_mj"]

DESCRIPCION_MODELOS = {
    "MLP": "Perceptrón multicapa: aplana la ventana de 14 días y la procesa con una capa densa.",
    "RNN": "Red recurrente simple: recorre los 14 días en orden y guarda un estado que resume lo visto.",
    "LSTM": "Red recurrente con compuertas que deciden qué recordar y qué olvidar.",
    "GRU": "Versión simplificada de la LSTM, con menos parámetros.",
}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px;}
    h1, h2, h3 {letter-spacing: -0.01em;}
    .encabezado {padding: 1.4rem 1.6rem; border-radius: 14px; margin-bottom: 1.2rem;
                 background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 60%, #257de0 100%); color: white;}
    .encabezado h1 {color: white; margin: 0; font-size: 1.9rem;}
    .encabezado p {color: #e6f0fd; margin: .35rem 0 0 0; font-size: 1rem;}
    .etiqueta {display: inline-block; padding: .15rem .6rem; margin: .55rem .35rem 0 0; border-radius: 999px;
               background: rgba(255,255,255,.16); color: white; font-size: .8rem;}
    div[data-testid="stMetric"] {background: #f6f8fb; border: 1px solid #e5e9f0; border-radius: 12px;
                                 padding: .8rem 1rem;}
    div[data-testid="stMetricLabel"] p {font-size: .85rem; color: #555;}
    .nota {font-size: .85rem; color: #666;}
    .caja {background: #f6f8fb; border-left: 4px solid #257de0; border-radius: 8px; padding: .8rem 1rem; margin: .4rem 0 1rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Carga de datos, modelos y resultados (con caché)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cargar_configuracion():
    with open(RUTA_MODELOS / "configuracion.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def cargar_datos_proyecto():
    return pd.read_csv(RUTA_DATOS, parse_dates=["fecha"], index_col="fecha").asfreq("D")


@st.cache_data(show_spinner=False)
def cargar_resultados():
    return {
        "h1": pd.read_csv(RUTA_RESULTADOS / "metricas_prueba_h1.csv", index_col=0),
        "h7": pd.read_csv(RUTA_RESULTADOS / "metricas_prueba_h7.csv", index_col=0),
        "horizonte": pd.read_csv(RUTA_RESULTADOS / "rmse_por_horizonte_h7.csv", index_col=0),
        "validacion": pd.read_csv(RUTA_RESULTADOS / "validacion_configuraciones_h1.csv"),
    }


@st.cache_resource(show_spinner=False)
def cargar_escaladores():
    return joblib.load(RUTA_MODELOS / "escaladores.joblib")


@st.cache_resource(show_spinner=False)
def cargar_modelo(tipo, enfoque, h):
    from tensorflow import keras   # se importa aquí para que la app abra más rápido
    return keras.models.load_model(RUTA_MODELOS / f"{tipo}_{enfoque.lower()}_h{h}.keras")


@st.cache_resource(show_spinner=False)
def feriados_peru(anio_inicio, anio_fin):
    return holidays.Peru(years=range(anio_inicio, anio_fin + 1))


def preparar_datos(crudo):
    """Aplica la misma preparación del Notebook 1 a un archivo con datos nuevos."""
    df = crudo.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values("fecha").drop_duplicates("fecha").set_index("fecha").asfreq("D")
    fer = feriados_peru(df.index.year.min(), df.index.year.max() + 1)
    siguiente = df.index + pd.Timedelta(days=1)
    df["es_feriado"] = [int(f in fer) for f in df.index.date]
    df["feriado_dia_siguiente"] = [int(f in fer) for f in siguiente.date]
    df["domingo_dia_siguiente"] = (siguiente.dayofweek == 6).astype(int)
    return df


# ---------------------------------------------------------------------------
# Funciones de pronóstico
# ---------------------------------------------------------------------------
def ventana_entrada(datos, fin, enfoque, variables, lookback, escaladores, feriado_manana=None):
    """Ventana de los `lookback` días que terminan en la posición `fin` (incluida)."""
    bloque = datos.iloc[fin - lookback + 1: fin + 1]
    if enfoque == "Univariado":
        x = escaladores["scaler_y"].transform(bloque[[variables[0]]])
    else:
        bloque = bloque[variables].copy()
        if feriado_manana is not None:   # escenario definido por el usuario
            bloque.iloc[-1, bloque.columns.get_loc("feriado_dia_siguiente")] = int(feriado_manana)
        x = escaladores["scaler_X"].transform(bloque)
    return x.reshape(1, lookback, -1)


def a_megavatios(valores, escaladores):
    v = np.asarray(valores, dtype=float)
    return escaladores["scaler_y"].inverse_transform(v.reshape(-1, 1)).reshape(v.shape)


@st.cache_data(show_spinner=False)
def evaluar_en_prueba(tipo, enfoque, h, _datos, _config, _escaladores):
    """Pronósticos del modelo en todo el periodo de prueba (mismas ventanas que el Notebook 2)."""
    lookback, variables = _config["lookback"], _config["variables"]
    n_val = _config["particion"]["n_val"]
    if enfoque == "Univariado":
        entrada = _escaladores["scaler_y"].transform(_datos[[variables[0]]])
    else:
        entrada = _escaladores["scaler_X"].transform(_datos[variables])
    origenes = np.arange(n_val, len(_datos) - h + 1)
    X = np.stack([entrada[i - lookback:i] for i in origenes])
    pred = a_megavatios(cargar_modelo(tipo, enfoque, h).predict(X, verbose=0), _escaladores)
    real = np.stack([_datos[variables[0]].values[i:i + h] for i in origenes])
    return origenes, real, pred


def metricas(real, pred):
    real, pred = np.ravel(real), np.ravel(pred)
    return {"MAE": mean_absolute_error(real, pred),
            "RMSE": float(np.sqrt(mean_squared_error(real, pred))),
            "MAPE (%)": float(100 * np.mean(np.abs((real - pred) / real))),
            "R2": r2_score(real, pred)}


def tipo_de_dia(fecha, fer):
    if fecha in fer:
        return f"Feriado · {fer.get(fecha)}"
    if fecha.weekday() == 6:
        return "Domingo"
    if fecha.weekday() == 5:
        return "Sábado"
    return "Laborable"


def estilo_figura(fig, alto=420, titulo=None):
    fig.update_layout(
        template="plotly_white", height=alto, margin=dict(l=10, r=10, t=50 if titulo else 20, b=10),
        title=dict(text=titulo, x=0, font=dict(size=15)) if titulo else None,
        hovermode="x unified", font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#191919"),
        separators=". ",   # decimal con punto y miles con espacio, igual que en el resto de la app
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#d0d4da")
    if any(getattr(t, "x", None) is not None and len(t.x) and isinstance(t.x[0], (pd.Timestamp, np.datetime64)) for t in fig.data):
        fig.update_xaxes(tickformat="%d/%m/%y")
    fig.update_yaxes(gridcolor="#eef0f3", zeroline=False)
    return fig


def fmt_mw(x):
    return f"{x:,.0f} MW".replace(",", " ")


# ---------------------------------------------------------------------------
# Carga inicial
# ---------------------------------------------------------------------------
try:
    CONFIG = cargar_configuracion()
    DATOS_PROYECTO = cargar_datos_proyecto()
    RESULTADOS = cargar_resultados()
    ESCALADORES = cargar_escaladores()
except FileNotFoundError as e:
    st.error(f"No se encontró un archivo necesario: `{e.filename}`. "
             "Ejecuten los Notebooks 1 y 2 y copien las carpetas `data/`, `modelos/` y `resultados/` junto a `app.py`.")
    st.stop()

LOOKBACK = CONFIG["lookback"]
VARIABLES = CONFIG["variables"]
OBJETIVO = CONFIG["objetivo"]
N_TRAIN, N_VAL = CONFIG["particion"]["n_train"], CONFIG["particion"]["n_val"]
FECHA_INICIO_VAL = DATOS_PROYECTO.index[N_TRAIN]
FECHA_INICIO_PRUEBA = DATOS_PROYECTO.index[N_VAL]
TIPO_REC, ENFOQUE_REC = [s.strip() for s in CONFIG["modelo_elegido_h1"].split("/")]
ENFOQUE_REC = ENFOQUE_REC.capitalize()

# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚡ Demanda eléctrica · SEIN")
    st.caption("Pronóstico con redes neuronales MLP, RNN, LSTM y GRU")
    st.divider()

    st.markdown("**1. Modelo**")
    modo = st.radio("Cómo elegir el modelo", ["Recomendado", "Elegir manualmente"], horizontal=True,
                    label_visibility="collapsed",
                    help="El recomendado es el que tuvo menor error en validación.")
    if modo == "Recomendado":
        tipo, enfoque = TIPO_REC, ENFOQUE_REC
        st.success(f"**{tipo} {enfoque.lower()}** · elegido por tener el menor error en validación", icon="✅")
    else:
        tipo = st.selectbox("Arquitectura", TIPOS, index=TIPOS.index(TIPO_REC))
        enfoque = st.selectbox("Enfoque", ENFOQUES, index=ENFOQUES.index(ENFOQUE_REC),
                               help="Univariado: solo la historia de la demanda. "
                                    "Multivariado: demanda, clima de Lima y calendario.")
    st.caption(DESCRIPCION_MODELOS[tipo])

    st.markdown("**2. Horizonte**")
    horizonte = st.segmented_control("Horizonte", [1, 7], default=1, required=True,
                                     format_func=lambda h: "1 día" if h == 1 else "7 días",
                                     label_visibility="collapsed", key="horizonte")

    st.markdown("**3. Datos**")
    archivo = st.file_uploader(
        "Actualizar con datos más recientes (opcional)", type="csv",
        help="CSV diario con las columnas: " + ", ".join(COLUMNAS_CRUDAS) +
             ". Se usa solo para el pronóstico y el histórico; la evaluación usa siempre los datos del proyecto.")

    datos = DATOS_PROYECTO
    origen_datos = "Datos del proyecto"
    if archivo is not None:
        try:
            nuevo = pd.read_csv(archivo)
            faltan = [c for c in COLUMNAS_CRUDAS if c not in nuevo.columns]
            if faltan:
                raise ValueError("faltan las columnas " + ", ".join(faltan))
            nuevo = preparar_datos(nuevo[COLUMNAS_CRUDAS])
            if nuevo[VARIABLES].isna().any().any():
                raise ValueError("hay días faltantes o valores vacíos")
            if len(nuevo) < LOOKBACK:
                raise ValueError(f"se necesitan al menos {LOOKBACK} días")
            datos, origen_datos = nuevo, f"Archivo cargado: {archivo.name}"
            st.success(f"Datos cargados: {len(nuevo)} días, hasta {nuevo.index[-1]:%d/%m/%Y}.")
        except Exception as err:
            st.error(f"No se pudo usar el archivo: {err}.")

    st.divider()
    st.caption(
        f"**Fuente:** COES (demanda) y Open-Meteo (clima de Lima). "
        f"**Datos:** {datos.index[0]:%d/%m/%Y} – {datos.index[-1]:%d/%m/%Y} · {len(datos):,} días.".replace(",", " ")
    )

FER = feriados_peru(datos.index.year.min(), datos.index.year.max() + 1)
NOMBRE_MODELO = f"{tipo} {enfoque.lower()}"
CLAVE_RES = f"{tipo} / {enfoque.lower()}"
MET_PRUEBA = RESULTADOS["h1" if horizonte == 1 else "h7"].loc[CLAVE_RES]

# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="encabezado">
      <h1>Pronóstico de la demanda eléctrica del SEIN</h1>
      <p>Demanda promedio diaria del Sistema Eléctrico Interconectado Nacional del Perú, en megavatios (MW),
         pronosticada con redes neuronales.</p>
      <span class="etiqueta">Modelo: {NOMBRE_MODELO}</span>
      <span class="etiqueta">Horizonte: {"1 día" if horizonte == 1 else "7 días"}</span>
      <span class="etiqueta">Ventana de entrada: {LOOKBACK} días</span>
      <span class="etiqueta">{origen_datos}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pron, tab_hist, tab_comp, tab_eval, tab_met = st.tabs(
    ["📈 Pronóstico", "🗂️ Histórico", "🏆 Comparación de modelos", "🔍 Evaluación del modelo", "📘 Metodología"]
)

# ===========================================================================
# 1. PRONÓSTICO
# ===========================================================================
with tab_pron:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fecha_corte = st.date_input(
            "Fecha de corte (último día con datos que usa el modelo)",
            value=datos.index[-1].date(),
            min_value=datos.index[LOOKBACK - 1].date(), max_value=datos.index[-1].date(),
            format="DD/MM/YYYY",
            help="Por defecto es el último día disponible: el pronóstico es para días futuros. "
                 "Si eligen una fecha pasada, la app compara el pronóstico con lo que realmente ocurrió.",
        )
    fin = datos.index.get_loc(pd.Timestamp(fecha_corte))
    fechas_pron = pd.date_range(pd.Timestamp(fecha_corte) + timedelta(days=1), periods=horizonte, freq="D")
    manana = fechas_pron[0].date()

    feriado_manana = None
    with c2:
        if enfoque == "Multivariado":
            es_feriado_real = manana in FER
            feriado_manana = st.toggle(
                f"Escenario: el {DIAS_ES[manana.weekday()]} {manana:%d/%m/%Y} es feriado",
                value=es_feriado_real,
                help="El modelo multivariado recibe si el día siguiente es feriado. Por defecto se usa el "
                     "calendario oficial; pueden cambiarlo para simular, por ejemplo, un feriado nuevo o un día no laborable.",
            )
            if feriado_manana != es_feriado_real:
                st.caption("⚠️ Escenario modificado: no coincide con el calendario oficial.")
        else:
            st.caption("El modelo univariado solo usa la historia de la demanda; no recibe el calendario.")

    with st.spinner("Calculando el pronóstico…"):
        X = ventana_entrada(datos, fin, enfoque, VARIABLES, LOOKBACK, ESCALADORES, feriado_manana)
        pron = a_megavatios(cargar_modelo(tipo, enfoque, horizonte).predict(X, verbose=0), ESCALADORES).ravel()

    reales = datos[OBJETIVO].reindex(fechas_pron)
    hay_reales = reales.notna().any()
    ultimo_real = datos[OBJETIVO].iloc[fin]

    # Error típico por día del horizonte (RMSE en prueba) para dibujar una banda de referencia
    if horizonte == 1:
        rmse_h = np.array([RESULTADOS["h1"].loc[CLAVE_RES, "RMSE"]])
    else:
        rmse_h = RESULTADOS["horizonte"].loc[CLAVE_RES].values.astype(float)

    # --- Indicadores
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Pronóstico para el {fechas_pron[0]:%d/%m/%Y}", fmt_mw(pron[0]),
              delta=f"{pron[0] - ultimo_real:+,.0f} MW vs. {pd.Timestamp(fecha_corte):%d/%m}".replace(",", " "),
              delta_color="off", delta_arrow="off")
    if horizonte == 7:
        k2.metric("Promedio de los 7 días", fmt_mw(pron.mean()))
        dmin = int(np.argmin(pron))
        k3.metric("Día de menor demanda", f"{DIAS_ES[fechas_pron[dmin].weekday()].capitalize()} {fechas_pron[dmin]:%d/%m}",
                  delta=fmt_mw(pron[dmin]), delta_color="off", delta_arrow="off")
    else:
        k2.metric(f"Demanda real del {pd.Timestamp(fecha_corte):%d/%m/%Y}", fmt_mw(ultimo_real))
        k3.metric("Tipo de día pronosticado", tipo_de_dia(manana, FER).split(" · ")[0])
    k4.metric("Error típico (prueba)", f"± {MET_PRUEBA['MAE']:,.0f} MW".replace(",", " "),
              delta=f"MAPE {MET_PRUEBA['MAPE (%)']:.2f} %", delta_color="off", delta_arrow="off",
              help="Error absoluto medio del modelo en el periodo de prueba (marzo–noviembre de 2026).")

    # --- Gráfico
    hist = datos[OBJETIVO].iloc[max(0, fin - 59): fin + 1]
    fig = go.Figure()
    if horizonte > 1:   # banda para varios días; para un solo día se usa una barra de error
        fig.add_trace(go.Scatter(x=list(fechas_pron) + list(fechas_pron[::-1]),
                                 y=list(pron + rmse_h) + list((pron - rmse_h)[::-1]),
                                 fill="toself", fillcolor="rgba(37,125,224,0.15)", line=dict(width=0),
                                 hoverinfo="skip", name="Error típico (± RMSE en prueba)"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines", name="Demanda real (histórico)",
                             line=dict(color=C_REAL, width=2),
                             hovertemplate="%{y:,.0f} MW<extra>Real</extra>"))
    fig.add_trace(go.Scatter(x=[hist.index[-1], fechas_pron[0]], y=[hist.values[-1], pron[0]], mode="lines",
                             line=dict(color=C_AZUL, width=2, dash="dot"), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=fechas_pron, y=pron, mode="lines+markers", name=f"Pronóstico · {NOMBRE_MODELO}",
                             line=dict(color=C_AZUL, width=2.5), marker=dict(size=10, line=dict(color="white", width=2)),
                             error_y=dict(type="data", array=rmse_h, color=C_AZUL, thickness=1.5, width=8)
                             if horizonte == 1 else None,
                             hovertemplate="%{y:,.0f} MW<extra>Pronóstico</extra>"))
    if hay_reales:
        fig.add_trace(go.Scatter(x=reales.index, y=reales.values, mode="markers", name="Demanda real (lo que ocurrió)",
                                 marker=dict(color=C_REAL, size=9, symbol="diamond", line=dict(color="white", width=2)),
                                 hovertemplate="%{y:,.0f} MW<extra>Real</extra>"))
    feriados_hist = [d for d in hist.index if d.date() in FER]
    if feriados_hist:
        fig.add_trace(go.Scatter(x=feriados_hist, y=hist.loc[feriados_hist].values, mode="markers", name="Feriado",
                                 marker=dict(color=C_VIOLETA, size=9, line=dict(color="white", width=2)),
                                 text=[FER.get(d.date()) for d in feriados_hist],
                                 hovertemplate="%{text}<extra>Feriado</extra>"))
    fig.add_vline(x=pd.Timestamp(fecha_corte), line=dict(color=C_GRIS, dash="dash", width=1))
    fig.update_yaxes(title="Demanda promedio (MW)", tickformat=",.0f")
    st.plotly_chart(estilo_figura(fig, 430), width="stretch")
    st.caption(("La barra" if horizonte == 1 else "La banda celeste") + " muestra el error típico del modelo en el periodo de prueba (± RMSE). "
               "No es un intervalo de confianza: indica el tamaño habitual de los errores.")

    # --- Tabla del pronóstico
    tabla = pd.DataFrame({
        "Fecha": fechas_pron.strftime("%d/%m/%Y"),
        "Día": [DIAS_ES[d.weekday()].capitalize() for d in fechas_pron],
        "Tipo de día": [tipo_de_dia(d.date(), FER) for d in fechas_pron],
        "Pronóstico (MW)": pron.round(0),
        "Rango típico (MW)": [f"{p - r:.0f} – {p + r:.0f}" for p, r in zip(pron, rmse_h)],
    })
    if hay_reales:
        tabla["Real (MW)"] = reales.values.round(0)
        tabla["Error (MW)"] = (reales.values - pron).round(0)
        tabla["Error (%)"] = (100 * (reales.values - pron) / reales.values).round(2)

    cta, ctb = st.columns([3, 1])
    with cta:
        st.markdown("##### Detalle del pronóstico")
    with ctb:
        st.download_button("⬇️ Descargar CSV", tabla.to_csv(index=False).encode("utf-8"),
                           file_name=f"pronostico_{tipo}_{enfoque.lower()}_h{horizonte}_{fecha_corte:%Y%m%d}.csv",
                           mime="text/csv", width="stretch")
    st.dataframe(tabla, hide_index=True, width="stretch",
                 column_config={"Pronóstico (MW)": st.column_config.NumberColumn(format="%.0f"),
                                "Real (MW)": st.column_config.NumberColumn(format="%.0f"),
                                "Error (MW)": st.column_config.NumberColumn(format="%+.0f"),
                                "Error (%)": st.column_config.NumberColumn(format="%+.2f %%")})
    if hay_reales:
        m = metricas(reales.dropna().values, pron[:reales.notna().sum()])
        st.info(f"La fecha de corte es pasada, así que podemos comparar: en estos {reales.notna().sum()} día(s) "
                f"el pronóstico se equivocó en promedio **{m['MAE']:,.0f} MW ({m['MAPE (%)']:.2f} %)**.".replace(",", " "))

    # --- Supuestos
    with st.expander("¿Qué información usa el modelo para este pronóstico?", expanded=False):
        inicio_ventana = datos.index[fin - LOOKBACK + 1]
        st.markdown(f"""
- **Ventana de entrada:** los {LOOKBACK} días del **{inicio_ventana:%d/%m/%Y} al {pd.Timestamp(fecha_corte):%d/%m/%Y}**.
- **Modelo univariado:** solo la demanda de esos días.
- **Modelo multivariado:** además usa la temperatura, la humedad y la radiación solar de Lima de esos mismos días,
  qué días de la ventana fueron feriados, y si el **día siguiente** a la fecha de corte es feriado o domingo.
- **No se necesita el clima futuro:** el modelo solo usa el clima de días que ya pasaron. El calendario sí se conoce
  de antemano, por eso se puede usar sin fuga de información.
- **Pronóstico a 7 días:** el modelo entrega los 7 valores de una vez (estrategia directa). Solo recibe
  explícitamente el calendario del primer día; el patrón semanal de los días siguientes lo aprende de la historia.
- Los modelos **no se vuelven a entrenar** con datos nuevos: son los que se eligieron con validación en el Notebook 2.
""")

# ===========================================================================
# 2. HISTÓRICO
# ===========================================================================
with tab_hist:
    serie = datos[OBJETIVO]
    anual = serie.groupby(serie.index.year).mean()
    h1c, h2c, h3c, h4c = st.columns(4)
    h1c.metric("Último dato", f"{serie.index[-1]:%d/%m/%Y}", delta=fmt_mw(serie.iloc[-1]), delta_color="off", delta_arrow="off")
    h2c.metric("Promedio últimos 30 días", fmt_mw(serie.iloc[-30:].mean()))
    h3c.metric("Máximo histórico", fmt_mw(serie.max()), delta=f"{serie.idxmax():%d/%m/%Y}",
               delta_color="off", delta_arrow="off")
    if len(anual) >= 2:
        ultimo_anio = serie.index[-1].year
        actual = serie[serie.index.year == ultimo_anio]
        previo = serie[(serie.index.year == ultimo_anio - 1) & (serie.index.dayofyear <= actual.index.dayofyear.max())]
        crec = 100 * (actual.mean() / previo.mean() - 1) if len(previo) else np.nan
        h4c.metric(f"Crecimiento {ultimo_anio} vs. {ultimo_anio - 1}", f"{crec:+.1f} %",
                   help="Compara el mismo periodo del año (del 1 de enero a la última fecha disponible).")

    op1, op2 = st.columns([2, 1])
    with op1:
        capas = st.pills("Mostrar", ["Media móvil 7 días", "Media móvil 30 días", "Feriados", "Partición"],
                         selection_mode="multi", default=["Media móvil 30 días", "Feriados"])
    st.markdown("##### Demanda eléctrica diaria del SEIN")
    fig = go.Figure()
    if "Partición" in capas:
        for ini, fin_p, nombre, color in [(serie.index[0], FECHA_INICIO_VAL, "Entrenamiento", "rgba(37,125,224,0.06)"),
                                          (FECHA_INICIO_VAL, FECHA_INICIO_PRUEBA, "Validación", "rgba(244,114,48,0.08)"),
                                          (FECHA_INICIO_PRUEBA, DATOS_PROYECTO.index[-1], "Prueba", "rgba(0,184,148,0.10)")]:
            fig.add_vrect(x0=ini, x1=fin_p, fillcolor=color, line_width=0, annotation_text=nombre,
                          annotation_position="top left", annotation_font_size=11, annotation_font_color="#666")
    fig.add_trace(go.Scatter(x=serie.index, y=serie.values, mode="lines", name="Demanda diaria",
                             line=dict(color=C_AZUL, width=1.2), opacity=0.75,
                             hovertemplate="%{y:,.0f} MW<extra>Diaria</extra>"))
    if "Media móvil 7 días" in capas:
        fig.add_trace(go.Scatter(x=serie.index, y=serie.rolling(7).mean(), mode="lines", name="Media móvil 7 días",
                                 line=dict(color=C_NARANJA, width=2), hovertemplate="%{y:,.0f} MW<extra>MM 7 días</extra>"))
    if "Media móvil 30 días" in capas:
        fig.add_trace(go.Scatter(x=serie.index, y=serie.rolling(30).mean(), mode="lines", name="Media móvil 30 días",
                                 line=dict(color=C_REAL, width=2.5), hovertemplate="%{y:,.0f} MW<extra>MM 30 días</extra>"))
    if "Feriados" in capas:
        fh = [d for d in serie.index if d.date() in FER]
        fig.add_trace(go.Scatter(x=fh, y=serie.loc[fh], mode="markers", name="Feriados",
                                 marker=dict(color=C_VIOLETA, size=8, line=dict(color="white", width=1.5)),
                                 text=[FER.get(d.date()) for d in fh], hovertemplate="%{text}<extra></extra>"))
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06),
                     rangeselector=dict(buttons=[dict(count=1, label="1 mes", step="month", stepmode="backward"),
                                                 dict(count=6, label="6 meses", step="month", stepmode="backward"),
                                                 dict(count=1, label="1 año", step="year", stepmode="backward"),
                                                 dict(step="all", label="Todo")],
                                        x=0, y=1.08, yanchor="bottom", bgcolor="#f6f8fb", activecolor="#cce3fd"))
    fig.update_yaxes(title="Demanda promedio (MW)", tickformat=",.0f")
    fig = estilo_figura(fig, 480)
    fig.update_xaxes(tickformat="%m/%Y")
    fig.update_layout(legend=dict(y=1.08))
    st.plotly_chart(fig, width="stretch")

    g1, g2 = st.columns(2)
    with g1:
        normales = datos[datos["es_feriado"] == 0]
        por_dia = normales[OBJETIVO].groupby(normales.index.dayofweek).mean()
        rel = 100 * por_dia / por_dia.loc[0:4].mean()
        fig = go.Figure(go.Bar(x=[d.capitalize()[:3] for d in DIAS_ES], y=rel.values,
                               marker=dict(color=[C_AZUL] * 5 + [C_NARANJA] * 2, cornerradius=4),
                               text=[f"{v:.1f} %" for v in rel.values], textposition="outside",
                               hovertemplate="%{x}: %{y:.1f} % de un día laborable<extra></extra>"))
        fig.update_yaxes(range=[85, 104], title="% día laborable")
        st.plotly_chart(estilo_figura(fig, 340, "Patrón semanal (sin feriados)"), width="stretch")
    with g2:
        relativa = 100 * serie / serie.groupby(serie.index.year).transform("mean")
        por_mes = relativa.groupby(relativa.index.month).mean()
        fig = go.Figure(go.Bar(x=[MESES_ES[m - 1] for m in por_mes.index], y=por_mes.values,
                               marker=dict(color=C_AZUL, cornerradius=4),
                               hovertemplate="%{x}: %{y:.1f} % del promedio de su año<extra></extra>"))
        fig.add_hline(y=100, line=dict(color=C_GRIS, dash="dot"))
        fig.update_yaxes(range=[94, 104.5], title="% promedio anual")
        st.plotly_chart(estilo_figura(fig, 340, "Patrón anual (sin el efecto del crecimiento)"), width="stretch")

    st.markdown("##### Clima de Lima y demanda")
    var_clima = st.segmented_control(
        "Variable de clima", ["temp_lima_c", "humedad_lima_pct", "radiacion_solar_mj"], default="temp_lima_c",
        required=True, format_func={"temp_lima_c": "Temperatura (°C)", "humedad_lima_pct": "Humedad (%)",
                                     "radiacion_solar_mj": "Radiación solar (MJ/m²)"}.get)
    etiquetas_clima = {"temp_lima_c": "Temperatura (°C)", "humedad_lima_pct": "Humedad (%)",
                       "radiacion_solar_mj": "Radiación (MJ/m²)"}
    cc1, cc2 = st.columns([1.6, 1])
    with cc1:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.55, 0.45],
                            subplot_titles=["Demanda (media móvil 7 días)", f"{etiquetas_clima[var_clima]} (media móvil 7 días)"])
        fig.add_trace(go.Scatter(x=serie.index, y=serie.rolling(7).mean(), name="Demanda (media 7 días)",
                                 line=dict(color=C_AZUL, width=2), hovertemplate="%{y:,.0f} MW<extra></extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=datos.index, y=datos[var_clima].rolling(7).mean(),
                                 name=f"{etiquetas_clima[var_clima]} (media 7 días)", line=dict(color=C_NARANJA, width=2),
                                 hovertemplate="%{y:.1f}<extra></extra>"), 2, 1)
        fig.update_yaxes(title_text="MW", tickformat=",.0f", row=1, col=1)
        fig.update_yaxes(title_text=etiquetas_clima[var_clima], row=2, col=1)
        fig = estilo_figura(fig, 440)
        fig.update_layout(showlegend=False, margin=dict(t=40))
        fig.update_annotations(font_size=13, x=0, xanchor="left")
        st.plotly_chart(fig, width="stretch")
    with cc2:
        lab = datos[(datos.index.dayofweek < 5) & (datos["es_feriado"] == 0)]
        fig = go.Figure()
        anios = sorted(lab.index.year.unique())
        escala = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
        for i, a in enumerate(anios):
            sub = lab[lab.index.year == a]
            fig.add_trace(go.Scatter(x=sub[var_clima], y=sub[OBJETIVO], mode="markers", name=str(a),
                                     marker=dict(size=7, color=escala[min(i, len(escala) - 1)] if len(anios) <= 5
                                                 else C_AZUL, line=dict(color="white", width=0.5)),
                                     hovertemplate=f"{a}<br>%{{x:.1f}} · %{{y:,.0f}} MW<extra></extra>"))
        fig.update_xaxes(title=etiquetas_clima[var_clima])
        fig.update_yaxes(title="Demanda (MW)", tickformat=",.0f")
        fig = estilo_figura(fig, 440, "Días laborables, por año")
        fig.update_layout(hovermode="closest", legend=dict(orientation="h", y=-0.22, x=0, xanchor="left", yanchor="top"))
        st.plotly_chart(fig, width="stretch")
    corr = datos[var_clima].shift(1).corr(serie / serie.rolling(365, center=True, min_periods=180).mean())
    st.caption(f"Correlación entre {etiquetas_clima[var_clima].lower()} del día anterior y la demanda sin tendencia "
               f"de largo plazo: **{corr:.2f}**. Cada año la nube de puntos está más arriba por el crecimiento de la demanda.")

    with st.expander("Ver la tabla de datos"):
        st.dataframe(datos.reset_index(), hide_index=True, width="stretch", height=320,
                     column_config={"fecha": st.column_config.DateColumn("Fecha", format="DD/MM/YYYY"),
                                    OBJETIVO: st.column_config.NumberColumn("Demanda (MW)", format="%.1f")})
        st.download_button("⬇️ Descargar datos", datos.to_csv().encode("utf-8"), "sein_datos.csv", "text/csv")

# ===========================================================================
# 3. COMPARACIÓN DE MODELOS
# ===========================================================================
with tab_comp:
    st.markdown(f"Resultados de los **8 modelos y las 2 referencias** en el periodo de prueba "
                f"(**{FECHA_INICIO_PRUEBA:%d/%m/%Y} – {DATOS_PROYECTO.index[-1]:%d/%m/%Y}**), "
                f"para el horizonte de **{'1 día' if horizonte == 1 else '7 días'}**. "
                "Cambien el horizonte en la barra lateral.")
    tabla_m = RESULTADOS["h1" if horizonte == 1 else "h7"].copy()
    tabla_m = tabla_m.sort_values("RMSE")
    elegido_h = CONFIG["modelo_elegido_h1" if horizonte == 1 else "modelo_elegido_h7"]
    mejor_ref = tabla_m[tabla_m.index.str.contains("referencia")]["RMSE"].min()

    m1, m2, m3 = st.columns(3)
    m1.metric("Modelo elegido con validación", elegido_h.replace(" / ", " "))
    m2.metric("Su RMSE en prueba", fmt_mw(tabla_m.loc[elegido_h, "RMSE"]),
              delta=f"{100 * (tabla_m.loc[elegido_h, 'RMSE'] / mejor_ref - 1):+.0f} % vs. mejor referencia",
              delta_color="inverse")
    m3.metric("Mejor RMSE en prueba", tabla_m.index[0].replace(" / ", " "), delta=fmt_mw(tabla_m["RMSE"].iloc[0]),
              delta_color="off", delta_arrow="off", help="La elección se hace con validación, no con prueba, para no sobreajustar a la prueba.")

    colores = [C_GRIS if "referencia" in n else (C_NARANJA if "multi" in n else C_AZUL) for n in tabla_m.index]
    fig = go.Figure(go.Bar(
        y=[n.replace(" (referencia)", " · ref.") for n in tabla_m.index], x=tabla_m["RMSE"], orientation="h",
        marker=dict(color=colores, cornerradius=4, line=dict(color=[C_REAL if n == elegido_h else "rgba(0,0,0,0)"
                                                                    for n in tabla_m.index], width=2)),
        text=[f"{v:,.0f}".replace(",", " ") for v in tabla_m["RMSE"]], textposition="outside",
        hovertemplate="%{y}: RMSE %{x:,.0f} MW<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="RMSE en prueba (MW) · menor es mejor")
    fig = estilo_figura(fig, 430, "RMSE por modelo")
    fig.update_layout(hovermode="closest", showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("🟦 Univariado · 🟧 Multivariado · ⬜ Referencias simples · el borde oscuro marca el modelo elegido con validación.")

    st.dataframe(
        tabla_m.reset_index().rename(columns={"Modelo / enfoque": "Modelo"}), hide_index=True, width="stretch",
        column_config={"MAE": st.column_config.NumberColumn("MAE (MW)", format="%.1f"),
                       "RMSE": st.column_config.NumberColumn("RMSE (MW)", format="%.1f"),
                       "MAPE (%)": st.column_config.NumberColumn(format="%.2f"),
                       "R2": st.column_config.NumberColumn("R²", format="%.3f")})

    if horizonte == 7:
        hz = RESULTADOS["horizonte"]
        fig = go.Figure()
        for nombre in hz.index:
            ref = "referencia" in nombre
            fig.add_trace(go.Scatter(
                x=list(range(1, 8)), y=hz.loc[nombre], mode="lines+markers", name=nombre.replace(" (referencia)", " · ref."),
                line=dict(color=C_GRIS if ref else (C_NARANJA if "multi" in nombre else C_AZUL),
                          width=3 if nombre == elegido_h else 1.6, dash="dot" if ref else "solid"),
                marker=dict(size=8 if nombre == elegido_h else 6),
                opacity=1 if (ref or nombre == elegido_h or nombre == CLAVE_RES) else 0.45,
                hovertemplate="Día %{x}: %{y:,.0f} MW<extra>" + nombre + "</extra>"))
        fig.update_xaxes(title="Días hacia adelante", dtick=1)
        fig.update_yaxes(title="RMSE en prueba (MW)")
        fig = estilo_figura(fig, 420, "Error según el horizonte")
        fig.update_layout(hovermode="closest", height=520,
                          legend=dict(orientation="h", x=0, xanchor="left", y=-0.22, yanchor="top", font=dict(size=12)))
        st.plotly_chart(fig, width="stretch")
        st.caption("El error crece con el horizonte. El ingenuo estacional (\"igual que la semana pasada\") se "
                   "mantiene estable, por eso desde el cuarto día es difícil de superar.")

    st.markdown("##### ¿Qué aporta cada decisión?")
    r = RESULTADOS["h1" if horizonte == 1 else "h7"]["RMSE"]
    aporte = pd.DataFrame({
        "RMSE univariado": [r[f"{t} / univariado"] for t in TIPOS],
        "RMSE multivariado": [r[f"{t} / multivariado"] for t in TIPOS],
    }, index=TIPOS)
    aporte["Mejora del multivariado (%)"] = 100 * (1 - aporte["RMSE multivariado"] / aporte["RMSE univariado"])
    a1, a2 = st.columns([1.2, 1])
    with a1:
        st.dataframe(aporte, width="stretch",
                     column_config={"RMSE univariado": st.column_config.NumberColumn(format="%.1f"),
                                    "RMSE multivariado": st.column_config.NumberColumn(format="%.1f"),
                                    "Mejora del multivariado (%)": st.column_config.NumberColumn(format="%+.1f %%")})
    with a2:
        st.markdown(f"""
<div class="caja">
<b>Variables adicionales:</b> un valor positivo indica que agregar clima y calendario redujo el error.<br><br>
<b>Redes recurrentes vs. MLP:</b> comparen cada fila con la MLP del mismo enfoque.<br><br>
<b>Selección:</b> el modelo se elige con el conjunto de <b>validación</b>; la prueba solo se usa para la evaluación final.
</div>""", unsafe_allow_html=True)

    with st.expander("Configuraciones probadas en validación (pronóstico a 1 día)"):
        val = RESULTADOS["validacion"].copy()
        st.dataframe(val, hide_index=True, width="stretch",
                     column_config={"RMSE validación": st.column_config.NumberColumn("RMSE validación (MW)", format="%.1f")})
        st.caption("Configuración A: 32 unidades, sin dropout. Configuración B: 64 unidades, dropout 0.2. "
                   "Para cada arquitectura y enfoque se eligió la de menor RMSE en validación.")

# ===========================================================================
# 4. EVALUACIÓN DEL MODELO SELECCIONADO
# ===========================================================================
with tab_eval:
    st.markdown(f"Desempeño de **{NOMBRE_MODELO}** a **{'1 día' if horizonte == 1 else '7 días'}** en el periodo de "
                f"prueba, que el modelo **nunca vio** durante el entrenamiento ni la selección.")
    with st.spinner("Evaluando el modelo en el periodo de prueba…"):
        origenes, real_m, pred_m = evaluar_en_prueba(tipo, enfoque, horizonte, DATOS_PROYECTO, CONFIG, ESCALADORES)
    dem = DATOS_PROYECTO[OBJETIVO].values
    ref_est = np.stack([dem[i - 7:i - 7 + horizonte] for i in origenes])   # ingenuo estacional
    met_m, met_ref = metricas(real_m, pred_m), metricas(real_m, ref_est)

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("MAE", fmt_mw(met_m["MAE"]), delta=f"{met_m['MAE'] - met_ref['MAE']:+,.0f} MW vs. ingenuo".replace(",", " "),
              delta_color="inverse", help="Error absoluto medio")
    e2.metric("RMSE", fmt_mw(met_m["RMSE"]), delta=f"{met_m['RMSE'] - met_ref['RMSE']:+,.0f} MW vs. ingenuo".replace(",", " "),
              delta_color="inverse", help="Raíz del error cuadrático medio; castiga más los errores grandes")
    e3.metric("MAPE", f"{met_m['MAPE (%)']:.2f} %", delta=f"{met_m['MAPE (%)'] - met_ref['MAPE (%)']:+.2f} pp vs. ingenuo",
              delta_color="inverse", help="Error porcentual medio")
    e4.metric("R²", f"{met_m['R2']:.3f}", delta=f"{met_m['R2'] - met_ref['R2']:+.3f} vs. ingenuo",
              help="Proporción de la variación de la demanda que explica el modelo (1 = perfecto)")
    st.caption("Comparación con el ingenuo estacional (\"igual que el mismo día de la semana pasada\"), la referencia más exigente.")

    paso = 1
    if horizonte == 7:
        paso = st.slider("Día del horizonte a visualizar", 1, 7, 1,
                         help="1 = pronóstico para el día siguiente a cada fecha de corte; 7 = una semana después.")
    fechas_obj = DATOS_PROYECTO.index[origenes + paso - 1]
    real_p, pred_p = real_m[:, paso - 1], pred_m[:, paso - 1]
    error_p = real_p - pred_p

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.68, 0.32])
    fig.add_trace(go.Scatter(x=fechas_obj, y=real_p, name="Real", line=dict(color=C_REAL, width=2),
                             hovertemplate="%{y:,.0f} MW<extra>Real</extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=fechas_obj, y=pred_p, name=f"Pronóstico · {NOMBRE_MODELO}",
                             line=dict(color=C_NARANJA if enfoque == "Multivariado" else C_AZUL, width=2),
                             hovertemplate="%{y:,.0f} MW<extra>Pronóstico</extra>"), 1, 1)
    fig.add_trace(go.Bar(x=fechas_obj, y=error_p, name="Error (real − pronóstico)",
                         marker=dict(color=np.where(error_p >= 0, C_AZUL, C_NARANJA)),
                         hovertemplate="%{y:+,.0f} MW<extra>Error</extra>"), 2, 1)
    fig.update_yaxes(title_text="Demanda (MW)", tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(title_text="Error (MW)", row=2, col=1)
    st.plotly_chart(estilo_figura(fig, 560, "Valores reales vs. pronosticados y error en el tiempo"), width="stretch")
    st.caption("Error positivo (azul): el modelo se quedó corto. Error negativo (naranja): pronosticó de más.")

    v1, v2 = st.columns(2)
    with v1:
        fig = go.Figure(go.Histogram(x=error_p, nbinsx=30, marker=dict(color=C_AZUL, line=dict(color="white", width=1)),
                                     hovertemplate="%{x} MW: %{y} días<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=C_REAL, dash="dot"))
        fig.update_xaxes(title="Error (MW)")
        fig.update_yaxes(title="Número de días")
        fig = estilo_figura(fig, 340, "Distribución del error")
        fig.update_layout(hovermode="closest", showlegend=False)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Sesgo promedio: **{error_p.mean():+,.0f} MW**. ".replace(",", " ") +
                   ("El modelo tiende a quedarse corto." if error_p.mean() > 0 else "El modelo tiende a pronosticar de más."))
    with v2:
        fer_p = DATOS_PROYECTO["es_feriado"].values
        idx_obj = origenes + paso - 1
        tipo_d = np.where(fer_p[idx_obj] == 1, "Feriado",
                          np.where(fer_p[idx_obj - 1] == 1, "Día después de feriado",
                                   np.where(fechas_obj.dayofweek == 6, "Domingo", "Día normal")))
        por_tipo = (pd.DataFrame({"Tipo de día": tipo_d, "Error absoluto": np.abs(error_p)})
                    .groupby("Tipo de día")["Error absoluto"].agg(["mean", "count"])
                    .reindex(["Día normal", "Domingo", "Feriado", "Día después de feriado"]).dropna())
        fig = go.Figure(go.Bar(x=[t.replace("Día después de feriado", "Día después<br>de feriado") for t in por_tipo.index],
                               y=por_tipo["mean"],
                               marker=dict(color=[C_AZUL, C_AZUL, C_VIOLETA, C_VIOLETA][:len(por_tipo)], cornerradius=4),
                               text=[f"{v:,.0f} MW<br>({int(n)} días)".replace(",", " ") for v, n in
                                     zip(por_tipo["mean"], por_tipo["count"])], textposition="outside",
                               hovertemplate="%{x}: %{y:,.0f} MW<extra></extra>"))
        fig.update_yaxes(title="Error absoluto medio (MW)", range=[0, por_tipo["mean"].max() * 1.3])
        fig = estilo_figura(fig, 340, "Error según el tipo de día")
        fig.update_layout(hovermode="closest", showlegend=False)
        st.plotly_chart(fig, width="stretch")

    st.markdown("##### Los 10 días con mayor error")
    peores = pd.DataFrame({"Fecha": fechas_obj, "Real (MW)": real_p, "Pronóstico (MW)": pred_p, "Error (MW)": error_p})
    peores = peores.reindex(peores["Error (MW)"].abs().sort_values(ascending=False).index).head(10)
    peores["Día"] = [DIAS_ES[d.weekday()].capitalize() for d in peores["Fecha"]]
    peores["Tipo de día"] = [tipo_de_dia(d.date(), FER) for d in peores["Fecha"]]
    st.dataframe(peores[["Fecha", "Día", "Tipo de día", "Real (MW)", "Pronóstico (MW)", "Error (MW)"]], hide_index=True,
                 width="stretch",
                 column_config={"Fecha": st.column_config.DateColumn(format="DD/MM/YYYY"),
                                "Real (MW)": st.column_config.NumberColumn(format="%.0f"),
                                "Pronóstico (MW)": st.column_config.NumberColumn(format="%.0f"),
                                "Error (MW)": st.column_config.NumberColumn(format="%+.0f")})

# ===========================================================================
# 5. METODOLOGÍA
# ===========================================================================
with tab_met:
    t_train = (DATOS_PROYECTO.index[0], DATOS_PROYECTO.index[N_TRAIN - 1], N_TRAIN)
    t_val = (FECHA_INICIO_VAL, DATOS_PROYECTO.index[N_VAL - 1], N_VAL - N_TRAIN)
    t_test = (FECHA_INICIO_PRUEBA, DATOS_PROYECTO.index[-1], len(DATOS_PROYECTO) - N_VAL)
    md1, md2 = st.columns(2)
    with md1:
        st.markdown(f"""
#### Problema
El **COES** programa cada día cuánta electricidad deben producir las centrales del país. Un buen pronóstico de la
demanda evita déficits de energía y el encendido innecesario de centrales más caras.

#### Datos
| Variable | Fuente |
|---|---|
| Demanda del SEIN (MW) | [COES · Portal de información](https://www.coes.org.pe/Portal/portalinformacion/demanda) |
| Temperatura, humedad y radiación de Lima | [Open-Meteo · Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (reanálisis) |
| Feriados nacionales | Calendario oficial del Perú (librería `holidays`) |

Serie diaria del **{DATOS_PROYECTO.index[0]:%d/%m/%Y} al {DATOS_PROYECTO.index[-1]:%d/%m/%Y}** ({len(DATOS_PROYECTO)} días, sin faltantes).

#### Partición cronológica (70 / 15 / 15)
| Conjunto | Periodo | Días |
|---|---|---|
| Entrenamiento | {t_train[0]:%d/%m/%Y} – {t_train[1]:%d/%m/%Y} | {t_train[2]} |
| Validación | {t_val[0]:%d/%m/%Y} – {t_val[1]:%d/%m/%Y} | {t_val[2]} |
| Prueba | {t_test[0]:%d/%m/%Y} – {t_test[1]:%d/%m/%Y} | {t_test[2]} |

El escalamiento (`MinMaxScaler`) se ajustó **solo con entrenamiento**, y cada ventana se asigna según su fecha objetivo,
para evitar fuga de información.
""")
    with md2:
        st.markdown(f"""
#### Entradas del modelo
- **Ventana:** {LOOKBACK} días anteriores (dos semanas completas).
- **Univariado:** demanda.
- **Multivariado (7 variables):** demanda, temperatura, humedad y radiación; feriados de la ventana;
  y si el día a pronosticar es feriado o domingo.

#### Modelos y entrenamiento
| | Configuración A | Configuración B |
|---|---|---|
| Unidades | 32 | 64 |
| Dropout | 0.0 | 0.2 |
| Optimizador | Adam (0.001) | Adam (0.001) |
| Lote / épocas máx. | 32 / 150 | 32 / 150 |
| Early stopping | paciencia 15 | paciencia 15 |

Arquitecturas: **MLP, RNN, LSTM y GRU**, en los dos enfoques. Para 7 días se usa la **estrategia directa**
(7 salidas). Referencias: **persistencia** e **ingenuo estacional**.

#### Métricas
**MAE** (error medio en MW), **RMSE** (castiga más los errores grandes), **MAPE** (error en %) y **R²**.
""")
    st.markdown("""
#### Limitaciones
- Los feriados se tratan todos por igual: el modelo no distingue un feriado fuerte (Navidad) de uno que casi no afecta la demanda.
- La demanda crece cada año; en los días con valores más altos que los vistos en entrenamiento, los modelos tienden a quedarse cortos.
- El clima corresponde solo a Lima (datos de reanálisis), aunque el SEIN abarca todo el país.
- La banda de "error típico" se basa en el error de prueba; no es un intervalo de confianza.
""")
    st.caption("Proyecto Final · Ciencia de Datos I · Código y datos en el repositorio del grupo.")
