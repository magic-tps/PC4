# ============================================================
# BONUS — Dashboard interactivo con Streamlit
# Archivo: dashboard_bomba_bonus.py
# ============================================================
# Ejecutar en terminal:
# streamlit run dashboard_bomba_bonus.py
#
# Requisitos:
# pip install streamlit pandas numpy matplotlib scikit-learn
#
# Archivos esperados en la misma carpeta:
# - sensor.csv
# - resultados.pkl
# ============================================================

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


st.set_page_config(
    page_title="Dashboard Predictivo — Bomba Industrial",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Dashboard predictivo de bomba industrial")
st.caption("Modelo secuencial para detección temprana de anomalías en sensores")


@st.cache_data
def cargar_sensor_csv(path="sensor.csv"):
    if not os.path.exists(path):
        return None

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    return df


@st.cache_data
def cargar_resultados(path="resultados.pkl"):
    if not os.path.exists(path):
        return None

    with open(path, "rb") as f:
        resultados = pickle.load(f)

    return resultados


def estado_semaforo(probabilidad, umbral_alerta, umbral_critico):
    if probabilidad >= umbral_critico:
        return "🔴 CRÍTICO", "La probabilidad supera el umbral crítico. Se recomienda intervención inmediata."
    elif probabilidad >= umbral_alerta:
        return "🟡 ALERTA", "La probabilidad supera el umbral de alerta. Se recomienda inspección preventiva."
    else:
        return "🟢 NORMAL", "La probabilidad está por debajo del umbral de alerta. Operación estable."


def limpiar_array(x):
    if x is None:
        return np.array([])
    return np.array(x)


df = cargar_sensor_csv("sensor.csv.gz")
resultados = cargar_resultados("resultados.pkl")

if df is None:
    st.error("No se encontró `sensor.csv`. Coloca el archivo en la misma carpeta que este dashboard.")
    st.stop()

if resultados is None:
    st.warning(
        "No se encontró `resultados.pkl`. El dashboard mostrará solo información del dataset. "
        "Ejecuta primero la celda de exportación en el notebook para usar resultados reales del modelo."
    )


st.sidebar.header("⚙️ Controles")

umbral_alerta = st.sidebar.slider(
    "Umbral de alerta",
    min_value=0.00,
    max_value=1.00,
    value=0.50,
    step=0.01
)

umbral_critico = st.sidebar.slider(
    "Umbral crítico",
    min_value=0.00,
    max_value=1.00,
    value=0.80,
    step=0.01
)

if umbral_critico < umbral_alerta:
    st.sidebar.error("El umbral crítico debe ser mayor o igual que el umbral de alerta.")

sensores = [c for c in df.columns if c.startswith("sensor")]

sensor_seleccionado = st.sidebar.selectbox(
    "Sensor para visualizar",
    sensores,
    index=0 if sensores else None
)


# ============================================================
# 1. Resumen del dataset
# ============================================================
st.subheader("1. Resumen del dataset")

col1, col2, col3, col4 = st.columns(4)

n_filas = len(df)
n_sensores = len(sensores)
fecha_min = df["timestamp"].min() if "timestamp" in df.columns else "N/A"
fecha_max = df["timestamp"].max() if "timestamp" in df.columns else "N/A"

with col1:
    st.metric("Registros", f"{n_filas:,}")

with col2:
    st.metric("Sensores", n_sensores)

with col3:
    st.metric("Inicio", str(fecha_min)[:10])

with col4:
    st.metric("Fin", str(fecha_max)[:10])


if "machine_status" in df.columns:
    conteo_estados = df["machine_status"].value_counts()
    porcentaje_estados = (df["machine_status"].value_counts(normalize=True) * 100).round(3)

    c1, c2 = st.columns(2)

    with c1:
        st.write("**Conteo por estado operativo**")
        st.dataframe(conteo_estados.rename("conteo"))

    with c2:
        st.write("**Porcentaje por estado operativo**")
        st.dataframe(porcentaje_estados.rename("%"))


# ============================================================
# 2. Resultados reales del modelo
# ============================================================
st.subheader("2. Resultados reales del modelo")

if resultados is not None:
    mejor_modelo = resultados.get("mejor_modelo_nombre", "Modelo no especificado")
    y_test = limpiar_array(resultados.get("y_test"))
    y_pred = limpiar_array(resultados.get("y_pred_mejor"))
    y_prob = limpiar_array(resultados.get("y_prob_mejor"))
    timestamps_test = limpiar_array(resultados.get("timestamps_test"))

    if y_prob.ndim == 2 and y_prob.shape[1] >= 2:
        prob_anomalia = y_prob[:, 1]
    elif y_prob.ndim == 1:
        prob_anomalia = y_prob
    else:
        prob_anomalia = np.array([])

    if len(prob_anomalia) > 0:
        prob_actual = float(prob_anomalia[-1])
        estado, mensaje = estado_semaforo(prob_actual, umbral_alerta, umbral_critico)
    else:
        prob_actual = 0.0
        estado, mensaje = "⚪ SIN DATOS", "No hay probabilidades disponibles."

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric("Mejor modelo", mejor_modelo)

    with m2:
        st.metric("Probabilidad última muestra", f"{prob_actual:.3f}")

    with m3:
        st.metric("Umbral alerta", f"{umbral_alerta:.2f}")

    with m4:
        st.metric("Umbral crítico", f"{umbral_critico:.2f}")

    st.markdown(f"## {estado}")
    st.info(mensaje)

    tabla_metricas = resultados.get("tabla_metricas", None)
    if tabla_metricas is not None:
        st.write("**Tabla comparativa de métricas**")
        st.dataframe(tabla_metricas)

    if len(y_test) > 0 and len(y_pred) > 0:
        st.write("**Matriz de confusión del mejor modelo**")

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        cm_df = pd.DataFrame(
            cm,
            index=["Real Normal", "Real Anomalía"],
            columns=["Pred Normal", "Pred Anomalía"]
        )
        st.dataframe(cm_df)

        st.caption(
            "Si el conjunto de prueba no contiene anomalías reales, "
            "el recall/F1 de anomalía no será informativo."
        )

    if len(prob_anomalia) > 0:
        st.write("**Probabilidad de anomalía en el tiempo**")

        n_plot = min(1000, len(prob_anomalia))

        if len(timestamps_test) >= n_plot:
            x_axis = pd.to_datetime(timestamps_test[-n_plot:])
        else:
            x_axis = np.arange(n_plot)

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(x_axis, prob_anomalia[-n_plot:], label="Probabilidad de anomalía")
        ax.axhline(umbral_alerta, linestyle="--", label="Umbral alerta")
        ax.axhline(umbral_critico, linestyle=":", label="Umbral crítico")
        ax.set_title("Evolución de probabilidad de anomalía")
        ax.set_xlabel("Tiempo")
        ax.set_ylabel("Probabilidad")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend()
        st.pyplot(fig)

    if len(y_test) > 0 and len(y_pred) > 0:
        st.write("**Estado real vs predicción**")

        n_plot = min(500, len(y_test))

        if len(timestamps_test) >= n_plot:
            x_axis = pd.to_datetime(timestamps_test[:n_plot])
        else:
            x_axis = np.arange(n_plot)

        fig2, ax2 = plt.subplots(figsize=(12, 4))
        ax2.plot(x_axis, y_test[:n_plot], label="Estado real", linewidth=1.5)
        ax2.plot(x_axis, y_pred[:n_plot], label="Predicción", linestyle="--")
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(["NORMAL", "ANOMALÍA"])
        ax2.set_title("Predicción vs realidad")
        ax2.set_xlabel("Tiempo")
        ax2.set_ylabel("Estado")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        st.pyplot(fig2)

else:
    st.info(
        "Para activar esta sección, guarda `resultados.pkl` desde el notebook usando la celda de exportación."
    )


# ============================================================
# 3. Monitoreo de sensores
# ============================================================
st.subheader("3. Monitoreo de sensores")

if sensor_seleccionado:
    df_viz = df.copy()

    if "timestamp" in df_viz.columns:
        df_viz = df_viz.sort_values("timestamp")

    max_puntos = st.slider(
        "Cantidad máxima de puntos a mostrar",
        min_value=500,
        max_value=10000,
        value=3000,
        step=500
    )

    paso = max(1, len(df_viz) // max_puntos)
    df_plot = df_viz.iloc[::paso]

    fig3, ax3 = plt.subplots(figsize=(12, 4))
    ax3.plot(
        df_plot["timestamp"] if "timestamp" in df_plot.columns else np.arange(len(df_plot)),
        df_plot[sensor_seleccionado],
        linewidth=0.8
    )
    ax3.set_title(f"Serie temporal — {sensor_seleccionado}")
    ax3.set_xlabel("Tiempo")
    ax3.set_ylabel(sensor_seleccionado)
    ax3.grid(True, alpha=0.3)
    st.pyplot(fig3)


# ============================================================
# 4. Recomendacion ejecutiva
# ============================================================
st.subheader("4. Recomendación operativa")

if resultados is not None and "prob_actual" in locals():
    if prob_actual >= umbral_critico:
        st.error(
            "Recomendación: detener o inspeccionar la bomba de forma inmediata. "
            "La probabilidad de anomalía supera el umbral crítico configurado."
        )
    elif prob_actual >= umbral_alerta:
        st.warning(
            "Recomendación: programar revisión preventiva. "
            "El modelo detecta señales de posible degradación."
        )
    else:
        st.success(
            "Recomendación: continuar operación normal y mantener monitoreo. "
            "La probabilidad de anomalía está bajo control."
        )
else:
    st.info(
        "Recomendación: ejecutar primero el notebook completo para generar resultados reales del modelo."
    )
