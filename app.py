"""
app.py — Dashboard de Mantenimiento Predictivo + Órdenes de Trabajo con Groq
Depende únicamente de modelo_mantenimiento.pkl (no lee el CSV).
"""
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mantenimiento Predictivo", page_icon="🏭", layout="wide")

RUTA_MODELO = Path(__file__).parent / "modelo_mantenimiento.pkl"
COLUMNAS = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
NOMBRES_ESTADO = {0: "Operación Normal", 1: "Mantenimiento Preventivo", 2: "Fallo Crítico"}


# ---------- Módulo B: carga del modelo ----------
@st.cache_resource
def cargar_modelo():
    return joblib.load(RUTA_MODELO)


try:
    modelo = cargar_modelo()
except Exception as e:
    st.error(f"No se pudo cargar el modelo ({RUTA_MODELO.name}). Ejecuta primero entrenar.py.\n\n{e}")
    st.stop()

st.title("🏭 Sistema Predictivo de Mantenimiento Industrial")
st.caption("Telemetría de sensores → Clasificación con Random Forest → Orden de Trabajo con IA (Groq)")

# ---------- Controles en la barra lateral ----------
st.sidebar.header("🔧 Lecturas de sensores")
temperatura = st.sidebar.slider("Temperatura (°C)", 40.0, 110.0, 60.0, 0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", 0.0, 12.0, 1.5, 0.1)
horas = st.sidebar.number_input("Horas de operación", min_value=0, max_value=6000, value=300, step=10)
presion = st.sidebar.slider("Presión (PSI)", 70.0, 170.0, 92.0, 0.5)

# ---------- Tarjetas st.metric ----------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

# ---------- Predicción ----------
entrada = pd.DataFrame([[temperatura, vibracion, horas, presion]], columns=COLUMNAS)
estado = int(modelo.predict(entrada)[0])
probabilidades = modelo.predict_proba(entrada)[0]
prob_estado = probabilidades[list(modelo.classes_).index(estado)]

st.subheader("📈 Diagnóstico del modelo")
mensaje = f"**Estado {estado} – {NOMBRES_ESTADO[estado]}** (probabilidad: {prob_estado * 100:.1f}%)"
if estado == 0:
    st.success(f"✅ {mensaje}")
elif estado == 1:
    st.warning(f"⚠️ {mensaje}")
else:
    st.error(f"🚨 {mensaje}")

with st.expander("Ver probabilidades por estado"):
    tabla = pd.DataFrame({
        "Estado": [f"{c} – {NOMBRES_ESTADO[int(c)]}" for c in modelo.classes_],
        "Probabilidad": [f"{p * 100:.1f}%" for p in probabilidades],
    })
    st.table(tabla)

# ---------- Módulo C: Orden de Trabajo con Groq ----------
SYSTEM_PROMPT = (
    "Eres el Jefe de Mantenimiento Industrial de una planta de manufactura automatizada. "
    "Redactas en español, con lenguaje técnico, claro y directo. "
    "Nunca inventes lecturas distintas a las que se te proporcionan."
)


def construir_prompt(folio: str) -> str:
    lecturas = (
        f"- Temperatura: {temperatura} °C\n"
        f"- Vibración: {vibracion} mm/s\n"
        f"- Horas de operación: {horas} hrs\n"
        f"- Presión: {presion} PSI\n"
        f"- Clasificación del modelo ML: Estado {estado} ({NOMBRES_ESTADO[estado]}), "
        f"probabilidad {prob_estado * 100:.1f}%"
    )
    if estado == 0:
        return (
            f"Lecturas actuales del equipo:\n{lecturas}\n\n"
            "El equipo opera con normalidad. Emite un DICTAMEN BREVE (máximo 4 líneas) de "
            "monitoreo preventivo de rutina. No generes orden de trabajo."
        )
    urgencia = (
        "URGENTE: incluye un protocolo de PARO INMEDIATO y bloqueo/etiquetado (LOTO) antes de intervenir."
        if estado == 2
        else "Prioridad programada: el mantenimiento puede agendarse sin detener la línea de inmediato."
    )
    return (
        f"Lecturas actuales del equipo:\n{lecturas}\n\n"
        f"{urgencia}\n\n"
        "Genera una ORDEN DE TRABAJO en Markdown con exactamente estas secciones:\n"
        f"## Orden de Trabajo – Folio {folio}\n"
        "### Diagnóstico\n(explica qué indican las lecturas)\n"
        "### Acciones Técnicas\n(exactamente 3 acciones numeradas)\n"
        "### Equipo de Protección Personal (EPP)\n(lista de EPP requerido)"
    )


def generar_orden(folio: str) -> tuple[str, str]:
    from groq import Groq

    client = Groq(api_key=st.secrets["GROQ_API_KEY"])

    # Detección dinámica de un modelo de chat activo (evita errores 404)
    modelos_activos = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed", "orpheus"])
    ]
    modelo_groq = next((m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0])

    respuesta = client.chat.completions.create(
        model=modelo_groq,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": construir_prompt(folio)},
        ],
        temperature=0.4,
    )
    return respuesta.choices[0].message.content, modelo_groq


st.subheader("🤖 Orden de Trabajo generada con IA")
texto_boton = "Generar dictamen de monitoreo" if estado == 0 else "Generar Orden de Trabajo"
if st.button(texto_boton, type="primary"):
    folio = "OT-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    with st.spinner("Consultando al Jefe de Mantenimiento (Groq)..."):
        try:
            contenido, modelo_usado = generar_orden(folio)
            st.markdown(contenido)
            st.caption(f"Modelo de Groq utilizado: {modelo_usado}")
        except Exception as e:
            # Resiliencia de API: la app no colapsa; el diagnóstico de ML sigue visible arriba
            st.warning(
                "⚠️ No fue posible generar la orden con Groq (clave inválida, sin clave "
                "o límite de peticiones). El diagnóstico del modelo ML sigue siendo válido."
            )
            st.caption(f"Detalle técnico: {type(e).__name__}: {e}")
