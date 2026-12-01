import streamlit as st
import pandas as pd
import joblib
import uuid
from datetime import datetime
from groq import Groq

# Configuración de página
st.set_page_config(
    page_title="Mantenimiento Predictivo Industrial",
    page_icon="⚙️",
    layout="wide"
)

# 1. Cargar modelo entrenado en caché (desacoplado del CSV)
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")

try:
    modelo = cargar_modelo()
except Exception as e:
    st.error(f"❌ No se pudo cargar 'modelo_mantenimiento.pkl'. Ejecuta 'entrenar.py' primero. Detalle: {e}")
    st.stop()

# 2. Controles interactivos en la barra lateral
st.sidebar.header("🎛️ Telemetría de Sensores")
st.sidebar.markdown("Ajusta las lecturas en tiempo real de la línea de producción:")

temperatura = st.sidebar.slider("Temperatura (°C)", min_value=40.0, max_value=120.0, value=60.0, step=0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", min_value=0.0, max_value=12.0, value=1.5, step=0.1)
horas = st.sidebar.slider("Horas de Operación (hrs)", min_value=0, max_value=5000, value=300, step=10)
presion = st.sidebar.slider("Presión (PSI)", min_value=70.0, max_value=170.0, value=92.0, step=0.5)

# 3. Encabezado y Tarjetas de Métricas
st.title("🏭 Sistema Predictivo de Mantenimiento Industrial")
st.markdown("Diagnóstico inteligente basado en **Machine Learning** y generación automática de **Órdenes de Trabajo** con IA.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

st.divider()

# 4. Predicción y Probabilidades
entrada = pd.DataFrame(
    [[temperatura, vibracion, horas, presion]],
    columns=["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
)

prediccion = int(modelo.predict(entrada)[0])
probabilidades = modelo.predict_proba(entrada)[0]
confianza = probabilidades[prediccion] * 100

st.subheader("📊 Diagnóstico del Modelo Predictivo")

if prediccion == 0:
    st.success(f"🟢 **ESTADO 0: OPERACIÓN NORMAL** — Confianza del modelo: **{confianza:.1f}%**")
    etiqueta_estado = "Operación Normal"
elif prediccion == 1:
    st.warning(f"🟡 **ESTADO 1: MANTENIMIENTO PREVENTIVO** — Confianza del modelo: **{confianza:.1f}%**")
    etiqueta_estado = "Mantenimiento Preventivo"
else:
    st.error(f"🔴 **ESTADO 2: FALLO CRÍTICO (PARO INMEDIATO)** — Confianza del modelo: **{confianza:.1f}%**")
    etiqueta_estado = "Fallo Crítico"

# Mostrar desglose de probabilidades
with st.expander("Ver distribución de probabilidades por clase"):
    st.write(f"- **Operación Normal (0):** {probabilidades[0]*100:.2f}%")
    st.write(f"- **Mantenimiento Preventivo (1):** {probabilidades[1]*100:.2f}%")
    st.write(f"- **Fallo Crítico (2):** {probabilidades[2]*100:.2f}%")

st.divider()

# 5. Integración con Groq API (Generación de Dictamen / Orden de Trabajo)
st.subheader("🤖 Asistente Técnico de Mantenimiento (Groq AI)")

def generar_respuesta_groq(estado_num, estado_texto, temp, vib, hrs, pres):
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        return None, "⚠️ No se encontró 'GROQ_API_KEY' en `st.secrets`. Configura tu archivo `.streamlit/secrets.toml` o los Secrets en Streamlit Cloud."

    try:
        client = Groq(api_key=api_key)

        # Detección dinámica de modelo activo
        modelos_activos = [
            m.id for m in client.models.list().data
            if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])
        ]
        if not modelos_activos:
            return None, "⚠️ No se detectaron modelos de chat disponibles en la cuenta de Groq."

        modelo_groq = next((m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0])

        system_prompt = (
            "Eres un Jefe de Mantenimiento Industrial experto en confiabilidad de maquinaria, "
            "análisis de vibraciones, termografía y seguridad industrial. Responde siempre en español, "
            "de forma técnica, directa y estructurada."
        )

        folio = f"OT-{datetime.now().strftime('%Y%m%d')}-{str(uuid.uuid4())[:6].upper()}"

        if estado_num == 0:
            user_prompt = (
                f"Lecturas actuales de la máquina:\n"
                f"- Temperatura: {temp} °C\n- Vibración: {vib} mm/s\n"
                f"- Horas de operación: {hrs} hrs\n- Presión: {pres} PSI\n"
                f"Diagnóstico ML: {estado_texto}.\n\n"
                f"Emite un dictamen breve (máximo 1 párrafo) confirmando la estabilidad operativa "
                f"y recomendando la frecuencia de monitoreo preventivo de rutina."
            )
        else:
            urgencia = "PROGRAMADA" if estado_num == 1 else "URGENTE / PARO INMEDIATO"
            user_prompt = (
                f"Lecturas actuales de la máquina:\n"
                f"- Temperatura: {temp} °C\n- Vibración: {vib} mm/s\n"
                f"- Horas de operación: {hrs} hrs\n- Presión: {pres} PSI\n"
                f"Diagnóstico ML: {estado_texto} (Prioridad: {urgencia}).\n\n"
                f"Genera una Orden de Trabajo Técnico en formato Markdown que incluya exactamente estas 4 secciones:\n"
                f"1. **Folio y Prioridad**: Usa el folio `{folio}` e indica nivel de urgencia.\n"
                f"2. **Diagnóstico Técnico**: Explica la causa probable según los valores anómalos.\n"
                f"3. **3 Acciones Técnicas**: Lista numerada con pasos concretos de intervención.\n"
                f"4. **Equipo de Protección Personal (EPP)**: Lista con el equipo de seguridad obligatorio."
            )

        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            model=modelo_groq,
            temperature=0.3,
        )

        return chat_completion.choices[0].message.content, None

    except Exception as e:
        return None, f"⚠️ Error de comunicación con la API de Groq (el diagnóstico ML sigue operando): {str(e)}"

if st.button("📄 Generar Dictamen / Orden de Trabajo", type="primary", use_container_width=True):
    with st.spinner("Consultando al Jefe de Mantenimiento IA..."):
        contenido, error = generar_respuesta_groq(
            prediccion, etiqueta_estado, temperatura, vibracion, horas, presion
        )
        if error:
            st.warning(error)
        else:
            st.markdown(contenido)