"""Interfaz web (Streamlit) del asistente multimodal. Consume la API REST de Flask.

Diseñada con los principios de interfaces de IA : claridad, retroalimentación, transparencia,
control del usuario, prevención de errores, explicabilidad, privacidad, accesibilidad y responsabilidad.

URL de la API: secrets["API_URL"], variable de entorno API_URL, http://localhost:5000.
Clave : ["API_KEY"] 
"""
import os
import uuid

import requests
import streamlit as st

st.set_page_config(page_title="Asistente de tiendas", page_icon="🛍️", layout="centered")

MAX_IMG_MB = 5
MAX_CHARS = 500


def _cfg(nombre, defecto=""):
    try:
        if nombre in st.secrets:
            return st.secrets[nombre]
    except Exception:
        pass
    return os.environ.get(nombre, defecto)


API_URL = str(_cfg("API_URL", "http://localhost:5000")).rstrip("/")
HEADERS = {"X-API-Key": str(_cfg("API_KEY"))} if _cfg("API_KEY") else {}
TIMEOUT = 60
FUENTES = {"texto": "tu mensaje", "imagen": "la foto que enviaste", "memoria": "tu consulta anterior"}

ss = st.session_state
ss.setdefault("sid", str(uuid.uuid4()))
ss.setdefault("mensajes", [{"rol": "assistant", "texto": "¡Hola! Soy un asistente automático de tiendas. "
                            "Pregúntame por precios por categoría, métodos de pago, sucursales o categorías disponibles, "
                            "o adjunta una foto de un producto para identificar su categoría."}])
ss.setdefault("uploader_n", 0)
ss.setdefault("pendiente", None)
ss.setdefault("solo_foto", False)


def api(metodo, ruta, **kw):
    """Llama a la API y traduce cualquier fallo a un mensaje entendible."""
    try:
        r = requests.request(metodo, f"{API_URL}{ruta}", headers=HEADERS, timeout=TIMEOUT, **kw)
    except requests.exceptions.ConnectionError:
        return None, "No se pudo conectar con el servicio. Es posible que el servidor esté apagado; intenta en unos minutos."
    except requests.exceptions.Timeout:
        return None, "El servicio se tardo demasiado en responder. Favor intenta de nuevo."
    except requests.exceptions.RequestException:
        return None, "La red tuvo un problema al contactar el servicio."
    try:
        datos = r.json()
    except ValueError:
        return None, f"El servicio respondió algo inesperado (código {r.status_code})."
    if r.status_code >= 400:
        return None, datos.get("error", f"Error {r.status_code}")
    return datos, None


# barra lateral
with st.sidebar:
    st.header("📷 Foto del producto")
    salud0, _ = api("GET", "/health")
    clases = ", ".join((salud0 or {}).get("clases_visuales") or []) or "las categorías del catálogo"
    st.caption(f"Opcional. Reconozco: {clases}. Formatos JPG, PNG , máximo "
               f"{MAX_IMG_MB} MB. Se enviará junto con tu próximo mensaje, o pulsa «Enviar solo la foto».")
    foto = st.file_uploader("Adjuntar foto", type=["jpg", "jpeg", "png" ], key=f"up_{ss.uploader_n}",
                            help="Puedes quitarla con la X antes de enviar.")
    if foto and foto.size > MAX_IMG_MB * 1024 * 1024:
        st.error(f"La imagen pesa {foto.size / 1024 / 1024:.1f} MB y el máximo es {MAX_IMG_MB} MB. Elige una más ligera.")
        foto = None
    if foto:
        st.image(foto, caption="Foto lista para enviar")
        if st.button("Enviar solo la foto", help="Envía la foto sin escribir ningún mensaje."):
            ss.solo_foto = True
    st.divider()
    st.subheader("Ejemplos de USO")
    for ej in ["precio de ropa", "formas de pago", "sucursales", "¿qué categorías manejan?"]:
        if st.button(ej):
            ss.pendiente = ej
    mostrar = st.toggle("Razonamiento de Agente", value=False,
                        help="Muestra el flujo del agente para dar respuesta.")
    st.divider()
    salud = salud0
    if salud:
        m = salud["modulos"]
        st.caption(f"🟢 Servicio activo · Texto: {'disponible' if m['nlp'] else 'no disponible'} · "
                   f"Imágenes: {'disponible' if m['vision'] else 'no disponible'}")
    else:
        st.caption("🔴 Servicio no disponible por ahora")
    hist, _ = api("GET", "/historial", params={"session_id": ss.sid})
    if hist and hist["turnos"]:
        import csv, io
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(hist["turnos"][0].keys()))
        w.writeheader(); w.writerows(hist["turnos"])
        st.download_button("Descargar conversación (CSV)", buf.getvalue().encode("utf-8-sig"),
                           file_name="mi_conversacion.csv", mime="text/csv")
    if st.button("Borrar conversación y memoria", help="Borra el chat, la memoria del asistente y tu historial guardado."):
        api("POST", "/reset", json={"session_id": ss.sid})
        ss.sid = str(uuid.uuid4())
        ss.mensajes = ss.mensajes[:1]
        ss.uploader_n += 1
        st.rerun()
    with st.expander("🔒 Privacidad y uso de datos"):
        st.markdown(
            "- Tus mensajes se guardan sin datos personales: correos o números largos se reemplazan antes de guardarse. "
            "Se conservan 30 días para mejorar el asistente y luego se eliminan solos.\n"
            "- Las fotos no se almacenan: se analizan en memoria y se descartan.\n"
            "- Para recordar el contexto, el asistente guarda temporalmente la última categoría de tu sesión; "
            "se borra con el botón de arriba.\n"
            "- Tus valoraciones 👍/👎 se ligan a esa respuesta no esta asociado a tu identidad para revisar qué falló.\n"
            "- Puedes descargar o borrar tu conversación cuando quieras (barra lateral).\n"
            "- No escribas datos sensibles (tarjetas, contraseñas).")
    with st.expander("⚠️ Límites de uso"):
        st.markdown(
            "- Es un asistente automático con IA: puede equivocarse.\n"
            "- Los precios son promedios de ventas históricas, no ofertas ni precios actuales.\n"
            f"- La foto se clasifica con un modelo probabilístico que solo conoce estas categorías: {clases}. "
            "Con una foto de otra cosa (una mascota, una planta) igual elegirá una de ellas, así que puede equivocarse.\n"
            "- No sirve para trámites, devoluciones, pagos ni decisiones importantes: para eso acude al personal de la tienda.")
    with st.expander("📈 Métricas del servicio"):
        met, _ = api("GET", "/metrics")
        if met:
            st.json({k: met[k] for k in ("solicitudes", "errores", "chats", "fallback_pct", "latencia_ms_p50", "latencia_ms_p95")})

# historial
st.title("🛍️ Asistente de tiendas")
st.caption("Escribe tu pregunta abajo. Si quieres identificar un producto, adjunta su foto en la barra lateral.")
for i, m in enumerate(ss.mensajes):
    with st.chat_message(m["rol"]):
        if m.get("imagen"):
            st.image(m["imagen"], width=160, caption="Foto enviada")
        st.write(m["texto"])
        meta = m.get("meta")
        if m["rol"] == "assistant" and meta:
            partes = ["🤖 Respuesta automática", f"intención detectada: {meta['intencion_efectiva']} ({meta['confianza']:.0%})"]
            if meta.get("fuente_categoria"):
                partes.append(f"categoría tomada de {FUENTES.get(meta['fuente_categoria'], meta['fuente_categoria'])}")
            st.caption(" · ".join(partes))
            if meta.get("imagen"):
                st.caption("Estimación probabilística de un modelo de IA: " +
                           " · ".join(f"{c} {p:.0%}" for c, p in meta["imagen"]["top3"]))
            if mostrar:
                with st.expander("Razonamiento del agente"):
                    st.markdown("\n".join(f"- {p}" for p in meta["plan"]))
            if not m.get("valorado"):
                c1, c2, _ = st.columns([1, 1, 3])
                for col, etiqueta, val in ((c1, "👍 Útil", "util"), (c2, "👎 No útil", "no_util")):
                    if col.button(etiqueta, key=f"{val}{i}"):
                        api("POST", "/feedback", json={"valoracion": val, "turno_id": meta.get("turno_id"), "session_id": ss.sid})
                        m["valorado"] = True
                        st.rerun()

#  entrada
texto = st.chat_input("Escribe tu mensaje…", max_chars=MAX_CHARS) or ss.pendiente
ss.pendiente = None
solo_foto, ss.solo_foto = ss.solo_foto, False        # la foto se envia al pulsar el control
if texto or (foto and solo_foto):
    bytes_foto = foto.getvalue() if foto else None
    ss.mensajes.append({"rol": "user", "texto": texto or "(solo imagen)", "imagen": bytes_foto})
    files = {"imagen": (foto.name, bytes_foto, foto.type)} if foto else None
    with st.status("Analizando tu foto y tu mensaje…" if foto else "Buscando la respuesta…") as estado:
        datos, err = api("POST", "/chat", data={"session_id": ss.sid, "mensaje": texto or ""}, files=files)
        if err:
            estado.update(label="No se pudo completar la consulta", state="error")
        else:
            estado.update(label="Listo", state="complete")
    if err:
        ss.mensajes.append({"rol": "assistant", "texto": f"⚠️ {err} Puedes intentarlo de nuevo o reformular tu mensaje."})
    else:
        ss.mensajes.append({"rol": "assistant", "texto": datos["respuesta"], "meta": datos})
    if foto:
        ss.uploader_n += 1  # limpia el cargador para no reenviar la misma foto
    st.rerun()
