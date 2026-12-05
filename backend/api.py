"""API REST (Flask) que expone los servicios de inferencia: NLP, visión y agente.

Endpoints
  GET  /health          estado del servicio y de cada módulo
  POST /predict_intent  mensaje > intención + confianza
  POST /predict_image   multipart: imagen  top 3 de categorías
  POST /chat            multipart: session_id, mensaje, imagen > respuesta del agente
  GET  /historial       session_id > turnos guardados de la sesión
  POST /reset           session_id > borra la memoria Y el historial de la sesión
  POST /feedback        valoracion, turno_id ,session_id > valoración ligada al turno
  GET  /metrics         métricas de monitoreo
"""
import os
import time
import uuid

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from flask import Flask, jsonify, request

import monitor as mon
import nlp_core as nc
from agente import Agente, ImagenInvalida, VisionNoDisponible
from historial import Historial
from vision import ClasificadorVisual

MAX_IMG_BYTES = 5 * 1024 * 1024
MAX_MSG_CHARS = 500
VERSION = "1.0.0"



def create_app(vision="auto", clasificador=None, kb=None, monitor=None, api_key=None, historial=None):
    """Fábrica de la app. Los parámetros permiten inyectar dependencias en las pruebas."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_IMG_BYTES + 100 * 1024
    clasificador = clasificador or nc.ClasificadorIntenciones()
    kb = kb or nc.BaseConocimiento()
    if vision == "auto":
        vision = ClasificadorVisual()
    monitor = monitor or mon.Monitor()
    historial = historial or Historial()
    agente = Agente(clasificador, kb, vision)
    api_key = api_key if api_key is not None else os.environ.get("API_KEY", "")
    app.extensions["agente"], app.extensions["monitor"], app.extensions["historial"] = agente, monitor, historial

    #  utilidades
    def error(status, mensaje, codigo):
        return jsonify({"error": mensaje, "codigo": codigo}), status

    @app.before_request
    def _inicio():
        request.environ["t0"] = time.perf_counter()
        if api_key and request.endpoint not in ("health",) and request.headers.get("X-API-Key") != api_key:
            return error(401, "No autorizado: falta o es incorrecta la clave de API.", "no_autorizado")

    def _log(status, **extra):
        ms = (time.perf_counter() - request.environ.get("t0", time.perf_counter())) * 1000
        monitor.registrar(endpoint=request.path, status=status, latencia_ms=round(ms, 1), **extra)

    @app.errorhandler(413)
    def _413(_):
        _log(413)
        return error(413, "La imagen supera el tamaño máximo permitido (5 MB).", "archivo_grande")

    @app.errorhandler(404)
    def _404(_):
        return error(404, "Ruta no encontrada.", "no_encontrado")

    @app.errorhandler(405)
    def _405(_):
        return error(405, "Método no permitido.", "metodo_no_permitido")

    @app.errorhandler(Exception)
    def _500(e):
        app.logger.exception("Error interno")
        _log(500, error=type(e).__name__)
        return error(500, "Ocurrió un error interno. Intenta de nuevo en un momento.", "error_interno")

    def _leer_imagen():
        f = request.files.get("imagen")
        if f is None or not f.filename:
            return None
        datos = f.read()
        if len(datos) > MAX_IMG_BYTES:
            raise ImagenInvalida("La imagen supera el tamaño máximo permitido (5 MB).")
        return datos

    # rutas
    @app.get("/health")
    def health():
        return jsonify({"estado": "ok", "version": VERSION, "stemmer": nc.STEMMER_INFO,
                        "modulos": {"nlp": True, "kb": True,
                                    "vision": bool(vision is not None and getattr(vision, "disponible", True)),
                                    "historial": historial.activo},
                        "clases_visuales": getattr(vision, "clases_disponibles", lambda: [])() if vision is not None else []})

    @app.post("/predict_intent")
    def predict_intent():
        datos = request.get_json(silent=True) or {}
        msg = str(datos.get("mensaje", "")).strip()
        if not msg:
            _log(400)
            return error(400, "El campo 'mensaje' es obligatorio.", "mensaje_vacio")
        if len(msg) > MAX_MSG_CHARS:
            _log(400)
            return error(400, f"El mensaje supera {MAX_MSG_CHARS} caracteres.", "mensaje_largo")
        intent, conf = clasificador.predecir(msg)
        _log(200, intencion=intent)
        return jsonify({"intencion": intent, "confianza": round(conf, 3),
                        "aceptada": conf >= nc.UMBRAL_TEXTO, "umbral": nc.UMBRAL_TEXTO})

    @app.post("/predict_image")
    def predict_image():
        try:
            datos = _leer_imagen()
        except ImagenInvalida as e:
            _log(413)
            return error(413, str(e), "archivo_grande")
        if datos is None:
            _log(400)
            return error(400, "Adjunta una imagen en el campo 'imagen'.", "imagen_faltante")
        if vision is None:
            _log(503)
            return error(503, "El módulo visual no está disponible.", "vision_no_disponible")
        try:
            top3 = vision.predecir(datos)
        except ImagenInvalida as e:
            _log(415)
            return error(415, str(e), "imagen_invalida")
        except VisionNoDisponible as e:
            _log(503)
            return error(503, str(e), "vision_no_disponible")
        _log(200, imagen=True)
        return jsonify({"top3": [{"clase": c, "prob": round(p, 3)} for c, p in top3]})

    @app.post("/chat")
    def chat():
        sid = (request.form.get("session_id") or request.args.get("session_id") or str(uuid.uuid4()))[:64]
        msg = (request.form.get("mensaje") or "").strip()
        if len(msg) > MAX_MSG_CHARS:
            _log(400)
            return error(400, f"El mensaje supera {MAX_MSG_CHARS} caracteres.", "mensaje_largo")
        try:
            imagen = _leer_imagen()
        except ImagenInvalida as e:
            _log(413)
            return error(413, str(e), "archivo_grande")
        if not msg and imagen is None:
            _log(400)
            return error(400, "Escribe un mensaje o adjunta una imagen.", "entrada_vacia")
        try:
            from vision import abrir_imagen
            if imagen is not None:
                abrir_imagen(imagen)  # valida antes de gastar inferencia
            out = agente.procesar(sid, msg, imagen)
        except ImagenInvalida as e:
            _log(415, mensaje=msg)
            return error(415, str(e), "imagen_invalida")
        ms = (time.perf_counter() - request.environ["t0"]) * 1000
        out["turno_id"] = historial.guardar_turno(sid, msg, out, round(ms, 1))
        _log(200, mensaje=msg, intencion=out["intencion_efectiva"], confianza=out["confianza"],
             fallback=out["fallback"], imagen=bool(imagen), degradado=out["degradado"],
             categoria=out["categoria"])
        out["session_id"] = sid
        return jsonify(out)

    @app.post("/reset")
    def reset():
        sid = str((request.get_json(silent=True) or {}).get("session_id", ""))
        agente.reiniciar(sid)
        return jsonify({"ok": True, "turnos_borrados": historial.borrar_sesion(sid)})

    @app.get("/historial")
    def ver_historial():
        sid = request.args.get("session_id", "")
        if not sid:
            _log(400)
            return error(400, "Falta session_id.", "sesion_faltante")
        return jsonify({"session_id": sid, "turnos": historial.historial(sid)})

    @app.post("/feedback")
    def feedback():
        datos = request.get_json(silent=True) or {}
        v = datos.get("valoracion")
        if v not in ("util", "no_util"):
            return error(400, "valoracion debe ser 'util' o 'no_util'.", "valoracion_invalida")
        monitor.registrar_feedback(v)
        if datos.get("turno_id") is not None:
            historial.valorar(datos.get("turno_id"), str(datos.get("session_id", "")), v)
        _log(200)
        return jsonify({"ok": True})

    @app.get("/metrics")
    def metrics():
        return jsonify({**monitor.resumen(), "historial": historial.resumen()})

    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    create_app().run(host="0.0.0.0", port=port)
