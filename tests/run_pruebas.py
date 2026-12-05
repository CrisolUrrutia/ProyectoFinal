# Pruebas funcionales de la aplicación integrada (API + agente + NLP + visión).


import io
import json
import os
import statistics
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

import pandas as pd  
from PIL import Image  

import monitor as mon  
from historial import Historial  
from api import create_app  
from vision import ClasificadorVisual, ImagenInvalida, VisionNoDisponible, abrir_imagen  

OUT = os.path.join(ROOT, "docs", "resultados")
os.makedirs(OUT, exist_ok=True)


class VisionSimulada:
    """Sustituye a la CNN: la 'predicción' se fija por prueba. Valida el flujo, NO la exactitud de la CNN."""
    disponible = True

    def clases_disponibles(self):
        return ["cosmeticos", "libros", "ropa", "zapatos"]

    def __init__(self):
        self.salida = [("zapatos", 0.95), ("ropa", 0.04), ("cosmeticos", 0.01)]

    def predecir(self, datos):
        abrir_imagen(datos) 
        return self.salida


def png(color=(120, 80, 40), size=(64, 64)):
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "PNG")
    return b.getvalue()


def main():
    real = ClasificadorVisual()
    usar_real = False
    if real.disponible:
        try:
            real._cargar()
            usar_real = True
        except VisionNoDisponible:
            pass
    vis = real if usar_real else VisionSimulada()
    modo = "CNN real" if usar_real else "CNN SIMULADA (sin pesos/TensorFlow)"
    print("Modo de visión:", modo)

    log = os.path.join(tempfile.mkdtemp(), "log.jsonl")
    hist = Historial(os.path.join(tempfile.mkdtemp(), 'h.db'))
    app = create_app(vision=vis, monitor=mon.Monitor(log), historial=hist)
    c = app.test_client()
    kb = app.extensions["agente"].kb
    resultados = []

    def caso(id_, desc, fn):
        t0 = time.perf_counter()
        try:
            ok, detalle = fn()
        except Exception as e:  # una prueba fallo, no detiene la corrida
            ok, detalle = False, f"EXCEPCIÓN {type(e).__name__}: {e}"
        ms = (time.perf_counter() - t0) * 1000
        estado = "OMITIDA" if ok is None else ("PASS" if ok else "FAIL")
        resultados.append({"id": id_, "descripcion": desc, "resultado": estado,
                           "detalle": str(detalle)[:200], "ms": round(ms, 1)})
        print(f"[{estado}] {id_} {desc} :: {str(detalle)[:110]}")

    def chat(msg="", img=None, sid="t1"):
        data = {"session_id": sid, "mensaje": msg}
        if img is not None:
            data["imagen"] = (io.BytesIO(img), "foto.png")
        return c.post("/chat", data=data, content_type="multipart/form-data")

    IMG_DIR = os.environ.get("IMG_TEST_DIR", "")      #  /content/imagenes  (carpetas = clases)

    def img_real(clase):
        """Primera imagen (orden alfabético) de IMG_TEST_DIR/<clase>/ o None."""
        d = ""
        if IMG_DIR and os.path.isdir(IMG_DIR):      # las carpetas pueden llamarse Zapatos o zapatos
            d = next((os.path.join(IMG_DIR, x) for x in os.listdir(IMG_DIR) if x.lower() == clase.lower()), "")
        if d and os.path.isdir(d):
            fs = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
            if fs:
                return open(os.path.join(d, fs[0]), "rb").read()
        return None

    def fijar(top):
        if not usar_real:
            vis.salida = top

    # ---------------- funcionales
    caso("F01", "GET /health responde ok", lambda: (c.get("/health").json["estado"] == "ok", c.get("/health").json))
    caso("F02", "/predict_intent clasifica un saludo", lambda: (
        (r := c.post("/predict_intent", json={"mensaje": "hola buenos dias"}).json)["intencion"] == "saludo", r))
    caso("F03", "/chat precio de ropa coincide con el CSV", lambda: (
        (r := chat("cuanto cuesta la ropa", sid="f03").json)["categoria"] == "Ropa"
        and f"{kb.stats('Ropa')['promedio']:.2f}" in r["respuesta"], r["respuesta"]))
    caso("F04", "/chat métodos de pago desde la KB", lambda: (
        all(m in (r := chat("aceptan tarjeta de credito", sid="f04").json)["respuesta"] for m in kb.metodos_pago), r["respuesta"]))
    caso("F05", "/chat sucursales desde la KB", lambda: (
        all(m in (r := chat("cuales son las sucursales", sid="f05").json)["respuesta"] for m in kb.sucursales), r["respuesta"]))
    caso("F06", "/chat 'hay ropa?' responde disponibilidad (limitación del Avance 2)", lambda: (
        (r := chat("hay ropa", sid="f06").json)["categoria"] == "Ropa" and "manejamos" in r["respuesta"], r["respuesta"]))
    caso("F07", "mensaje ininteligible activa fallback", lambda: (
        (r := chat("xqzv wpl", sid="f07").json)["fallback"] is True, r["respuesta"]))

    def f08():
        fijar([("zapatos", 0.95), ("ropa", 0.04), ("cosmeticos", 0.01)])
        foto = img_real("zapatos") if usar_real else png()
        if foto is None:
            return None, "OMITIDA: con la CNN real define IMG_TEST_DIR (carpeta con subcarpetas por clase)"
        r = chat("te mando una foto, que categoria es", foto, "f08").json
        if usar_real:   # con la CNN real: debe reconocer la foto de zapatos (alta o media confianza)
            return (r["categoria"] == "Zapatos" and r["imagen"]["nivel_confianza"] in ("alta", "media"), r["respuesta"])
        return (r["categoria"] == "Zapatos" and r["fuente_categoria"] == "imagen"
                and r["imagen"]["nivel_confianza"] == "alta", r["respuesta"])
    caso("F08", "texto + imagen: intercambio NLP→CNN→KB (confianza alta)" + ("" if not usar_real else " [real]"), f08)

    def f09():
        if usar_real:
            return None, "OMITIDA: la confianza no se puede forzar con la CNN real (se valida con la simulada)"
        fijar([("ropa", 0.73), ("cosmeticos", 0.20), ("zapatos", 0.07)])
        r = chat("cuanto cuesta esto", png(), "f09").json
        return ("no estoy del todo seguro" in r["respuesta"] and r["imagen"]["nivel_confianza"] == "media"
               , r["respuesta"])
    def f15():
        fijar([("zapatos", 0.95), ("ropa", 0.04), ("cosmeticos", 0.01)])
        foto = img_real("zapatos") if usar_real else png()
        if foto is None:
            return None, "OMITIDA: con la CNN real define IMG_TEST_DIR"
        r = chat("que categoria es", foto, "f15").json
        return ("Solo reconozco" in r["respuesta"], r["respuesta"])
    caso("F15", "la respuesta con foto avisa qué categorías reconoce (foto ajena = posible error)", f15)
    caso("F09", "imagen con 73% de confianza: respuesta cautelosa (caso del error del Avance 2)", f09)

    def f10():
        if usar_real:
            return None, "OMITIDA: la confianza no se puede forzar con la CNN real (se valida con la simulada)"
        fijar([("ropa", 0.45), ("cosmeticos", 0.40), ("zapatos", 0.15)])
        r = chat("que categoria es esto", png(), "f10").json
        return ("otra foto" in r["respuesta"] and r["aclaracion"], r["respuesta"])
    caso("F10", "imagen con confianza baja: pide otra foto", f10)

    def f11():
        fijar([("zapatos", 0.97), ("ropa", 0.02), ("cosmeticos", 0.01)])
        foto = img_real("zapatos") if usar_real else png()
        if foto is None:
            return None, "OMITIDA: con la CNN real define IMG_TEST_DIR"
        p = chat("te mando una foto, que categoria es", foto, "f11").json
        if usar_real and p["imagen"]["nivel_confianza"] != "alta":
            return None, f"OMITIDA: la foto salió con confianza {p['imagen']['nivel_confianza']}; la memoria solo guarda confianza alta"
        r = chat("cuanto cuesta esto", None, "f11").json
        return (r["fuente_categoria"] == "memoria" and r["categoria"] == "Zapatos", r["respuesta"])
    caso("F11", "memoria: 'cuánto cuesta esto' usa la categoría de la foto anterior", f11)

    caso("F12", "precio de algo no catalogado ni en memoria → no inventa un precio", lambda: (
        (r := chat("cuanto cuesta un coche", sid="f12").json)["categoria"] is None
        and "precio promedio" not in r["respuesta"], r["respuesta"]))
    def f13():
        fijar([("cosmeticos", 0.95), ("ropa", 0.03), ("zapatos", 0.02)])
        foto = img_real("cosmeticos") if usar_real else png()
        if foto is None:
            return None, "OMITIDA: con la CNN real define IMG_TEST_DIR"
        r = chat("", foto, "f13").json
        return (r["intencion"] == "identificar_producto_imagen" and r["categoria"] == "Cosmeticos", r["respuesta"])
    caso("F13", "imagen sin texto se interpreta como identificar producto", f13)
    caso("F14", "/predict_image devuelve top-3", lambda: (
        len((r := (fijar([("zapatos", 0.9), ("ropa", 0.07), ("cosmeticos", 0.03)]),
                   c.post("/predict_image", data={"imagen": (io.BytesIO(png()), "x.png")},
                          content_type="multipart/form-data"))[1].json)["top3"]) == 3, r))

    # ---------------- errores
    caso("E01", "/chat vacío → 400 con mensaje claro", lambda: (
        (r := chat("", None, "e01")).status_code == 400 and r.json["codigo"] == "entrada_vacia", r.json))
    caso("E02", "archivo que no es imagen → 415", lambda: (
        (r := c.post("/chat", data={"mensaje": "clasifica esta imagen", "imagen": (io.BytesIO(b"no soy una imagen"), "a.png")},
                     content_type="multipart/form-data")).status_code == 415, r.json))
    caso("E03", "imagen > 5 MB → 413", lambda: (
        (r := c.post("/chat", data={"mensaje": "hola", "imagen": (io.BytesIO(b"0" * (6 * 1024 * 1024)), "g.png")},
                     content_type="multipart/form-data")).status_code == 413, r.json))
    caso("E04", "mensaje de 600 caracteres → 400", lambda: (
        (r := chat("a" * 600, None, "e04")).status_code == 400, r.json))
    caso("E05", "/predict_intent sin mensaje → 400", lambda: (
        (r := c.post("/predict_intent", json={})).status_code == 400, r.json))
    caso("E06", "ruta inexistente → 404 JSON", lambda: (
        (r := c.get("/nada")).status_code == 404 and "error" in r.json, r.json))

    def e07():
        app2 = create_app(vision=None, monitor=mon.Monitor(log + "2"), historial=Historial(log + "2.db"))
        c2 = app2.test_client()
        r = c2.post("/chat", data={"mensaje": "que categoria es", "imagen": (io.BytesIO(png()), "f.png")},
                    content_type="multipart/form-data").json
        t = c2.post("/chat", data={"mensaje": "sucursales"}, content_type="multipart/form-data").json
        return (r["degradado"] and "no puedo analizar imágenes" in r["respuesta"] and "Kanyon" in t["respuesta"], r["respuesta"])
    caso("E07", "degradación: sin módulo visual el chat de texto sigue funcionando", e07)

    def e08():
        app3 = create_app(vision=vis, monitor=mon.Monitor(log + "3"), api_key="secreto", historial=Historial(log + "3.db"))
        c3 = app3.test_client()
        a = c3.post("/predict_intent", json={"mensaje": "hola"})
        b = c3.post("/predict_intent", json={"mensaje": "hola"}, headers={"X-API-Key": "secreto"})
        return (a.status_code == 401 and b.status_code == 200, f"{a.status_code}/{b.status_code}")
    caso("E08", "clave de API: sin clave 401, con clave 200", e08)


    # ---------------- historial de conversaciones (SQLite)
    def h01():
        r = chat("cuanto cuesta la ropa", None, "h01").json
        t = c.get("/historial?session_id=h01").json["turnos"]
        return (len(t) == 1 and t[0]["intencion"] == "consultar_precio_categoria" and t[0]["id"] == r["turno_id"], t)
    caso("H01", "cada turno se guarda y /historial lo devuelve", h01)

    def h02():
        chat("mi correo es ana@mail.com y mi tarjeta 4111 1111 1111 1111", None, "h02")
        t = c.get("/historial?session_id=h02").json["turnos"][0]["mensaje"]
        return ("ana@mail.com" not in t and "4111" not in t, t)
    caso("H02", "el historial guarda el mensaje sin correos ni números (privacidad)", h02)

    def h03():
        r = chat("quiero devolver unos zapatos", None, "h03").json
        ok = c.post("/feedback", json={"valoracion": "no_util", "turno_id": r["turno_id"], "session_id": "h03"}).status_code == 200
        ajeno = c.post("/feedback", json={"valoracion": "util", "turno_id": r["turno_id"], "session_id": "otra"}).status_code == 200
        v = c.get("/historial?session_id=h03").json["turnos"][0]["valoracion"]
        return (ok and ajeno and v == "no_util", f"valoracion={v}")
    caso("H03", "la valoración se liga al turno y no se acepta de otra sesión", h03)

    def h04():
        chat("hola", None, "h04"); chat("gracias", None, "h04")
        r = c.post("/reset", json={"session_id": "h04"}).json
        return (r["turnos_borrados"] == 2 and c.get("/historial?session_id=h04").json["turnos"] == [], r)
    caso("H04", "/reset borra el historial de la sesión (derecho a borrar)", h04)

    def h05():
        chat("xqzv wpl", None, "h05")
        ids = [x["mensaje"] for x in hist.para_etiquetar()]
        return ("xqzv wpl" in ids, ids[:3])
    caso("H05", "los mensajes con fallback quedan listos para etiquetar y reentrenar", h05)

    def h06():
        import sqlite3
        chat("hola", None, "h06")
        with sqlite3.connect(hist.ruta) as cx:
            cx.execute("UPDATE turnos SET ts='2020-01-01T00:00:00' WHERE session_id='h06'")
        n = hist.purgar(30)
        return (n >= 1 and c.get("/historial?session_id=h06").json["turnos"] == [], f"purgados={n}")
    caso("H06", "los turnos con más de 30 días se eliminan (retención)", h06)

    def h07():
        d = tempfile.mkdtemp()  # una carpeta como ruta de la BD: SQLite no puede abrirla
        rota = Historial(d)
        c3 = create_app(vision=vis, monitor=mon.Monitor(log + "5"), historial=rota).test_client()
        r = c3.post("/chat", data={"mensaje": "hola"}, content_type="multipart/form-data")
        return (r.status_code == 200 and r.json["turno_id"] is None and not rota.activo, f"{r.status_code}, historial activo={rota.activo}")
    caso("H07", "si la base de datos falla, el chat sigue funcionando", h07)

    # ---------------- monitoreo
    def m01():
        mo = mon.Monitor(log + "4")
        mo.registrar(endpoint="/chat", status=200, mensaje="mi correo es ana@mail.com y mi tarjeta 4111 1111 1111 1111")
        s = open(log + "4", encoding="utf-8").read()
        return ("ana@mail.com" not in s and "4111" not in s, s.strip()[:150])
    caso("M01", "bitácora enmascara correos y números (privacidad)", m01)

    def m02():
        r = c.get("/metrics").json
        return (r["chats"] > 0 and r["errores"] > 0 and r["latencia_ms_p95"] is not None, r)
    caso("M02", "/metrics reporta chats, errores y latencia p95", m02)

    # ---------------- rendimiento (secuencial, un solo proceso)
    fijar([("zapatos", 0.95), ("ropa", 0.04), ("cosmeticos", 0.01)])
    frases = ["hola", "cuanto cuesta la ropa", "formas de pago", "sucursales", "gracias", "precio de zapatos"]
    lat_txt = []
    for i in range(300):
        t0 = time.perf_counter()
        chat(frases[i % len(frases)], None, f"b{i % 20}")
        lat_txt.append((time.perf_counter() - t0) * 1000)
    img = png()
    lat_img = []
    for i in range(30):
        t0 = time.perf_counter()
        chat("que categoria es", img, "bi")
        lat_img.append((time.perf_counter() - t0) * 1000)
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]  # noqa: E731
    rend = {"modo_vision": modo, "n_texto": len(lat_txt), "texto_ms_p50": round(q(lat_txt, .5), 1),
            "texto_ms_p95": round(q(lat_txt, .95), 1), "texto_msg_por_s": round(1000 / statistics.mean(lat_txt), 1),
            "n_imagen": len(lat_img), "imagen_ms_p50": round(q(lat_img, .5), 1), "imagen_ms_p95": round(q(lat_img, .95), 1),
            "nota": "Con CNN simulada la latencia de imagen NO incluye la inferencia de ResNet50; medirla con la CNN real."
                    if not usar_real else "Latencia medida con la CNN real."}
    json.dump(rend, open(f"{OUT}/rendimiento.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    df = pd.DataFrame(resultados)
    df.insert(0, "modo_vision", modo)
    df.to_csv(f"{OUT}/pruebas_funcionales.csv", index=False)
    print("\nRendimiento:", rend)
    omitidas = int((df.resultado == "OMITIDA").sum())
    print(f"\nRESUMEN: {(df.resultado == 'PASS').sum()}/{len(df)} pruebas PASS" + (f" ({omitidas} omitidas)" if omitidas else ""))
    return int((df.resultado == "FAIL").sum())


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
