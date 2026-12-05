"""Historial de conversaciones en SQLite

Guarda cada turno Sirve para: que el usuario consulte/descargue/borre su sesión,
etectar mensajes que el asistente no entendió y  ampliar el dataset con revisión del personal.

Privacidad: no se guardan fotos; los correos y números largos se enmascaran 
los turnos se eliminan solos tras RETENCION_DIAS  30 dias


"""
import os
import sqlite3
import time

from monitor import anonimizar

BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_DB = os.environ.get("DB_PATH", os.path.join(BASE, "data", "historial.db"))
RETENCION_DIAS = int(os.environ.get("RETENCION_DIAS", "30"))

ESQUEMA = """
CREATE TABLE IF NOT EXISTS turnos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    session_id TEXT NOT NULL,
    mensaje TEXT,
    respuesta TEXT,
    intencion TEXT,
    confianza REAL,
    fallback INTEGER DEFAULT 0,
    categoria TEXT,
    fuente_categoria TEXT,
    con_imagen INTEGER DEFAULT 0,
    img_clase TEXT,
    img_conf REAL,
    img_nivel TEXT,
    degradado INTEGER DEFAULT 0,
    latencia_ms REAL,
    valoracion TEXT,
    revisado INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_turnos_sesion ON turnos(session_id, id);
CREATE INDEX IF NOT EXISTS ix_turnos_ts ON turnos(ts);
"""


class Historial:
    def __init__(self, ruta=RUTA_DB, retencion_dias=RETENCION_DIAS):
        self.ruta = ruta
        self.retencion_dias = retencion_dias
        self.activo = False
        try:
            os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
            with self._con() as c:
                c.executescript(ESQUEMA)
            self.activo = True
            self.purgar(retencion_dias)
        except Exception:
            self.activo = False

    def _con(self):
        c = sqlite3.connect(self.ruta, timeout=5)
        c.row_factory = sqlite3.Row
        return c

    def _run(self, fn, defecto=None):
        if not self.activo:
            return defecto
        try:
            with self._con() as c:
                return fn(c)
        except Exception:
            return defecto

    # escritura
    def guardar_turno(self, session_id, mensaje, out, latencia_ms=None):
        """out es el diccionario que devuelve el agente. Regresa el id del turno (o None)."""
        img = out.get("imagen") or {}
        top = (img.get("top3") or [[None, None]])[0]

        def f(c):
            cur = c.execute(
                "INSERT INTO turnos (ts, session_id, mensaje, respuesta, intencion, confianza, fallback, categoria,"
                " fuente_categoria, con_imagen, img_clase, img_conf, img_nivel, degradado, latencia_ms)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (time.strftime("%Y-%m-%dT%H:%M:%S"), session_id, anonimizar(mensaje), anonimizar(out["respuesta"], 500),
                 out.get("intencion_efectiva"), out.get("confianza"), int(out.get("fallback", False)),
                 out.get("categoria"), out.get("fuente_categoria"), int(bool(img)), top[0], top[1],
                 img.get("nivel_confianza"), int(out.get("degradado", False)), latencia_ms))
            return cur.lastrowid
        return self._run(f)

    def valorar(self, turno_id, session_id, valoracion):
        """La valoración solo se acepta si el turno pertenece a la sesión (evita valorar turnos ajenos)."""
        def f(c):
            return c.execute("UPDATE turnos SET valoracion=? WHERE id=? AND session_id=?",
                             (valoracion, turno_id, session_id)).rowcount
        return bool(self._run(f, 0))

    def borrar_sesion(self, session_id):
        return self._run(lambda c: c.execute("DELETE FROM turnos WHERE session_id=?", (session_id,)).rowcount, 0)

    def purgar(self, dias):
        limite = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - dias * 86400))
        return self._run(lambda c: c.execute("DELETE FROM turnos WHERE ts < ?", (limite,)).rowcount, 0)

    # lectura
    def historial(self, session_id, limite=100):
        def f(c):
            filas = c.execute("SELECT id, ts, mensaje, respuesta, intencion, confianza, categoria, con_imagen, valoracion"
                              " FROM turnos WHERE session_id=? ORDER BY id LIMIT ?", (session_id, limite)).fetchall()
            return [dict(r) for r in filas]
        return self._run(f, [])

    def para_etiquetar(self, umbral=0.60, limite=500):
        """Turnos que el asistente que no entendió: fallback, confianza baja o valorados ."""
        def f(c):
            filas = c.execute(
                "SELECT id, ts, mensaje, intencion AS intencion_predicha, confianza, fallback, valoracion FROM turnos"
                " WHERE revisado=0 AND mensaje IS NOT NULL AND mensaje != '' AND"
                " (fallback=1 OR confianza < ? OR valoracion='no_util') ORDER BY id DESC LIMIT ?", (umbral, limite)).fetchall()
            return [dict(r) for r in filas]
        return self._run(f, [])

    def marcar_revisados(self, ids):
        return self._run(lambda c: c.executemany("UPDATE turnos SET revisado=1 WHERE id=?", [(i,) for i in ids]).rowcount, 0)

    def resumen(self):
        def f(c):
            r = c.execute("SELECT COUNT(*) n, COUNT(DISTINCT session_id) s, SUM(fallback) fb,"
                          " SUM(valoracion='util') u, SUM(valoracion='no_util') nu FROM turnos").fetchone()
            return {"turnos": r["n"], "sesiones": r["s"], "fallback": r["fb"] or 0,
                    "util": r["u"] or 0, "no_util": r["nu"] or 0, "retencion_dias": self.retencion_dias}
        return self._run(f, {"turnos": 0, "activo": False})
