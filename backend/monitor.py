"""Monitoreo básico  sin datos personales """
import json
import os
import re
import threading
import time
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_LOG = os.environ.get("LOG_FILE", os.path.join(BASE, "logs", "interacciones.jsonl"))
_PII = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[correo]"),
        (re.compile(r"\d[\d \-]{6,}\d"), "[numero]")]


def anonimizar(texto, maximo=200):
    t = str(texto)[:maximo]
    for rx, rep in _PII:
        t = rx.sub(rep, t)
    return t


class Monitor:
    def __init__(self, ruta=RUTA_LOG):
        self.ruta = ruta
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        self._lock = threading.Lock()
        self.inicio = time.time()
        self.eventos = []          # en memoria (últimos 5000) para /metrics
        self.feedback = Counter()

    def registrar(self, **ev):
        ev["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        if "mensaje" in ev:
            ev["mensaje"] = anonimizar(ev["mensaje"])
        with self._lock:
            self.eventos.append(ev)
            self.eventos = self.eventos[-5000:]
            try:
                with open(self.ruta, "a", encoding="utf-8") as f:
                    f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            except OSError:
                pass  # si falla no debe tumbar el servicio

    def registrar_feedback(self, valoracion):
        with self._lock:
            self.feedback[valoracion] += 1

    @staticmethod
    def _pct(vals, q):
        if not vals:
            return None
        v = sorted(vals)
        return round(v[min(len(v) - 1, int(q * len(v)))], 1)

    def resumen(self):
        with self._lock:
            ev = list(self.eventos)
            fb = dict(self.feedback)
        chats = [e for e in ev if e.get("endpoint") == "/chat"]
        lat = [e["latencia_ms"] for e in ev if "latencia_ms" in e]
        n = len(chats)
        return {
            "uptime_s": round(time.time() - self.inicio),
            "solicitudes": len(ev),
            "errores": sum(1 for e in ev if e.get("status", 200) >= 400),
            "chats": n,
            "fallback_pct": round(100 * sum(1 for e in chats if e.get("fallback")) / n, 1) if n else 0.0,
            "con_imagen": sum(1 for e in chats if e.get("imagen")),
            "latencia_ms_p50": self._pct(lat, 0.5),
            "latencia_ms_p95": self._pct(lat, 0.95),
            "intenciones": dict(Counter(e.get("intencion") for e in chats if e.get("intencion"))),
            "feedback": fb,
        }
