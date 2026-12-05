"""Núcleo de NLP del asistente (Avance 2 reutilizado).

Contiene: preprocesamiento (tokenización, normalización, stopwords, stemming),
corrección ortográfica, clasificador de intenciones (TF-IDF + SVM calibrado),
extracción de categoría y base de conocimiento derivada del CSV de ventas.
"""
import difflib
import json
import os
import re
import unicodedata

import joblib

BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_DATOS = os.path.join(BASE, "data", "intenciones.json")
RUTA_MODELO = os.path.join(BASE, "models", "intent_model.joblib")
RUTA_KB = os.path.join(BASE, "data", "kb.json")

UMBRAL_TEXTO = 0.60

# stemming
try:
    from nltk.stem import SnowballStemmer
    _stemmer = SnowballStemmer("spanish")

    def stem(w):
        return _stemmer.stem(w)
    STEMMER_INFO = "NLTK SnowballStemmer(spanish)"
except Exception:  
    def stem(w):
        for suf in ("aciones", "acion", "amos", "ando", "mente", "ores", "ones", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                return w[: -len(suf)]
        return w
    STEMMER_INFO = "stemmer de respaldo (instala nltk para el oficial)"

# preprocesamiento
STOPWORDS_ES = set("""
a al ante con contra de del desde el la las los lo en entre es esta este esto estos estas ese esa eso
para por segun sin sobre tras un una unos unas y o u e ni que se su sus mi mis tu tus me te le les
nos yo usted ustedes ellos ellas muy mas tambien pero porque ya fue son ser soy eres era he ha han
quisiera quiero necesito puedo podria favor""".split())
STOPWORDS_ES -= {"no", "nunca", "jamas", "tampoco", "sin"}  # se conservan negaciones
# "hay" se conserva (a diferencia del Avance 2): distingue "hay ropa?" (disponibilidad) de otras consultas.


def normalizar(texto):
    t = unicodedata.normalize("NFD", str(texto).lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenizar(texto):
    return re.findall(r"[a-z0-9]+", texto)


def quitar_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS_ES]


def _cargar_datos():
    with open(RUTA_DATOS, encoding="utf-8") as f:
        return json.load(f)


_DATOS = _cargar_datos()
VOCABULARIO = sorted({t for lst in _DATOS["intenciones"].values() for x in lst
                      for t in tokenizar(normalizar(x))})
_VOC_SET = set(VOCABULARIO)


def corregir_ortografia(tokens, corte=0.8):
    salida = []
    for t in tokens:
        if t in _VOC_SET or len(t) < 4 or t.isdigit():
            salida.append(t)
            continue
        cerca = difflib.get_close_matches(t, VOCABULARIO, n=1, cutoff=corte)
        salida.append(cerca[0] if cerca else t)
    return salida


def preprocesar(texto):
    toks = corregir_ortografia(tokenizar(normalizar(texto)))
    filtrados = quitar_stopwords(toks)
    toks = filtrados if filtrados else toks
    return " ".join(stem(t) for t in toks)


# modelo
def cargar_modelo():
    return joblib.load(RUTA_MODELO)


class ClasificadorIntenciones:
    def __init__(self, pipeline=None):
        self.pipeline = pipeline or cargar_modelo()

    def predecir(self, mensaje):
        p = self.pipeline.predict_proba([preprocesar(mensaje)])[0]
        i = int(p.argmax())
        return str(self.pipeline.classes_[i]), float(p[i])


# base de conocimiento
def construir_kb(ruta_csv, destino=RUTA_KB):
    """Resume el CSV de ventas (99,457 registros) en un JSON ligero para el despliegue."""
    import pandas as pd
    df = pd.read_csv(ruta_csv)
    cats = {}
    for c, g in df.groupby(df["Categoria"].astype(str).str.strip()):
        s = g["PrecioVenta"]
        cats[c] = {"n": int(s.size), "promedio": float(s.mean()), "mediana": float(s.median()),
                   "min": float(s.min()), "max": float(s.max())}
    kb = {"categorias": cats,
          "sucursales": sorted(df["Sucursal"].astype(str).unique()),
          "metodos_pago": sorted(df["MetodoPago"].astype(str).unique()),
          "registros": int(len(df))}
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(kb, f, ensure_ascii=False, indent=1)
    return kb


class BaseConocimiento:
    SINONIMOS = {
        "ropa": ["ropa", "camisa", "pantalon", "vestido", "falda", "blusa", "short", "playera", "chamarra", "sudadera", "abrigo"],
        "zapatos": ["zapato", "zapatos", "tenis", "bota", "botas", "sandalia", "sandalias", "calzado", "tacones"],
        "tecnologia": ["tecnologia", "celular", "laptop", "computadora", "tablet", "televisor", "audifonos", "smartphone", "telefono"],
        "cosmeticos": ["cosmetico", "cosmeticos", "maquillaje", "perfume", "labial", "crema", "shampoo"],
        "libros": ["libro", "libros", "novela", "revista"],
        "juguetes": ["juguete", "juguetes", "muneca", "peluche", "lego", "videojuego"],
        "comida": ["comida", "alimento", "alimentos", "bebida", "snack"],
        "souvenir": ["souvenir", "souvenirs", "recuerdo", "recuerdos", "regalo"],
    }

    def __init__(self, ruta=RUTA_KB):
        with open(ruta, encoding="utf-8") as f:
            self.kb = json.load(f)
        self.categorias = sorted(self.kb["categorias"])
        self.sucursales = self.kb["sucursales"]
        self.metodos_pago = self.kb["metodos_pago"]
        self._cats_norm = {normalizar(c): c for c in self.categorias}
        self._idx_sin = {stem(normalizar(s)): k for k, lst in self.SINONIMOS.items() for s in lst}

    def concepto_a_categoria(self, concepto):
       
        m = difflib.get_close_matches(normalizar(concepto), list(self._cats_norm), n=1, cutoff=0.6)
        return self._cats_norm[m[0]] if m else None

    def detectar_categoria(self, mensaje):
        for tk in tokenizar(normalizar(mensaje)):
            s = stem(tk)
            concepto = self._idx_sin.get(s)
            if concepto is None:
                cerca = difflib.get_close_matches(s, list(self._idx_sin), n=1, cutoff=0.85)
                concepto = self._idx_sin[cerca[0]] if cerca else None
            if concepto:
                return self.concepto_a_categoria(concepto)
        return None

    def stats(self, categoria):
        return self.kb["categorias"].get(categoria)
