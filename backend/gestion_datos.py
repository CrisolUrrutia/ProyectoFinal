"""Gestión del dataset textual con mensajes reales o reales de compañero atraves de un formularios, historial de la app cuando se analiza el historial y se agrega.

Comandos:
  python gestion_datos.py importar respuestas.csv --fuente formulario   # limpia 
  python gestion_datos.py escenarios respuestas.csv                    # formulario con intención en el encabezado
  python gestion_datos.py historial                                     # exporta del historial lo que no se entendió
  python gestion_datos.py validar                                       # revisa data

Flujo: (1) importar/exportar -> (2) tú completas la columna intencio en data/por_etiquetar.csv
(3) python gestion_datos.py aceptar mueve lo etiquetado a data/mensajes_reales.csv (4) train_texto.py.
"""
import argparse
import csv
import os
import re
import sys

import pandas as pd

import nlp_core as nc
from historial import Historial
from monitor import anonimizar

DATA = os.path.join(nc.BASE, "data")
REALES = os.path.join(DATA, "mensajes_reales.csv")
POR_ETIQUETAR = os.path.join(DATA, "por_etiquetar.csv")
INTENCIONES = set(nc._cargar_datos()["intenciones"])
MAX_LARGO = 300


def _vistos_base():
    v = set(nc.normalizar(t) for lst in nc._cargar_datos()["intenciones"].values() for t in lst)
    return v | {nc.normalizar(t) for t, _ in nc._cargar_datos()["casos_dificiles"]}


def _limpiar(textos, vistos=None):
    vistos = _vistos_base() if vistos is None else vistos   # evita duplicados entre preguntas
    salida = []
    for t in textos:
        t = re.sub(r"\s+", " ", str(t)).strip()
        if len(t) > MAX_LARGO:
            continue          # demasiado largo  mezcla varias intenciones
        t = anonimizar(t, MAX_LARGO)
        n = nc.normalizar(t)
        if len(n) < 2 or n in vistos or "[correo]" in t or "[numero]" in t:
            continue          # vacío, duplicado del dataset sintético o con datos personales
        vistos.add(n)
        salida.append(t)
    return salida


def _guardar_por_etiquetar(filas, extra=None):
    df = pd.DataFrame(filas)
    if os.path.exists(POR_ETIQUETAR):
        df = pd.concat([pd.read_csv(POR_ETIQUETAR), df]).drop_duplicates("texto")
    df.to_csv(POR_ETIQUETAR, index=False, encoding="utf-8-sig")
    print(f"{len(df)} mensajes en {POR_ETIQUETAR}. Completa la columna 'intencion' con una de: {sorted(INTENCIONES)}")


# Preguntas numeradas de la encuesta  -> intención. en la encuesta no se mostraron las etiquetas
MAPA_ENCUESTA = {1: "consultar_precio_categoria", 2: "consultar_precio_categoria", 3: "consultar_metodos_pago",
                 4: "consultar_sucursales", 5: "consultar_categorias", 6: "identificar_producto_imagen",
                 7: "saludo", 8: "despedida", 9: "fuera_de_alcance", 10: "fuera_de_alcance"}


def _intencion_de_columna(col):
    m = re.match(r"\s*\[(\w+)\]", col)             # formato anterior "[saludo] ..."
    if m:
        return m.group(1)
    m = re.match(r"\s*P?(\d{1,2})\s*[\.\)\-:]", col)  
    return MAPA_ENCUESTA.get(int(m.group(1))) if m else None


def importar_escenarios(archivo, fuente):
    """Encuesta con una pregunta por escenario (columnas numeradas 1..10). Cada celda puede traer varios
    mensajes, uno por renglón"""
    df = pd.read_csv(archivo)
    filas, descartadas, vistos = [], 0, _vistos_base()
    for col in df.columns:
        intencion = _intencion_de_columna(col)
        if intencion is None:
            continue
        if intencion not in INTENCIONES:
            print(f"Aviso: la columna '{col[:40]}...' usa una intención desconocida: {intencion}")
            continue
        crudos = [t for celda in df[col].dropna() for t in str(celda).splitlines() if t.strip()]
        textos = _limpiar(crudos, vistos)
        descartadas += len(crudos) - len(textos)
        filas += [{"texto": t, "intencion": intencion, "fuente": fuente} for t in textos]
    _guardar_por_etiquetar(filas)
    print(f"{len(filas)} mensajes aceptados; {descartadas} descartados (duplicados o con datos personales).")


def importar(archivo, fuente, columna):
    df = pd.read_csv(archivo)
    col = columna or next((c for c in df.columns if df[c].dtype == object), None)
    textos = _limpiar(df[col].dropna())
    _guardar_por_etiquetar([{"texto": t, "intencion": "", "fuente": fuente} for t in textos])
    print(f"Leídos {len(df)}; aceptados {len(textos)} (se descartan duplicados, vacíos y los que traen datos personales).")


def historial():
    filas = Historial().para_etiquetar()
    textos = _limpiar([f["mensaje"] for f in filas])
    _guardar_por_etiquetar([{"texto": t, "intencion": "", "fuente": "historial_app"} for t in textos])


def aceptar():
    if not os.path.exists(POR_ETIQUETAR):
        sys.exit("No existe por_etiquetar.csv")
    df = pd.read_csv(POR_ETIQUETAR).fillna("")
    ok = df[df["intencion"].isin(INTENCIONES)]
    mal = df[(df["intencion"] != "") & ~df["intencion"].isin(INTENCIONES)]
    if len(mal):
        print("Etiquetas inválidas (se ignoran):", mal["intencion"].unique().tolist())
    prev = pd.read_csv(REALES) if os.path.exists(REALES) else pd.DataFrame(columns=["texto", "intencion", "fuente"])
    todo = pd.concat([prev, ok[["texto", "intencion", "fuente"]]]).drop_duplicates("texto")
    todo.to_csv(REALES, index=False, encoding="utf-8-sig")
    df[~df["texto"].isin(ok["texto"])].to_csv(POR_ETIQUETAR, index=False, encoding="utf-8-sig")
    print(f"mensajes_reales.csv: {len(todo)} mensajes.\n{todo['intencion'].value_counts().to_string()}")


def validar():
    df = pd.read_csv(REALES)
    print(len(df), "mensajes reales/semi-reales\n", df["intencion"].value_counts().to_string())
    print("Por fuente:\n", df["fuente"].value_counts().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("importar"); a.add_argument("archivo"); a.add_argument("--fuente", default="formulario"); a.add_argument("--columna")
    e = sp.add_parser("escenarios"); e.add_argument("archivo"); e.add_argument("--fuente", default="formulario_companeros")
    sp.add_parser("historial"); sp.add_parser("aceptar"); sp.add_parser("validar")
    x = p.parse_args()
    {"importar": lambda: importar(x.archivo, x.fuente, x.columna), "escenarios": lambda: importar_escenarios(x.archivo, x.fuente), "historial": historial, "aceptar": aceptar, "validar": validar}[x.cmd]()
