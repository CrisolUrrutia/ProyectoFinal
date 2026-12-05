"""Entrena y evalúa el clasificador de intenciones; genera el modelo y la base de conocimiento.

Uso:  python train_texto.py [ruta/Different_stores_dataset.csv]
Salidas: models/intent_model.joblib, data/kb.json
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import nlp_core as nc

SEED = 42
OUT = os.path.join(nc.BASE, "..", "docs", "resultados")
os.makedirs(OUT, exist_ok=True)


def pipeline(vec, modelo):
    v = {"bow": CountVectorizer(ngram_range=(1, 2)),
         "tfidf": TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)}[vec]
    m = {"nb": MultinomialNB(alpha=0.5),
         "svm": CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced"), cv=3)}[modelo]
    return Pipeline([("vec", v), ("clf", m)])


EXPERIMENTOS = {"BoW + Naive Bayes": ("bow", "nb"), "TF-IDF + Naive Bayes": ("tfidf", "nb"),
                "BoW + SVM": ("bow", "svm"), "TF-IDF + SVM": ("tfidf", "svm")}


def main(ruta_csv=None):
    if ruta_csv and os.path.exists(ruta_csv):
        kb = nc.construir_kb(ruta_csv)
        print(f"KB generada desde CSV: {kb['registros']:,} registros")
    elif not os.path.exists(nc.RUTA_KB):
        sys.exit("Falta data/kb.json: pasa la ruta de Different_stores_dataset.csv")

    d = nc._cargar_datos()
    df = pd.DataFrame([(t, i) for i, lst in d["intenciones"].items() for t in lst], columns=["texto", "intencion"])
    df["proc"] = df["texto"].apply(nc.preprocesar)
    dif = pd.DataFrame(d["casos_dificiles"], columns=["texto", "intencion"])
    dif["proc"] = dif["texto"].apply(nc.preprocesar)
    print("Stemmer:", nc.STEMMER_INFO, "| mensajes:", len(df), "| casos difíciles:", len(dif))

    Xtr, Xte, ytr, yte = train_test_split(df["proc"], df["intencion"], test_size=0.20,
                                          stratify=df["intencion"], random_state=SEED)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    filas, modelos = [], {}
    for nombre, (v, m) in EXPERIMENTOS.items():
        p = pipeline(v, m)
        cvp = cross_val_predict(p, df["proc"], df["intencion"], cv=skf)
        p.fit(Xtr, ytr)
        modelos[nombre] = p
        pr = p.predict(Xte)
        P, R, F, _ = precision_recall_fscore_support(yte, pr, average="macro", zero_division=0)
        Fcv = precision_recall_fscore_support(df["intencion"], cvp, average="macro", zero_division=0)[2]
        filas.append({"modelo": nombre, "accuracy": accuracy_score(yte, pr), "precision_macro": P,
                      "recall_macro": R, "f1_macro": F, "f1_macro_CV5": Fcv,
                      "accuracy_casos_dificiles": accuracy_score(dif["intencion"], p.predict(dif["proc"]))})
    tabla = pd.DataFrame(filas).set_index("modelo").round(3)
    print(tabla)
    tabla.to_csv(f"{OUT}/comparacion_modelos_texto.csv")

    mejor_nombre = tabla["f1_macro_CV5"].idxmax()
    mejor = modelos[mejor_nombre]
    pred = mejor.predict(Xte)
    rep = classification_report(yte, pred, zero_division=0, output_dict=True)
    pd.DataFrame(rep).T.round(3).to_csv(f"{OUT}/reporte_intenciones.csv")
    print("Modelo seleccionado:", mejor_nombre)
    print(classification_report(yte, pred, zero_division=0))

    # umbral de confianza con los casos difíciles
    proba = mejor.predict_proba(dif["proc"])
    dif["predicha"] = mejor.classes_[proba.argmax(1)]
    dif["confianza"] = proba.max(1).round(2)
    dif["correcto"] = dif["predicha"] == dif["intencion"]
    dif.drop(columns="proc").to_csv(f"{OUT}/casos_dificiles.csv", index=False)
    um = []
    for th in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7]:
        m = dif["confianza"] >= th
        um.append({"umbral": th, "cobertura": round(float(m.mean()), 2),
                   "accuracy_en_aceptadas": round(float(dif.loc[m, "correcto"].mean()), 2) if m.any() else None})
    pd.DataFrame(um).to_csv(f"{OUT}/analisis_umbral.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        clases = sorted(df["intencion"].unique())
        plt.figure(figsize=(8, 6.5))
        sns.heatmap(confusion_matrix(yte, pred, labels=clases), annot=True, fmt="d", cmap="Blues",
                    xticklabels=clases, yticklabels=clases)
        plt.xlabel("Intención predicha"); plt.ylabel("Intención real")
        plt.title(f"Matriz de confusión — {mejor_nombre}")
        plt.xticks(rotation=40, ha="right"); plt.tight_layout()
        plt.savefig(f"{OUT}/matriz_confusion_intenciones.png", dpi=150); plt.close()
    except Exception as e:  # pragma: no cover
        print("No se generó la figura:", e)

    # mensajes reales / semi-reales (compañeros, formularios, historial)
    reales_info = None
    ruta_reales = os.environ.get("REALES_CSV", os.path.join(nc.BASE, "data", "mensajes_reales.csv"))
    if os.path.exists(ruta_reales):
        rr = pd.read_csv(ruta_reales).dropna(subset=["texto", "intencion"])
        rr = rr[rr["intencion"].isin(set(df["intencion"]))]
        if len(rr) >= 10:
            rr["proc"] = rr["texto"].apply(nc.preprocesar)
            rr["predicha"] = mejor.predict(rr["proc"])        # modelo entrenado SOLO con sintéticos
            rr["confianza"] = mejor.predict_proba(rr["proc"]).max(1).round(2)
            rr.drop(columns="proc").to_csv(f"{OUT}/mensajes_reales_predicciones.csv", index=False)
            P2, R2, F2, _ = precision_recall_fscore_support(rr["intencion"], rr["predicha"], average="macro", zero_division=0)
            reales_info = {"n": len(rr), "accuracy": float(accuracy_score(rr["intencion"], rr["predicha"])),
                           "precision_macro": float(P2), "recall_macro": float(R2), "f1_macro": float(F2),
                           "por_fuente": rr["fuente"].value_counts().to_dict() if "fuente" in rr else {}}
            ok6 = rr["confianza"] >= nc.UMBRAL_TEXTO
            reales_info["umbral"] = nc.UMBRAL_TEXTO
            reales_info["cobertura_umbral"] = float(ok6.mean())
            reales_info["accuracy_en_aceptadas"] = float((rr.loc[ok6, "intencion"] == rr.loc[ok6, "predicha"]).mean()) if ok6.any() else None
            pd.DataFrame(classification_report(rr["intencion"], rr["predicha"], zero_division=0, output_dict=True)).T.round(3)\
                .to_csv(f"{OUT}/reporte_mensajes_reales.csv")
            if len(rr) < 30:
                reales_info["advertencia"] = (f"Solo {len(rr)} mensajes: evaluación EXPLORATORIA (cada error mueve la "
                                              f"métrica ~{100 / len(rr):.1f} puntos). No presentarla como concluyente.")
                print("AVISO:", reales_info["advertencia"])
            print("Mensajes reales (evaluación externa):", reales_info)
        else:
            print(f"mensajes_reales.csv tiene {len(rr)} filas válidas; se necesitan >= 10 para evaluar.")
            rr = None
    else:
        rr = None

    # modelo de producción: se reentrena con todos los datos DESPUÉS de evaluar (incluye los reales)
    if rr is not None:
        df_final = pd.concat([df[["proc", "intencion"]], rr[["proc", "intencion"]]], ignore_index=True)
    else:
        df_final = df
    final = pipeline(*EXPERIMENTOS[mejor_nombre]).fit(df_final["proc"], df_final["intencion"])
    joblib.dump(final, nc.RUTA_MODELO)
    resumen = {"modelo": mejor_nombre, "stemmer": nc.STEMMER_INFO, "n_mensajes": len(df),
               "n_test": len(yte), "n_casos_dificiles": len(dif),
               "accuracy": float(accuracy_score(yte, pred)),
               "precision_macro": float(rep["macro avg"]["precision"]),
               "recall_macro": float(rep["macro avg"]["recall"]),
               "f1_macro": float(rep["macro avg"]["f1-score"]),
               "f1_macro_CV5": float(tabla.loc[mejor_nombre, "f1_macro_CV5"]),
               "accuracy_casos_dificiles": float(dif["correcto"].mean()),
               "mensajes_reales": reales_info,
               "errores_test": [{"texto": df.loc[i, "texto"], "real": r, "predicha": p}
                                for i, r, p in zip(Xte.index, yte, pred) if r != p]}
    with open(f"{OUT}/metricas_intenciones.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print("Modelo guardado en", nc.RUTA_MODELO)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
