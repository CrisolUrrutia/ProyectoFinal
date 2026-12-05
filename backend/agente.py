"""Agente inteligente HÍBRIDO que coordina el chatbot (NLP), el clasificador visual y la base de conocimiento.

  * Capa REACTIVA: reglas inmediatas sobre lo percibido (umbral de confianza del texto,
    imagen sin texto, imagen adjunta ante mensaje ambiguo, niveles de confianza visual).
  * Capa DELIBERATIVA: construye un plan de pasos para resolver de dónde sale la categoría
    texto > imagen > memoria de la conversación antes de consultar la base de conocimiento,
    y verifica que la respuesta esté fundamentada solo precio con categoría..
"""
from collections import OrderedDict

from nlp_core import UMBRAL_TEXTO, normalizar, tokenizar
from vision import ImagenInvalida, VisionNoDisponible  

UMBRAL_IMG_ALTO = 0.80   # afirma la categoría
UMBRAL_IMG_MIN = 0.60    # si esta por debajo responde indicando que no esta seguro de lo respondido
MAX_SESIONES = 500
LEXICO_PRECIO = {"cuanto", "cuesta", "cuestan", "precio", "precios", "costo", "costos", "vale", "valen", "sale", "salen"}

SUGERENCIAS = ["precio de ropa", "formas de pago", "sucursales", "¿qué categorías manejan?",
               "quiero identificar un producto con una foto"]


class Agente:
    def __init__(self, clasificador, kb, vision=None):
        self.clf, self.kb, self.vision = clasificador, kb, vision
        self.sesiones = OrderedDict()

    #  memoria
    def _sesion(self, sid):
        if sid not in self.sesiones:
            self.sesiones[sid] = {"ultima_categoria": None, "ultima_intencion": None, "turnos": 0, "historial": []}
            if len(self.sesiones) > MAX_SESIONES:
                self.sesiones.popitem(last=False)
        self.sesiones.move_to_end(sid)
        return self.sesiones[sid]

    def memoria(self, sid):
        return dict(self._sesion(sid))

    def reiniciar(self, sid):
        self.sesiones.pop(sid, None)

    # herramientas
    def _precio_txt(self, cat):
        s = self.kb.stats(cat)
        return (f"En el catálogo, '{cat}' tiene un precio promedio de {s['promedio']:.2f} "
                f"(rango {s['min']:.2f} a {s['max']:.2f}; {s['n']:,} ventas registradas).")

    def _ver_imagen(self, imagen, plan):
        """Invoca la CNB y devuelve (top3, categoria_csv, nivel, texto_imagen)."""
        top3 = self.vision.predecir(imagen) if self.vision is not None else None
        if top3 is None:
            raise VisionNoDisponible("El módulo visual no está configurado.")
        cat_img, p = top3[0]
        cat_csv = self.kb.concepto_a_categoria(cat_img)
        # La CNN no tiene clase "otro": ante una foto ajena (mascota, planta...) igual elige una de sus clases.
        conocidas = getattr(self.vision, "clases_disponibles", lambda: [])()
        aviso = (f" Solo reconozco: {', '.join(conocidas)}; si la foto es de otra cosa, puedo equivocarme." if conocidas else "")
        if p >= UMBRAL_IMG_ALTO:
            nivel = "alta"
            txt = f"Identifiqué un producto de la categoría '{cat_img}' ({p:.0%} de confianza).{aviso}"
        elif p >= UMBRAL_IMG_MIN:
            nivel = "media"
            alt = top3[1]
            txt = (f"Creo que es '{cat_img}' ({p:.0%}), pero no estoy del todo seguro; "
                   f"la segunda opción es '{alt[0]}' ({alt[1]:.0%}).{aviso}")
        else:
            nivel = "baja"
            alt = ", ".join(f"'{c}' ({q:.0%})" for c, q in top3[:2])
            txt = (f"No estoy seguro de qué producto es (mejores opciones: {alt}). "
                   "¿Puedes enviar otra foto con mejor luz o encuadre?")
        plan.append(f"visión: CNN → '{cat_img}' {p:.0%} → confianza {nivel} "
                    f"(umbrales {UMBRAL_IMG_MIN:.2f}/{UMBRAL_IMG_ALTO:.2f})")
        return top3, cat_csv, nivel, txt

    # flujo del agente
    def procesar(self, sid, mensaje, imagen=None):
        mem = self._sesion(sid)
        plan = []
        msg = (mensaje or "").strip()
        out = {"respuesta": "", "categoria": None, "fuente_categoria": None, "imagen": None,
               "fallback": False, "aclaracion": False, "degradado": False}

        # PERCEPCIÓN
        if not msg and imagen:
            intent, conf = "identificar_producto_imagen", 1.0
            plan.append("percepción: imagen sin texto → regla: se asume identificar_producto_imagen")
        else:
            intent, conf = self.clf.predecir(msg)
            plan.append(f"percepción: SVM → {intent} ({conf:.2f})")
        cat_txt = self.kb.detectar_categoria(msg) if msg else None
        if cat_txt:
            plan.append(f"percepción: entidad en texto → categoría '{cat_txt}'")
        if imagen:
            plan.append("percepción: el usuario adjuntó una imagen")

        # CAPA REACTIVA
        efectiva = intent if conf >= UMBRAL_TEXTO else "desconocida"
        if efectiva == "desconocida" and not imagen and LEXICO_PRECIO & set(tokenizar(normalizar(msg))):
            efectiva = "consultar_precio_categoria"
            plan.append("reactivo: confianza baja pero el mensaje usa léxico de precio → se trata como consulta de precio")
        elif imagen and efectiva in ("desconocida", "consultar_categorias"):
            efectiva = "identificar_producto_imagen"
            plan.append(f"reactivo: hay imagen adjunta y la intención es ambigua ({intent}) → se identifica el producto")
        elif efectiva == "desconocida":
            plan.append(f"reactivo: confianza {conf:.2f} < {UMBRAL_TEXTO:.2f} → fallback con aclaración")
        out.update(intencion=intent, intencion_efectiva=efectiva, confianza=round(conf, 2))

        # CAPA DELIBERATIVA 
        r = self._ejecutar(efectiva, msg, imagen, cat_txt, mem, plan, out)
        out["respuesta"] = r
        out["plan"] = plan

        mem["turnos"] += 1
        mem["ultima_intencion"] = efectiva
        mem["historial"] = (mem["historial"] + [{"intencion": efectiva, "categoria": out["categoria"]}])[-10:]
        return out

    def _ejecutar(self, efectiva, msg, imagen, cat_txt, mem, plan, out):
        kb = self.kb
        if efectiva == "saludo":
            return ("¡Hola! Puedo ayudarte con precios por categoría, métodos de pago, sucursales, "
                    "las categorías que manejamos o identificar un producto a partir de una foto.")
        if efectiva == "despedida":
            return "¡Gracias por escribir! Quedo a tu disposición."
        if efectiva == "fuera_de_alcance":
            return ("Eso está fuera de lo que puedo resolver por ahora. Puedo ayudarte con precios de categorías, "
                    "métodos de pago, sucursales o identificar productos por foto.")
        if efectiva == "consultar_metodos_pago":
            plan.append("acción: consultar métodos de pago en la base de conocimiento (CSV)")
            return "Métodos de pago registrados: " + ", ".join(kb.metodos_pago) + "."
        if efectiva == "consultar_sucursales":
            plan.append("acción: consultar sucursales en la base de conocimiento (CSV)")
            return "Sucursales registradas: " + ", ".join(kb.sucursales) + "."
        if efectiva == "consultar_categorias":
            plan.append("acción: consultar categorías en la base de conocimiento (CSV)")
            if cat_txt:
                out.update(categoria=cat_txt, fuente_categoria="texto")
                mem["ultima_categoria"] = cat_txt
                return f"Sí, manejamos '{cat_txt}'. " + self._precio_txt(cat_txt)
            return "Categorías que manejamos: " + ", ".join(kb.categorias) + "."
        if efectiva == "desconocida":
            out["fallback"] = out["aclaracion"] = True
            return ("No estoy seguro de haber entendido. Prueba con: " + ", ".join(f"'{s}'" for s in SUGERENCIAS) + ".")

        # intenciones donde hay una imagen
        if efectiva == "identificar_producto_imagen" and not imagen:
            out["aclaracion"] = True
            plan.append("deliberación: falta la imagen → se solicita al usuario")
            return "Con gusto. Adjunta la foto del producto con el botón de imagen y te digo su categoría."

        categoria, fuente, texto_img = cat_txt, ("texto" if cat_txt else None), ""
        if imagen and not (efectiva == "consultar_precio_categoria" and cat_txt):
            try:
                top3, cat_csv, nivel, texto_img = self._ver_imagen(imagen, plan)
            except VisionNoDisponible as e:
                out["degradado"] = True
                plan.append(f"degradación: módulo visual no disponible ({e})")
                return ("Por ahora no puedo analizar imágenes (el módulo visual no está disponible). "
                        "Si me dices la categoría por texto, por ejemplo 'precio de zapatos', te ayudo.")
            out["imagen"] = {"top3": [(c, round(p, 3)) for c, p in top3], "nivel_confianza": nivel}
            if nivel == "baja":
                out["aclaracion"] = True
                return texto_img
            if categoria is None:
                categoria, fuente = cat_csv, "imagen"
        elif imagen:
            plan.append("deliberación: la categoría ya viene en el texto → no se necesita la imagen")

        if efectiva == "identificar_producto_imagen":
            if categoria and out["imagen"]["nivel_confianza"] == "alta":
                mem["ultima_categoria"] = categoria
            out.update(categoria=categoria, fuente_categoria=fuente)
            extra = (" " + self._precio_txt(categoria)) if categoria and kb.stats(categoria) else ""
            return texto_img + extra

        # ---- consultar_precio_categoria: texto > imagen > memoria > preguntar
        if categoria is None and mem["ultima_categoria"]:
            categoria, fuente = mem["ultima_categoria"], "memoria"
            plan.append(f"deliberación: sin categoría en el mensaje → se usa la de la conversación ('{categoria}')")
        if categoria is None:
            out["aclaracion"] = True
            plan.append("deliberación: no hay categoría (texto, imagen ni memoria) → se pide aclaración; "
                        "no se responde un precio sin fundamento")
            return ("No identifiqué la categoría. Las que manejo son: " + ", ".join(kb.categorias) +
                    ". ¿Cuál te interesa? También puedes enviarme una foto del producto.")
        plan.append(f"deliberación: categoría ← {fuente} ('{categoria}')")
        plan.append("acción: consultar estadísticas de precio en la base de conocimiento (CSV)")
        out.update(categoria=categoria, fuente_categoria=fuente)
        if fuente != "memoria" and not (out["imagen"] and out["imagen"]["nivel_confianza"] != "alta"):
            mem["ultima_categoria"] = categoria
        s = kb.stats(categoria)
        base = (f"Para '{categoria}' el precio promedio registrado es {s['promedio']:.2f}; "
                f"rango {s['min']:.2f} a {s['max']:.2f}; {s['n']:,} ventas.")
        if fuente == "memoria":
            base = "Hablando de la categoría de tu consulta anterior. " + base
        return (texto_img + " " + base).strip()
