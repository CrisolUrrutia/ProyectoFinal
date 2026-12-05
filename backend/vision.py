"""Clasificador visual (ResNet50 + transfer learning). TensorFlow 
 la API arranque aunque el modelo no esté disponible (degradación controlada)."""
import io
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_PESOS = os.environ.get("CNN_WEIGHTS", os.path.join(BASE, "models", "resnet50_final.weights.h5"))
RUTA_CLASES = os.environ.get("CNN_CLASSES", os.path.join(BASE, "models", "clases_imagenes.json"))
RUTA_KERAS = os.environ.get("CNN_MODEL", os.path.join(BASE, "models", "resnet50_final.keras"))   # alternativa: modelo completo
IMG = 224


class VisionNoDisponible(RuntimeError):
    pass


class ImagenInvalida(ValueError):
    pass


def abrir_imagen(datos: bytes):
    """Valida y normaliza la imagen subida (formato, tamaño,  RGB)."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(datos))
        im.verify()
        im = Image.open(io.BytesIO(datos)).convert("RGB")
    except Exception as e:
        raise ImagenInvalida("El archivo no es una imagen válida (usa JPG, PNG o WEBP).") from e
    if min(im.size) < 32:
        raise ImagenInvalida("La imagen es demasiado pequeña (mínimo 32×32 píxeles).")
    return im


class ClasificadorVisual:
    def __init__(self, ruta_pesos=RUTA_PESOS, ruta_clases=RUTA_CLASES):
        self.ruta_pesos, self.ruta_clases = ruta_pesos, ruta_clases
        self.modelo = None
        self.clases = None

    @property
    def disponible(self):
        return (os.path.exists(self.ruta_pesos) or os.path.exists(RUTA_KERAS)) and os.path.exists(self.ruta_clases)

    def clases_disponibles(self):
        """Lee las clases del JSON sin necesidad de cargar TensorFlow """
        try:
            return json.load(open(self.ruta_clases, encoding="utf-8"))
        except Exception:
            return []

    def _cargar(self):
        if self.modelo is not None:
            return
        if not self.disponible:
            raise VisionNoDisponible("No se encontraron los pesos de la CNN (models/resnet50_final.weights.h5).")
        try:
            import tensorflow as tf
            from tensorflow.keras import layers
            from tensorflow.keras.applications import ResNet50
            from tensorflow.keras.applications.resnet50 import preprocess_input
        except Exception as e:
            raise VisionNoDisponible("TensorFlow no está instalado en el servidor.") from e
        self.clases = json.load(open(self.ruta_clases, encoding="utf-8"))
        # Misma arquitectura que el notebook (Avance 2, sección 6); weights=None evita descargar ImageNet.
        aug = tf.keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.08),
                                   layers.RandomZoom(0.10), layers.RandomContrast(0.10)], name="aumento_datos")
        base = ResNet50(include_top=False, weights=None, input_shape=(IMG, IMG, 3))
        inp = layers.Input((IMG, IMG, 3))
        x = aug(inp)
        x = layers.Lambda(preprocess_input, name="preprocess_resnet50")(x)
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        out = layers.Dense(len(self.clases), activation="softmax")(x)
        m = tf.keras.Model(inp, out)
        try:
            if not os.path.exists(self.ruta_pesos):
                raise FileNotFoundError(self.ruta_pesos)
            m.load_weights(self.ruta_pesos)
            self.modelo = m
        except Exception as e_pesos:
            # Respaldo: si los pesos no encajan con la arquitectura reconstruida, se usa el modelo completo exportado.
            if not os.path.exists(RUTA_KERAS):
                raise VisionNoDisponible(f"No se pudieron cargar los pesos ({type(e_pesos).__name__}: {e_pesos}) "
                                         "y no existe models/resnet50_final.keras como alternativa.") from e_pesos
            self.modelo = tf.keras.models.load_model(RUTA_KERAS, safe_mode=False, compile=False,
                                                     custom_objects={"preprocess_input": preprocess_input})

    def predecir(self, datos: bytes):
        """Devuelve top 3 ordenado de mayor a menor."""
        import numpy as np
        im = abrir_imagen(datos).resize((IMG, IMG))
        self._cargar()
        arr = np.asarray(im, dtype="float32")[None, ...]
        p = self.modelo.predict(arr, verbose=0)[0]
        orden = p.argsort()[::-1][:3]
        return [(self.clases[i], float(p[i])) for i in orden]
