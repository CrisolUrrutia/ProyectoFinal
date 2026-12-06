ASISTENTE INTELIGENTE MULTIMODAL PARA TIENDAS (PROYECTO FINAL)
==============================================================

Aplicación web que integra un chatbot NLP (TF-IDF/BoW + SVM), un clasificador visual (ResNet50 mediante transfer learning) y un agente híbrido (reactivo + deliberativo) que coordina ambos módulos y consulta una base de conocimiento construida a partir de Different_stores_dataset.csv (99,457 registros de ventas).

ESTRUCTURA DEL PROYECTO
-----------------------
ProyectoFinal/
├── backend/      # API en Flask, agente híbrido, NLP, visión y monitoreo
├── colab/        # Entrenamiento de la CNN (Avance2_Asistente_Multimodal_FINAL) y pruebas con túnel con ejecutar_colab.ipynb
├── doc/          # Desarrollo (proyectofinal.pdf)
├── frontend/     # Interfaz en Streamlit (desplegada en Streamlit Community Cloud)
└── tests/        # Pruebas funcionales, de errores y de rendimiento (run_pruebas.py)


1. PREPARACIÓN (EJECUCIÓN ÚNICA)
--------------------------------
Instala dependencias del backend y entrena el modelo de intenciones y la base de conocimiento

pip install -r backend/requirements.txt
cd backend
python train_texto.py ../Different_stores_dataset.csv

Esto genera backend/models/intent_model.joblib y backend/data/kb.json.

Archivos del módulo visual (ResNet50):
Los pesos entrenados (resnet50_final.weights.h5) y clases_imagenes.json se obtienen a partir de Avance2_Asistente_Multimodal_FINAL y deben ubicarse en backend/models/:
- Los archivos .h5 están excluidos en .gitignore por su tamaño y se publican en GitHub Releases (tag v1.0-weights).
- Si no están presentes en backend/models/, el backend sigue operando para texto, pero /health reportará vision: false y el chat indicará que el servicio de análisis de imágenes no está disponible.


2. EJECUCIÓN LOCAL Y PRUEBAS
----------------------------
Para ejecutar pruebas funcionales, de errores y de rendimiento:
python tests/run_pruebas.py

Para levantar la API de Flask en local:
cd backend
python api.py


3. DESPLIEGUE
-------------

A) Backend en Render (Web Service)
1. Conecta el repositorio CrisolUrrutia/ProyectoFinal (rama main) a un Web Service en Render.
2. Configura Root Directory en "backend"  y utiliza:
   - Build Command:
     pip install -r requirements.txt && mkdir -p models && curl -L -o models/resnet50_final.weights.h5 https://github.com/CrisolUrrutia/ProyectoFinal/releases/download/v1.0-weights/resnet50_final.weights.h5
   - Start Command:
     gunicorn "api:create_app()" --bind 0.0.0.0:$PORT
3. Configura las variables de entorno en Environment (API_KEY).

NOTA SOBRE EL PLAN GRATUITO DE RENDER:
El backend está hospedado en Render (plan gratuito), por lo que tiene 512 MB de RAM, entra en suspensión tras 15 minutos sin tráfico y puede tardar cerca de un minuto en despertar en la primera petición.

B) Alternativa temporal con Google Colab + Cloudflare Tunnel
1. Ejecuta api.py en Colab (escuchando en http://127.0.0.1:5000).
2. Abre un túnel rápido con: cloudflared tunnel --url http://localhost:5000 y copia la URL https://*.trycloudflare.com generada.
3. Las URLs de quick tunnel cambian cada vez que se reinicia cloudflared, por lo que es necesario actualizar el secret API_URL en Streamlit.

C) Frontend en Streamlit Community Cloud
1. Se creo la aplicación en https://share.streamlit.io apuntando a frontend/app.py.
2. En Settings -> Secrets, se configuro  URL de  backend y  clave:

API_URL = "https://asistente-tiendas-api.onrender.com"
API_KEY = "claveapikey"


4. ENDPOINTS DE LA API
----------------------
- GET /health          : Estado del servicio y disponibilidad de módulos (incluyendo visión).
- POST /predict_intent : Clasificación de intención del mensaje de texto.
- POST /predict_image  : Clasificación visual con ResNet50.
- POST /chat           : Flujo conversacional coordinado por el agente híbrido.
- GET /historial       : Consulta el historial de la sesión.
- POST /reset          : Reinicia la memoria y el historial de la sesión.
- POST /feedback       : Registra retroalimentación del usuario.
- GET /metrics         : Consulta métricas de operación y monitoreo.



