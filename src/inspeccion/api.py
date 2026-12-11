"""API REST en Flask: recibe la foto de una pieza y dice si es defectuosa.

    GET  /                        portada: sube una foto o prueba con un ejemplo (HTML)
    GET  /health                  comprueba que el servicio está en marcha
    POST /api/v1/inspeccionar     la foto en el campo «foto» (multipart/form-data)
    GET  /api/v1/modelo           el umbral y las métricas del modelo en prueba
    GET  /ejemplos/<archivo>      las fotos de ejemplo de la portada

Ejemplo:
    curl -F "foto=@ejemplos/cast_def_0_5978.jpeg" http://localhost:8000/api/v1/inspeccionar
    {"resultado": "defectuosa", "probabilidad_defecto": 0.9996, "umbral": 0.9929}

El modelo es una ResNet18 exportada a ONNX (modelos/piezas.onnx). Se ejecuta con ONNX
Runtime, sin PyTorch. Salvo la portada, todas las respuestas son JSON, también los errores.
En Docker se sirve con gunicorn:
    gunicorn "inspeccion.api:create_app()"
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from flask import Flask, abort, request, send_from_directory
from werkzeug.exceptions import HTTPException

from inspeccion.portada import pagina
from inspeccion.preparar import preparar

# Las rutas salen de la de este archivo, no de la carpeta desde la que se arranque
RAIZ = Path(__file__).resolve().parents[2]
MODELO = RAIZ / "modelos" / "piezas.onnx"
METRICAS = RAIZ / "informes" / "metricas.json"  # el umbral sale de aquí (evaluar.py)
EJEMPLOS = RAIZ / "ejemplos"
MAX_BYTES = 4 * 1024 * 1024  # fotos de hasta 4 MB (Vercel no admite peticiones de más de 4,5)

# Flask escribe en inglés los errores que genera él solo; estos son los mismos en español
ERRORES_DE_FLASK = {
    404: "Esa dirección no existe. En la portada (/) se puede probar el detector",
    405: "Este método no está permitido en esta dirección",
    413: "La foto pasa de 4 MB",
    500: "Ha fallado algo en el servidor",
}


def probabilidad(logit: float) -> float:
    """Sigmoide del logit: la probabilidad de que la pieza sea defectuosa. Con tanh no se
    desborda aunque el logit sea muy grande o muy pequeño."""
    return float(0.5 * (1 + np.tanh(logit / 2)))


def create_app(ruta_modelo: Path = MODELO, ruta_metricas: Path = METRICAS) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES  # con más, Flask responde 413
    app.json.sort_keys = False  # el JSON sale en el orden en que se escribe
    app.json.ensure_ascii = False  # las tildes tal cual, sin convertirlas en códigos

    # El modelo y las métricas se cargan una sola vez al arrancar, no en cada petición
    sesion = ort.InferenceSession(str(ruta_modelo), providers=["CPUExecutionProvider"])
    entrada = sesion.get_inputs()[0].name
    metricas = json.loads(Path(ruta_metricas).read_text(encoding="utf-8"))
    umbral = metricas["umbral"]
    html = pagina(sorted(foto.name for foto in EJEMPLOS.glob("*.jpeg")))

    @app.get("/")
    def portada():
        return html  # Flask envía un texto como HTML

    @app.get("/health")
    def salud():
        """Para saber si el servicio está en pie (lo usan Docker y la CI)."""
        return {"estado": "ok"}

    @app.post("/api/v1/inspeccionar")
    def inspeccionar():
        archivo = request.files.get("foto")
        if archivo is None:
            abort(400, "Envía la foto en el campo «foto»")
        try:
            tensor = preparar(archivo.read())
        except ValueError as error:
            abort(400, str(error))
        logit = float(sesion.run(None, {entrada: tensor})[0].squeeze())
        prob = probabilidad(logit)
        return {
            "resultado": "defectuosa" if prob >= umbral else "correcta",
            "probabilidad_defecto": round(prob, 4),
            "umbral": umbral,
        }

    @app.get("/api/v1/modelo")
    def modelo():
        """El modelo que se usa, su umbral y cómo le fue en la prueba."""
        resnet = metricas["modelos"]["resnet18"]
        return {
            "modelo": resnet["nombre"],
            "umbral": umbral,
            "criterio_del_umbral": metricas["criterio_del_umbral"],
            "fotos": metricas["fotos"],
            "prueba": resnet["prueba"],
        }

    @app.get("/ejemplos/<path:archivo>")
    def ejemplo(archivo: str):
        return send_from_directory(EJEMPLOS, archivo)

    @app.errorhandler(HTTPException)
    def error_en_json(error):
        """Los errores (400, 404...) también en JSON: {"error": "qué ha pasado"}."""
        mensaje = error.description
        # Si el mensaje es el que trae Flask de fábrica, se cambia por el de aquí. Los que
        # escribe la API con abort(400, "...") son distintos y se quedan como están.
        if mensaje == type(error).description:
            mensaje = ERRORES_DE_FLASK.get(error.code, mensaje)
        return {"error": mensaje}, error.code

    return app
