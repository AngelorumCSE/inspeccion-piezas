"""API en FastAPI: recibe la foto de una pieza y dice si es defectuosa.

    GET  /                       la portada, para probar el detector desde el navegador
    GET  /health                 responde si el servicio está en marcha
    POST /api/v1/inspeccionar    recibe la foto en el campo «foto»
    GET  /api/v1/modelo          el umbral y las métricas del modelo
    GET  /docs                   la documentación, que FastAPI genera sola

Para arrancarla en local:
    uvicorn inspeccion.api:app
"""

import json
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from inspeccion.preparar import preparar

RAIZ = Path(__file__).resolve().parents[2]  # la carpeta del proyecto
PORTADA = Path(__file__).with_name("portada.html")
EJEMPLOS = RAIZ / "ejemplos"

MB = 1024 * 1024
MAX_FOTO = 4 * MB  # Vercel no admite peticiones de más de 4,5 MB

# La red y sus métricas se cargan una sola vez, al arrancar, y sirven para todas las peticiones
red = ort.InferenceSession(RAIZ / "modelos" / "piezas.onnx")
metricas = json.loads((RAIZ / "informes" / "metricas.json").read_text(encoding="utf-8"))
umbral = metricas["umbral"]  # desde esta probabilidad, la pieza se da por defectuosa

app = FastAPI(
    title="Detector de defectos en piezas de fundición",
    description="Recibe la foto de un impulsor de bomba sumergible, tomada desde arriba, "
    "y dice si la pieza es defectuosa.",
    version="1.0.0",
    max_body_size=5 * MB,  # si llega algo más grande, FastAPI corta la subida
)

# Las fotos de ejemplo se sirven tal cual, como archivos
app.mount("/ejemplos", StaticFiles(directory=EJEMPLOS))


class Inspeccion(BaseModel):
    """Lo que responde la API al inspeccionar una foto. Pydantic comprueba los tipos."""

    resultado: Literal["defectuosa", "correcta"]
    probabilidad_defecto: float
    umbral: float


@app.get("/", include_in_schema=False)
def portada() -> FileResponse:
    return FileResponse(PORTADA)


@app.get("/health")
def salud() -> dict:
    """Responde «ok» si el servicio está en marcha. Lo usan Docker y la CI."""
    return {"estado": "ok"}


# Esta función es def y no async def porque la red ocupa la CPU mientras calcula. FastAPI
# ejecuta las funciones def en un hilo aparte, y así puede seguir atendiendo a los demás.
@app.post(
    "/api/v1/inspeccionar",
    responses={
        400: {"description": "El archivo no es una imagen"},
        413: {"description": "La foto pasa de 4 MB"},
    },
)
def inspeccionar(foto: UploadFile) -> Inspeccion:
    """Dice si la pieza de la foto es defectuosa."""
    if foto.size > MAX_FOTO:
        raise HTTPException(413, "La foto pasa de 4 MB")
    try:
        entrada = preparar(foto.file.read())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error

    # La red devuelve un solo número, el logit. La función sigmoide lo pasa a una
    # probabilidad entre 0 y 1.
    logit = red.run(None, {"foto": entrada})[0].item()
    probabilidad = float(1 / (1 + np.exp(-logit)))

    return Inspeccion(
        resultado="defectuosa" if probabilidad >= umbral else "correcta",
        probabilidad_defecto=round(probabilidad, 4),
        umbral=umbral,
    )


@app.get("/api/v1/modelo")
def modelo() -> dict:
    """El modelo que se usa, su umbral y cómo le fue con las fotos de prueba."""
    resnet = metricas["modelos"]["resnet18"]
    return {
        "modelo": resnet["nombre"],
        "umbral": umbral,
        "criterio_del_umbral": metricas["criterio_del_umbral"],
        "fotos": metricas["fotos"],
        "prueba": resnet["prueba"],
    }
