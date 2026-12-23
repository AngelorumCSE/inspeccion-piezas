"""API REST en FastAPI: recibe la foto de una pieza y dice si es defectuosa.

    GET  /                        portada: sube una foto o prueba con un ejemplo (HTML)
    GET  /health                  comprueba que el servicio está en marcha
    POST /api/v1/inspeccionar     la foto en el campo «foto» (multipart/form-data)
    GET  /api/v1/modelo           el umbral y las métricas del modelo en prueba
    GET  /ejemplos/<archivo>      las fotos de ejemplo de la portada
    GET  /docs                    la documentación de la API, que FastAPI genera del código

Ejemplo:
    curl -F "foto=@ejemplos/cast_def_0_5978.jpeg" http://localhost:8000/api/v1/inspeccionar
    {"resultado": "defectuosa", "probabilidad_defecto": 0.9996, "umbral": 0.9929}

El modelo es una ResNet18 exportada a ONNX (modelos/piezas.onnx). Se ejecuta con ONNX
Runtime, sin PyTorch. Salvo las dos páginas (la portada y /docs), todo se responde en JSON,
también los errores. En Docker se sirve con uvicorn:
    uvicorn --factory inspeccion.api:create_app
"""

import json
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as ErrorDeStarlette
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from inspeccion.portada import pagina
from inspeccion.preparar import preparar

# Las rutas salen de la de este archivo, no de la carpeta desde la que se arranque
RAIZ = Path(__file__).resolve().parents[2]
MODELO = RAIZ / "modelos" / "piezas.onnx"
METRICAS = RAIZ / "informes" / "metricas.json"  # el umbral sale de aquí (evaluar.py)
EJEMPLOS = RAIZ / "ejemplos"
MAX_BYTES = 4 * 1024 * 1024  # fotos de hasta 4 MB (Vercel no admite peticiones de más de 4,5)

# FastAPI escribe en inglés los errores que genera él solo; estos son los mismos en español
ERRORES_DE_FASTAPI = {
    400: "Envía la foto en el campo «foto»",
    404: "Esa dirección no existe. En la portada (/) se puede probar el detector",
    405: "Este método no está permitido en esta dirección",
    500: "Ha fallado algo en el servidor",
}


# Lo que devuelve cada ruta. Con estas clases, Pydantic comprueba la respuesta antes de
# enviarla y FastAPI la describe en /docs.


class Inspeccion(BaseModel):
    resultado: Literal["defectuosa", "correcta"]
    probabilidad_defecto: float = Field(ge=0, le=1, examples=[0.9996])
    umbral: float = Field(description="Desde aquí se da por defectuosa", examples=[0.9929])


class Prueba(BaseModel):
    matriz_confusion: dict[str, int]
    recall_defectuosas: float
    precision_defectuosas: float
    exactitud: float
    auc_roc: float


class FichaDelModelo(BaseModel):
    modelo: str
    umbral: float
    criterio_del_umbral: str
    fotos: dict[str, dict[str, int]]
    prueba: Prueba


class Error(BaseModel):
    error: str = Field(examples=["El archivo no es una imagen"])


class LimiteDeTamano:
    """Middleware que deja de leer una petición en cuanto pasa del máximo, sin esperar a
    tenerla entera, y responde 413. FastAPI trae uno (max_body_size), pero su respuesta es un
    texto en inglés que no se puede cambiar, y aquí los errores van en JSON."""

    def __init__(self, app: ASGIApp, maximo: int):
        self.app = app
        self.maximo = maximo

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        leidos = 0

        async def recibir() -> Message:
            # El cuerpo de la petición llega a trozos: cada mensaje trae uno
            nonlocal leidos
            mensaje = await receive()
            leidos += len(mensaje.get("body", b""))
            if leidos > self.maximo:
                raise HTTPException(413, "La foto pasa de 4 MB")
            return mensaje

        await self.app(scope, recibir, send)


def probabilidad(logit: float) -> float:
    """Sigmoide del logit: la probabilidad de que la pieza sea defectuosa. Con tanh no se
    desborda aunque el logit sea muy grande o muy pequeño."""
    return float(0.5 * (1 + np.tanh(logit / 2)))


def create_app(ruta_modelo: Path = MODELO, ruta_metricas: Path = METRICAS) -> FastAPI:
    app = FastAPI(
        title="Detector de defectos en piezas de fundición",
        description="Recibe la foto de un impulsor de bomba sumergible, tomada desde arriba, "
        "y dice si la pieza es defectuosa.",
        version="1.0.0",
    )
    app.add_middleware(LimiteDeTamano, maximo=MAX_BYTES)

    # El modelo y las métricas se cargan una sola vez al arrancar, no en cada petición
    sesion = ort.InferenceSession(str(ruta_modelo), providers=["CPUExecutionProvider"])
    entrada = sesion.get_inputs()[0].name
    metricas = json.loads(Path(ruta_metricas).read_text(encoding="utf-8"))
    umbral = metricas["umbral"]
    html = pagina(sorted(foto.name for foto in EJEMPLOS.glob("*.jpeg")))

    # FastAPI no responde a HEAD en las rutas GET, y hay programas que miran así si una web
    # está en pie
    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def portada() -> HTMLResponse:
        return HTMLResponse(html)

    @app.get("/health")
    def salud() -> dict[str, str]:
        """Para saber si el servicio está en pie (lo usan Docker y la CI)."""
        return {"estado": "ok"}

    # Con def y no con async def: la red ocupa la CPU mientras calcula, y en una función
    # async pararía el bucle de eventos, y con él las demás peticiones. FastAPI ejecuta las
    # funciones def en un hilo aparte.
    @app.post(
        "/api/v1/inspeccionar",
        responses={
            "4XX": {
                "model": Error,
                "description": "400 si falta la foto o no es una imagen; 413 si pasa de 4 MB",
            }
        },
    )
    def inspeccionar(foto: UploadFile) -> Inspeccion:
        """Dice si la pieza de la foto es defectuosa."""
        try:
            tensor = preparar(foto.file.read())
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        logit = float(sesion.run(None, {entrada: tensor})[0].squeeze())
        prob = probabilidad(logit)
        return Inspeccion(
            resultado="defectuosa" if prob >= umbral else "correcta",
            probabilidad_defecto=round(prob, 4),
            umbral=umbral,
        )

    @app.get("/api/v1/modelo")
    def modelo() -> FichaDelModelo:
        """El modelo que se usa, su umbral y cómo le fue en la prueba."""
        resnet = metricas["modelos"]["resnet18"]
        return FichaDelModelo(
            modelo=resnet["nombre"],
            umbral=umbral,
            criterio_del_umbral=metricas["criterio_del_umbral"],
            fotos=metricas["fotos"],
            prueba=resnet["prueba"],
        )

    app.mount("/ejemplos", StaticFiles(directory=EJEMPLOS), name="ejemplos")

    @app.exception_handler(ErrorDeStarlette)
    def error_en_json(_: Request, error: ErrorDeStarlette) -> JSONResponse:
        """Los errores (400, 404...) también en JSON: {"error": "qué ha pasado"}."""
        mensaje = error.detail
        # La API lanza la HTTPException de FastAPI, con su mensaje en español. Los errores que
        # salen solos (una ruta que no existe, un formulario mal hecho) son la de Starlette,
        # la librería sobre la que está hecho FastAPI, y llegan en inglés.
        if not isinstance(error, HTTPException):
            mensaje = ERRORES_DE_FASTAPI.get(error.status_code, mensaje)
        return JSONResponse({"error": mensaje}, error.status_code, error.headers)

    @app.exception_handler(RequestValidationError)
    def falta_la_foto(_: Request, error: RequestValidationError) -> JSONResponse:
        """Sin la foto, FastAPI respondería un 422 con el detalle en inglés. Lo único que
        valida es ese campo, así que aquí se responde 400 y se dice cuál falta."""
        return JSONResponse({"error": ERRORES_DE_FASTAPI[400]}, 400)

    @app.exception_handler(Exception)
    def fallo_inesperado(_: Request, error: Exception) -> JSONResponse:
        """Un fallo del código. El error completo queda en el registro del servidor."""
        return JSONResponse({"error": ERRORES_DE_FASTAPI[500]}, 500)

    return app
