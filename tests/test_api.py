"""La API con el modelo de mentira: inspecciona una foto, rechaza lo que no lo es y responde
siempre en JSON, salvo la portada."""

import asyncio

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from inspeccion import api
from inspeccion.api import LimiteDeTamano, create_app, probabilidad
from tests.conftest import jpeg

INSPECCIONAR = "/api/v1/inspeccionar"
FALTA_LA_FOTO = {"error": "Envía la foto en el campo «foto»"}


@pytest.fixture
def cliente(modelo_falso, metricas):
    return TestClient(create_app(modelo_falso, metricas))


def enviar(cliente, contenido: bytes, nombre: str = "pieza.jpeg"):
    return cliente.post(INSPECCIONAR, files={"foto": (nombre, contenido)})


def test_una_foto_clara_sale_defectuosa(cliente):
    # El modelo de mentira suma el brillo: una foto clara da un logit alto
    respuesta = enviar(cliente, jpeg(np.full((300, 300), 250, dtype=np.uint8)))
    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert list(datos) == ["resultado", "probabilidad_defecto", "umbral"]
    assert datos["resultado"] == "defectuosa"
    assert datos["probabilidad_defecto"] > 0.5
    assert datos["umbral"] == 0.5


def test_una_foto_oscura_sale_correcta(cliente):
    datos = enviar(cliente, jpeg(np.full((300, 300), 5, dtype=np.uint8))).json()
    assert datos["resultado"] == "correcta"
    assert datos["probabilidad_defecto"] < 0.5


@pytest.mark.parametrize(
    "peticion",
    [
        {},
        {"files": {"imagen": ("pieza.jpeg", b"da igual")}},
        {"data": {"foto": "un texto, no un archivo"}},
        {"json": {"foto": "pieza.jpeg"}},
        # Un formulario mal hecho: no dice qué separa un campo de otro
        {"content": b"abc", "headers": {"Content-Type": "multipart/form-data"}},
    ],
    ids=["sin_nada", "otro_campo", "foto_como_texto", "json", "mal_formado"],
)
def test_sin_la_foto(cliente, peticion):
    respuesta = cliente.post(INSPECCIONAR, **peticion)
    assert respuesta.status_code == 400
    assert respuesta.json() == FALTA_LA_FOTO


@pytest.mark.parametrize("contenido", [b"esto no es una foto", b""], ids=["texto", "vacio"])
def test_un_archivo_que_no_es_una_imagen(cliente, contenido):
    respuesta = enviar(cliente, contenido, "notas.txt")
    assert respuesta.status_code == 400
    assert respuesta.json() == {"error": "El archivo no es una imagen"}


def test_una_foto_de_mas_de_4_mb(cliente):
    respuesta = enviar(cliente, b"0" * (4 * 1024 * 1024 + 1))
    assert respuesta.status_code == 413
    assert respuesta.json() == {"error": "La foto pasa de 4 MB"}


def test_el_limite_corta_sin_leer_toda_la_peticion():
    leidos = []

    async def recibir():
        leidos.append(1)
        return {"type": "http.request", "body": b"0" * 10, "more_body": True}

    async def leer_sin_parar(scope, receive, send):
        while True:
            await receive()

    with pytest.raises(HTTPException) as error:
        asyncio.run(LimiteDeTamano(leer_sin_parar, maximo=35)({}, recibir, None))
    assert error.value.status_code == 413
    assert len(leidos) == 4  # con el cuarto trozo de 10 ya son 40


def test_salud(cliente):
    assert cliente.get("/health").json() == {"estado": "ok"}


def test_el_modelo_y_sus_metricas(cliente):
    datos = cliente.get("/api/v1/modelo").json()
    assert datos["modelo"] == "ResNet18 preentrenada"
    assert datos["umbral"] == 0.5
    assert datos["prueba"]["recall_defectuosas"] == 1.0


def test_la_portada_tiene_un_boton_por_ejemplo(cliente):
    portada = cliente.get("/")
    assert portada.headers["content-type"] == "text/html; charset=utf-8"
    for foto in sorted(api.EJEMPLOS.glob("*.jpeg")):
        assert f'data-foto="/ejemplos/{foto.name}"' in portada.text
        respuesta = cliente.get(f"/ejemplos/{foto.name}")
        assert respuesta.status_code == 200
        assert respuesta.headers["content-type"] == "image/jpeg"
    assert cliente.head("/").status_code == 200


def test_la_documentacion_describe_la_api(cliente):
    assert cliente.get("/docs").status_code == 200
    rutas = cliente.get("/openapi.json").json()["paths"]
    assert set(rutas) == {"/health", INSPECCIONAR, "/api/v1/modelo"}
    # La API no responde nunca el 422 de FastAPI, así que no debe salir en la documentación
    assert set(rutas[INSPECCIONAR]["post"]["responses"]) == {"200", "4XX"}


@pytest.mark.parametrize("ruta", ["/no-existe", "/ejemplos/no-existe.jpeg"])
def test_una_direccion_que_no_existe(cliente, ruta):
    respuesta = cliente.get(ruta)
    assert respuesta.status_code == 404
    assert "no existe" in respuesta.json()["error"]


def test_un_metodo_que_no_se_admite(cliente):
    respuesta = cliente.get(INSPECCIONAR)
    assert respuesta.status_code == 405
    assert respuesta.json() == {"error": "Este método no está permitido en esta dirección"}


def test_un_fallo_inesperado_responde_500_en_json(modelo_falso, metricas, monkeypatch):
    def romperse(_):
        raise RuntimeError("algo ha ido mal")

    monkeypatch.setattr(api, "preparar", romperse)
    # Sin esto, el cliente de pruebas lanza el error en vez de dar la respuesta
    cliente = TestClient(create_app(modelo_falso, metricas), raise_server_exceptions=False)
    respuesta = enviar(cliente, jpeg(np.zeros((10, 10), dtype=np.uint8)))
    assert respuesta.status_code == 500
    assert respuesta.json() == {"error": "Ha fallado algo en el servidor"}


def test_la_probabilidad_no_se_desborda():
    assert probabilidad(0.0) == 0.5
    assert probabilidad(1000.0) == 1.0
    assert probabilidad(-1000.0) == 0.0
