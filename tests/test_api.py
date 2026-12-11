"""La API con el modelo de mentira: inspecciona una foto, rechaza lo que no lo es y responde
siempre en JSON, salvo la portada."""

import io

import numpy as np
import pytest

from inspeccion import api
from inspeccion.api import create_app, probabilidad
from tests.conftest import jpeg


@pytest.fixture
def cliente(modelo_falso, metricas):
    return create_app(modelo_falso, metricas).test_client()


def enviar(cliente, contenido: bytes, nombre: str = "pieza.jpeg"):
    return cliente.post(
        "/api/v1/inspeccionar",
        data={"foto": (io.BytesIO(contenido), nombre)},
        content_type="multipart/form-data",
    )


def test_una_foto_clara_sale_defectuosa(cliente):
    # El modelo de mentira suma el brillo: una foto clara da un logit alto
    respuesta = enviar(cliente, jpeg(np.full((300, 300), 250, dtype=np.uint8)))
    assert respuesta.status_code == 200
    assert list(respuesta.json) == ["resultado", "probabilidad_defecto", "umbral"]
    assert respuesta.json["resultado"] == "defectuosa"
    assert respuesta.json["probabilidad_defecto"] > 0.5
    assert respuesta.json["umbral"] == 0.5


def test_una_foto_oscura_sale_correcta(cliente):
    respuesta = enviar(cliente, jpeg(np.full((300, 300), 5, dtype=np.uint8)))
    assert respuesta.json["resultado"] == "correcta"
    assert respuesta.json["probabilidad_defecto"] < 0.5


def test_sin_archivo(cliente):
    respuesta = cliente.post("/api/v1/inspeccionar", data={}, content_type="multipart/form-data")
    assert respuesta.status_code == 400
    assert respuesta.json == {"error": "Envía la foto en el campo «foto»"}


def test_un_archivo_que_no_es_una_imagen(cliente):
    respuesta = enviar(cliente, b"esto no es una foto", "notas.txt")
    assert respuesta.status_code == 400
    assert respuesta.json == {"error": "El archivo no es una imagen"}


def test_una_foto_de_mas_de_4_mb(cliente):
    respuesta = enviar(cliente, b"0" * (4 * 1024 * 1024 + 1))
    assert respuesta.status_code == 413
    assert respuesta.json == {"error": "La foto pasa de 4 MB"}


def test_salud(cliente):
    assert cliente.get("/health").json == {"estado": "ok"}


def test_el_modelo_y_sus_metricas(cliente):
    datos = cliente.get("/api/v1/modelo").json
    assert datos["modelo"] == "ResNet18 preentrenada"
    assert datos["umbral"] == 0.5
    assert datos["prueba"]["recall_defectuosas"] == 1.0


def test_la_portada_tiene_un_boton_por_ejemplo(cliente):
    portada = cliente.get("/")
    assert portada.mimetype == "text/html"
    for foto in sorted(api.EJEMPLOS.glob("*.jpeg")):
        assert f'data-foto="/ejemplos/{foto.name}"' in portada.text
        respuesta = cliente.get(f"/ejemplos/{foto.name}")
        assert respuesta.status_code == 200
        assert respuesta.mimetype == "image/jpeg"


def test_una_direccion_que_no_existe(cliente):
    respuesta = cliente.get("/no-existe")
    assert respuesta.status_code == 404
    assert "no existe" in respuesta.json["error"]


def test_un_metodo_que_no_se_admite(cliente):
    respuesta = cliente.get("/api/v1/inspeccionar")
    assert respuesta.status_code == 405
    assert respuesta.json == {"error": "Este método no está permitido en esta dirección"}


def test_un_fallo_inesperado_responde_500_en_json(modelo_falso, metricas, monkeypatch):
    def romperse(_):
        raise RuntimeError("algo ha ido mal")

    monkeypatch.setattr(api, "preparar", romperse)
    cliente = create_app(modelo_falso, metricas).test_client()
    respuesta = enviar(cliente, jpeg(np.zeros((10, 10), dtype=np.uint8)))
    assert respuesta.status_code == 500
    assert respuesta.json == {"error": "Ha fallado algo en el servidor"}


def test_la_probabilidad_no_se_desborda():
    assert probabilidad(0.0) == 0.5
    assert probabilidad(1000.0) == 1.0
    assert probabilidad(-1000.0) == 0.0
