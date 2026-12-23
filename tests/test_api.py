"""Prueba la API con el modelo de verdad y las seis fotos de ejemplo, que la red no vio al
entrenar. TestClient llama a la API sin tener que arrancar un servidor."""

import pytest
from fastapi.testclient import TestClient

from inspeccion.api import EJEMPLOS, MB, app

cliente = TestClient(app)
FOTOS = sorted(EJEMPLOS.glob("*.jpeg"))


def inspeccionar(contenido: bytes):
    return cliente.post("/api/v1/inspeccionar", files={"foto": ("pieza.jpeg", contenido)})


@pytest.mark.parametrize("foto", FOTOS, ids=lambda foto: foto.name)
def test_acierta_con_las_fotos_de_ejemplo(foto):
    respuesta = inspeccionar(foto.read_bytes())
    assert respuesta.status_code == 200
    datos = respuesta.json()
    # El nombre de la foto dice cómo es la pieza: cast_def_... o cast_ok_...
    assert datos["resultado"] == ("defectuosa" if "_def_" in foto.name else "correcta")
    assert 0 <= datos["probabilidad_defecto"] <= 1
    assert datos["umbral"] == 0.9929


@pytest.mark.parametrize("contenido", [b"esto no es una foto", b""], ids=["texto", "vacio"])
def test_rechaza_lo_que_no_es_una_imagen(contenido):
    respuesta = inspeccionar(contenido)
    assert respuesta.status_code == 400
    assert respuesta.json() == {"detail": "El archivo no es una imagen"}


def test_rechaza_una_foto_de_mas_de_4_mb():
    respuesta = inspeccionar(b"0" * (4 * MB + 1))
    assert respuesta.status_code == 413
    assert respuesta.json() == {"detail": "La foto pasa de 4 MB"}


def test_corta_una_subida_de_mas_de_5_mb():
    assert inspeccionar(b"0" * (6 * MB)).status_code == 413


def test_sin_la_foto_responde_422():
    # Este error lo da FastAPI sola, al ver que falta el campo «foto»
    assert cliente.post("/api/v1/inspeccionar").status_code == 422


def test_esta_en_marcha():
    assert cliente.get("/health").json() == {"estado": "ok"}


def test_da_las_metricas_del_modelo():
    datos = cliente.get("/api/v1/modelo").json()
    assert datos["modelo"] == "ResNet18 preentrenada"
    assert datos["prueba"]["matriz_confusion"]["defectuosas_detectadas"] == 155


def test_la_portada_ensena_las_fotos_de_ejemplo():
    portada = cliente.get("/")
    assert portada.status_code == 200
    for foto in FOTOS:
        assert f"/ejemplos/{foto.name}" in portada.text
        assert cliente.get(f"/ejemplos/{foto.name}").content == foto.read_bytes()


def test_la_documentacion_se_abre():
    assert cliente.get("/docs").status_code == 200
