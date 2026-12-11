"""El modelo de verdad (modelos/piezas.onnx) acierta con las fotos de ejemplo de la portada.

Son fotos de la partición de prueba, que la red no vio al entrenar. La prueba recorre el
mismo camino que una petición real: los bytes del JPEG, la preparación con OpenCV, ONNX
Runtime y el umbral de informes/metricas.json. No necesita PyTorch.
"""

import io

import pytest

from inspeccion.api import EJEMPLOS, METRICAS, MODELO, create_app

pytestmark = pytest.mark.skipif(not MODELO.exists(), reason="falta modelos/piezas.onnx")


@pytest.fixture(scope="module")
def cliente():
    return create_app(MODELO, METRICAS).test_client()


@pytest.mark.parametrize("foto", sorted(EJEMPLOS.glob("*.jpeg")), ids=lambda ruta: ruta.name)
def test_las_fotos_de_ejemplo(cliente, foto):
    respuesta = cliente.post(
        "/api/v1/inspeccionar",
        data={"foto": (io.BytesIO(foto.read_bytes()), foto.name)},
        content_type="multipart/form-data",
    )
    esperado = "defectuosa" if "_def_" in foto.name else "correcta"
    assert respuesta.json["resultado"] == esperado
