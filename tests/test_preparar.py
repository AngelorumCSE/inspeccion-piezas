"""La preparación da el tensor que espera el modelo y rechaza lo que no es una imagen."""

import cv2
import numpy as np
import pytest

from inspeccion.preparar import DESVIACION, MEDIA, preparar
from tests.conftest import jpeg, textura


def test_forma_y_tipo():
    tensor = preparar(jpeg(textura()))
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32


def test_acepta_cualquier_tamano_y_png():
    foto = cv2.resize(textura(), (640, 480))
    tensor = preparar(cv2.imencode(".png", foto)[1].tobytes())
    assert tensor.shape == (1, 3, 224, 224)


def test_normaliza_como_imagenet():
    # Una foto blanca da, en cada canal, (1 - media) / desviación
    blanca = np.full((50, 50, 3), 255, dtype=np.uint8)
    tensor = preparar(cv2.imencode(".png", blanca)[1].tobytes())
    esperado = (1 - MEDIA) / DESVIACION
    assert np.allclose(tensor[0, :, 0, 0], esperado, atol=1e-5)


@pytest.mark.parametrize("contenido", [b"esto es texto", b""], ids=["texto", "vacio"])
def test_un_archivo_que_no_es_una_imagen(contenido):
    with pytest.raises(ValueError, match="no es una imagen"):
        preparar(contenido)
