"""La preparación da lo que espera la red y rechaza lo que no es una imagen."""

import numpy as np
import pytest

from inspeccion.preparar import DESVIACION, MEDIA, preparar
from tests.fotos import archivo, textura


@pytest.mark.parametrize("formato", [".jpg", ".png"])
def test_tiene_la_forma_que_espera_la_red(formato):
    entrada = preparar(archivo(textura(0), formato))
    assert entrada.shape == (1, 3, 224, 224)
    assert entrada.dtype == np.float32


def test_normaliza_como_imagenet():
    # Un píxel blanco vale 1, así que al normalizarlo queda (1 - media) / desviación
    blanca = np.full((50, 50, 3), 255, dtype=np.uint8)
    entrada = preparar(archivo(blanca, ".png"))
    assert np.allclose(entrada[0, :, 0, 0], (1 - MEDIA) / DESVIACION)


def test_pone_los_colores_en_orden():
    # OpenCV escribe en azul, verde y rojo. Una foto roja tiene que llegar con el rojo delante
    roja = np.zeros((50, 50, 3), dtype=np.uint8)
    roja[:, :, 2] = 255
    rojo, verde, azul = preparar(archivo(roja, ".png"))[0, :, 0, 0]
    assert rojo > 0 > max(verde, azul)


@pytest.mark.parametrize("contenido", [b"esto es texto", b""], ids=["texto", "vacio"])
def test_rechaza_lo_que_no_es_una_imagen(contenido):
    with pytest.raises(ValueError, match="no es una imagen"):
        preparar(contenido)
