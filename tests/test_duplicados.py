"""Cuántos detalles en común encuentra entre dos fotos."""

import cv2
import numpy as np

from entrenamiento.duplicados import puntos, puntos_en_comun
from tests.fotos import textura


def test_una_foto_girada_y_ampliada_comparte_muchos_puntos():
    foto = textura(3)
    giro = cv2.getRotationMatrix2D(center=(150, 150), angle=37, scale=1.1)
    girada = cv2.warpAffine(foto, giro, (300, 300), borderMode=cv2.BORDER_REFLECT)
    assert puntos_en_comun(puntos(foto), puntos(girada)) >= 50


def test_dos_fotos_distintas_comparten_pocos_puntos():
    assert puntos_en_comun(puntos(textura(3)), puntos(textura(4))) < 10


def test_una_foto_lisa_no_tiene_puntos():
    lisa = np.full((300, 300), 128, dtype=np.uint8)
    assert puntos_en_comun(puntos(lisa), puntos(textura(5))) == 0
