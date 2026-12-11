"""Las dos formas de comparar fotos: la huella de 64 bits y los puntos ORB."""

import cv2
import numpy as np

from inspeccion.duplicados import distancia, huella, puntos, puntos_en_comun
from tests.conftest import textura


def girar(foto: np.ndarray, angulo: float, zoom: float = 1.0) -> np.ndarray:
    alto, ancho = foto.shape
    matriz = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, zoom)
    return cv2.warpAffine(foto, matriz, (ancho, alto), borderMode=cv2.BORDER_REFLECT)


def test_la_huella_de_una_copia_mas_clara_cambia_poco():
    foto = textura(1)
    mas_clara = cv2.convertScaleAbs(foto, alpha=1.0, beta=20)
    assert distancia(huella(foto), huella(mas_clara)) <= 5


def test_la_huella_de_dos_fotos_distintas_cambia_mucho():
    assert distancia(huella(textura(1)), huella(textura(2))) > 15


def test_una_copia_girada_y_ampliada_comparte_muchos_puntos():
    foto = textura(3)
    assert puntos_en_comun(puntos(foto), puntos(girar(foto, 37, zoom=1.1))) >= 50


def test_dos_fotos_distintas_comparten_pocos_puntos():
    assert puntos_en_comun(puntos(textura(3)), puntos(textura(4))) < 10


def test_una_foto_lisa_no_tiene_puntos():
    lisa = np.full((300, 300), 128, dtype=np.uint8)
    assert puntos_en_comun(puntos(lisa), puntos(textura(5))) == 0
