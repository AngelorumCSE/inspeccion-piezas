"""Dos maneras de saber si dos fotos son casi la misma.

- La huella (dHash) resume una foto en 64 bits, y dos fotos parecidas tienen huellas
  parecidas. Es muy rápida, pero con estas fotos no sirve: todas son de la misma pieza,
  centrada y con la misma luz, y salen casi todas iguales.
- Los puntos ORB son detalles que se reconocen aunque la foto esté girada o ampliada, como
  una marca del molde o una rebaba. Si dos fotos comparten muchos, son la misma pieza.
"""

import cv2
import numpy as np


def huella(foto: np.ndarray) -> int:
    """Reduce la foto a 9 x 8 píxeles y apunta un 1 cada vez que un píxel es más claro que el
    de su izquierda. Son 8 comparaciones en cada una de las 8 filas: 64 bits."""
    miniatura = cv2.resize(foto, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (miniatura[:, 1:] > miniatura[:, :-1]).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


def puntos(foto: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Busca hasta 500 puntos ORB. Devuelve dónde está cada uno y su descriptor, que es la
    descripción en bits de cómo es la foto alrededor de ese punto."""
    claves, descriptores = cv2.ORB_create(nfeatures=500).detectAndCompute(foto, None)
    return np.float32([clave.pt for clave in claves]).reshape(-1, 2), descriptores


def puntos_en_comun(a: tuple, b: tuple) -> int:
    """Cuántos puntos de la foto a aparecen también en la b, y en el sitio que les toca."""
    (sitios_a, descriptores_a), (sitios_b, descriptores_b) = a, b
    if len(sitios_a) < 2 or len(sitios_b) < 2:
        return 0  # una foto lisa no tiene detalles que comparar

    # Para cada punto de a se buscan los dos más parecidos de b. Solo vale si el primero gana
    # con claridad al segundo; si están igualados, puede ser casualidad.
    candidatos = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptores_a, descriptores_b, k=2)
    buenos = [
        primero for primero, segundo in candidatos if primero.distance < 0.75 * segundo.distance
    ]
    if len(buenos) < 4:
        return 0

    # Si es la misma pieza, un único giro (con su desplazamiento y su zoom) lleva los puntos de
    # una foto a los de la otra. RANSAC busca ese giro y dice qué puntos encajan con él.
    origen = sitios_a[[pareja.queryIdx for pareja in buenos]]
    destino = sitios_b[[pareja.trainIdx for pareja in buenos]]
    _, encajan = cv2.estimateAffinePartial2D(
        origen, destino, method=cv2.RANSAC, ransacReprojThreshold=3
    )
    return 0 if encajan is None else int(encajan.sum())
