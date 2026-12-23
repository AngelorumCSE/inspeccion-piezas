"""Dice cuánto se parecen dos fotos, aunque una esté girada o ampliada.

Usa ORB, un método de OpenCV que busca detalles fáciles de reconocer, como una marca del molde o
una rebaba. Si dos fotos comparten muchos, son de la misma pieza.
"""

import cv2
import numpy as np


def puntos(foto: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Busca hasta 500 de esos detalles. Devuelve dónde está cada uno y su descriptor: una
    descripción, en bits, de cómo es la foto alrededor de ese punto."""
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
