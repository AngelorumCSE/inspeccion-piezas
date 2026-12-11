"""Busca fotos casi iguales, para comprobar que no hay fuga de datos entre las particiones.

Hay dos formas de compararlas:

- huella() y distancia(): una huella de 64 bits (dHash). Reduce la foto a una miniatura de
  9x8 y compara cada píxel con el de su derecha. Es rápida y separa bien fotos de cosas
  distintas, pero aquí no sirve: todas las fotos son de la misma pieza, centrada y con la
  misma luz, y casi todas salen a 5 bits o menos unas de otras (ver informes/fuga.json).
- puntos() y puntos_en_comun(): puntos característicos ORB. Busca en las dos fotos los
  mismos detalles (una marca del molde, una rebaba, la textura del fondo) y cuenta cuántos
  siguen en su sitio después de girar, mover o ampliar una de ellas. Dos fotos de la misma
  pieza comparten decenas o cientos; dos de piezas distintas, menos, aunque aquí, como
  todas las piezas son iguales y salen en el mismo sitio, pueden pasar de 50 (ver el
  umbral en entrenamiento/fuga.py).
"""

import cv2
import numpy as np


def huella(foto: np.ndarray) -> int:
    """Huella de una foto en gris: compara cada píxel con el de su derecha en una miniatura."""
    miniatura = cv2.resize(foto, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (miniatura[:, 1:] > miniatura[:, :-1]).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


def distancia(a: int, b: int) -> int:
    """En cuántos bits se diferencian dos huellas (0 = iguales; hasta 5, casi iguales)."""
    return (a ^ b).bit_count()


def puntos(foto: np.ndarray, cantidad: int = 500) -> tuple[np.ndarray, np.ndarray | None]:
    """Los puntos característicos ORB de una foto en gris: dónde están y su descriptor.
    Se devuelven como arrays de NumPy para poder repartirlos entre procesos."""
    claves, descriptores = cv2.ORB_create(nfeatures=cantidad).detectAndCompute(foto, None)
    return np.float32([clave.pt for clave in claves]).reshape(-1, 2), descriptores


def puntos_en_comun(a: tuple, b: tuple) -> int:
    """Cuántos puntos de la foto a reaparecen en la b en su sitio, admitiendo que la b esté
    girada, desplazada o ampliada."""
    (sitios_a, descriptores_a), (sitios_b, descriptores_b) = a, b
    if descriptores_a is None or descriptores_b is None:
        return 0  # una foto lisa no tiene puntos
    if len(descriptores_a) < 2 or len(descriptores_b) < 2:
        return 0
    candidatos = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptores_a, descriptores_b, k=2)
    # Prueba del cociente de Lowe: el mejor candidato tiene que ganar con claridad al segundo
    buenos = [p[0] for p in candidatos if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(buenos) < 4:
        return 0
    origen = sitios_a[[m.queryIdx for m in buenos]]
    destino = sitios_b[[m.trainIdx for m in buenos]]
    # RANSAC busca el giro, desplazamiento y zoom que mejor explican las parejas y cuenta
    # las que encajan con él (a menos de 3 píxeles). Las parejas por casualidad no encajan.
    _, dentro = cv2.estimateAffinePartial2D(
        origen, destino, method=cv2.RANSAC, ransacReprojThreshold=3
    )
    return int(dentro.sum()) if dentro is not None else 0
