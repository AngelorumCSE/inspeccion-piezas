"""Convierte una foto en lo que espera la red: un array de 224 x 224 con tres canales.

Lo usan tanto el entrenamiento como la API. Tiene que ser la misma función en los dos sitios,
porque si la API preparase las fotos de otra manera (otro tamaño, los colores en otro orden),
la red fallaría sin dar ningún error.
"""

import cv2
import numpy as np

LADO = 224  # el tamaño de las fotos con las que se entrenó la ResNet18 en ImageNet
# La media y la desviación de los canales rojo, verde y azul en ImageNet
MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DESVIACION = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preparar(contenido: bytes) -> np.ndarray:
    """Recibe los bytes de un archivo (JPEG, PNG...) y devuelve un array (1, 3, 224, 224)."""
    # OpenCV devuelve None si no entiende el archivo, pero con cero bytes lanza un error
    foto = cv2.imdecode(np.frombuffer(contenido, np.uint8), cv2.IMREAD_COLOR) if contenido else None
    if foto is None:
        raise ValueError("El archivo no es una imagen")

    foto = cv2.cvtColor(foto, cv2.COLOR_BGR2RGB)  # OpenCV lee los colores al revés: BGR
    foto = cv2.resize(foto, (LADO, LADO), interpolation=cv2.INTER_AREA)
    foto = (foto.astype(np.float32) / 255 - MEDIA) / DESVIACION  # normaliza como en ImageNet
    foto = foto.transpose(2, 0, 1)  # PyTorch quiere los canales delante: (3, 224, 224)
    return foto[np.newaxis]  # la red trabaja con lotes, y este es un lote de una foto
