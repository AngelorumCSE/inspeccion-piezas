"""De una foto a la entrada del modelo. Lo usan igual el entrenamiento y la API.

Si las fotos se prepararan de dos maneras (otro tamaño, otro orden de los canales, otra
normalización), el modelo fallaría en la API aunque sus métricas fueran buenas, y sin dar
ningún error. Por eso hay una sola función, y la usan los dos.
"""

import cv2
import numpy as np

LADO = 224  # el tamaño con el que se entrenó la ResNet18 en ImageNet
MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # las de ImageNet
DESVIACION = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def decodificar(contenido: bytes) -> np.ndarray:
    """De los bytes de un archivo (JPEG, PNG...) a una foto RGB. Las fotos del conjunto
    están en gris, pero se leen en color para que la red reciba los tres canales que espera."""
    # Con un archivo vacío, OpenCV no devuelve None: lanza su propio error
    datos = np.frombuffer(contenido, np.uint8)
    foto = cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None
    if foto is None:
        raise ValueError("El archivo no es una imagen")
    return cv2.cvtColor(foto, cv2.COLOR_BGR2RGB)  # OpenCV lee en BGR; la red espera RGB


def normalizar(foto: np.ndarray) -> np.ndarray:
    """De una foto RGB de cualquier tamaño a un tensor (3, 224, 224) en float32."""
    foto = cv2.resize(foto, (LADO, LADO), interpolation=cv2.INTER_AREA)
    foto = (foto.astype(np.float32) / 255 - MEDIA) / DESVIACION
    return foto.transpose(2, 0, 1)  # de alto x ancho x canal a canal x alto x ancho


def preparar(contenido: bytes) -> np.ndarray:
    """De los bytes de una foto a un tensor (1, 3, 224, 224) en float32, el lote de una foto
    que espera el modelo."""
    return normalizar(decodificar(contenido))[np.newaxis]
