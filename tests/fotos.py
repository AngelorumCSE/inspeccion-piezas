"""Fotos inventadas para las pruebas, así no hay que descargar el conjunto de datos."""

import cv2
import numpy as np


def textura(semilla: int) -> np.ndarray:
    """Una foto en gris con mucho detalle. Con otra semilla sale otra foto distinta."""
    ruido = np.random.default_rng(semilla).integers(0, 256, (300, 300)).astype(np.uint8)
    return cv2.GaussianBlur(ruido, (7, 7), 0)


def archivo(foto: np.ndarray, formato: str = ".jpg") -> bytes:
    """Los bytes que tendría esa foto guardada en un archivo."""
    return cv2.imencode(formato, foto)[1].tobytes()
