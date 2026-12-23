"""Fotos y un modelo de mentira para las pruebas.

Las fotos se generan con NumPy y se codifican con OpenCV, así que las pruebas no dependen
del conjunto de datos. El modelo de mentira es un ONNX diminuto hecho a mano: suma el
brillo medio de los tres canales, y así una foto clara sale «defectuosa» y una oscura,
«correcta». Sirve para probar la API sin el modelo de verdad ni PyTorch.
"""

import json

import cv2
import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper, save_model


def textura(semilla: int = 0, lado: int = 300) -> np.ndarray:
    """Una foto en gris con mucho detalle: ruido suavizado, como el fondo y el metal."""
    ruido = np.random.default_rng(semilla).integers(0, 256, (lado, lado)).astype(np.uint8)
    return cv2.GaussianBlur(ruido, (7, 7), 0)


def jpeg(foto: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", foto)[1].tobytes()


@pytest.fixture
def modelo_falso(tmp_path):
    """foto (N, 3, 224, 224) -> media de cada canal -> suma -> logit (N, 1)."""
    pesos = numpy_helper.from_array(np.ones((3, 1), dtype=np.float32), "pesos")
    grafo = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["foto"], ["medias"]),  # (N, 3, 1, 1)
            helper.make_node("Flatten", ["medias"], ["plano"], axis=1),  # (N, 3)
            helper.make_node("MatMul", ["plano", "pesos"], ["logit"]),  # (N, 1)
        ],
        "modelo_falso",
        [helper.make_tensor_value_info("foto", TensorProto.FLOAT, ["lote", 3, 224, 224])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, ["lote", 1])],
        initializer=[pesos],
    )
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 17)])
    modelo.ir_version = 8  # una versión que entienden todas las de ONNX Runtime
    ruta = tmp_path / "falso.onnx"
    save_model(modelo, str(ruta))
    return ruta


@pytest.fixture
def metricas(tmp_path):
    """Un metricas.json como el de evaluar.py, con umbral 0,5."""
    prueba = {
        "matriz_confusion": {"defectuosas_detectadas": 1, "correctas_aceptadas": 1},
        "recall_defectuosas": 1.0,
        "precision_defectuosas": 1.0,
        "exactitud": 1.0,
        "auc_roc": 1.0,
    }
    datos = {
        "umbral": 0.5,
        "criterio_del_umbral": "de prueba",
        "fotos": {"prueba": {"defectuosas": 1, "correctas": 1}},
        "modelos": {"resnet18": {"nombre": "ResNet18 preentrenada", "prueba": prueba}},
    }
    ruta = tmp_path / "metricas.json"
    ruta.write_text(json.dumps(datos), encoding="utf-8")
    return ruta
