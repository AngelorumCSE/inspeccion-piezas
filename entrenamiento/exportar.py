"""Guarda la ResNet18 en ONNX, un formato que se puede usar sin tener PyTorch instalado.

La API abre ese archivo (modelos/piezas.onnx) con ONNX Runtime, que ocupa mucho menos que
PyTorch. Al terminar se comprueba que las dos versiones de la red responden lo mismo.

    python -m entrenamiento.exportar
"""

import warnings

import numpy as np
import onnxruntime as ort
import torch

from entrenamiento.comun import MODELOS
from entrenamiento.entrenar import cargar
from entrenamiento.evaluar import abrir

RUTA = MODELOS / "piezas.onnx"


def exportar_onnx(red: torch.nn.Module, ruta) -> None:
    # PyTorch exporta la red viendo qué hace con una foto. Vale cualquiera de este tamaño
    foto = torch.zeros(1, 3, 224, 224)
    with warnings.catch_warnings():
        # dynamo=False usa el exportador antiguo. Avisa de que algún día lo quitarán
        warnings.simplefilter("ignore")
        torch.onnx.export(
            red.eval(),
            (foto,),
            str(ruta),
            input_names=["foto"],
            output_names=["logit"],
            dynamic_axes={"foto": {0: "lote"}, "logit": {0: "lote"}},  # admite varias a la vez
            dynamo=False,
        )


def diferencia_maxima(red: torch.nn.Module, ruta, fotos: torch.Tensor) -> float:
    """La mayor diferencia entre los logits de PyTorch y los de ONNX Runtime."""
    with torch.no_grad():
        con_pytorch = red(fotos).numpy()
    con_onnx = ort.InferenceSession(ruta).run(None, {"foto": fotos.numpy()})[0]
    return float(np.abs(con_pytorch - con_onnx).max())


def main() -> None:
    red = abrir("resnet18", torch.device("cpu"))
    exportar_onnx(red, RUTA)
    fotos, _ = cargar("prueba")
    diferencia = diferencia_maxima(red, RUTA, fotos[:32])
    print(f"{RUTA.name} guardado. Diferencia máxima con PyTorch: {diferencia:.1e}")
    assert diferencia < 1e-4, "ONNX y PyTorch no dan lo mismo"


if __name__ == "__main__":
    main()
