"""Exporta la ResNet18 a ONNX, para servirla sin PyTorch.

La API carga modelos/piezas.onnx con ONNX Runtime, que ocupa mucho menos que PyTorch y
arranca antes. Al exportar se comprueba que ONNX y PyTorch dan los mismos logits.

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


def exportar_onnx(modelo: torch.nn.Module, ruta) -> None:
    """Como exportar_onnx del proyecto de dígitos, con una foto de 3x224x224 y un logit."""
    modelo.eval()
    ejemplo = torch.zeros(1, 3, 224, 224)  # entrada de ejemplo con la forma que espera la red
    with warnings.catch_warnings():
        # El exportador clásico (dynamo=False) avisa de que quedará obsoleto; aquí funciona igual
        warnings.simplefilter("ignore", category=DeprecationWarning)
        warnings.simplefilter("ignore", category=FutureWarning)
        torch.onnx.export(
            modelo,
            (ejemplo,),
            str(ruta),
            input_names=["foto"],
            output_names=["logit"],
            dynamic_axes={"foto": {0: "lote"}, "logit": {0: "lote"}},  # lotes de cualquier tamaño
            dynamo=False,
        )


def diferencia_maxima(modelo: torch.nn.Module, ruta, fotos: torch.Tensor) -> float:
    """Diferencia más grande entre los logits de PyTorch y los de ONNX Runtime."""
    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        referencia = modelo(fotos).numpy()
    return float(np.abs(referencia - sesion.run(None, {"foto": fotos.numpy()})[0]).max())


def main() -> None:
    modelo = abrir("resnet18", torch.device("cpu"))
    exportar_onnx(modelo, RUTA)
    fotos, _ = cargar("prueba")
    diferencia = diferencia_maxima(modelo, RUTA, fotos[:32])
    print(
        f"{RUTA.name}: {RUTA.stat().st_size / 1e6:.1f} MB, diferencia con PyTorch {diferencia:.2e}"
    )
    assert diferencia < 1e-4, "ONNX y PyTorch no dan lo mismo"


if __name__ == "__main__":
    main()
