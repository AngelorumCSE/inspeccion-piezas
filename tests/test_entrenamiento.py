"""Las piezas del entrenamiento que se pueden probar sin datos. Necesitan PyTorch, así que
en la CI, que no lo instala, se saltan solas."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_grad_cam")

from entrenamiento.entrenar import aumentar, crear_modelo  # noqa: E402
from entrenamiento.evaluar import elegir_umbral, medir  # noqa: E402
from entrenamiento.exportar import diferencia_maxima, exportar_onnx  # noqa: E402


@pytest.mark.parametrize("nombre", ["cnn", "resnet18"])
def test_las_dos_redes_dan_un_logit_por_foto(nombre):
    modelo = crear_modelo(nombre, preentrenada=False).eval()
    with torch.no_grad():
        assert modelo(torch.zeros(3, 3, 224, 224)).shape == (3, 1)


def test_el_aumento_no_cambia_la_forma():
    lote = torch.randn(4, 3, 224, 224)
    assert aumentar(lote, torch.Generator().manual_seed(0)).shape == lote.shape


def test_onnx_y_pytorch_dan_lo_mismo(tmp_path):
    modelo = crear_modelo("resnet18", preentrenada=False).eval()
    ruta = tmp_path / "modelo.onnx"
    exportar_onnx(modelo, ruta)
    assert diferencia_maxima(modelo, ruta, torch.randn(2, 3, 224, 224)) < 1e-4


def test_el_umbral_deja_escapar_como_mucho_el_1_por_ciento():
    # 200 defectuosas: se puede escapar 1 de cada 100, es decir, 2
    prob = np.concatenate([np.linspace(0.05, 0.99, 200), np.full(50, 0.01)])
    etiquetas = np.concatenate([np.ones(200, dtype=int), np.zeros(50, dtype=int)])
    umbral = elegir_umbral(prob, etiquetas)
    assert medir(prob, etiquetas, umbral)["matriz_confusion"]["defectuosas_escapadas"] == 2
    assert medir(prob, etiquetas, umbral)["recall_defectuosas"] >= 0.99
