"""Lo que se puede probar del entrenamiento sin descargar las fotos. Hace falta PyTorch; si no
está, como en GitHub Actions, estas pruebas se saltan."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_grad_cam")

from entrenamiento.entrenar import aumentar, crear_red  # noqa: E402
from entrenamiento.evaluar import elegir_umbral, medir  # noqa: E402
from entrenamiento.exportar import diferencia_maxima, exportar_onnx  # noqa: E402


@pytest.mark.parametrize("nombre", ["cnn", "resnet18"])
def test_las_redes_dan_un_numero_por_foto(nombre):
    red = crear_red(nombre, preentrenada=False).eval()
    with torch.no_grad():
        assert red(torch.zeros(3, 3, 224, 224)).shape == (3, 1)


def test_aumentar_no_cambia_el_tamano_de_las_fotos():
    fotos = torch.randn(4, 3, 224, 224)
    assert aumentar(fotos, torch.Generator().manual_seed(0)).shape == fotos.shape


def test_onnx_y_pytorch_dan_lo_mismo(tmp_path):
    red = crear_red("resnet18", preentrenada=False).eval()
    ruta = tmp_path / "red.onnx"
    exportar_onnx(red, ruta)
    assert diferencia_maxima(red, ruta, torch.randn(2, 3, 224, 224)) < 1e-4


def test_el_umbral_deja_escapar_como_mucho_el_1_por_ciento():
    # De 200 defectuosas se pueden escapar 2
    prob = np.concatenate([np.linspace(0.05, 0.99, 200), np.full(50, 0.01)])
    etiquetas = np.concatenate([np.ones(200), np.zeros(50)])
    metricas = medir(prob, etiquetas, elegir_umbral(prob, etiquetas))
    assert metricas["matriz_confusion"]["defectuosas_escapadas"] == 2
    assert metricas["recall_defectuosas"] == 0.99
