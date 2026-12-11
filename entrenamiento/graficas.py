"""Figuras del README: parejas de fotos, curvas de pérdida y mapas Grad-CAM.

Las fotos del conjunto tienen licencia CC BY-NC-ND, que no permite publicarlas modificadas.
Por eso salen siempre tal cual, sin nada dibujado encima.
"""

from itertools import pairwise

import matplotlib

matplotlib.use("Agg")  # sin ventana: solo se guardan archivos
import matplotlib.pyplot as plt  # noqa: E402

from entrenamiento.comun import INFORMES  # noqa: E402

NOMBRES = {"cnn": "CNN de referencia", "resnet18": "ResNet18 preentrenada"}


def curvas(resultado: dict) -> None:
    """Pérdida de entrenamiento y de validación por época, una gráfica por red."""
    figura, ejes = plt.subplots(1, 2, figsize=(10, 3.6))
    for eje, (clave, nombre) in zip(ejes, NOMBRES.items(), strict=True):
        historial = resultado[clave]["historial"]
        epocas = [h["epoca"] for h in historial]
        eje.plot(epocas, [h["entrenamiento"] for h in historial], "o-", label="entrenamiento")
        eje.plot(epocas, [h["validacion"] for h in historial], "o-", label="validación")
        eje.axvline(resultado[clave]["mejor_epoca"], color="gray", ls="--", lw=1)
        cambios = [h["epoca"] for a, h in pairwise(historial) if a["fase"] != h["fase"]]
        for epoca in cambios:
            eje.axvspan(0.5, epoca - 0.5, color="#eeeeee", zorder=0)
            eje.text(1, 0.02, "solo la capa nueva", transform=eje.get_xaxis_transform(), fontsize=8)
        eje.set_title(nombre)
        eje.set_xlabel("época (la línea discontinua marca la que se guarda)")
        eje.grid(alpha=0.3)
    ejes[0].set_ylabel("pérdida (entropía cruzada binaria)")
    ejes[0].legend()
    figura.tight_layout()
    figura.savefig(INFORMES / "curvas.png", dpi=120)
    plt.close(figura)


def fotos_en_pareja(casos: list[dict], ruta) -> None:
    """Cada caso en una fila: dos fotos, una al lado de otra, con su título."""
    figura, ejes = plt.subplots(len(casos), 2, figsize=(5.2, 2.9 * len(casos)), squeeze=False)
    for fila, caso in zip(ejes, casos, strict=True):
        for eje, foto, titulo in zip(fila, caso["fotos"], caso["titulos"], strict=True):
            eje.imshow(foto, cmap="gray", vmin=0, vmax=255)
            eje.set_title(titulo, fontsize=8, loc="left")
            eje.set_xticks([])
            eje.set_yticks([])
    figura.tight_layout()
    figura.savefig(ruta, dpi=110)
    plt.close(figura)


def gradcam(casos: list[dict], ruta) -> None:
    """Cada caso en una fila: la foto tal cual y, al lado, el mapa Grad-CAM.

    El mapa va aparte y no encima de la foto porque la licencia de las fotos (CC BY-NC-ND)
    no permite publicarlas modificadas. Las dos mitades tienen el mismo encuadre: lo rojo
    del mapa corresponde a esa misma zona de la foto."""
    figura, ejes = plt.subplots(len(casos), 2, figsize=(5.2, 2.9 * len(casos)), squeeze=False)
    for (eje_foto, eje_mapa), caso in zip(ejes, casos, strict=True):
        eje_foto.imshow(caso["foto"], cmap="gray", vmin=0, vmax=255)
        eje_foto.set_title(caso["titulo"], fontsize=8, loc="left")
        eje_mapa.imshow(caso["mapa"], cmap="jet", vmin=0, vmax=1)
        eje_mapa.set_title("dónde mira la red", fontsize=8, loc="left")
        for eje in (eje_foto, eje_mapa):
            eje.set_xticks([])
            eje.set_yticks([])
    figura.tight_layout()
    figura.savefig(ruta, dpi=110)
    plt.close(figura)
