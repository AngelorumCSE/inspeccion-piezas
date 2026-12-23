"""Las figuras del README.

La licencia de las fotos (CC BY-NC-ND) no permite publicarlas modificadas. Por eso salen tal
cual, y los mapas Grad-CAM van al lado y no encima.
"""

import cv2
import matplotlib

matplotlib.use("Agg")  # guarda las figuras en un archivo, sin abrir ninguna ventana
import matplotlib.pyplot as plt  # noqa: E402

from entrenamiento.comun import INFORMES  # noqa: E402

NOMBRES = {"cnn": "CNN de referencia", "resnet18": "ResNet18 preentrenada"}


def foto_gris(ruta):
    return cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)


def cuadricula(filas: list, ruta) -> None:
    """Dibuja filas de dos imágenes, cada una con su título. Las fotos, que van de 0 a 255,
    salen en gris. Los mapas Grad-CAM, que van de 0 a 1, en colores."""
    figura, ejes = plt.subplots(len(filas), 2, figsize=(5.2, 2.9 * len(filas)), squeeze=False)
    for ejes_de_la_fila, fila in zip(ejes, filas, strict=True):
        for eje, (imagen, titulo) in zip(ejes_de_la_fila, fila, strict=True):
            es_foto = imagen.dtype == "uint8"
            eje.imshow(
                imagen, cmap="gray" if es_foto else "jet", vmin=0, vmax=255 if es_foto else 1
            )
            eje.set_title(titulo, fontsize=8, loc="left")
            eje.set_xticks([])
            eje.set_yticks([])
    figura.tight_layout()
    figura.savefig(ruta, dpi=110)
    plt.close(figura)


def curvas(resultado: dict) -> None:
    """La pérdida de cada red época a época, para ver cuándo deja de mejorar."""
    figura, ejes = plt.subplots(1, 2, figsize=(10, 3.6))
    for eje, (clave, nombre) in zip(ejes, NOMBRES.items(), strict=True):
        historial = resultado[clave]["historial"]
        epocas = [h["epoca"] for h in historial]
        eje.plot(epocas, [h["entrenamiento"] for h in historial], "o-", label="entrenamiento")
        eje.plot(epocas, [h["validacion"] for h in historial], "o-", label="validación")
        eje.axvline(resultado[clave]["mejor_epoca"], color="gray", ls="--", lw=1)
        # En gris, las épocas en las que solo se entrena la capa nueva
        primera_fase = sum(h["fase"] == "capa nueva" for h in historial)
        if primera_fase:
            eje.axvspan(0.5, primera_fase + 0.5, color="#eeeeee", zorder=0)
            eje.text(1, 0.02, "solo la capa nueva", transform=eje.get_xaxis_transform(), fontsize=8)
        eje.set_title(nombre)
        eje.set_xlabel("época (la línea discontinua marca la que se guarda)")
        eje.grid(alpha=0.3)
    ejes[0].set_ylabel("pérdida (entropía cruzada binaria)")
    ejes[0].legend()
    figura.tight_layout()
    figura.savefig(INFORMES / "curvas.png", dpi=120)
    plt.close(figura)
