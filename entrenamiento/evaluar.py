"""Elige el umbral con validación, mide en prueba y dibuja los mapas Grad-CAM.

El umbral es el más alto con el que se detecta al menos el 99 % de las piezas defectuosas
de validación: dejar pasar una pieza mala cuesta más que revisar a mano una buena. Se elige
con validación y no con prueba, para que la medida final siga siendo independiente. Con el
umbral ya fijo, se mide en prueba una sola vez.

Guarda informes/metricas.json (lo lee también la API), informes/predicciones_prueba.csv y
las figuras de Grad-CAM.

    python -m entrenamiento.evaluar
"""

from collections import Counter

import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
from sklearn.metrics import roc_auc_score

from entrenamiento.comun import INFORMES, MODELOS, guardar_json, leer_particion
from entrenamiento.entrenar import cargar, crear_modelo, dispositivo
from entrenamiento.graficas import NOMBRES, gradcam

RECALL_MINIMO = 0.99


def abrir(nombre: str, disp: torch.device) -> torch.nn.Module:
    modelo = crear_modelo(nombre, preentrenada=False)
    modelo.load_state_dict(torch.load(MODELOS / f"{nombre}.pt", map_location="cpu"))
    return modelo.to(disp).eval()


@torch.no_grad()
def probabilidades(modelo, fotos: torch.Tensor, disp: torch.device) -> np.ndarray:
    """Probabilidad de defecto de cada foto: sigmoide del logit."""
    salidas = [
        torch.sigmoid(modelo(fotos[i : i + 64].to(disp))).cpu() for i in range(0, len(fotos), 64)
    ]
    return torch.cat(salidas).squeeze(1).numpy()


def elegir_umbral(prob: np.ndarray, etiquetas: np.ndarray) -> float:
    """El umbral más alto con el que se detectan al menos el 99 % de las defectuosas."""
    defectuosas = np.sort(prob[etiquetas == 1])
    se_pueden_escapar = int(np.floor(len(defectuosas) * (1 - RECALL_MINIMO)))
    return float(defectuosas[se_pueden_escapar])


def medir(prob: np.ndarray, etiquetas: np.ndarray, umbral: float) -> dict:
    """Matriz de confusión y métricas de las defectuosas (la clase que hay que encontrar)."""
    prediccion = prob >= umbral
    vp = int((prediccion & (etiquetas == 1)).sum())  # defectuosas detectadas
    fn = int((~prediccion & (etiquetas == 1)).sum())  # defectuosas que se escapan
    fp = int((prediccion & (etiquetas == 0)).sum())  # correctas que se mandan a revisar
    vn = int((~prediccion & (etiquetas == 0)).sum())
    return {
        "matriz_confusion": {
            "defectuosas_detectadas": vp,
            "defectuosas_escapadas": fn,
            "correctas_marcadas": fp,
            "correctas_aceptadas": vn,
        },
        "recall_defectuosas": round(vp / (vp + fn), 4),
        "precision_defectuosas": round(vp / (vp + fp), 4) if vp + fp else 0.0,
        "exactitud": round((vp + vn) / len(etiquetas), 4),
        "auc_roc": round(float(roc_auc_score(etiquetas, prob)), 4),
    }


def mapas_gradcam(
    modelo, fotos: torch.Tensor, filas: list[dict], prob: np.ndarray, umbral: float
) -> None:
    """Grad-CAM de la ResNet18 con su última capa convolucional (layer4[-1]): tres aciertos
    y todos los fallos de prueba. Muestra las zonas que más pesan en la decisión tomada."""
    etiquetas = np.array([f["etiqueta"] for f in filas])
    prediccion = (prob >= umbral).astype(int)
    aciertos = np.flatnonzero(prediccion == etiquetas)
    # Dos defectuosas bien detectadas (las más claras) y una correcta
    defectuosas = [i for i in aciertos[np.argsort(-prob[aciertos])] if etiquetas[i] == 1][:2]
    correctas = [i for i in aciertos[np.argsort(prob[aciertos])] if etiquetas[i] == 0][:1]
    fallos = list(np.flatnonzero(prediccion != etiquetas))
    modelo = modelo.cpu()  # Grad-CAM necesita gradientes; en CPU es más sencillo y basta
    with GradCAM(model=modelo, target_layers=[modelo.layer4[-1]]) as cam:
        for nombre, indices in (("aciertos", defectuosas + correctas), ("fallos", fallos)):
            if not indices:
                continue
            objetivos = [BinaryClassifierOutputTarget(int(prediccion[i])) for i in indices]
            mapas = cam(input_tensor=fotos[indices], targets=objetivos)
            casos = []
            for i, mapa in zip(indices, mapas, strict=True):
                real = "defectuosa" if etiquetas[i] else "correcta"
                dicho = "defectuosa" if prediccion[i] else "correcta"
                foto = cv2.imread(str(filas[i]["ruta"]), cv2.IMREAD_GRAYSCALE)  # tal cual
                probabilidad = f"{prob[i]:.4f}".replace(".", ",")
                titulo = (
                    f"{filas[i]['archivo']}\nes {real}; la red dice {dicho}\n"
                    f"probabilidad de defecto: {probabilidad}"
                )
                casos.append({"foto": foto, "mapa": mapa, "titulo": titulo})
            gradcam(casos, INFORMES / f"gradcam_{nombre}.png")
    print(f"Grad-CAM: {len(defectuosas) + len(correctas)} aciertos y {len(fallos)} fallos")


def main() -> None:
    disp = dispositivo()
    filas = leer_particion()
    cuenta = Counter((f["parte"], f["clase"]) for f in filas)
    datos = {parte: cargar(parte) for parte in ("validacion", "prueba")}
    resultado = {
        "criterio_del_umbral": (
            f"el más alto que detecta al menos el {RECALL_MINIMO * 100:.0f} % "
            "de las defectuosas de validación"
        ),
        "fotos": {
            parte: {
                "defectuosas": cuenta[(parte, "def_front")],
                "correctas": cuenta[(parte, "ok_front")],
            }
            for parte in ("entrenamiento", "validacion", "prueba")
        },
        "modelos": {},
    }
    for nombre in ("cnn", "resnet18"):
        modelo = abrir(nombre, disp)
        prob = {parte: probabilidades(modelo, fotos, disp) for parte, (fotos, _) in datos.items()}
        etiquetas = {parte: e.numpy().astype(int) for parte, (_, e) in datos.items()}
        umbral = elegir_umbral(prob["validacion"], etiquetas["validacion"])
        resultado["modelos"][nombre] = {
            "nombre": NOMBRES[nombre],
            "umbral": round(umbral, 4),
            "validacion": medir(prob["validacion"], etiquetas["validacion"], umbral),
            "prueba": medir(prob["prueba"], etiquetas["prueba"], umbral),
        }
        print(f"{NOMBRES[nombre]}: umbral {umbral:.4f}")
        print(f"  prueba: {resultado['modelos'][nombre]['prueba']}")
        if nombre == "resnet18":
            resultado["umbral"] = round(umbral, 4)  # el de la API
            prueba = [f for f in filas if f["parte"] == "prueba"]
            with (INFORMES / "predicciones_prueba.csv").open("w", encoding="utf-8") as archivo:
                archivo.write("archivo,clase,probabilidad_defecto,resultado\n")
                for fila, p in zip(prueba, prob["prueba"], strict=True):
                    dicho = "defectuosa" if p >= umbral else "correcta"
                    archivo.write(f"{fila['archivo']},{fila['clase']},{p:.4f},{dicho}\n")
            mapas_gradcam(modelo, datos["prueba"][0], prueba, prob["prueba"], umbral)
    guardar_json(resultado, "metricas.json")


if __name__ == "__main__":
    main()
