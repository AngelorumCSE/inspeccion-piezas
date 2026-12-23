"""Elige el umbral de cada red y mide cómo le va con las fotos de prueba.

La red da una probabilidad, y hace falta un umbral para decidir desde dónde se da una pieza
por defectuosa. Se elige con las fotos de validación. Las de prueba se usan una sola vez, con
el umbral ya decidido, para que el resultado sea de fiar.

Deja en informes/ las métricas (la API lee de ahí el umbral), lo que ha dicho la ResNet18 de
cada foto de prueba y los mapas Grad-CAM, que enseñan en qué parte de la foto se fija.

    python -m entrenamiento.evaluar
"""

from collections import Counter

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
from sklearn.metrics import roc_auc_score

from entrenamiento.comun import INFORMES, MODELOS, guardar_json, leer_particion
from entrenamiento.entrenar import cargar, crear_red, dispositivo
from entrenamiento.graficas import NOMBRES, cuadricula, foto_gris


def abrir(nombre: str, disp: torch.device) -> torch.nn.Module:
    """Carga una de las redes que ha guardado entrenar.py."""
    red = crear_red(nombre, preentrenada=False)
    red.load_state_dict(torch.load(MODELOS / f"{nombre}.pt", map_location="cpu"))
    return red.to(disp).eval()


@torch.no_grad()
def probabilidades(red, fotos: torch.Tensor, disp: torch.device) -> np.ndarray:
    """La probabilidad de defecto de cada foto. Van de 64 en 64 para no llenar la memoria."""
    logits = torch.cat([red(lote.to(disp)).cpu() for lote in fotos.split(64)])
    return torch.sigmoid(logits).squeeze(1).numpy()


def elegir_umbral(prob: np.ndarray, etiquetas: np.ndarray) -> float:
    """El umbral más alto que detecta al menos el 99 % de las defectuosas. Dejar pasar una
    pieza mala cuesta más que revisar a mano una buena, y por eso se exige tanto."""
    defectuosas = np.sort(prob[etiquetas == 1])  # de menos a más probabilidad
    se_pueden_escapar = int(len(defectuosas) * 0.01)
    return float(defectuosas[se_pueden_escapar])


def medir(prob: np.ndarray, etiquetas: np.ndarray, umbral: float) -> dict:
    """Cuenta los aciertos y los fallos, y saca de ahí las métricas."""
    dice_defectuosa, es_defectuosa = prob >= umbral, etiquetas == 1
    detectadas = int((dice_defectuosa & es_defectuosa).sum())
    escapadas = int((~dice_defectuosa & es_defectuosa).sum())
    falsas_alarmas = int((dice_defectuosa & ~es_defectuosa).sum())
    aceptadas = int((~dice_defectuosa & ~es_defectuosa).sum())
    return {
        "matriz_confusion": {
            "defectuosas_detectadas": detectadas,
            "defectuosas_escapadas": escapadas,
            "correctas_marcadas": falsas_alarmas,
            "correctas_aceptadas": aceptadas,
        },
        # De todas las defectuosas, cuántas encuentra
        "recall_defectuosas": round(detectadas / (detectadas + escapadas), 4),
        # De todas las que da por defectuosas, cuántas lo son
        "precision_defectuosas": round(detectadas / (detectadas + falsas_alarmas), 4),
        "exactitud": round((detectadas + aceptadas) / len(etiquetas), 4),
        # Si ordena bien las piezas, sin contar con el umbral. Un 1 es perfecto
        "auc_roc": round(float(roc_auc_score(etiquetas, prob)), 4),
    }


def guardar_predicciones(filas: list[dict], prob: np.ndarray, umbral: float) -> None:
    with (INFORMES / "predicciones_prueba.csv").open("w", encoding="utf-8") as archivo:
        archivo.write("archivo,clase,probabilidad_defecto,resultado\n")
        for fila, p in zip(filas, prob, strict=True):
            resultado = "defectuosa" if p >= umbral else "correcta"
            archivo.write(f"{fila['archivo']},{fila['clase']},{p:.4f},{resultado}\n")


def dibujar_gradcam(red, fotos: torch.Tensor, filas: list, prob: np.ndarray, umbral: float) -> None:
    """Dibuja dónde mira la ResNet18 en tres aciertos y en todos los fallos."""
    dice = np.where(prob >= umbral, "defectuosa", "correcta")
    es = np.array(["defectuosa" if fila["etiqueta"] else "correcta" for fila in filas])
    de_menos_a_mas = np.argsort(prob)
    defectuosas = [i for i in de_menos_a_mas[::-1] if dice[i] == es[i] == "defectuosa"][:2]
    correctas = [i for i in de_menos_a_mas if dice[i] == es[i] == "correcta"][:1]
    fallos = np.flatnonzero(dice != es)

    red = red.cpu()
    # Grad-CAM mira la última capa de convolución: ahí la red ya ha reunido lo que ha visto en
    # la foto, y todavía se sabe en qué zona estaba
    with GradCAM(model=red, target_layers=[red.layer4[-1]]) as cam:
        for nombre, elegidas in (("aciertos", defectuosas + correctas), ("fallos", fallos)):
            if len(elegidas) == 0:
                continue
            decisiones = [BinaryClassifierOutputTarget(int(prob[i] >= umbral)) for i in elegidas]
            mapas = cam(input_tensor=fotos[elegidas], targets=decisiones)
            dibujos = []
            for i, mapa in zip(elegidas, mapas, strict=True):
                con_coma = f"{prob[i]:.4f}".replace(".", ",")
                titulo = (
                    f"{filas[i]['archivo']}\nes {es[i]}; la red dice {dice[i]}\n"
                    f"probabilidad de defecto: {con_coma}"
                )
                dibujos.append([(foto_gris(filas[i]["ruta"]), titulo), (mapa, "dónde mira la red")])
            cuadricula(dibujos, INFORMES / f"gradcam_{nombre}.png")


def main() -> None:
    disp = dispositivo()
    partes = ("entrenamiento", "validacion", "prueba")
    filas = {parte: leer_particion(parte) for parte in partes}
    cuenta = {parte: Counter(fila["clase"] for fila in filas[parte]) for parte in partes}
    resultado = {
        "criterio_del_umbral": "el más alto que detecta al menos el 99 % de las defectuosas "
        "de validación",
        "fotos": {
            parte: {"defectuosas": c["def_front"], "correctas": c["ok_front"]}
            for parte, c in cuenta.items()
        },
        "modelos": {},
    }

    validacion, etiquetas_validacion = cargar("validacion")
    prueba, etiquetas_prueba = cargar("prueba")
    for nombre in ("cnn", "resnet18"):
        red = abrir(nombre, disp)
        prob_validacion = probabilidades(red, validacion, disp)
        prob_prueba = probabilidades(red, prueba, disp)
        umbral = elegir_umbral(prob_validacion, etiquetas_validacion.numpy())
        metricas = {
            "nombre": NOMBRES[nombre],
            "umbral": round(umbral, 4),
            "validacion": medir(prob_validacion, etiquetas_validacion.numpy(), umbral),
            "prueba": medir(prob_prueba, etiquetas_prueba.numpy(), umbral),
        }
        resultado["modelos"][nombre] = metricas
        print(f"{NOMBRES[nombre]}, umbral {umbral:.4f}: {metricas['prueba']}")

    # Al salir del bucle quedan las variables de la ResNet18, que es la que usa la API
    resultado["umbral"] = round(umbral, 4)
    guardar_json(resultado, "metricas.json")
    guardar_predicciones(filas["prueba"], prob_prueba, umbral)
    dibujar_gradcam(red, prueba, filas["prueba"], prob_prueba, umbral)


if __name__ == "__main__":
    main()
