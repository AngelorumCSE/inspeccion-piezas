"""Entrena con PyTorch la CNN de referencia y la ResNet18.

Aprende con las fotos de «entrenamiento» de informes/particion.csv y elige la mejor época
con las de «validacion». Las de «prueba» no se tocan aquí: las usa evaluar.py una sola vez.

Las dos redes devuelven un único número (logit); la probabilidad de que la pieza sea
defectuosa es sigmoide(logit). Se entrenan con BCEWithLogitsLoss y Adam, en lotes de 32,
y se guarda la época con menor pérdida de validación. Si deja de mejorar, se para.

    python -m entrenamiento.entrenar

En un Mac con chip M1 tarda unos minutos (usa la GPU con «mps»). En Colab, con «cuda».
"""

import random
import time

import numpy as np
import torch
import torchvision
from torch import nn

from entrenamiento.comun import MODELOS, SEMILLA, guardar_json, leer_particion
from inspeccion.preparar import DESVIACION, MEDIA, decodificar, normalizar

LOTE = 32


def dispositivo() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")  # la GPU de los Mac con chip de Apple
    return torch.device("cpu")


def fijar_semillas(semilla: int = SEMILLA) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def cargar(parte: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Las fotos de una parte, preparadas con la misma función que usa la API."""
    filas = [f for f in leer_particion() if f["parte"] == parte]
    fotos = np.stack([normalizar(decodificar(f["ruta"].read_bytes())) for f in filas])
    etiquetas = np.array([f["etiqueta"] for f in filas], dtype=np.float32)
    return torch.from_numpy(fotos), torch.from_numpy(etiquetas)


# --- Las dos redes ---------------------------------------------------------------------------


class CNNPequena(nn.Module):
    """Modelo de referencia: cuatro bloques de convolución, como la cnn_aumentada del
    proyecto de dígitos, pero con entrada de 3x224x224 y una sola salida. Se entrena desde
    cero, así que sirve para ver cuánto aporta partir de una red preentrenada."""

    def __init__(self):
        super().__init__()

        def bloque(entrada: int, salida: int) -> list[nn.Module]:
            return [
                nn.Conv2d(entrada, salida, 3, padding=1),
                nn.BatchNorm2d(salida),
                nn.ReLU(),
                nn.MaxPool2d(2),  # la mitad de alto y de ancho
            ]

        self.caracteristicas = nn.Sequential(
            *bloque(3, 16), *bloque(16, 32), *bloque(32, 64), *bloque(64, 128)
        )  # 224 -> 14
        self.clasificador = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # media de cada uno de los 128 mapas
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.clasificador(self.caracteristicas(x))


def crear_modelo(nombre: str, preentrenada: bool = True) -> nn.Module:
    """«cnn» (la de referencia) o «resnet18», con una sola salida."""
    if nombre == "cnn":
        return CNNPequena()
    if nombre == "resnet18":
        pesos = torchvision.models.ResNet18_Weights.DEFAULT if preentrenada else None
        modelo = torchvision.models.resnet18(weights=pesos)  # aprendida con ImageNet
        modelo.fc = nn.Linear(modelo.fc.in_features, 1)  # un logit: defectuosa o no
        return modelo
    raise ValueError(f"Modelo desconocido: {nombre}")


# --- Aumento de datos ------------------------------------------------------------------------


def aumentar(lote: torch.Tensor, generador: torch.Generator) -> torch.Tensor:
    """Espejos, giros de 90 grados y cambios de brillo, sobre el tensor ya preparado y
    solo al entrenar. La pieza es redonda y se fotografía desde arriba, así que girada o
    en espejo sigue siendo una foto posible."""
    media = torch.as_tensor(MEDIA, device=lote.device).view(1, 3, 1, 1)
    desviacion = torch.as_tensor(DESVIACION, device=lote.device).view(1, 3, 1, 1)
    salida = []
    for foto in lote:
        giros = int(torch.randint(4, (1,), generator=generador))
        foto = torch.rot90(foto, giros, dims=(1, 2))
        if torch.rand(1, generator=generador) < 0.5:
            foto = torch.flip(foto, dims=(2,))
        salida.append(foto)
    lote = torch.stack(salida)
    # Brillo: se deshace la normalización, se multiplica y se vuelve a normalizar
    brillo = (0.8 + 0.4 * torch.rand(len(lote), 1, 1, 1, generator=generador)).to(lote.device)
    pixeles = ((lote * desviacion + media) * brillo).clamp(0, 1)
    return (pixeles - media) / desviacion


# --- Entrenamiento ---------------------------------------------------------------------------


def pasada(modelo, fotos, etiquetas, disp, optimizador=None, generador=None) -> float:
    """Una época: con optimizador entrena (barajando y aumentando); sin él, solo mide.
    Devuelve la pérdida media."""
    perdida_fn = nn.BCEWithLogitsLoss(reduction="sum")
    entrenando = optimizador is not None
    modelo.train(entrenando)
    orden = (
        torch.randperm(len(fotos), generator=generador) if entrenando else torch.arange(len(fotos))
    )
    total = 0.0
    with torch.set_grad_enabled(entrenando):
        for inicio in range(0, len(fotos), LOTE):
            indices = orden[inicio : inicio + LOTE]
            x, y = fotos[indices].to(disp), etiquetas[indices].to(disp)
            if entrenando:
                x = aumentar(x, generador)
            perdida = perdida_fn(modelo(x).squeeze(1), y)
            if entrenando:
                optimizador.zero_grad()
                (perdida / len(indices)).backward()
                optimizador.step()
            total += perdida.detach().item()
    return total / len(fotos)


# Fases de cada red: (épocas como mucho, tasa de aprendizaje, qué se entrena)
FASES = {
    # La ResNet18 primero ajusta solo la capa nueva, con el resto congelado, y después toda
    # la red con una tasa más baja, para no estropear lo que aprendió con ImageNet
    "resnet18": [(3, 1e-3, "capa nueva"), (10, 1e-4, "toda la red")],
    "cnn": [(100, 1e-3, "toda la red")],
}
# Épocas sin mejorar antes de parar. La CNN empieza de cero y su pérdida de validación va
# a saltos: con 3 se paraba en la séptima época sin haber aprendido casi nada (ver README)
PACIENCIA = {"resnet18": 3, "cnn": 10}


def entrenar(nombre: str, datos: dict, disp: torch.device) -> dict:
    fijar_semillas()
    generador = torch.Generator().manual_seed(SEMILLA)
    modelo = crear_modelo(nombre).to(disp)
    historial, mejor = [], {"perdida": float("inf"), "epoca": 0}
    for epocas, tasa, que in FASES[nombre]:
        for nombre_param, parametro in modelo.named_parameters():
            parametro.requires_grad = que == "toda la red" or nombre_param.startswith("fc.")
        entrenables = [p for p in modelo.parameters() if p.requires_grad]
        optimizador = torch.optim.Adam(entrenables, lr=tasa)
        sin_mejorar = 0
        for _ in range(epocas):
            inicio = time.time()
            p_ent = pasada(modelo, *datos["entrenamiento"], disp, optimizador, generador)
            p_val = pasada(modelo, *datos["validacion"], disp)
            historial.append(
                {
                    "epoca": len(historial) + 1,
                    "fase": que,
                    "entrenamiento": p_ent,
                    "validacion": p_val,
                }
            )
            segundos = time.time() - inicio
            print(
                f"{nombre} época {len(historial):2d} ({que}): pérdida {p_ent:.4f}, "
                f"validación {p_val:.4f} ({segundos:.0f} s)"
            )
            if p_val < mejor["perdida"]:
                mejor = {"perdida": p_val, "epoca": len(historial)}
                torch.save(modelo.state_dict(), MODELOS / f"{nombre}.pt")
                sin_mejorar = 0
            else:
                sin_mejorar += 1
                if sin_mejorar >= PACIENCIA[nombre]:
                    break
    return {
        "historial": historial,
        "mejor_epoca": mejor["epoca"],
        "mejor_perdida_validacion": mejor["perdida"],
    }


def main() -> None:
    disp = dispositivo()
    print(f"Entrenando en {disp}")
    datos = {parte: cargar(parte) for parte in ("entrenamiento", "validacion")}
    for parte, (fotos, etiquetas) in datos.items():
        print(f"{parte}: {len(fotos)} fotos, {int(etiquetas.sum())} defectuosas")
    MODELOS.mkdir(exist_ok=True)
    resultado = {nombre: entrenar(nombre, datos, disp) for nombre in ("cnn", "resnet18")}
    resultado["dispositivo"] = str(disp)
    guardar_json(resultado, "entrenamiento.json")
    from entrenamiento.graficas import curvas

    curvas(resultado)


if __name__ == "__main__":
    main()
