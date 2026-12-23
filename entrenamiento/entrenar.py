"""Entrena dos redes con PyTorch y guarda la mejor versión de cada una en modelos/.

- La CNN de referencia es pequeña y aprende desde cero. Sirve para comparar.
- La ResNet18 ya viene entrenada con ImageNet, un conjunto de más de un millón de fotos, y
  aquí se ajusta a las piezas. Es la que usa la API.

Aprenden con las fotos de entrenamiento, y las de validación dicen en qué época les va mejor.
Las de prueba no se tocan hasta evaluar.py.

Tarda unos 4 minutos en un MacBook Pro con M1 Pro.

    python -m entrenamiento.entrenar
"""

import numpy as np
import torch
import torchvision
from torch import nn

from entrenamiento.comun import MODELOS, SEMILLA, guardar_json, leer_particion
from entrenamiento.graficas import curvas
from inspeccion.preparar import DESVIACION, MEDIA, preparar

LOTE = 32  # cuántas fotos ve la red antes de cada corrección

# Las fases de entrenamiento de cada red: épocas como mucho, tasa de aprendizaje y qué se
# entrena. La ResNet18 tiene dos. Primero aprende solo la capa nueva, y después toda la red,
# pero más despacio, para que no olvide lo que aprendió con ImageNet.
FASES = {
    "cnn": [(100, 1e-3, "toda la red")],
    "resnet18": [(3, 1e-3, "capa nueva"), (10, 1e-4, "toda la red")],
}
# Cuántas épocas seguidas se esperan sin que mejore antes de parar. La CNN necesita más
# paciencia, porque al empezar de cero su pérdida da muchos saltos.
PACIENCIA = {"cnn": 10, "resnet18": 3}


def dispositivo() -> torch.device:
    """La tarjeta gráfica si la hay, que es mucho más rápida, y si no, el procesador."""
    if torch.cuda.is_available():
        return torch.device("cuda")  # las de NVIDIA
    if torch.backends.mps.is_available():
        return torch.device("mps")  # la de los Mac con chip de Apple
    return torch.device("cpu")


def cargar(parte: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Las fotos de una parte y sus etiquetas, preparadas igual que en la API."""
    filas = leer_particion(parte)
    fotos = np.concatenate([preparar(fila["ruta"].read_bytes()) for fila in filas])
    etiquetas = np.array([fila["etiqueta"] for fila in filas], dtype=np.float32)
    return torch.from_numpy(fotos), torch.from_numpy(etiquetas)


# --- Las dos redes ---------------------------------------------------------------------------
# Las dos devuelven un solo número por foto, el logit. Cuanto más alto, más segura está la red
# de que la pieza es defectuosa.


class CNNPequena(nn.Module):
    """La red de referencia: cuatro bloques de convolución y una capa final."""

    def __init__(self):
        super().__init__()

        def bloque(entrada: int, salida: int) -> list[nn.Module]:
            return [
                nn.Conv2d(entrada, salida, 3, padding=1),  # busca patrones en la foto
                nn.BatchNorm2d(salida),  # mantiene los números en un rango estable
                nn.ReLU(),
                nn.MaxPool2d(2),  # reduce la foto a la mitad
            ]

        # La foto pasa de 224 x 224 a 14 x 14, y los canales, de 3 a 128
        self.caracteristicas = nn.Sequential(
            *bloque(3, 16), *bloque(16, 32), *bloque(32, 64), *bloque(64, 128)
        )
        self.clasificador = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # deja un número por canal: su media
            nn.Flatten(),
            nn.Dropout(0.3),  # apaga el 30 % al azar, para que no memorice
            nn.Linear(128, 1),  # y de esos 128 números saca el logit
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.clasificador(self.caracteristicas(x))


def crear_red(nombre: str, preentrenada: bool = True) -> nn.Module:
    if nombre == "cnn":
        return CNNPequena()
    pesos = torchvision.models.ResNet18_Weights.DEFAULT if preentrenada else None
    red = torchvision.models.resnet18(weights=pesos)
    # La última capa distinguía las 1.000 clases de ImageNet. Se cambia por una con un número
    red.fc = nn.Linear(red.fc.in_features, 1)
    return red


# --- Entrenamiento ---------------------------------------------------------------------------


def aumentar(fotos: torch.Tensor, azar: torch.Generator) -> torch.Tensor:
    """Cambia un poco cada foto para que la red no se las aprenda de memoria: la gira, a veces
    le da la vuelta como en un espejo, y la aclara u oscurece hasta un 20 %. La pieza es
    redonda y se fotografía desde arriba, así que girada sigue siendo una foto normal."""
    giradas = []
    for foto in fotos:
        foto = torch.rot90(foto, int(torch.randint(4, (1,), generator=azar)), dims=(1, 2))
        if torch.rand(1, generator=azar) < 0.5:
            foto = torch.flip(foto, dims=(2,))
        giradas.append(foto)
    fotos = torch.stack(giradas)

    # Las fotos llegan normalizadas. Para cambiar el brillo hay que deshacer la normalización,
    # multiplicar los píxeles y volver a normalizar.
    media = torch.from_numpy(MEDIA).to(fotos.device).view(1, 3, 1, 1)
    desviacion = torch.from_numpy(DESVIACION).to(fotos.device).view(1, 3, 1, 1)
    brillo = 0.8 + 0.4 * torch.rand(len(fotos), 1, 1, 1, generator=azar).to(fotos.device)
    pixeles = ((fotos * desviacion + media) * brillo).clamp(0, 1)
    return (pixeles - media) / desviacion


# Mide cuánto se equivoca la red. Es la pérdida habitual cuando hay dos clases, y recibe el
# logit directamente.
calcular_perdida = nn.BCEWithLogitsLoss()


def entrenar_epoca(red, fotos, etiquetas, disp, optimizador, azar) -> float:
    """La red ve una vez todas las fotos, en orden aleatorio, y se corrige tras cada lote.
    Devuelve la pérdida media."""
    red.train()
    total = 0.0
    for indices in torch.randperm(len(fotos), generator=azar).split(LOTE):
        x = aumentar(fotos[indices].to(disp), azar)
        y = etiquetas[indices].to(disp)
        perdida = calcular_perdida(red(x).squeeze(1), y)
        optimizador.zero_grad()  # borra las correcciones del lote anterior
        perdida.backward()  # calcula cómo corregir cada peso
        optimizador.step()  # y los corrige
        total += perdida.item() * len(indices)
    return total / len(fotos)


@torch.no_grad()
def medir_perdida(red, fotos, etiquetas, disp) -> float:
    """La pérdida media con unas fotos, sin que la red aprenda de ellas."""
    red.eval()
    total = 0.0
    for x, y in zip(fotos.split(LOTE), etiquetas.split(LOTE), strict=True):
        total += calcular_perdida(red(x.to(disp)).squeeze(1), y.to(disp)).item() * len(y)
    return total / len(fotos)


def entrenar(nombre: str, entrenamiento: tuple, validacion: tuple, disp: torch.device) -> dict:
    """Entrena una red y guarda en modelos/ la época con menor pérdida de validación."""
    torch.manual_seed(SEMILLA)
    azar = torch.Generator().manual_seed(SEMILLA)
    red = crear_red(nombre).to(disp)
    historial = []
    mejor_perdida, mejor_epoca = float("inf"), 0

    for epocas, tasa, que_se_entrena in FASES[nombre]:
        # En la primera fase de la ResNet18 solo aprende la capa nueva, que se llama «fc»
        for capa, pesos in red.named_parameters():
            pesos.requires_grad = que_se_entrena == "toda la red" or capa.startswith("fc.")
        optimizador = torch.optim.Adam([p for p in red.parameters() if p.requires_grad], lr=tasa)

        sin_mejorar = 0
        for _ in range(epocas):
            perdida = entrenar_epoca(red, *entrenamiento, disp, optimizador, azar)
            perdida_validacion = medir_perdida(red, *validacion, disp)
            epoca = len(historial) + 1
            historial.append(
                {
                    "epoca": epoca,
                    "fase": que_se_entrena,
                    "entrenamiento": perdida,
                    "validacion": perdida_validacion,
                }
            )
            print(f"{nombre}, época {epoca}: {perdida:.4f}, validación {perdida_validacion:.4f}")

            if perdida_validacion < mejor_perdida:
                mejor_perdida, mejor_epoca = perdida_validacion, epoca
                torch.save(red.state_dict(), MODELOS / f"{nombre}.pt")
                sin_mejorar = 0
            else:
                sin_mejorar += 1
                if sin_mejorar == PACIENCIA[nombre]:
                    break

    return {
        "historial": historial,
        "mejor_epoca": mejor_epoca,
        "mejor_perdida_validacion": mejor_perdida,
    }


def main() -> None:
    disp = dispositivo()
    print(f"Entrenando en {disp}")
    entrenamiento, validacion = cargar("entrenamiento"), cargar("validacion")
    resultado = {nombre: entrenar(nombre, entrenamiento, validacion, disp) for nombre in FASES}
    resultado["dispositivo"] = str(disp)
    guardar_json(resultado, "entrenamiento.json")
    curvas(resultado)


if __name__ == "__main__":
    main()
