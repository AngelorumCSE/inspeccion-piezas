"""Carpetas y funciones pequeñas que comparten los demás scripts."""

import csv
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos"
INFORMES = RAIZ / "informes"
MODELOS = RAIZ / "modelos"

# Las dos carpetas que trae el conjunto de Kaggle
ORIGINALES = DATOS / "casting_512x512"  # las 1.300 fotos originales
AUMENTADAS = DATOS / "casting_data"  # 7.348 copias giradas y ampliadas, ya repartidas

# El 1 es para las defectuosas, porque son las que hay que encontrar
CLASES = {"ok_front": 0, "def_front": 1}

PARTICION = INFORMES / "particion.csv"
SEMILLA = 2026  # con una semilla fija, lo que se hace al azar sale siempre igual


def fotos(carpeta: Path) -> list[tuple[Path, int]]:
    """Las fotos de una carpeta, cada una con su etiqueta (0 correcta, 1 defectuosa)."""
    return [
        (ruta, etiqueta)
        for clase, etiqueta in CLASES.items()
        for ruta in sorted((carpeta / clase).glob("*.jpeg"))
    ]


def leer_particion(parte: str) -> list[dict]:
    """Las fotos de una parte: «entrenamiento», «validacion» o «prueba»."""
    with PARTICION.open(encoding="utf-8") as archivo:
        filas = [fila for fila in csv.DictReader(archivo) if fila["parte"] == parte]
    for fila in filas:
        fila["etiqueta"] = int(fila["etiqueta"])
        fila["ruta"] = ORIGINALES / fila["clase"] / fila["archivo"]
    return filas


def guardar_json(datos: dict, nombre: str) -> None:
    texto = json.dumps(datos, ensure_ascii=False, indent=2) + "\n"
    (INFORMES / nombre).write_text(texto, encoding="utf-8")
