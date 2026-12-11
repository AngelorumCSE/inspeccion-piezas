"""Rutas y lecturas que comparten los scripts de entrenamiento."""

import csv
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos"
INFORMES = RAIZ / "informes"
MODELOS = RAIZ / "modelos"

# Las dos carpetas del conjunto (ver descargar.py)
ORIGINALES = DATOS / "casting_512x512"  # 1.300 fotos de 512x512, sin aumentar
AUMENTADAS = DATOS / "casting_data"  # 7.348 fotos de 300x300, ya aumentadas y partidas

# Etiquetas: 1 para las defectuosas, que son las que hay que encontrar
CLASES = {"ok_front": 0, "def_front": 1}

PARTICION = INFORMES / "particion.csv"
SEMILLA = 2026


def fotos(carpeta: Path) -> list[tuple[Path, int]]:
    """Las fotos de una carpeta con subcarpetas def_front y ok_front, con su etiqueta."""
    return [
        (ruta, etiqueta)
        for clase, etiqueta in CLASES.items()
        for ruta in sorted((carpeta / clase).glob("*.jpeg"))
    ]


def leer_particion() -> list[dict]:
    """Las filas de informes/particion.csv: archivo, clase, etiqueta, grupo y parte."""
    with PARTICION.open(encoding="utf-8") as archivo:
        filas = list(csv.DictReader(archivo))
    for fila in filas:
        fila["etiqueta"] = int(fila["etiqueta"])
        fila["ruta"] = ORIGINALES / fila["clase"] / fila["archivo"]
    return filas


def guardar_json(datos: dict, nombre: str) -> None:
    """Guarda un diccionario en informes/, legible y con tildes."""
    INFORMES.mkdir(exist_ok=True)
    texto = json.dumps(datos, ensure_ascii=False, indent=2) + "\n"
    (INFORMES / nombre).write_text(texto, encoding="utf-8")
