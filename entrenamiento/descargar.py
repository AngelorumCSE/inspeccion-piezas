"""Descarga las fotos de Kaggle a la carpeta datos/. Son unos 100 MB.

El conjunto es «casting product image data for quality inspection», de Ravirajsinh Dabhi.
Es público, así que no hace falta tener cuenta en Kaggle.

    python -m entrenamiento.descargar
"""

import shutil
from pathlib import Path

import kagglehub

from entrenamiento.comun import AUMENTADAS, ORIGINALES, fotos

CONJUNTO = "ravirajsinh45/real-life-industrial-dataset-of-casting-product"


def main() -> None:
    descarga = Path(kagglehub.dataset_download(CONJUNTO))
    for carpeta in (ORIGINALES, AUMENTADAS):
        # En la descarga, cada carpeta viene metida dentro de otra con el mismo nombre
        shutil.copytree(descarga / carpeta.name / carpeta.name, carpeta, dirs_exist_ok=True)
    print(f"{len(fotos(ORIGINALES))} fotos originales")
    print(f"{len(fotos(AUMENTADAS / 'train'))} copias de entrenamiento")
    print(f"{len(fotos(AUMENTADAS / 'test'))} copias de prueba")


if __name__ == "__main__":
    main()
