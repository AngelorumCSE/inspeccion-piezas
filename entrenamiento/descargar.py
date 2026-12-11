"""Descarga el conjunto de datos de Kaggle en datos/.

Es «casting product image data for quality inspection», de Ravirajsinh Dabhi, con licencia
CC BY-NC-ND 4.0 (ver el README):
https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product

Como es público, kagglehub lo baja sin cuenta de Kaggle (unos 100 MB).

    python -m entrenamiento.descargar
"""

import shutil
from pathlib import Path

import kagglehub

from entrenamiento.comun import AUMENTADAS, DATOS, ORIGINALES

CONJUNTO = "ravirajsinh45/real-life-industrial-dataset-of-casting-product"


def main() -> None:
    origen = Path(kagglehub.dataset_download(CONJUNTO))
    # Dentro del zip cada carpeta viene repetida: casting_data/casting_data/train...
    for destino in (ORIGINALES, AUMENTADAS):
        shutil.copytree(origen / destino.name / destino.name, destino, dirs_exist_ok=True)
    for carpeta in sorted(DATOS.glob("**/*_front")):
        print(f"{len(list(carpeta.glob('*.jpeg'))):5d} fotos en {carpeta.relative_to(DATOS)}")


if __name__ == "__main__":
    main()
