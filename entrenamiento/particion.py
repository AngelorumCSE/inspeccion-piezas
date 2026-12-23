"""Reparte las 1.300 fotos originales: 60 % entrenamiento, 20 % validación y 20 % prueba.

Las fotos de una misma pieza (los grupos que forma fuga.py) van siempre juntas a la misma
parte, y en las tres hay la misma proporción de defectuosas. De las dos cosas se encarga
StratifiedGroupKFold, de scikit-learn. El reparto queda en informes/particion.csv.

    python -m entrenamiento.particion
"""

import csv
from collections import Counter

from sklearn.model_selection import StratifiedGroupKFold

from entrenamiento.comun import DATOS, PARTICION, SEMILLA


def apartar_un_quinto(filas: list[dict]) -> tuple[list[dict], list[dict]]:
    """Separa una quinta parte de las fotos. Devuelve el resto y el quinto."""
    # StratifiedGroupKFold divide las fotos en cinco partes, y aquí se usa la primera
    cinco_partes = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    etiquetas = [fila["etiqueta"] for fila in filas]
    grupos = [fila["grupo"] for fila in filas]
    resto, quinto = next(cinco_partes.split(filas, etiquetas, grupos))
    return [filas[i] for i in resto], [filas[i] for i in quinto]


def main() -> None:
    with (DATOS / "grupos.csv").open(encoding="utf-8") as archivo:
        filas = list(csv.DictReader(archivo))

    # Primero se aparta un 20 % para prueba. De lo que queda, otro 20 % para validación.
    resto, prueba = apartar_un_quinto(filas)
    entrenamiento, validacion = apartar_un_quinto(resto)
    partes = {"entrenamiento": entrenamiento, "validacion": validacion, "prueba": prueba}
    for parte, suyas in partes.items():
        for fila in suyas:
            fila["parte"] = parte
        cuenta = Counter(fila["clase"] for fila in suyas)
        print(f"{parte}: {cuenta['def_front']} defectuosas y {cuenta['ok_front']} correctas")

    # Comprueba que ninguna pieza ha caído en dos partes
    grupos = [{fila["grupo"] for fila in suyas} for suyas in partes.values()]
    assert sum(len(g) for g in grupos) == len(set().union(*grupos)), "hay un grupo partido"

    with PARTICION.open("w", encoding="utf-8", newline="") as archivo:
        columnas = ["archivo", "clase", "etiqueta", "grupo", "parte"]
        escritor = csv.DictWriter(archivo, columnas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(sorted(filas, key=lambda f: (f["parte"], f["clase"], f["archivo"])))


if __name__ == "__main__":
    main()
