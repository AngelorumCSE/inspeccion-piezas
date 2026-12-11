"""Reparte las 1.300 fotos originales en entrenamiento, validación y prueba, sin fuga.

No se usa la partición que trae el conjunto (casting_data) porque sus fotos ya vienen
aumentadas y la prueba tiene copias de fotos de entrenamiento (ver fuga.py y el README).

Las fotos de un mismo grupo (la misma foto o la misma pieza fotografiada dos veces) caen
siempre del mismo lado, y cada parte conserva la proporción de defectuosas y correctas:
StratifiedGroupKFold hace las dos cosas a la vez. Primero aparta un 20 % para prueba y
después, de lo que queda, otro 20 % para validación. La semilla es fija, así que la
partición sale siempre igual. Se guarda en informes/particion.csv.

    python -m entrenamiento.particion
"""

import csv
from collections import Counter

from sklearn.model_selection import StratifiedGroupKFold

from entrenamiento.comun import DATOS, INFORMES, PARTICION, SEMILLA


def apartar_un_quinto(indices: list[int], filas: list[dict]) -> tuple[list[int], list[int]]:
    """Separa una quinta parte de las filas indicadas, por grupos y estratificada."""
    pliegues = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    etiquetas = [filas[i]["etiqueta"] for i in indices]
    grupos = [filas[i]["grupo"] for i in indices]
    resto, quinto = next(pliegues.split(indices, etiquetas, grupos))
    return [indices[i] for i in resto], [indices[i] for i in quinto]


def main() -> None:
    with (DATOS / "grupos.csv").open(encoding="utf-8") as archivo:
        filas = list(csv.DictReader(archivo))
    resto, prueba = apartar_un_quinto(list(range(len(filas))), filas)
    entrenamiento, validacion = apartar_un_quinto(resto, filas)
    for parte, indices in (
        ("entrenamiento", entrenamiento),
        ("validacion", validacion),
        ("prueba", prueba),
    ):
        for i in indices:
            filas[i]["parte"] = parte

    INFORMES.mkdir(exist_ok=True)
    with PARTICION.open("w", encoding="utf-8", newline="") as archivo:
        columnas = ["archivo", "clase", "etiqueta", "grupo", "parte"]
        escritor = csv.DictWriter(archivo, fieldnames=columnas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(sorted(filas, key=lambda f: (f["parte"], f["clase"], f["archivo"])))
    for parte in ("entrenamiento", "validacion", "prueba"):
        cuenta = Counter(f["clase"] for f in filas if f["parte"] == parte)
        total = cuenta["def_front"] + cuenta["ok_front"]
        defectuosas, correctas = cuenta["def_front"], cuenta["ok_front"]
        print(f"{parte:14s} {total:4d} fotos: {defectuosas} defectuosas, {correctas} correctas")
    # Comprobación: ningún grupo está en dos partes
    partes_por_grupo: dict[str, set] = {}
    for f in filas:
        partes_por_grupo.setdefault(f["grupo"], set()).add(f["parte"])
    assert all(len(p) == 1 for p in partes_por_grupo.values()), "un grupo ha caído en dos partes"


if __name__ == "__main__":
    main()
