"""Busca fotos repetidas, para que ninguna esté a la vez en entrenamiento y en prueba.

Si la red ya ha visto una foto de prueba al entrenar, acertarla no tiene mérito, y el
resultado sale mejor de lo que es. A eso se le llama fuga de datos. Este script hace dos
cosas y guarda los números en informes/fuga.json:

1. Mira si la partición que trae el conjunto tiene fuga. La tiene: 99 de las 100 fotos de
   prueba revisadas son copias de una de entrenamiento.
2. Agrupa las 1.300 fotos originales que son de la misma pieza, para que particion.py pueda
   repartir los grupos enteros. Los guarda en datos/grupos.csv.

Tarda unos 5 minutos en un MacBook Pro con M1 Pro.

    python -m entrenamiento.fuga
"""

import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from entrenamiento.comun import (
    AUMENTADAS,
    DATOS,
    INFORMES,
    ORIGINALES,
    SEMILLA,
    fotos,
    guardar_json,
)
from entrenamiento.duplicados import puntos, puntos_en_comun
from entrenamiento.graficas import cuadricula, foto_gris

# Dos fotos son de la misma pieza si comparten 60 puntos o más. El número sale de comparar
# defectuosas con correctas, que por fuerza son piezas distintas. Las que más se parecen de esas
# comparten 56
UMBRAL_PUNTOS = 60


def leer(ruta) -> np.ndarray:
    """La foto en gris y a 300 x 300, el tamaño de las copias que trae el conjunto."""
    foto = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(foto, (300, 300), interpolation=cv2.INTER_AREA)


# --- Comparar todas con todas -------------------------------------------------------------------
# Son cientos de miles de parejas, así que el trabajo se reparte entre todos los núcleos del
# ordenador. Cada proceso guarda en «comparar_con» los puntos de todas las fotos, para no tener que
# mandárselos en cada tarea

comparar_con: list = []


def preparar_proceso(puntos_de_las_fotos: list) -> None:
    global comparar_con
    comparar_con = puntos_de_las_fotos


def repartir(funcion, tareas, puntos_de_las_fotos: list) -> list:
    """Ejecuta la función con cada tarea, repartidas entre los núcleos."""
    with ProcessPoolExecutor(
        initializer=preparar_proceso, initargs=(puntos_de_las_fotos,)
    ) as procesos:
        return list(procesos.map(funcion, tareas, chunksize=4))


def mas_parecida(foto_y_espejo: list) -> tuple[int, int]:
    """Cuál es la foto que más se parece a esta y cuántos puntos comparten. ORB reconoce los
    giros, pero no el espejo, y por eso se prueba con las dos versiones."""
    comunes = [
        max(puntos_en_comun(version, otra) for version in foto_y_espejo) for otra in comparar_con
    ]
    mejor = int(np.argmax(comunes))
    return mejor, comunes[mejor]


def parejas_de(i: int) -> list[tuple[int, int, int]]:
    """Las fotos que van después de la i y comparten puntos con ella. Con menos de 10 no se
    apuntan, porque eso lo comparte cualquiera."""
    parejas = [
        (i, j, puntos_en_comun(comparar_con[i], comparar_con[j]))
        for j in range(i + 1, len(comparar_con))
    ]
    return [pareja for pareja in parejas if pareja[2] >= 10]


# --- 1. La partición que trae el conjunto ----------------------------------------------------


def particion_oficial() -> dict:
    """Cuántas fotos de prueba tienen una copia en entrenamiento."""
    entrenamiento = [ruta for ruta, _ in fotos(AUMENTADAS / "train")]
    prueba = [ruta for ruta, _ in fotos(AUMENTADAS / "test")]

    # Se miran 100 fotos elegidas al azar. Con las 715 tardaría horas
    muestra = random.Random(SEMILLA).sample(prueba, 100)
    consultas = [[puntos(leer(ruta)), puntos(cv2.flip(leer(ruta), 1))] for ruta in muestra]
    mejores = repartir(mas_parecida, consultas, [puntos(leer(ruta)) for ruta in entrenamiento])
    copias = [
        (ruta, entrenamiento[mejor], comunes)
        for ruta, (mejor, comunes) in zip(muestra, mejores, strict=True)
        if comunes >= UMBRAL_PUNTOS
    ]
    print(f"{len(copias)} de {len(muestra)} fotos de prueba tienen una copia en entrenamiento")

    # Una figura con dos fotos de prueba, cada una junto a su copia
    cuadricula(
        [
            [
                (foto_gris(de_prueba), f"prueba: {de_prueba.name}"),
                (foto_gris(copia), f"entrenamiento: {copia.name}\n{comunes} puntos en común"),
            ]
            for de_prueba, copia, comunes in copias[:2]
        ],
        INFORMES / "fuga_oficial.png",
    )
    return {
        "fotos_de_entrenamiento": len(entrenamiento),
        "fotos_de_prueba": len(prueba),
        "fotos_de_prueba_revisadas": len(muestra),
        "con_copia_en_entrenamiento": len(copias),
    }


# --- 2. Las 1.300 fotos originales -----------------------------------------------------------


def agrupar(parejas: list, cuantas: int) -> np.ndarray:
    """El número de grupo de cada foto. Al principio cada una está sola en el suyo, y cada
    pareja de la misma pieza junta dos grupos. Así, si A va con B y B con C, van las tres."""
    grupos = np.arange(cuantas)
    for i, j, comunes in parejas:
        if comunes >= UMBRAL_PUNTOS:
            grupos[grupos == grupos[i]] = grupos[j]
    return grupos


def originales() -> dict:
    """Agrupa las fotos de la misma pieza y guarda los grupos en datos/grupos.csv."""
    lista = fotos(ORIGINALES)
    rutas = [ruta for ruta, _ in lista]
    etiquetas = [etiqueta for _, etiqueta in lista]

    por_foto = repartir(parejas_de, range(len(rutas)), [puntos(leer(ruta)) for ruta in rutas])
    parejas = [pareja for lote in por_foto for pareja in lote]
    grupos = agrupar(parejas, len(rutas)).tolist()
    with (DATOS / "grupos.csv").open("w", encoding="utf-8") as archivo:
        archivo.write("archivo,clase,etiqueta,grupo\n")
        for ruta, etiqueta, grupo in zip(rutas, etiquetas, grupos, strict=True):
            archivo.write(f"{ruta.name},{ruta.parent.name},{etiqueta},{grupo}\n")

    # Una defectuosa y una correcta nunca son la misma pieza. La pareja de este tipo que más
    # puntos comparte dice hasta dónde llega la casualidad, y el umbral va por encima.
    distintas = [(i, j, comunes) for i, j, comunes in parejas if etiquetas[i] != etiquetas[j]]
    piezas_distintas = max(distintas, key=lambda pareja: pareja[2])
    misma_pieza = max(parejas, key=lambda pareja: pareja[2])

    # La figura del README: esas dos parejas, para compararlas
    filas = []
    for (i, j, comunes), que_son in (
        (misma_pieza, "la misma pieza"),
        (piezas_distintas, "piezas distintas"),
    ):
        titulo = f"{rutas[j].name}\n{que_son}: {comunes} puntos en común"
        filas.append([(foto_gris(rutas[i]), rutas[i].name), (foto_gris(rutas[j]), titulo)])
    cuadricula(filas, INFORMES / "fuga_originales.png")

    # Si algún grupo mezclara defectuosas y correctas, el umbral estaría mal puesto
    con_defectuosas = {grupos[i] for i, etiqueta in enumerate(etiquetas) if etiqueta == 1}
    con_correctas = {grupos[i] for i, etiqueta in enumerate(etiquetas) if etiqueta == 0}

    resultado = {
        "fotos": len(rutas),
        "maximo_de_puntos_entre_una_defectuosa_y_una_correcta": piezas_distintas[2],
        "grupos": len(set(grupos)),
        "fotos_del_grupo_mas_grande": Counter(grupos).most_common(1)[0][1],
        "grupos_con_las_dos_etiquetas": len(con_defectuosas & con_correctas),
    }
    print(f"Originales: {resultado}")
    return resultado


def main() -> None:
    resultado = {
        "umbral_de_puntos": UMBRAL_PUNTOS,
        "particion_oficial_casting_data": particion_oficial(),
        "originales_casting_512x512": originales(),
    }
    guardar_json(resultado, "fuga.json")


if __name__ == "__main__":
    main()
