"""Busca fotos casi iguales a los dos lados de una partición (fuga de datos).

Si la misma foto, o una copia girada, está en entrenamiento y en prueba, la prueba mide en
parte si el modelo se acuerda de esa foto, y el resultado sale inflado.

Mira dos cosas y guarda los números en informes/fuga.json:

1. La partición que trae el conjunto (casting_data, fotos de 300x300). Según su descripción
   en Kaggle, esas fotos ya vienen aumentadas (giradas, desplazadas, ampliadas) a partir de
   1.300 originales. Si se aumentaron antes de partirlas, la prueba tiene copias de fotos
   de entrenamiento.
2. Las 1.300 fotos originales (casting_512x512), entre ellas. Las que son la misma pieza
   fotografiada varias veces se agrupan en datos/grupos.csv para que particion.py reparta
   grupos enteros. Los grupos se encadenan: si A se parece a B y B a C, las tres van juntas.

Primero se prueba la huella de 64 bits (dHash), comparando también los giros de 90 grados y
el espejo. Después, los puntos ORB, que sí distinguen unas fotos de otras (ver duplicados.py).
Las parejas que encuentra quedan dibujadas en datos/revision/ para mirarlas a ojo.

El umbral de ORB sale de las parejas de una foto defectuosa y una correcta. Esas son por
fuerza piezas distintas, así que lo que compartan es lo que pueden llegar a compartir dos
piezas distintas, y el umbral tiene que quedar por encima.

    python -m entrenamiento.fuga
"""

import os
import random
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
from entrenamiento.graficas import fotos_en_pareja
from inspeccion.duplicados import huella, puntos, puntos_en_comun

LADO = 300  # las originales se reducen al tamaño de las de casting_data
UMBRAL_BITS = 5  # dHash: hasta aquí, la misma foto
# ORB: desde aquí, la misma pieza. Como todas las piezas son iguales y salen en el mismo
# sitio de la foto, dos distintas llegan a compartir 40 o 50 puntos, pero ninguna pareja de
# una defectuosa y una correcta llega a 60 (fuga.json guarda la que más comparte).
UMBRAL_PUNTOS = 60
MUESTRA_OFICIAL = 100  # fotos de prueba de casting_data que se comparan con todo entrenamiento


def tal_cual(ruta) -> np.ndarray:
    """La foto sin tocar, para las figuras del README."""
    return cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)


def leer_gris(ruta) -> np.ndarray:
    foto = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(foto, (LADO, LADO), interpolation=cv2.INTER_AREA)


def giros_y_espejo(foto: np.ndarray) -> list[np.ndarray]:
    """La foto y sus tres giros de 90 grados, y lo mismo en espejo: 8 variantes."""
    salida = []
    for base in (foto, cv2.flip(foto, 1)):
        salida.append(base)
        for giro in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
            salida.append(cv2.rotate(base, giro))
    return salida


# --- Huella de 64 bits ----------------------------------------------------------------------


def huellas_minimas(consultas: list, referencia: list, misma_lista: bool = False) -> np.ndarray:
    """Para cada foto de consultas, la menor distancia en bits a una de referencia, probando
    sus 8 variantes. Con misma_lista, una foto no se compara consigo misma."""
    ref = np.array([huella(leer_gris(r)) for r in referencia], dtype=np.uint64)
    minimas = []
    for i, ruta in enumerate(consultas):
        variantes = np.array([huella(v) for v in giros_y_espejo(leer_gris(ruta))], np.uint64)
        bits = np.bitwise_count(variantes[:, None] ^ ref[None, :]).min(axis=0)
        if misma_lista:
            bits[i] = 64
        minimas.append(int(bits.min()))
    return np.array(minimas)


def gemelas_cruzadas(lista: list) -> int:
    """Parejas de una defectuosa y una correcta que dHash da por gemelas. Son piezas
    distintas por fuerza, así que cada una es un error de la huella."""
    correctas = np.array([huella(leer_gris(r)) for r, e in lista if e == 0], dtype=np.uint64)
    total = 0
    for ruta in (r for r, e in lista if e == 1):
        variantes = np.array([huella(v) for v in giros_y_espejo(leer_gris(ruta))], np.uint64)
        bits = np.bitwise_count(variantes[:, None] ^ correctas[None, :]).min(axis=0)
        total += int((bits <= UMBRAL_BITS).sum())
    return total


# --- Puntos ORB, repartidos entre varios procesos -------------------------------------------

_referencia: list = []


def _iniciar(referencia: list) -> None:
    global _referencia
    _referencia = referencia


def _mejor_pareja(consulta: list) -> tuple[int, int]:
    """La foto de referencia con más puntos en común con alguna variante de la consulta."""
    mejor, indice = 0, -1
    for j, otra in enumerate(_referencia):
        comunes = max(puntos_en_comun(variante, otra) for variante in consulta)
        if comunes > mejor:
            mejor, indice = comunes, j
    return mejor, indice


def _parejas_desde(i: int) -> list[tuple[int, int, int]]:
    """Las fotos posteriores a la i que comparten al menos 10 puntos con ella."""
    salida = []
    for j in range(i + 1, len(_referencia)):
        comunes = puntos_en_comun(_referencia[i], _referencia[j])
        if comunes >= 10:
            salida.append((i, j, comunes))
    return salida


def repartir(funcion, tareas, referencia: list) -> list:
    with ProcessPoolExecutor(os.cpu_count(), initializer=_iniciar, initargs=(referencia,)) as p:
        return list(p.map(funcion, tareas, chunksize=4))


def tramos(valores, cortes: dict) -> dict:
    valores = np.asarray(valores)
    return {k: int(((valores >= a) & (valores <= b)).sum()) for k, (a, b) in cortes.items()}


TRAMOS_PUNTOS = {
    "menos de 25": (0, 24),
    f"de 25 a {UMBRAL_PUNTOS - 1}": (25, UMBRAL_PUNTOS - 1),
    f"{UMBRAL_PUNTOS} o más": (UMBRAL_PUNTOS, 10**6),
}


def dibujar_parejas(parejas: list, nombre: str) -> None:
    """Hoja con hasta 12 parejas de fotos, una al lado de otra, para mirarlas a ojo."""
    casillas = []
    for a, b, texto in parejas[:12]:
        pareja = cv2.cvtColor(
            np.hstack([cv2.resize(leer_gris(r), (160, 160)) for r in (a, b)]), cv2.COLOR_GRAY2BGR
        )
        cv2.putText(pareja, texto, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        casillas.append(pareja)
    if not casillas:
        return
    while len(casillas) % 3:
        casillas.append(np.zeros_like(casillas[0]))
    filas = [np.hstack(casillas[i : i + 3]) for i in range(0, len(casillas), 3)]
    (DATOS / "revision").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DATOS / "revision" / f"{nombre}.jpg"), np.vstack(filas))


def particion_oficial() -> dict:
    """¿Tienen las fotos de prueba de casting_data una copia en entrenamiento?"""
    entrenamiento = [r for r, _ in fotos(AUMENTADAS / "train")]
    prueba = [r for r, _ in fotos(AUMENTADAS / "test")]
    bits = huellas_minimas(prueba, entrenamiento)
    print(f"dHash: {int((bits <= UMBRAL_BITS).sum())} de {len(prueba)} con gemela")

    # Con ORB, una muestra: comparar las 715 con las 6.633 llevaría horas
    muestra = random.Random(SEMILLA).sample(prueba, MUESTRA_OFICIAL)
    referencia = [puntos(leer_gris(r)) for r in entrenamiento]
    consultas = [[puntos(leer_gris(r)), puntos(cv2.flip(leer_gris(r), 1))] for r in muestra]
    mejores = repartir(_mejor_pareja, consultas, referencia)
    comunes = [m for m, _ in mejores]
    copias = sum(m >= UMBRAL_PUNTOS for m in comunes)
    print(f"ORB: {copias} de {len(muestra)} fotos de prueba con copia en entrenamiento")
    dibujar_parejas(
        [(r, entrenamiento[j], f"{m} puntos") for r, (m, j) in zip(muestra, mejores, strict=True)],
        "oficial_prueba_y_su_pareja",
    )
    # Para el README: dos fotos de prueba junto a su copia en entrenamiento
    ejemplos = [(r, entrenamiento[j], m) for r, (m, j) in zip(muestra, mejores, strict=True)]
    fotos_en_pareja(
        [
            {
                "fotos": [tal_cual(a), tal_cual(b)],
                "titulos": [f"prueba: {a.name}", f"entrenamiento: {b.name}\n{m} puntos en común"],
            }
            for a, b, m in [e for e in ejemplos if e[2] >= UMBRAL_PUNTOS][:2]
        ],
        INFORMES / "fuga_oficial.png",
    )
    return {
        "fotos_de_entrenamiento": len(entrenamiento),
        "fotos_de_prueba": len(prueba),
        "dhash_fotos_de_prueba_con_gemela": int((bits <= UMBRAL_BITS).sum()),
        "orb_fotos_de_prueba_revisadas": len(muestra),
        "orb_fotos_de_prueba_con_copia_en_entrenamiento": copias,
        "orb_puntos_en_comun_con_la_mas_parecida": tramos(comunes, TRAMOS_PUNTOS),
    }


def originales() -> dict:
    """Agrupa las originales que son la misma pieza y guarda el grupo de cada una en
    datos/grupos.csv, que es lo que lee particion.py."""
    lista = fotos(ORIGINALES)
    rutas = [r for r, _ in lista]
    bits = huellas_minimas(rutas, rutas, misma_lista=True)
    print(f"dHash: {int((bits <= UMBRAL_BITS).sum())} de {len(rutas)} con alguna gemela")

    referencia = [puntos(leer_gris(r)) for r in rutas]
    parejas = [p for lote in repartir(_parejas_desde, range(len(rutas)), referencia) for p in lote]
    with (DATOS / "parejas_orb.csv").open("w", encoding="utf-8") as archivo:
        archivo.write("i,j,puntos\n")
        archivo.writelines(f"{i},{j},{c}\n" for i, j, c in parejas)
    padre = list(range(len(rutas)))  # unión-búsqueda: cada foto apunta a la cabeza de su grupo

    def cabeza(i: int) -> int:
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i, j, comunes in parejas:
        if comunes >= UMBRAL_PUNTOS:
            padre[cabeza(i)] = cabeza(j)
    grupos = [cabeza(i) for i in range(len(rutas))]
    miembros: dict[int, list[int]] = {}
    for i, g in enumerate(grupos):
        miembros.setdefault(g, []).append(i)
    juntos = [m for m in miembros.values() if len(m) > 1]
    mezclados = [m for m in juntos if len({lista[i][1] for i in m}) > 1]

    with (DATOS / "grupos.csv").open("w", encoding="utf-8") as archivo:
        archivo.write("archivo,clase,etiqueta,grupo\n")
        for (ruta, etiqueta), grupo in zip(lista, grupos, strict=True):
            archivo.write(f"{ruta.name},{ruta.parent.name},{etiqueta},{grupo}\n")

    # Una defectuosa y una correcta son piezas distintas: su máximo marca el techo del azar
    cruzadas = [p for p in parejas if lista[p[0]][1] != lista[p[1]][1]]
    techo = max(c for _, _, c in cruzadas)
    # Para mirar a ojo: las parejas que se agrupan por poco y las cruzadas que más comparten
    justas = sorted((p for p in parejas if p[2] >= UMBRAL_PUNTOS), key=lambda p: p[2])
    cruzadas.sort(key=lambda p: -p[2])
    for nombre, elegidas in (("misma_pieza_por_poco", justas), ("defectuosa_y_correcta", cruzadas)):
        dibujar_parejas(
            [(rutas[i], rutas[j], f"{c} puntos") for i, j, c in elegidas], f"originales_{nombre}"
        )
    # Para el README: la pareja que más comparte y la cruzada que más comparte
    i, j, c = max(parejas, key=lambda p: p[2])
    k, m, d = cruzadas[0]
    fotos_en_pareja(
        [
            {
                "fotos": [tal_cual(rutas[i]), tal_cual(rutas[j])],
                "titulos": [rutas[i].name, f"{rutas[j].name}\nla misma pieza: {c} puntos en común"],
            },
            {
                "fotos": [tal_cual(rutas[k]), tal_cual(rutas[m])],
                "titulos": [
                    rutas[k].name,
                    f"{rutas[m].name}\npiezas distintas: {d} puntos en común",
                ],
            },
        ],
        INFORMES / "fuga_originales.png",
    )
    resultado = {
        "fotos": len(rutas),
        "dhash_fotos_con_alguna_gemela": int((bits <= UMBRAL_BITS).sum()),
        "dhash_parejas_de_una_defectuosa_y_una_correcta_gemelas": gemelas_cruzadas(lista),
        "orb_maximo_entre_una_defectuosa_y_una_correcta": techo,
        "orb_parejas_de_la_misma_pieza": sum(c >= UMBRAL_PUNTOS for _, _, c in parejas),
        "grupos_de_mas_de_una_foto": len(juntos),
        "fotos_en_esos_grupos": sum(len(m) for m in juntos),
        "grupos_con_las_dos_etiquetas": len(mezclados),
    }
    print(f"ORB: {resultado}")
    return resultado


def main() -> None:
    guardar_json(
        {
            "umbral_dhash_bits": UMBRAL_BITS,
            "umbral_orb_puntos": UMBRAL_PUNTOS,
            "particion_oficial_casting_data": particion_oficial(),
            "originales_casting_512x512": originales(),
        },
        "fuga.json",
    )


if __name__ == "__main__":
    main()
