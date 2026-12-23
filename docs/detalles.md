# Más detalle

Lo que no cabe en el [README](../README.md).

- [Las fotos](#las-fotos)
- [La fuga de datos](#la-fuga-de-datos)
- [El entrenamiento](#el-entrenamiento)
- [El umbral](#el-umbral)
- [La pieza que se escapa](#la-pieza-que-se-escapa)
- [La API](#la-api)
- [Límites](#límites)
- [Volver a entrenar](#volver-a-entrenar)
- [Las pruebas](#las-pruebas)

## Las fotos

El conjunto se llama
[«casting product image data for quality inspection»](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)
y lo publicó Ravirajsinh Dabhi en Kaggle. Son fotos en gris de impulsores de bomba sumergible, hechas
desde arriba y siempre con la misma luz. Trae dos carpetas:

| Carpeta | Fotos | Qué son |
|---|---|---|
| `casting_512x512` | 1.300: 781 defectuosas y 519 correctas | las originales |
| `casting_data` | 7.348, ya repartidas: 6.633 para entrenar y 715 para probar | copias giradas, movidas o ampliadas de las originales |

La licencia deja compartirlas sin cambiarlas, citando al autor y sin ganar dinero. Por eso no están en el
repositorio, salvo seis de ejemplo, y en las figuras el mapa de calor va al lado de la foto y no encima.

## La fuga de datos

Si las copias se hicieron antes de repartir, en la prueba hay fotos que la red ya ha visto al entrenar.
Había que comprobarlo antes de empezar.

**Primer intento.** Resumí cada foto en una huella de 64 bits (dHash) y comparé las huellas. No sirvió.
Encontraba copias, pero también daba por iguales 5.547 parejas de una pieza defectuosa y una correcta, que
por fuerza son distintas. Todas las fotos son de la misma clase de pieza, centrada y con la misma luz, y
64 bits no dan para separarlas. Ese código ya no está aquí, pero se puede ver
[en el historial](https://github.com/AngelorumCSE/inspeccion-piezas/blob/2b42f2b/entrenamiento/duplicados.py).

**Lo que funcionó.** ORB, un método de OpenCV, busca detalles fáciles de reconocer, como una marca o una
rebaba, y cuenta cuántos comparten dos fotos aunque una esté girada o ampliada. Así, de 100 fotos de
prueba elegidas al azar, 99 compartían 60 detalles o más con alguna de entrenamiento. Estas dos, 179 y 152:

<img src="../informes/fuga_oficial.png" width="400" alt="Dos fotos de prueba junto a su copia en entrenamiento, con los detalles que comparten: 179 y 152">

El 60 no es un número a ojo. Una pieza defectuosa y una correcta nunca son la misma, y la pareja de ese
tipo que más se parece comparte 56:

<img src="../informes/fuga_originales.png" width="480" alt="Arriba, dos fotos de la misma pieza. Abajo, una defectuosa y una correcta que comparten 56 detalles">

Con ese límite, las 1.300 fotos originales salen de 361 piezas, y ningún grupo mezcla defectuosas con
correctas. Cada grupo va entero a una de las tres partes, y en todas hay la misma proporción de
defectuosas:

| Parte | Para qué | Defectuosas | Correctas |
|---|---|---:|---:|
| Entrenamiento | que la red aprenda | 500 | 332 |
| Validación | elegir cuándo parar y el umbral | 125 | 83 |
| Prueba | medir, una sola vez y al final | 156 | 104 |

El reparto está en [`particion.csv`](../informes/particion.csv) y los números, en
[`fuga.json`](../informes/fuga.json).

## El entrenamiento

**La ResNet18 aprende en dos fases.** Primero solo la última capa, que es nueva, con el resto congelado.
Después toda la red, pero diez veces más despacio, para que no olvide lo que ya sabía.

**Las fotos cambian un poco cada vez.** Se giran, se les da la vuelta y se aclaran u oscurecen, para que
la red no se las aprenda de memoria. La pieza es redonda, así que girada sigue siendo una foto normal.

**Se guarda la mejor época, no la última.** Es la que menos se equivoca con las fotos de validación. En
la ResNet18 fue la 11 y en la red sencilla, la 60:

<img src="../informes/curvas.png" width="800" alt="Cuánto se equivoca cada red en cada época, con las fotos de entrenamiento y con las de validación">

La red sencilla va a saltos, algo normal cuando se empieza de cero con 832 fotos. Al principio la paraba
si pasaba tres épocas sin mejorar, y se quedaba en la séptima sin haber aprendido casi nada. Ahora le dejo
diez.

**La foto se prepara en un solo sitio.** El entrenamiento y la API usan la misma función. Si cada uno lo
hiciera por su cuenta y algo no coincidiera, como el orden de los colores, la API fallaría sin dar ningún
error.

## El umbral

Es 0,9929, y llama la atención lo alto que está. La regla es quedarse con el más alto que encuentra al
menos el 99 % de las defectuosas de validación. Son 125, así que se puede escapar una. La red les da a casi
todas una probabilidad altísima, y la segunda más baja es 0,9929.

Se elige con las fotos de validación y no se vuelve a tocar. Moverlo después de ver el resultado de la
prueba sería hacer trampa.

## La pieza que se escapa

Es `cast_def_0_1139.jpeg`. Tiene un agujerito en el borde, arriba a la izquierda, y la red le da 0,9912, a
menos de dos milésimas del umbral. El mapa de calor enseña que mira a otro lado:

<img src="../informes/gradcam_fallos.png" width="480" alt="La pieza que se escapa y su mapa de calor, con la zona roja abajo a la derecha, lejos del agujero">

Lo que dijo la red de cada foto de prueba está en
[`predicciones_prueba.csv`](../informes/predicciones_prueba.csv), y todas las medidas, en
[`metricas.json`](../informes/metricas.json).

## La API

```bash
curl -F "foto=@ejemplos/cast_def_0_5978.jpeg" https://inspeccion-piezas.vercel.app/api/v1/inspeccionar
```

```json
{"resultado": "defectuosa", "probabilidad_defecto": 0.9996, "umbral": 0.9929}
```

Si el archivo no es una imagen contesta con un error 400, y si pasa de 4 MB, con un 413. En
[/docs](https://inspeccion-piezas.vercel.app/docs) se puede probar desde el navegador.

## Límites

- La red solo sabe de esta pieza, vista desde arriba y con esta luz. Si se le enseña otra cosa contesta con
  la misma seguridad, porque no tiene forma de decir «esto no es un impulsor».
- 260 fotos son pocas. Con 155 de 156, lo que se puede asegurar es que encuentra entre el 96,5 % y el
  99,9 % de las defectuosas (intervalo de confianza del 95 %).
- Puede quedar alguna pieza repetida que se fotografió desde un ángulo muy distinto. Si la hay, el
  resultado está algo inflado.

## Volver a entrenar

```bash
make instalar-todo   # además, PyTorch
make datos           # descarga las fotos, busca las repetidas y las reparte: unos 5 minutos
make entrenar        # entrena las dos redes, las mide y exporta la ResNet18: unos 4 minutos
```

Son los tiempos de un MacBook Pro con M1 Pro. La descarga son 100 MB y no pide cuenta de Kaggle. Al
exportar la red a ONNX se comprueba que contesta lo mismo que en PyTorch.

En un Mac con el Python de python.org, la descarga de la ResNet18 puede fallar con
`CERTIFICATE_VERIFY_FAILED`. Se arregla ejecutando una vez «Install Certificates.command», que está en la
carpeta de Python dentro de Aplicaciones.

## Las pruebas

Usan la red de verdad: le mandan las seis fotos de ejemplo, un archivo que no es una foto, otro vacío y
otro demasiado grande. En cada cambio, GitHub las pasa y después construye la imagen de Docker, la arranca
y le manda las fotos de ejemplo para ver si acierta. Las del entrenamiento necesitan PyTorch y se saltan si
no está instalado.
