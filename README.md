# Detector de defectos en piezas de fundición

[![CI](https://github.com/AngelorumCSE/inspeccion-piezas/actions/workflows/ci.yml/badge.svg)](https://github.com/AngelorumCSE/inspeccion-piezas/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.32-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
[![Licencia MIT](https://img.shields.io/badge/licencia-MIT-green)](LICENSE)

Una red neuronal que mira la foto de una pieza de fundición y dice si tiene defectos. La
pieza es el impulsor de una bomba sumergible, fotografiado desde arriba. La red es una
ResNet18 ajustada con PyTorch sobre 1.300 fotos industriales reales. Después se guarda en
formato ONNX, y así la API, hecha con FastAPI, la usa sin tener PyTorch instalado.

La demo está en https://inspeccion-piezas.vercel.app: se sube una foto, o se pulsa en una de
las seis de ejemplo, y la API devuelve la probabilidad de que la pieza sea defectuosa. La
documentación de la API, desde la que también se puede probar, está en
https://inspeccion-piezas.vercel.app/docs.

> *English summary.* A defect detector for cast parts (submersible pump impellers). A ResNet18
> pretrained on ImageNet is fine-tuned with PyTorch on 1,300 real industrial photos, exported to
> ONNX and served by a FastAPI app that runs on ONNX Runtime and OpenCV, without PyTorch, both in
> Docker and on Vercel. Before training, the dataset's official split turned out to leak: its
> test photos are rotated or zoomed copies of training photos (99 out of 100 sampled), which
> ORB keypoints with RANSAC revealed after a perceptual hash proved useless on such uniform
> images. So the model is trained and tested on the original photos instead, split by groups
> of photos of the same part, with the grouping threshold calibrated on defective/good pairs,
> which are always different parts. The decision threshold is set on the validation set to
> catch at least 99 % of defective parts. On 260 unseen test photos the model finds 155 of 156
> defective parts with no false alarms, while a small CNN trained from scratch finds 154 with
> 19 false alarms. Grad-CAM maps show where the network looks. Tested with pytest, with a
> GitHub Actions pipeline that also runs the Docker image end to end.

## Resultados

Con 260 fotos de prueba que la red no había visto, de piezas que tampoco había visto (ver
[La fuga de datos de la partición oficial](#la-fuga-de-datos-de-la-partición-oficial)):

| | CNN de referencia | ResNet18 preentrenada |
|---|---:|---:|
| Defectuosas detectadas (recall) | 154 de 156 (98,7 %) | 155 de 156 (99,4 %) |
| Correctas mandadas a revisar | 19 de 104 | 0 de 104 |
| Precisión con las defectuosas | 89,0 % | 100 % |
| Exactitud | 91,9 % | 99,6 % |
| AUC ROC | 0,995 | 1,000 |
| Umbral, elegido con validación | 0,2331 | 0,9929 |

La CNN de referencia es una red pequeña que aprende desde cero. Está para comparar: la
ResNet18 ya viene entrenada con ImageNet, y así se ve cuánto se gana con eso. Las dos ordenan
bien las piezas (AUC por encima de 0,99), pero para detectar el 99 % de las defectuosas la CNN
tiene que mandar a revisar casi una de cada cinco correctas. La ResNet18, ninguna.

La única defectuosa que se escapa es `cast_def_0_1139.jpeg`. Tiene un agujerito en el borde,
arriba a la izquierda, y la red le da una probabilidad de defecto de 0,9912, a menos de dos
milésimas del umbral. Todas las correctas de prueba se quedan por debajo de 0,31, así que con
un umbral más bajo se habría detectado sin ninguna falsa alarma. Pero el umbral se fija antes
de mirar la prueba y no se toca después: ajustarlo a la vista del resultado sería hacer trampa
con la medida.

![Pérdida de entrenamiento y de validación por época de las dos redes](informes/curvas.png)

La pérdida de validación de la CNN va a saltos, algo habitual en una red que empieza de cero
con 832 fotos. Por eso se le dejan hasta 100 épocas y se para cuando lleva 10 sin mejorar. Con
3, como la ResNet18, se paraba en la séptima sin haber aprendido casi nada (pérdida de
validación de 0,54). Con 10, su mejor época es la 60, con 0,07. La mejor de la ResNet18 es la
11: tres ajustando solo la capa nueva y ocho con toda la red.

Todas las cifras salen de [informes/metricas.json](informes/metricas.json), que escribe
`evaluar.py` y lee la API, y la clase de cada foto de prueba según la red está en
[informes/predicciones_prueba.csv](informes/predicciones_prueba.csv).

## Cómo funciona

```mermaid
flowchart TD
    subgraph datos ["Datos"]
        direction LR
        K[("Kaggle<br>1.300 fotos originales")] --> F["fuga.py<br>fotos repetidas, con ORB"]
        F --> P["particion.py<br>grupos enteros, 60 / 20 / 20"]
    end
    subgraph modelo ["Modelo, con PyTorch"]
        direction LR
        E["entrenar.py<br>CNN y ResNet18"] --> V["evaluar.py<br>umbral, métricas y Grad-CAM"]
        V --> X["exportar.py<br>ONNX"]
    end
    subgraph servicio ["Servicio, sin PyTorch"]
        direction LR
        A["API en FastAPI<br>ONNX Runtime y OpenCV"] --> D["Docker"]
        A --> W["Vercel"]
    end
    datos --> modelo --> servicio
```

Los scripts de `entrenamiento/` se ejecutan en ese orden y cada uno deja sus resultados en
`informes/`. La API está en `src/inspeccion/` y solo necesita dos archivos: la red
(`modelos/piezas.onnx`) y las métricas, de donde saca el umbral (`informes/metricas.json`).

### Decisiones de diseño

**Las fotos se preparan en un solo sitio.** La función `preparar()` abre la foto con OpenCV,
la pasa a RGB, la reduce a 224 x 224 y la normaliza como en ImageNet. La usan el entrenamiento
y la API. Si cada uno lo hiciera por su cuenta y algo no coincidiera (el tamaño, el orden de los
colores), la API fallaría sin dar ningún error, y con buenas métricas en el entrenamiento.

**La API no lleva PyTorch.** ONNX Runtime ocupa mucho menos, y tanto la imagen de Docker como
la función de Vercel se quedan pequeñas. Al exportar la red se comprueba que PyTorch y ONNX
Runtime responden lo mismo: en 32 fotos de prueba, la mayor diferencia entre logits es de
6·10⁻⁵.

**La función que inspecciona es `def` y no `async def`.** La red ocupa la CPU mientras calcula.
En una función `async`, el servidor se quedaría parado hasta que terminase. Las funciones `def`
las ejecuta FastAPI en un hilo aparte, y mientras tanto puede atender a otros.

**La ResNet18 se entrena en dos fases.** Primero solo la última capa, que es nueva, con el
resto congelado. Después toda la red, con una tasa de aprendizaje diez veces menor para que no
olvide lo que aprendió con ImageNet. Mientras entrena, las fotos se giran, se voltean y cambian
de brillo. La pieza es redonda y se fotografía desde arriba, así que girada sigue siendo una
foto posible.

## Los datos

El conjunto es [«casting product image data for quality inspection»](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product),
de Ravirajsinh Dabhi, publicado en Kaggle con licencia
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/deed.es). Son fotos en
gris de impulsores de bomba sumergible, hechas desde arriba con una iluminación preparada para
que no cambie. En la descripción, el autor da las gracias a PILOT TECHNOCAST, de Shapar
(Rajkot, India), por dejarle trabajar en el problema. Trae dos carpetas:

| Carpeta | Fotos | Tamaño | Qué son |
|---|---|---|---|
| `casting_512x512` | 1.300: 781 defectuosas y 519 correctas | 512 x 512 | las originales |
| `casting_data` | 7.348, ya partidas: 6.633 de entrenamiento y 715 de prueba | 300 x 300 | copias aumentadas de las originales |

`python -m entrenamiento.descargar` lo baja con kagglehub, sin cuenta de Kaggle (unos 100 MB).

La licencia permite compartir las fotos sin modificarlas, citando al autor y sin fines
comerciales. Por eso el conjunto no está en el repositorio. Solo van seis fotos de prueba, tal
cual, en `ejemplos/` para la demo, y en las figuras de este README las fotos salen sin tocar,
con el mapa de Grad-CAM al lado y no encima.

## La fuga de datos de la partición oficial

El conjunto ya trae una partición hecha, la de `casting_data`. Según su descripción en Kaggle,
esas fotos son copias giradas, desplazadas o ampliadas de las 1.300 originales. Si las copias
se hicieron antes de repartir, en prueba hay fotos que la red ya ha visto al entrenar, y
acertarlas no tiene mérito. Eso es una fuga de datos, y había que comprobarlo antes de
entrenar. Lo hace `entrenamiento/fuga.py`.

La primera idea fue resumir cada foto en una huella de 64 bits (dHash) y comparar las huellas,
también con la foto girada y en espejo. Con estas fotos no sirve. Dice que 711 de las 715 de
prueba tienen una gemela en entrenamiento, sí, pero también da por gemelas 5.547 parejas de una
defectuosa y una correcta, que por fuerza son piezas distintas. Todas las fotos son de la misma
clase de pieza, centrada y con la misma luz, y 64 bits no dan para separarlas.

Lo que sí funciona es ORB, que busca detalles reconocibles en las dos fotos (una marca, una
rebaba) y permite contar cuántos coinciden aunque una esté girada, movida o ampliada. RANSAC
descarta las coincidencias que no encajan con ese giro. Comparadas así, 99 de 100 fotos de
prueba tomadas al azar comparten 60 puntos o más con alguna de entrenamiento. Son la misma
foto, girada o ampliada:

![Dos fotos de prueba de la partición oficial junto a su copia en entrenamiento](informes/fuga_oficial.png)

En esa prueba, un modelo que se aprendiera de memoria las fotos de entrenamiento sacaría muy
buena nota, así que este proyecto no la usa: entrena y mide con las 1.300 originales.

Pero las originales tampoco son 1.300 piezas distintas, porque muchas están fotografiadas
varias veces, movidas o giradas. Para saber cuántos puntos comparten dos fotos de la misma
pieza vuelven a servir las parejas de una defectuosa y una correcta. Son piezas distintas, y
la que más comparte llega a 56 puntos:

![Arriba, dos fotos de la misma pieza; abajo, una defectuosa y una correcta con 56 puntos en común](informes/fuga_originales.png)

Con el umbral en 60, las 1.300 fotos quedan en 361 grupos, el mayor de 20 fotos, y ningún
grupo mezcla defectuosas y correctas. `particion.py` reparte los grupos enteros con
`StratifiedGroupKFold`, de scikit-learn, que además mantiene en cada parte la misma proporción
de defectuosas.

| Parte | Fotos | Defectuosas | Correctas |
|---|---:|---:|---:|
| Entrenamiento | 832 | 500 | 332 |
| Validación | 208 | 125 | 83 |
| Prueba | 260 | 156 | 104 |

La partición, con el grupo de cada foto, está en
[informes/particion.csv](informes/particion.csv), y las cifras de la comprobación, en
[informes/fuga.json](informes/fuga.json).

## El umbral

La red da una probabilidad de defecto y hace falta un umbral para decidir. En una línea de
producción, dejar pasar una pieza mala cuesta más que revisar a mano una buena, así que el
umbral es el más alto que detecta al menos el 99 % de las defectuosas. Se elige con las fotos
de validación. Las de prueba se usan una sola vez, con el umbral ya fijo.

Con 125 defectuosas en validación, ese 1 % es una foto. La ResNet18 separa del todo las dos
clases en validación, de modo que la regla deja el umbral en la segunda defectuosa con menos
probabilidad, 0,9929, y por eso queda tan alto.

## Dónde mira la red

Grad-CAM marca las zonas de la foto que más pesan en la decisión de la ResNet18, a partir de
su última capa convolucional (`layer4`). En las dos defectuosas, el mapa se enciende sobre la
marca oscura del borde, que es el defecto. En la correcta se reparte por el centro de la pieza.

![Grad-CAM de dos defectuosas y una correcta bien clasificadas](informes/gradcam_aciertos.png)

En la defectuosa que se escapa, el mapa no se fija en el agujerito de arriba a la izquierda,
sino en la parte de abajo a la derecha:

![Grad-CAM de la defectuosa que la red da por correcta](informes/gradcam_fallos.png)

Grad-CAM enseña dónde mira la red, no por qué decide lo que decide. En estos casos, al menos,
mira la pieza y no el fondo.

## La API

| Método | Ruta | Qué hace |
|---|---|---|
| `GET` | `/` | la portada de la demo |
| `GET` | `/health` | comprueba que el servicio está en marcha |
| `POST` | `/api/v1/inspeccionar` | recibe la foto en el campo `foto` y dice si la pieza es defectuosa |
| `GET` | `/api/v1/modelo` | el modelo, su umbral y sus métricas en prueba |
| `GET` | `/ejemplos/<archivo>` | las fotos de ejemplo de la portada |
| `GET` | `/docs` | la documentación, que FastAPI genera a partir del código |

```bash
curl -F "foto=@ejemplos/cast_def_0_5978.jpeg" https://inspeccion-piezas.vercel.app/api/v1/inspeccionar
```

```json
{"resultado": "defectuosa", "probabilidad_defecto": 0.9996, "umbral": 0.9929}
```

Si el archivo no es una imagen, la API responde un 400, y si la foto pasa de 4 MB, un 413. En
los dos casos, con el motivo en `detail`. Los demás errores son los que FastAPI da por su
cuenta, como el 422 cuando falta la foto. En la demo hay uno más: si se suben más de 4,5 MB,
es Vercel quien corta, y la petición ni siquiera llega a la API.

En [/docs](https://inspeccion-piezas.vercel.app/docs) está cada dirección con sus respuestas, y
se puede probar desde el navegador.

## Limitaciones

La red solo sabe de esta pieza, fotografiada desde arriba y con esta luz. Ante cualquier otra
cosa responde con la misma seguridad y la respuesta no significa nada, porque no tiene manera
de decir «esto no es un impulsor».

260 fotos de prueba son pocas para hilar fino. Con 155 de 156, el intervalo de confianza del
95 % para el recall (Wilson) va del 96,5 % al 99,9 %, y una sola foto mueve el resultado 0,6
puntos. Con el umbral pasa algo parecido: depende sobre todo de una foto de validación.

Los grupos de ORB pueden dejarse alguna pieza repetida que se fotografió desde un ángulo muy
distinto y comparte menos de 60 puntos con sus otras fotos. Si la hay, la prueba está algo
inflada. Además, las etiquetas del conjunto se dan por buenas.

## Ejecutar en local

Hace falta Python 3.12 o posterior.

```bash
git clone https://github.com/AngelorumCSE/inspeccion-piezas.git
cd inspeccion-piezas
python3 -m venv .venv && source .venv/bin/activate
make instalar      # la API y las pruebas, sin PyTorch
make pruebas
make arrancar      # la API, en http://localhost:8000
```

Con Docker basta `make docker`, que construye la imagen y la arranca en la misma dirección.

## Volver a entrenar

```bash
make instalar-todo   # además, PyTorch y lo necesario para entrenar
make datos           # descarga, busca fotos repetidas y reparte
make entrenar        # entrena las dos redes, las evalúa y exporta la ResNet18
```

En un MacBook Pro con M1 Pro, `make datos` tarda unos 5 minutos (casi todo en comparar fotos
con ORB) y `make entrenar`, unos 4, con la GPU del Mac (`mps`). Con CUDA también funciona. Las
semillas están fijas y la partición sale siempre igual.

Con el Python de python.org en macOS, la descarga de los pesos de la ResNet18 puede fallar con
`CERTIFICATE_VERIFY_FAILED`. Se arregla ejecutando una vez «Install Certificates.command», que
está en la carpeta de Python dentro de Aplicaciones.

## Pruebas y CI

`make pruebas` pasa 31 pruebas con pytest. Las de la API usan la red de verdad: le mandan las
seis fotos de ejemplo, un archivo que no es una foto, otro vacío y otro demasiado grande. Las
demás comprueban cómo se preparan las fotos y cómo se buscan las repetidas. Cinco son del
entrenamiento y se saltan solas si PyTorch no está instalado.

En cada push, GitHub Actions revisa el estilo con ruff y pasa las pruebas, con una cobertura
mínima de la API del 90 %. Después construye la imagen de Docker, la arranca y le manda las
fotos de ejemplo para ver si acierta.

## Estructura

```
inspeccion-piezas/
├── src/inspeccion/          la API
│   ├── api.py               las direcciones y la red en ONNX
│   ├── preparar.py          convierte la foto en lo que espera la red
│   └── portada.html         la página de la demo
├── entrenamiento/           de las fotos de Kaggle al modelo
│   ├── descargar.py
│   ├── fuga.py              busca fotos repetidas (con duplicados.py)
│   ├── particion.py
│   ├── entrenar.py
│   ├── evaluar.py           umbral, métricas y Grad-CAM
│   └── exportar.py          de PyTorch a ONNX
├── modelos/piezas.onnx      la ResNet18 exportada (45 MB)
├── informes/                métricas, partición, fuga y figuras
├── ejemplos/                seis fotos de prueba, sin modificar
├── tests/
├── docker/api.Dockerfile
├── asgi.py, vercel.json     despliegue en Vercel
└── Makefile
```

## Licencia

El código tiene licencia MIT (ver [LICENSE](LICENSE)). Las fotos de `ejemplos/` y las de las
figuras son del conjunto de Ravirajsinh Dabhi, sin modificar, con licencia
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/deed.es). El modelo
(`modelos/piezas.onnx`) se entrenó con esas fotos, así que tampoco debe usarse con fines
comerciales.
