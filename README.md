# Detector de defectos en piezas de fundición

[![CI](https://github.com/AngelorumCSE/inspeccion-piezas/actions/workflows/ci.yml/badge.svg)](https://github.com/AngelorumCSE/inspeccion-piezas/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

Una red neuronal que mira la foto de una pieza y dice si tiene defectos. Con 260 fotos que no había
visto, encontró 155 de las 156 piezas defectuosas y no dio por mala ninguna de las buenas.

<a href="https://inspeccion-piezas.vercel.app"><img src="docs/boton.svg" alt="Probarlo con una foto"></a>

<a href="https://inspeccion-piezas.vercel.app"><img src="docs/web.png" width="640" alt="La web da por defectuosa la foto de una pieza, con una probabilidad del 99,96 %. Debajo hay seis fotos para probar"></a>

La pieza es el impulsor de una bomba de agua, fotografiado desde arriba. En la web hay seis fotos de
ejemplo, así que no hace falta tener una.

## Cómo funciona

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/esquema-oscuro.png">
  <img src="docs/esquema-claro.png" alt="La ResNet18 mira dos fotos. A la primera le da un 99,96 % de probabilidad de defecto, que pasa del umbral, y dice que tiene defectos. A la segunda, un 0,02 %, y dice que está bien.">
</picture>

1. **Preparar la foto.** OpenCV la abre y la reduce a 224 x 224 píxeles, el tamaño con el que aprendió
   la red.
2. **Mirarla.** La red es una ResNet18. Ya sabía distinguir objetos en más de un millón de fotos y la he
   ajustado con 832 fotos de esta pieza. Contesta con una probabilidad de defecto.
3. **Decidir.** La pieza se da por defectuosa si la probabilidad pasa de un umbral, elegido para
   encontrar al menos el 99 % de las malas. Dejar pasar una cuesta más que revisar a mano una buena.

La red se entrena con PyTorch y se guarda en formato ONNX. Así la API, hecha con FastAPI, la usa sin
tener PyTorch instalado, que ocupa muchísimo más.

## ¿Acierta?

| Con 260 fotos nuevas | Red sencilla | ResNet18 |
|---|---:|---:|
| Defectuosas que encuentra | 154 de 156 | **155 de 156** |
| Buenas que manda a revisar | 19 de 104 | **0 de 104** |

La red sencilla aprende desde cero y está para comparar. Encuentra casi las mismas, pero a cambio de
mandar a revisar una de cada cinco piezas buenas.

Los mapas de calor enseñan en qué parte de la foto se fija la red. En las defectuosas mira la mancha del
borde, que es el defecto:

<img src="docs/donde-mira.png" alt="Dos piezas defectuosas y una correcta, cada una con su mapa de calor. En las defectuosas, la zona roja cae sobre la mancha del borde">

## El conjunto de fotos tenía trampa

Las fotos son [de Kaggle](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)
y venían ya repartidas en dos montones, uno para entrenar y otro para examinar a la red. Pero las del
examen eran copias giradas o ampliadas de las de entrenar. Revisé 100 al azar y 99 tenían una copia:

<img src="docs/fotos-repetidas.png" alt="Dos fotos de examinar al lado de su copia en las de entrenar. Es la misma pieza, un poco girada, con las mismas marcas">

Con ese reparto, una red que se aprendiera las fotos de memoria parecería perfecta. A esto se le llama
fuga de datos.

Así que hice otro reparto con las 1.300 fotos originales. Primero las agrupé por pieza, buscando con
OpenCV marcas que se repiten de una foto a otra, y luego puse todas las fotos de cada pieza en el mismo
montón. Los resultados de arriba son con ese reparto.

## Probarlo en tu ordenador

Hace falta Python 3.12 o posterior.

```bash
git clone https://github.com/AngelorumCSE/inspeccion-piezas.git
cd inspeccion-piezas
python3 -m venv .venv && source .venv/bin/activate
make instalar      # la API y las pruebas, sin PyTorch
make pruebas
make arrancar      # en http://localhost:8000
```

Con Docker, `make docker`. Para volver a entrenar la red hacen falta unos diez minutos en un portátil y
los tres comandos que están en [docs/detalles.md](docs/detalles.md#volver-a-entrenar).

## Dónde está cada cosa

| Archivo | Qué hay |
|---|---|
| [`src/inspeccion/api.py`](src/inspeccion/api.py) | La API: recibe la foto y contesta. Un buen sitio para empezar a leer |
| [`src/inspeccion/preparar.py`](src/inspeccion/preparar.py) | Cómo se prepara cada foto |
| [`entrenamiento/fuga.py`](entrenamiento/fuga.py) | La búsqueda de fotos repetidas |
| [`entrenamiento/entrenar.py`](entrenamiento/entrenar.py) | El entrenamiento de las dos redes |
| [`entrenamiento/evaluar.py`](entrenamiento/evaluar.py) | El umbral, los resultados y los mapas de calor |
| [`informes/`](informes/) | Los resultados, foto por foto |
| [`tests/`](tests/) | Las pruebas |

En [docs/detalles.md](docs/detalles.md) está lo demás: el reparto de las fotos, cómo se entrena, por qué
el umbral es tan alto y qué límites tiene.

## In English

A neural network that spots casting defects in photos of a pump impeller. A ResNet18 fine-tuned with
PyTorch, exported to ONNX and served with FastAPI. The dataset's own test split leaks (99 of 100 sampled
test photos are rotated or zoomed copies of training photos), so I rebuilt it, keeping all photos of each
part together. On 260 unseen photos it finds 155 of 156 defective parts with no false alarms.

---

Las fotos son del conjunto de Ravirajsinh Dabhi, sin modificar, con licencia
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/deed.es). El modelo se entrenó con
ellas, así que tampoco se puede usar con fines comerciales. El código tiene licencia [MIT](LICENSE).
