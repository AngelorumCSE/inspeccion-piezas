"""Entrada de la API en Vercel.

Vercel busca un archivo wsgi.py con una variable «app» y lo sirve como una función serverless.
En local y en Docker no se usa: allí la API arranca con gunicorn (ver docker/api.Dockerfile).

La configuración está en vercel.json, que al ser JSON no admite comentarios. «ignoreCommand»
evita despliegues inútiles: si el último commit no toca la API, el modelo, su umbral ni las
fotos de ejemplo, Vercel no vuelve a desplegar. Si no hay commit anterior con el que
comparar (el primero del repositorio), despliega siempre.
"""

import sys
from pathlib import Path

# El paquete está en src/, que Vercel no añade a la ruta de búsqueda
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from inspeccion.api import create_app  # noqa: E402

app = create_app()
