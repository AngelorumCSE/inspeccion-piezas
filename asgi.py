"""Entrada de la API en Vercel, que busca una variable «app» en un archivo asgi.py.

Solo se usa allí. En local y en Docker la API arranca con uvicorn.

En vercel.json, «ignoreCommand» evita despliegues que no hacen falta: si el último commit no
toca la API ni el modelo, Vercel deja la versión que ya está publicada.
"""

import sys
from pathlib import Path

# El paquete está en src/, y Vercel no busca ahí si no se le dice
sys.path.insert(0, str(Path(__file__).parent / "src"))

from inspeccion.api import app  # noqa: E402, F401
