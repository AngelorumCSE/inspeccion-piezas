# Imagen de la API. Lleva ONNX Runtime y OpenCV, pero no PyTorch.
FROM python:3.12-slim

WORKDIR /app

# Primero, el código y sus librerías
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

# Después, la red, su umbral y las fotos de ejemplo de la portada
COPY modelos/piezas.onnx ./modelos/
COPY informes/metricas.json ./informes/
COPY ejemplos ./ejemplos

# La API se ejecuta con un usuario normal, sin permisos de administrador
RUN useradd api
USER api

EXPOSE 8000
# Docker pregunta cada 30 segundos si la API sigue en marcha
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
CMD ["uvicorn", "inspeccion.api:app", "--host", "0.0.0.0", "--port", "8000"]
