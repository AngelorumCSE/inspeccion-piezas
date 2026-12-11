# Imagen de la API en Flask, servida con gunicorn. Lleva ONNX Runtime y OpenCV, pero no
# PyTorch: el modelo ya está exportado a ONNX.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# En modo editable (-e), el paquete se usa desde /app/src, y la API encuentra el modelo
# donde lo busca: dos carpetas por encima de su código, en /app/modelos
RUN pip install -e ".[api]"
# El modelo, su umbral y las fotos de ejemplo de la portada
COPY modelos/piezas.onnx ./modelos/
COPY informes/metricas.json ./informes/
COPY ejemplos ./ejemplos

# Sin permisos de administrador dentro del contenedor
RUN useradd --create-home --uid 10001 api
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"]
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--access-logfile", "-", "inspeccion.api:create_app()"]
