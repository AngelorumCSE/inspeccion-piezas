"""Detector de defectos en piezas de fundición.

El paquete tiene solo lo que necesita la API: preparar.py convierte una foto en la entrada
del modelo, duplicados.py busca fotos casi iguales y api.py sirve el modelo con FastAPI.
El entrenamiento, que necesita PyTorch, está aparte, en la carpeta entrenamiento/.
"""
