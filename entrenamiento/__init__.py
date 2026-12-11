"""Scripts para descargar los datos, partirlos, entrenar, evaluar y exportar el modelo.

Necesitan el extra «entrenar» (PyTorch y compañía) y se ejecutan en este orden:

    python -m entrenamiento.descargar   baja el conjunto de Kaggle a datos/
    python -m entrenamiento.fuga        busca fotos repetidas entre entrenamiento y prueba
    python -m entrenamiento.particion   reparte las fotos originales sin fuga
    python -m entrenamiento.entrenar    entrena la CNN de referencia y la ResNet18
    python -m entrenamiento.evaluar     elige el umbral, mide en prueba y dibuja Grad-CAM
    python -m entrenamiento.exportar    exporta la ResNet18 a ONNX para la API

(o make datos, make entrenar...). Cada uno deja sus resultados en informes/.
"""
