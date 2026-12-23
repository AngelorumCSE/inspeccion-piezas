"""Todo lo que hace falta para llegar al modelo: descargar, repartir, entrenar y medir.

Necesita PyTorch (make instalar-todo) y se ejecuta en este orden:

    python -m entrenamiento.descargar   baja las fotos de Kaggle a datos/
    python -m entrenamiento.fuga        busca fotos repetidas y las agrupa
    python -m entrenamiento.particion   reparte las fotos en entrenamiento, validación y prueba
    python -m entrenamiento.entrenar    entrena las dos redes
    python -m entrenamiento.evaluar     elige el umbral y mide con las fotos de prueba
    python -m entrenamiento.exportar    guarda la ResNet18 en ONNX para la API

Con make datos y make entrenar se lanzan todos. Los resultados quedan en informes/.
"""
