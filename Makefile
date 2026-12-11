# Atajos para las tareas habituales: make instalar, make pruebas, make entrenar...

.PHONY: instalar instalar-todo pruebas estilo datos entrenar imagen arrancar

instalar:  # la API y las herramientas de pruebas (en un entorno virtual)
	pip install -e ".[api,dev]"

instalar-todo:  # además, PyTorch y lo necesario para entrenar
	pip install -e ".[api,dev,entrenar]"

pruebas:  # ejecuta las pruebas y mide la cobertura
	pytest --cov

estilo:  # revisa el estilo del código
	ruff check .
	ruff format --check .

datos:  # descarga el conjunto, busca fotos repetidas y reparte las originales
	python -m entrenamiento.descargar
	python -m entrenamiento.fuga
	python -m entrenamiento.particion

entrenar:  # entrena las dos redes, las evalúa y exporta la ResNet18 a ONNX
	python -m entrenamiento.entrenar
	python -m entrenamiento.evaluar
	python -m entrenamiento.exportar

imagen:  # construye la imagen de Docker de la API
	docker build -f docker/api.Dockerfile -t inspeccion-piezas .

arrancar: imagen  # arranca la API en http://localhost:8000
	docker run --rm -p 8000:8000 inspeccion-piezas
