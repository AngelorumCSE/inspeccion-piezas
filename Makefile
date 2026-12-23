# Atajos para lo que más se usa. Por ejemplo: make pruebas

.PHONY: instalar instalar-todo pruebas estilo datos entrenar arrancar docker

instalar:  # la API y las pruebas
	pip install -e ".[dev]"

instalar-todo:  # además, PyTorch y lo necesario para entrenar
	pip install -e ".[dev,entrenar]"

arrancar:  # pone la API en marcha en http://localhost:8000
	uvicorn inspeccion.api:app --reload

docker:  # lo mismo, pero dentro de Docker
	docker build -f docker/api.Dockerfile -t inspeccion-piezas .
	docker run --rm -p 8000:8000 inspeccion-piezas

pruebas:
	pytest --cov

estilo:
	ruff check .
	ruff format --check .

datos:  # descarga las fotos, busca las repetidas y las reparte (unos 5 minutos)
	python -m entrenamiento.descargar
	python -m entrenamiento.fuga
	python -m entrenamiento.particion

entrenar:  # entrena las dos redes, las mide y exporta la ResNet18 (unos 4 minutos)
	python -m entrenamiento.entrenar
	python -m entrenamiento.evaluar
	python -m entrenamiento.exportar
