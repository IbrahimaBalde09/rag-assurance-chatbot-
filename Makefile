.PHONY: install install-dev build-index run test lint evaluate docker-build docker-run clean

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt

build-index:
	python -m ingestion.build_index

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

test:
	pytest tests/ -v

lint:
	ruff check .

evaluate:
	python -m evaluation.evaluate

evaluate-full:
	python -m evaluation.evaluate --with-generation

docker-build:
	docker build -t rag-assurance-chatbot .

docker-run:
	docker compose up --build

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
