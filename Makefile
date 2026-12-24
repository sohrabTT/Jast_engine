.PHONY: help install test lint format clean serve benchmark

help:
	@echo "Jast Engine - Common Development Commands"
	@echo ""
	@echo "install       Install package in development mode"
	@echo "test          Run all tests"
	@echo "test-cov      Run tests with coverage"
	@echo "lint          Run linting checks"
	@echo "format        Format code"
	@echo "clean         Clean build artifacts"
	@echo "serve         Start HTTP API server"
	@echo "benchmark     Run benchmark"
	@echo "generate      Generate text from prompt"

install:
	pip install -e .

test:
	pytest

test-cov:
	pytest --cov=jast --cov-report=html --cov-report=term

lint:
	python -m py_compile src/jast/*.py
	python -m py_compile tests/*.py

format:
	@echo "No formatter configured yet. Add black/autopre-commit later."

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

serve:
	python -m jast.cli serve

benchmark:
	python -m jast.cli benchmark --prompt "Hello world" --iterations 5

generate:
	python -m jast.cli generate "Hello world" --max-tokens 50
