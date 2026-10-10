.PHONY: help install install-dev lint format typecheck test test-fast clean run-sample run-demo docker-build

SHELL := /bin/bash
PYTHON := python3

help:
	@echo "Available commands:"
	@echo "  make install       - Install core dependencies"
	@echo "  make install-dev   - Install development & testing dependencies"
	@echo "  make lint          - Run Ruff linter"
	@echo "  make format        - Run Ruff formatter"
	@echo "  make typecheck     - Run Mypy static type checker"
	@echo "  make test          - Run full pytest suite with coverage"
	@echo "  make test-fast     - Run unit tests without coverage"
	@echo "  make run-sample    - Execute pipeline on sample data"
	@echo "  make run-demo      - Launch Streamlit interactive web application"
	@echo "  make clean         - Remove cache, build and temporary files"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements-dev.txt
	pre-commit install

lint:
	ruff check src tests

format:
	ruff format src tests

typecheck:
	mypy src

test:
	pytest tests/

test-fast:
	pytest tests/ -o addopts=""

run-demo:
	streamlit run streamlit_app/app.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	rm -rf .coverage coverage.xml htmlcov/ dist/ build/ *.egg-info
