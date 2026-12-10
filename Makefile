.PHONY: help install install-dev install-databricks lint format typecheck test test-fast clean run-sample run-demo

SHELL := /bin/bash
PYTHON := python3

help:
	@echo "Available commands:"
	@echo "  make install       - Install core dependencies"
	@echo "  make install-dev   - Install development & testing dependencies"
	@echo "  make install-databricks - Create .venv-databricks (Python 3.12 + databricks-connect)"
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

# Separate venv for Databricks Connect (Python 3.12, no standalone pyspark)
DBC_PYTHON_VERSION := 3.12.16
DBC_VENV := .venv-databricks

install-databricks:
	asdf install python $(DBC_PYTHON_VERSION)
	$$(asdf where python $(DBC_PYTHON_VERSION))/bin/python3 -m venv $(DBC_VENV)
	$(DBC_VENV)/bin/python -m pip install --upgrade pip
	$(DBC_VENV)/bin/python -m pip install -r requirements-databricks.txt
	@if [ -f /opt/homebrew/etc/ca-certificates/cert.pem ]; then \
		cp /opt/homebrew/etc/ca-certificates/cert.pem "$$($(DBC_VENV)/bin/python -c 'import certifi; print(certifi.where())')"; \
		cp /opt/homebrew/etc/ca-certificates/cert.pem "$$($(DBC_VENV)/bin/python -c 'import os, grpc; print(os.path.join(os.path.dirname(grpc.__file__), "_cython", "_credentials", "roots.pem"))')"; \
	fi
	@echo "Activate with: source $(DBC_VENV)/bin/activate"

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

run-sample:
	PYTHONPATH=src $(PYTHON) -m citation_network.pipeline.runner --data data/sample/sample_papers.json

run-demo:
	@if [ -x .venv/bin/streamlit ]; then \
		.venv/bin/streamlit run streamlit_app/app.py; \
	else \
		streamlit run streamlit_app/app.py; \
	fi

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	rm -rf .coverage coverage.xml htmlcov/ dist/ build/ *.egg-info
