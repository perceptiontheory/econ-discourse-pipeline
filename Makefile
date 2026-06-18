.PHONY: help sync test lint format ingest classify-baseline optimize classify-dspy evaluate report all clean

help:
	@echo "Targets:"
	@echo "  sync               Install/update dependencies via uv"
	@echo "  test               Run pytest"
	@echo "  lint               Run ruff check"
	@echo "  format             Run ruff format"
	@echo "  ingest             Download + parse + normalize NBER and BIS sources"
	@echo "  classify-baseline  Run baseline engine on both sources"
	@echo "  optimize           Compile DSPy program (MIPROv2)"
	@echo "  classify-dspy      Run DSPy engine on both sources"
	@echo "  evaluate           Compute all metrics; write reports/comparison.json"
	@echo "  report             Render figures notebook"
	@echo "  all                ingest -> baseline -> optimize -> dspy -> evaluate -> report"

sync:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

ingest:
	uv run python -m src.pipeline ingest

classify-baseline:
	uv run python -m src.pipeline classify --engine baseline

optimize:
	uv run python -m src.pipeline optimize

classify-dspy:
	uv run python -m src.pipeline classify --engine dspy

evaluate:
	uv run python -m src.pipeline evaluate

report:
	uv run jupyter nbconvert --to notebook --execute notebooks/analysis.ipynb --inplace

all: ingest classify-baseline optimize classify-dspy evaluate report

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ src/**/__pycache__
