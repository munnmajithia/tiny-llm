.PHONY: lint test train-fixture

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy

test:
	uv run pytest

train-fixture:
	uv run python -m tiny_llm.train.run --config fixture --out runs/fixture-cpu
