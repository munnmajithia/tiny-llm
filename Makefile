.PHONY: test lint report

test:
	uv run pytest

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy

report:
	uv run python -m tiny_llm.report.generate
