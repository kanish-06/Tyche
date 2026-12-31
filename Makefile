.PHONY: install format lint typecheck test test-gpu pre-commit

install:
	uv sync --all-groups

format:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff format --check .
	uv run ruff check .

typecheck:
	uv run mypy --strict engine api copilot

test:
	uv run pytest

test-gpu:
	uv run pytest -m gpu

pre-commit:
	uv run pre-commit run --all-files
