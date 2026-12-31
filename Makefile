.PHONY: install format lint typecheck test test-ci test-gpu pre-commit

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

test-ci:
	uv run pytest -m "not gpu and not network and not llm" \
		--cov=engine --cov=api --cov=copilot \
		--cov-report=term-missing --cov-report=xml
	uv run coverage report --include="engine/*" --fail-under=90
	uv run coverage report --include="api/*" --fail-under=80
	uv run coverage report --include="copilot/*" --fail-under=80

test-gpu:
	uv run pytest -m gpu

pre-commit:
	uv run pre-commit run --all-files
