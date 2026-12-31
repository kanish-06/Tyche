.PHONY: install format lint typecheck test test-ci test-gpu bench pre-commit web-install web-lint web-build web-gen-types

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

bench:
	uv run python benchmarks/run_bench.py

pre-commit:
	uv run pre-commit run --all-files

# Web targets
web-install:
	cd web && npm ci

web-lint:
	cd web && npm run lint

web-build:
	cd web && npm run build

web-gen-types:
	cd web && npm run gen:types
