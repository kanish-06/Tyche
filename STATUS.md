# Tyche Status

## Environment (verified on this machine)

| Tool | Version / Value |
|---|---|
| OS | Linux (x86_64) |
| Python | 3.12.3 (`/usr/bin/python3`) |
| uv | 0.13.15 |
| git | 2.43.0 |
| Node | v26.15.0 |
| npm | 11.21.3 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB |
| NVIDIA driver | 610.91 (`nvidia-smi` 610.59, CUDA UMD 13.3) |
| CuPy | Not installed in the dev environment; declared as optional extra `[gpu]` = `cupy-cuda13x[ctk]>=13.0` |
| Next.js | Not set up yet (Stage 6) |

### Locked Python dependencies (resolved via `uv.lock`)

Key versions: numpy 2.6.0, pandas 3.1.2, pyarrow 27.0.0, pydantic 2.14.4,
pydantic-settings 2.16.4, ruff 0.17.8, mypy 2.5.0, pytest 9.2.0,
pytest-cov 7.1.0, pre-commit 4.7.0.

## Stage 1: Foundation and tooling

### Task 1.1: Repo scaffold, `AGENTS.md`, `STATUS.md`, `pyproject.toml`, `Makefile`, pre-commit, git — DONE

Files created: `.gitignore`, `.pre-commit-config.yaml`, `AGENTS.md`, `STATUS.md`,
`pyproject.toml`, `Makefile`, `README.md`, `uv.lock`, `engine/__init__.py`,
`api/__init__.py`, `copilot/__init__.py`, `tests/unit/test_scaffold.py`, plus
scaffold directories (`docs/`, `benchmarks/results/`, `data/cache/`).
Git initialized on branch `main` (no commit made).

Done when command: `make lint typecheck test`

Real terminal output:

```text
$ make lint typecheck test
uv run ruff format --check .
7 files already formatted
uv run ruff check .
All checks passed!
uv run mypy --strict engine api copilot
Success: no issues found in 3 source files
uv run pytest
.                                                                        [100%]
1 passed in 0.03s
```

Exit code: 0.

### Task 1.2: CI workflow — DONE

Files: created `.github/workflows/ci.yml`; modified `Makefile` (added `test-ci`
target), `.gitignore` (ignores `coverage.xml`), and `STATUS.md`.

CI runs on `ubuntu-latest` with `uv` pinned to `0.13.15` and Python 3.12. It runs
`uv sync --locked --all-groups` (CPU-only; the optional `[gpu]` extra is not
installed), then `make lint typecheck test-ci`. The `test-ci` target excludes
`gpu`, `network` and `llm` markers and enforces coverage thresholds of 90% for
`engine/` and 80% for `api/` and `copilot/`.

Done when: green workflow on a clean clone. Locally verified the workflow commands
with `uv sync --locked --all-groups && make lint typecheck test-ci`.

Real terminal output:

```text
$ uv sync --locked --all-groups && make lint typecheck test-ci
Resolved 51 packages in 23ms
Checked 36 packages in 7ms
uv run ruff format --check .
8 files already formatted
uv run ruff check .
All checks passed!
uv run mypy --strict engine api copilot
Success: no issues found in 3 source files
uv run pytest -m "not gpu and not network and not llm" \
	--cov=engine --cov=api --cov=copilot \
	--cov-report=term-missing --cov-report=xml
.                                                                        [100%]
================================ tests coverage ================================
_______________ coverage: platform linux, python 3.12.3-final-0 ________________

Name                  Stmts   Miss  Cover   Missing
---------------------------------------------------
api/__init__.py           0      0   100%
copilot/__init__.py       0      0   100%
engine/__init__.py        0      0   100%
---------------------------------------------------
TOTAL                     0      0   100%
Coverage XML written to file coverage.xml
1 passed in 0.07s
uv run coverage report --include="engine/*" --fail-under=90
Name                 Stmts   Miss  Cover   Missing
--------------------------------------------------
engine/__init__.py       0      0   100%
--------------------------------------------------
TOTAL                    0      0   100%
uv run coverage report --include="api/*" --fail-under=80
Name              Stmts   Miss  Cover   Missing
-----------------------------------------------
api/__init__.py       0      0   100%
-----------------------------------------------
TOTAL                 0      0   100%
uv run coverage report --include="copilot/*" --fail-under=80
Name                 Stmts   Miss  Cover   Missing
---------------------------------------------------
copilot/__init__.py       0      0   100%
---------------------------------------------------
TOTAL                    0      0   100%
```

Exit code: 0.

Note: the GitHub Actions workflow has not yet run remotely; the human must commit
and push for CI to run on GitHub.

### Task 1.3: `backend.py` — NOT STARTED
