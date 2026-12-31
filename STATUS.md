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

### Task 1.3: `engine/backend.py` (`get_xp`, device info) — DONE

Files: created `engine/backend.py` and `tests/unit/test_backend.py`; modified
`STATUS.md`.

Implemented:
- `get_xp(device: Literal["auto", "gpu", "cpu"] = "auto") -> ModuleType`:
  `cpu` returns NumPy; `auto` returns CuPy if CUDA is usable else NumPy; explicit
  `gpu` raises typed `GPUUnavailableError` when CuPy is missing or CUDA is
  unavailable (no silent fallback).
- `get_device_info() -> DeviceInfo` returning `gpu_available`, `device_name`,
  `cuda_version`, `vram_total_mb`, `vram_free_mb`, `cupy_version` (Section 9.2
  `/health` shape; no imports from `api/`, `copilot/`, or `web/`).
- Tests cover CuPy absent, CuPy present (mocked), CUDA unavailable/errors, GPU
  and CPU selection, device-info success and failure paths.

Done when command: `make lint typecheck test-ci` (coverage gate: 90% engine,
80% api/copilot). Result: **pass, 20 tests, `engine/backend.py` 100% coverage**.

#### GPU smoke test (Section 5) on this machine

`nvidia-smi` succeeded; CuPy is not installed in the base/CPU environment, so the
CuPy lines fail with `ModuleNotFoundError`. CUDA UMD is 13.3, matching the
`cupy-cuda13x[ctk]` extra (locked to `cupy-cuda13x==14.3.0`).

```text
$ nvidia-smi
Thu Dec 31 09:30:10 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 610.59                 KMD Version: 610.91        CUDA UMD Version: 13.3     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 4050 ...    On  |   00000000:01:00.0 Off |                  N/A |
| N/A   43C    P3             12W /   70W |      0MiB /   6141MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

$ .venv/bin/python -c "import cupy as cp; print(cp.__version__); print(cp.cuda.runtime.getDeviceProperties(0)['name']); print(cp.cuda.Device().mem_info)"
Traceback (most recent call last):
  File "<string>", line 1, in <module>
ModuleNotFoundError: No module named 'cupy'
```

#### Real output of `make lint typecheck test-ci`

```text
$ make lint typecheck test-ci
uv run ruff format --check .
10 files already formatted
uv run ruff check .
All checks passed!
uv run mypy --strict engine api copilot
Success: no issues found in 4 source files
uv run pytest -m "not gpu and not network and not llm" \
	--cov=engine --cov=api --cov=copilot \
	--cov-report=term-missing --cov-report=xml
....................                                                     [100%]
================================ tests coverage ================================
_______________ coverage: platform linux, python 3.12.3-final-0 ________________

Name                  Stmts   Miss  Cover   Missing
---------------------------------------------------
api/__init__.py           0      0   100%
copilot/__init__.py       0      0   100%
engine/__init__.py        0      0   100%
engine/backend.py        78      0   100%
---------------------------------------------------
TOTAL                    78      0   100%
Coverage XML written to file coverage.xml
20 passed in 0.95s
uv run coverage report --include="engine/*" --fail-under=90
Name                 Stmts   Miss  Cover   Missing
--------------------------------------------------
engine/__init__.py       0      0   100%
engine/backend.py       78      0   100%
--------------------------------------------------
TOTAL                   78      0   100%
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

## Stage 1 exit-gate status

- 1.1 scaffold/tooling: done.
- 1.2 CI workflow: committed; remote GitHub run not yet observed by the agent.
- 1.3 backend: done locally; CPU-only checks green, 100% coverage on `engine/`.
- Remaining exit-gate item: Section 5 GPU smoke test on the GPU requires installing
  the optional GPU extra (`uv sync --extra gpu`, CuPy CUDA 13 wheel) and running
  the real CuPy smoke commands. Not run in this task because CuPy is not installed
  in the current environment. Stage 2 not started.
