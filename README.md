# Tyche

**Steer through uncertainty: a multi-asset Monte Carlo portfolio risk engine and dashboard.**

Tyche simulates many possible futures for your portfolio to estimate how much it could lose. You can apply shocks, such as a price drop or a volatility spike, and compare the result with a normal baseline. It runs on an NVIDIA GPU or on the CPU.

The AI risk copilot is **not built yet** .

## Architecture

### End to end

```mermaid
flowchart LR
  U["User browser"] --> W["Next.js dashboard"]
  W -->|REST| A["FastAPI<br/>validation + error mapping"]
  A --> L["GPU lock<br/>one simulation slot"]
  L --> E["Monte Carlo engine<br/>CuPy (GPU) / NumPy (CPU)"]
  E --> R["Risk metrics and<br/>stress results"]
  R -->|JSON| W

  C["Stage 7, planned:<br/>LangGraph AI risk copilot"]
  A -.-> C
  C -.-> E

  classDef planned stroke-dasharray: 5 5
  class C planned
```

API routes: `/health`, `/portfolio/fetch-data`, `/simulate`, `/stress-test`, `/benchmark`.

### Simulation and stress-test pipeline

```mermaid
flowchart TD
  D["Market data<br/>live / cache / stale_cache / synthetic"] --> M["Calibrate returns,<br/>volatility and correlation"]
  M --> P["Generate paths in<br/>VRAM-bounded chunks"]
  S["Optional shock<br/>price, drift, volatility, correlation"] --> P
  P --> G["Aggregate VaR, CVaR,<br/>max drawdown and quantiles"]
  G --> X["Compare baseline vs stressed<br/>(same seed and settings)"]

  C["Stage 7, planned:<br/>plain-English scenario to shock"]
  C -.-> S

  classDef planned stroke-dasharray: 5 5
  class C planned
```

- **VaR** is a loss threshold: at 95%, losses are worse than this in about 5% of simulated paths.
- **CVaR** is the average loss across those worst paths.
- **Max drawdown (MDD)** is the largest peak-to-trough fall along a path.

The data source is always reported, so synthetic or stale data is never used silently.

## Project status

| Stage | Focus | Status | Key deliverables |
|---|---|---|---|
| 1 | Foundation and tooling | Done | Repo scaffold, CI, CPU/GPU backend selection |
| 2 | Core Gaussian engine | Done | Seeded noise, streaming kernel, VaR/CVaR, closed-form checks, CLI demo |
| 3 | Advanced risk modelling | Done | Student-t, jumps, shocks, rebalancing, protective put, component CVaR |
| 4 | Scale, data and benchmarks | Done | VRAM-bounded chunking, OOM retry, market data, CPU/GPU benchmarks |
| 5 | Backend API | Done | FastAPI routes, GPU locking, timeouts, typed errors |
| 6 | Dashboard | Done | Portfolio builder, fan chart, loss histogram, stress tools, telemetry, E2E test |
| 7 | Copilot core | Planned | LangGraph graph, guardrails, mock provider, grounded memo |
| 8 | Live models and Ask Tyche | Planned | Ollama and Gemini providers, `/copilot/analyze`, Ask Tyche panel |
| 9 | Release | Planned | Docker Compose, math docs, final README and media, optional kernel fusion |

### Latest live run

Measured on an NVIDIA RTX 4050 Laptop GPU under WSL2, with 252 days and 4 assets.

| Run | Time | Throughput | Peak VRAM |
|---|---|---|---|
| Simulation, 1,000,000 paths | ~1.7 s | ~587k paths/s | ~729 MiB |
| Stress test | ~1.25 s | ~802k paths/s | not recorded here |

### Verified tests

- **Backend:** 257 tests passing. Coverage is 96% for `engine/`, 92% for `api/` and 100% for `copilot/` (the copilot features themselves are still planned).
- **Web:** 11 suites (91 tests) passing, with clean ESLint, type check and build.
- **End to end:** Playwright passing with `device=cpu` and offline fixture data.

## Quick start

You need Python 3.12, [`uv`](https://docs.astral.sh/uv/) and Node.js LTS.

### 1. Backend

```bash
uv sync                 # CPU only
# uv sync --extra gpu   # NVIDIA GPU: use this instead (installs CuPy)
uv run uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

GPU mode uses `cupy-cuda13x` and needs a driver that supports CUDA 13. Check with `nvidia-smi`. On WSL2, install the NVIDIA driver on Windows only.

`--host 0.0.0.0` can expose the API to your network, and there is no authentication. Use `--host 127.0.0.1` to keep it local.

### 2. Frontend

In a second terminal:

```bash
npm --prefix web install
npm --prefix web run dev
```

Open <http://localhost:3000>.

### 3. Verify

With the backend running:

```bash
curl http://localhost:8000/health
make lint typecheck test-ci
npm --prefix web test -- --runInBand
(cd web && npx playwright install chromium)   # first run only
npm --prefix web run test:e2e
```

## Tech stack

- **Engine:** Python 3.12, NumPy, CuPy, yfinance
- **API:** FastAPI, Pydantic v2
- **Web:** Next.js 14 (App Router), TypeScript, Apache ECharts, OpenAPI-generated types
- **Testing and tooling:** pytest, Playwright, Ruff, mypy, uv

## Repository structure

```text
tyche/
├── engine/       # simulation, risk metrics, market data
├── api/          # FastAPI backend
├── web/          # Next.js dashboard
├── copilot/      # AI risk copilot (planned)
├── benchmarks/   # CPU/GPU benchmark runner and results
└── tests/        # backend tests
```

## Limitations

Parameters come from a short price history, correlations stay constant within a run, jump settings are not calibrated and put pricing is approximate. Daily monitoring can understate intraday drawdown, and costs, taxes and liquidity effects are ignored.

---

*Educational project. Not investment advice.*