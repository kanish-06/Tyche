## 0. Executor contract (the coding agent reads this first)

> [!IMPORTANT]
> **VERY IMPORTANT: Never commit yourself. Just give a good, simple commit message to the user.**
> This also means no `git push`, `git tag`, `git commit --amend` or any other command that changes git history. The user runs those.

### 0.1 Working loop

1. Read this whole file once. Then re-read the section named by the current task.
2. Do **one task ID at a time** from Section 12, in order.
3. Write the test first when the task has a numeric acceptance check.
4. Run the task's "Done when" command. Paste the real output into `STATUS.md`.
5. A task is done only when that command passes on this machine. Then **do not commit**. Give the user one simple commit message, such as `Add seeded noise generator`, and wait for them to commit before the next task.
6. If a task fails 3 times, stop. Write what was tried, the exact error and two options in `STATUS.md`, then ask the human.

### 0.2 Hard rules

| # | Rule |
|---|---|
| R0 | **Never commit yourself.** Give the user a good, simple commit message instead. |
| R1 | Never invent a library API. Check the installed version first (`python -c "help(obj)"`, `pip show`, read the source in `site-packages` or `node_modules`). |
| R2 | Never weaken, skip or delete a test to make it pass. Never raise a tolerance without writing the statistical reason in `STATUS.md`. |
| R3 | Never write a benchmark number, speedup or screenshot that was not produced on this machine. |
| R4 | `engine/` imports nothing from `api/`, `copilot/` or `web/`. |
| R5 | No `np.random.standard_normal`, `np.random.seed` or `cp.random.seed`. Use `Generator` objects only. |
| R6 | Never allocate an array shaped `(n_paths, n_steps, n_assets)` outside a test with `n_paths <= 10_000`. |
| R7 | Never run two GPU jobs at once. Parallel tool calls are fine for reading and editing separate files, never for GPU tests or benchmarks. |
| R8 | Secrets live in `.env` (gitignored). `.env.example` holds names only. |
| R9 | The LLM layer never produces numbers that reach the user (Section 10.5). |
| R10 | Do not add features that are not in this plan. Put ideas in `docs/BACKLOG.md`. |
- Commit messages must be a single short line (no multi-line body, no bullet lists), e.g. `Add POST /simulate endpoint`.

### 0.3 Engineering standards

- **Python:** `ruff format` and `ruff check` (rules `E,F,I,B,UP,SIM`), `mypy --strict` on `engine/`, `api/` and `copilot/`, full type hints, docstrings on public functions.
- **TypeScript:** `strict` mode, ESLint and Prettier, no `any`.
- **Errors:** a typed exception hierarchy mapped to the API error codes. No bare `except`, no silent fallbacks.
- **Configuration:** `pydantic-settings` and named constants. No magic numbers in logic.
- **Logging:** structured logs with `run_id`. No `print` in library code, no secrets in logs.
- **Coverage:** at least 90% for `engine/`, 80% for `api/` and `copilot/`.
- **Gates:** pre-commit hooks and CI run format, lint, type check and tests. Dependencies are locked.

### 0.4 Tasks only the human can do

Committing, tagging and pushing, installing GPU drivers and the NVIDIA container runtime, creating API keys, pulling Ollama models if the agent lacks network access, preparing the machine for benchmarks, and recording GIFs. The agent asks and waits.
