"""Tests for the engine.__main__ command-line demo."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import pytest

import engine.__main__ as cli


def test_python_m_engine_executes_cleanly_on_cpu() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    completed = subprocess.run(
        [sys.executable, "-m", "engine"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    output = completed.stdout
    for expected in (
        "Tyche demo simulation",
        "Portfolio:",
        "Device:",
        "Elapsed:",
        "Terminal value percentiles",
        "P10:",
        "P50:",
        "P90:",
        "VaR 95%:",
        "CVaR 95%:",
        "VaR 99%:",
        "CVaR 99%:",
        "P(Loss):",
        "P(Ruin):",
        "Max drawdown percentiles",
        "MDD P50:",
        "MDD P95:",
        "MDD P99:",
    ):
        assert expected in output


def test_main_runs_in_process_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    small_cpu_config = dataclasses.replace(
        cli._DEMO_CONFIG,
        n_paths=2_000,
        n_steps=5,
        device="cpu",
    )
    monkeypatch.setattr(cli, "_DEMO_CONFIG", small_cpu_config)
    exit_code = cli.main()
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "Tyche demo simulation" in output
    assert "Portfolio: AAPL 35%, MSFT 30%, TLT 20%, GLD 15%" in output
    assert "Device: cpu" in output
    assert "VaR 95%:" in output
    assert "CVaR 99%:" in output
    assert "MDD P99:" in output
