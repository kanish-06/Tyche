"""Scaffold smoke test."""

import api
import copilot
import engine


def test_packages_import() -> None:
    assert engine.__doc__
    assert api.__doc__
    assert copilot.__doc__
