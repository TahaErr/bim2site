"""Staging-only: no test of this folder can write work/out/isaac/LOG.md (paths.log_line, its only writer, refuses)."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "isaac"))
import paths  # noqa: E402


@pytest.fixture(autouse=True)
def no_log_md(monkeypatch):
    def refuse(text):
        raise AssertionError(f"a test reached LOG.md: {text}")
    monkeypatch.setattr(paths, "log_line", refuse)
