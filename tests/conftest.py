"""Shared test fixtures.

The stage cache persists to ./metrics/stage_cache across processes BY DESIGN
(eval reruns replay identical LLM calls). Unit tests must not see those
entries: identical inputs would replay a success from a previous session and
skip the failure paths under test. Every new ModelRouter therefore gets an
isolated, config-faithful StageCache bound to a per-test temp directory.
"""
import sys
from pathlib import Path

import pytest

# Bare `pytest` (e.g. CI) does not put the repo root on sys.path the way
# `python -m pytest` does; the root modules imported below need it there.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import model_router
from stage_cache import StageCache


@pytest.fixture(autouse=True)
def isolated_stage_cache(tmp_path, monkeypatch):
    def _factory(*_args, **_kwargs):
        return StageCache(
            enabled=True,  # keep semantics faithful; only isolation changes
            cache_dir=str(tmp_path / "stage_cache"),
        )

    monkeypatch.setattr(model_router, "StageCache", _factory)
    yield
