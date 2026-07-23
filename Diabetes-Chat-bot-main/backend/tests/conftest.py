"""Shared test fixtures.

Disable the LLM by default so the suite is hermetic regardless of whether a real GEMINI_API_KEY
is present in the environment / .env. Tests that exercise the LLM path opt back in explicitly
(see test_orchestrator._use_llm).
"""
from __future__ import annotations

import pytest

from app.config import settings


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", None)
