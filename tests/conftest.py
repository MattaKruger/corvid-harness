"""Shared test isolation."""

import pytest

from corvid_harness.config import settings


@pytest.fixture(autouse=True)
def use_in_memory_event_store(monkeypatch):
    """Keep ordinary tests independent from the runtime PostgreSQL default."""
    monkeypatch.setattr(settings, "database_url", "")
