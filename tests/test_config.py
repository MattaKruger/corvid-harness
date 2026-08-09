"""Runtime configuration defaults and environment overrides."""

from __future__ import annotations

import pytest

from deverino_v2.config import Settings


DEFAULT_DATABASE_URL = "postgresql+asyncpg://deverino:deverino@localhost:55432/deverino"


@pytest.mark.parametrize("value", [None, ""])
def test_database_url_defaults_to_compose_postgres(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("DATABASE_URL", raising=False)
    else:
        monkeypatch.setenv("DATABASE_URL", value)

    assert Settings(_env_file=None).database_url == DEFAULT_DATABASE_URL


def test_database_url_allows_non_empty_override(monkeypatch):
    url = "sqlite+aiosqlite:///:memory:"
    monkeypatch.setenv("DATABASE_URL", url)

    assert Settings(_env_file=None).database_url == url
