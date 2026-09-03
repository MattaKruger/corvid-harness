"""Runtime configuration defaults and environment overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from corvid_harness.config import Settings

DEFAULT_DATABASE_URL = "postgresql+asyncpg://corvid_harness:corvid_harness@localhost:55432/corvid_harness"
ENV_EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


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


def test_azure_base_url_binds_to_its_environment_variable(monkeypatch):
    """The Azure endpoint is configured by ``AZURE_OPENAI_BASE_URL``, not the old name."""
    monkeypatch.setenv("AZURE_OPENAI_BASE_URL", "https://example.openai.azure.com")

    assert Settings(_env_file=None).azure_openai_base_url == "https://example.openai.azure.com"


def test_env_example_keys_all_bind_to_settings_fields():
    """Every key a user copies from ``.env.example`` must reach a field.

    A field rename that misses ``.env.example`` leaves the variable silently inert —
    the config still validates, and the setting stays at its default. This pins the
    two files together so the next rename fails here instead of at runtime.
    """
    keys = {
        line.split("=", 1)[0]
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }

    assert keys, "no assignments parsed out of .env.example"
    assert {key.lower() for key in keys} <= set(Settings.model_fields)
