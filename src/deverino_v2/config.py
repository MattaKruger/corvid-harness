"""Runtime configuration for the agent's model provider.

Values are read from the environment (or a local ``.env`` file, gitignored) via
pydantic-settings. Copy ``.env.example`` to ``.env`` and fill in the placeholders.

Field names mirror their environment variables (with an empty env prefix), so e.g.
``AZURE_OPENAI_BASE_URL`` populates ``azure_openai_base_url``.

- ``provider`` selects the active backend: ``azure`` (default) or ``anthropic``.
- Azure OpenAI: ``azure_openai_base_url``, ``azure_openai_api_key``,
  ``azure_openai_api_version`` (blank for /v1 endpoints), ``azure_openai_deployment``
  → model id ``azure:<deployment>``.
- Anthropic: ``anthropic_api_key``, ``anthropic_model`` (e.g. ``claude-sonnet-4-6``).
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="", extra="ignore", env_ignore_empty=True
    )

    provider: str = "azure"

    # Production defaults to the local PostgreSQL Compose service. Tests explicitly
    # override this to use the in-memory event store or their SQLite/PostgreSQL fixture.
    database_url: str = (
        "postgresql+asyncpg://deverino:deverino@localhost:55432/deverino"
    )

    azure_openai_base_url: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = ""
    azure_openai_deployment: str = ""

    anthropic_api_key: str = ""
    anthropic_model: str = ""

    # Run-level budgets enforced by the framework (pydantic-ai ``UsageLimits``). Blank/None
    # means unset — the framework default applies (``request_limit`` defaults to 50). The
    # ``TOOL_BUDGET`` prompt block *describes* these; ``UsageLimits`` *enforces* them. The
    # control plane's consecutive-failure budget (``max_retries``) lives on ``RunControl``,
    # not here — it is not a framework-native limit.
    max_request_limit: int | None = 50
    max_total_tokens: int | None = None
    max_tool_calls: int | None = None

    context_map_token_budget: int = Field(default=1024, gt=0)


settings = Settings()


def usage_limits():
    """Build the ``UsageLimits`` for a run from configured settings.

    Kept here (not on ``Deps``) because these are deployment config, not per-session state.
    The REPL passes the result to ``agent.run_sync(..., usage_limits=...)``.
    """
    from pydantic_ai.usage import UsageLimits  # noqa: PLC0415

    return UsageLimits(
        request_limit=settings.max_request_limit,
        total_tokens_limit=settings.max_total_tokens,
        tool_calls_limit=settings.max_tool_calls,
    )


__all__ = ["Settings", "settings", "usage_limits"]
