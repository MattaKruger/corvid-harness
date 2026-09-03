"""Runtime configuration for the agent's model provider and retrieval services.

Values are read from the environment (or a local ``.env`` file, gitignored) via
pydantic-settings. Copy ``.env.example`` to ``.env`` and fill in the placeholders.

Field names mirror their environment variables (with an empty env prefix), so e.g.
``AZURE_OPENAI_BASE_URL`` populates ``azure_openai_base_url``.

- ``provider`` selects the active backend: ``azure`` (default), ``azure-deepseek``, or
  ``anthropic``.
- Azure OpenAI: ``azure_openai_base_url``, ``azure_openai_api_key``,
  ``azure_openai_api_version`` (blank for /v1 endpoints), ``azure_openai_deployment``
  → model id ``azure:<deployment>``.
- ``azure-deepseek`` is a second deployment on the *same* Azure resource: it reuses the
  endpoint, key, and API version above and only overrides the deployment name via
  ``azure_deepseek_deployment``.
- Anthropic: ``anthropic_api_key``, ``anthropic_model`` (e.g. ``claude-sonnet-4-6``).
- Retrieval: ``vespa_url``/``vespa_config_url`` (the Compose Vespa service),
  ``vllm_base_url``/``embedding_model``/``embedding_dimension`` (the local embedding
  server). See ``docs/handover/vespa-handover.md``.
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
    database_url: str = "postgresql+asyncpg://corvid_harness:corvid_harness@localhost:55432/corvid_harness"

    azure_openai_base_url: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = ""
    azure_openai_deployment: str = ""
    azure_deepseek_deployment: str = ""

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

    history_compaction_target_fraction: float = Field(default=0.75, gt=0, lt=1)
    history_compaction_keep_messages: int = Field(default=20, ge=0)
    history_compaction_keep_tool_pairs: int = Field(default=3, ge=0)
    history_compaction_fallback_context_window: int = Field(default=200_000, gt=0)

    context_map_token_budget: int = Field(default=1024, gt=0)
    # Agent memory (docs/20260815-mindmemos-memory-layer-spec.md §9). Two settings,
    # because two are read: a write over the char limit is rejected before publication,
    # and a search returns at most ``memory_max_hits``.
    memory_max_record_chars: int = Field(default=800, gt=0)
    memory_max_hits: int = Field(default=8, gt=0)

    # --- arXiv → Vespa retrieval pipeline ---
    # ``vespa_url`` is the container endpoint (feed + query); ``vespa_config_url`` is the
    # config server the application package deploys to. ``vllm_base_url`` is an
    # OpenAI-compatible embeddings server run *outside* this project — vllm-metal needs
    # arm64 Python 3.12 and this repo pins >=3.14, so the boundary is HTTP, not an import.
    # ``embedding_dimension`` must match the tensor width in ``paper_chunk.sd``.
    vespa_url: str = "http://localhost:8090"
    vespa_config_url: str = "http://localhost:19081"
    vllm_base_url: str = "http://localhost:8000"
    embedding_model: str = "mlx-community/Qwen3-Embedding-0.6B-8bit"
    embedding_dimension: int = Field(default=1024, gt=0)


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
