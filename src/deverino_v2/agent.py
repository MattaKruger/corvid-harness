"""Agent wiring factory.

Generic infrastructure comes from ``pydantic-ai-harness`` (Principle #3): the agent is
built the standard way with ``capabilities=[...]`` and only domain-specific value is
bespoke. The wiring-factory composition pattern is kept from v2 — one place assembles
everything, no module-global agent instance.

The agent run is wired to the event log via ``Hooks`` (the rewrite doc: "Hooks for
lifecycle interception instead of hand-wrapped tool decorators"). Every lifecycle event
flows through :func:`Deps.bus.publish`, so the log is the source of truth and no state is
mutated as a side effect.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities.hooks import Hooks
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    TextContent,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext

from .config import settings
from .deps import Deps
from .events import AssistantResponded, SessionStarted, ToolCalled, ToolReturned
from .events.base import _truncate
from .prompts import default_assembly, enforcement_hooks, register_prompt_blocks
from .prompts.blocks import PromptBlock

_log = logging.getLogger(__name__)
_CONTEXT_MAP_METADATA = "deverino_v2.context_map"

# The default model is selected by ``settings.provider`` (``azure`` or ``anthropic``).
# Pass ``model`` to ``build_agent`` (e.g. ``'test'``) to override; tests do this.
default_model_name = (
    f"azure:{settings.azure_openai_deployment}"
    if settings.provider == "azure"
    else settings.anthropic_model or "anthropic"
)
DEFAULT_MODEL = default_model_name

# The system prompt is composed from data-driven blocks (Feature 5, Seam A) registered
# in :func:`build_agent` via :func:`register_prompt_blocks`; there is no inline
# ``instructions`` string. See :mod:`deverino_v2.prompts.blocks`.


def _session_id(ctx: RunContext[Deps]) -> str:
    return ctx.run_id or ""


def _event_hooks() -> Hooks:
    """Publish run/tool/response events to ``ctx.deps.bus`` — the only write path."""
    hooks = Hooks()

    @hooks.on.before_run
    async def on_before_run(ctx: RunContext[Deps]) -> None:
        await ctx.deps.bus.publish(
            SessionStarted(session_id=_session_id(ctx), prompt=str(ctx.prompt or ""))
        )

    @hooks.on.before_tool_execute
    async def on_before_tool(
        ctx: RunContext[Deps], *, call: ToolCallPart, tool_def, args
    ):
        await ctx.deps.bus.publish(
            ToolCalled(
                session_id=_session_id(ctx),
                tool_name=call.tool_name,
                args=_truncate(str(args)),
            )
        )
        return args

    @hooks.on.after_tool_execute
    async def on_after_tool(
        ctx: RunContext[Deps], *, call: ToolCallPart, tool_def, args, result
    ):
        await ctx.deps.bus.publish(
            ToolReturned(
                session_id=_session_id(ctx),
                tool_name=call.tool_name,
                result=_truncate(str(result)),
            )
        )
        return result

    @hooks.on.after_run
    async def on_after_run(ctx: RunContext[Deps], *, result):
        await ctx.deps.bus.publish(
            AssistantResponded(session_id=_session_id(ctx), output=str(result.output))
        )
        return result

    return hooks


def azure_model() -> Model:
    """Build the Azure OpenAI model from configured settings (endpoint/key/version/deployment)."""
    from pydantic_ai.models.openai import OpenAIChatModel  # noqa: PLC0415
    from pydantic_ai.providers.azure import AzureProvider  # noqa: PLC0415

    provider = AzureProvider(
        azure_endpoint=settings.azure_openai_base_url,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version or None,
    )
    return OpenAIChatModel(settings.azure_openai_deployment, provider=provider)


def anthropic_model() -> Model:
    """Build the Anthropic model from configured settings (api_key/model)."""
    from pydantic_ai.models.anthropic import AnthropicModel  # noqa: PLC0415
    from pydantic_ai.providers.anthropic import AnthropicProvider  # noqa: PLC0415

    provider = AnthropicProvider(api_key=settings.anthropic_api_key or None)
    return AnthropicModel(settings.anthropic_model, provider=provider)


def default_model() -> Model:
    """Return the configured provider's model (selected by ``settings.provider``)."""
    if settings.provider == "anthropic":
        return anthropic_model()
    return azure_model()


def _event_replay_hooks() -> Hooks:
    """Rebuild every projection from the event log before publishing live events."""
    hooks = Hooks()

    @hooks.on.before_run
    async def startup(ctx: RunContext[Deps]) -> None:
        await ctx.deps.bus.replay()

    return hooks


def _context_map_hooks() -> Hooks:
    """Refresh the workspace map before live events, without blocking a primary run."""
    hooks = Hooks()

    @hooks.on.before_run
    async def refresh(ctx: RunContext[Deps]) -> None:
        try:
            await ctx.deps.context_map.refresh(ctx.model, _session_id(ctx))
        except Exception:  # noqa: BLE001 — a bad map must never abort the primary run
            _log.exception("context map refresh failed; using the last good map")

    @hooks.on.before_model_request
    async def inject(
        ctx: RunContext[Deps], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        messages: list[ModelMessage] = []
        for message in request_context.messages:
            if not isinstance(message, ModelRequest):
                messages.append(message)
                continue
            parts = []
            changed = False
            for part in message.parts:
                if not isinstance(part, UserPromptPart) or isinstance(part.content, str):
                    parts.append(part)
                    continue
                content = [
                    item
                    for item in part.content
                    if not (
                        isinstance(item, TextContent)
                        and item.metadata == _CONTEXT_MAP_METADATA
                    )
                ]
                if len(content) == len(part.content):
                    parts.append(part)
                elif content:
                    parts.append(replace(part, content=content))
                    changed = True
                else:
                    changed = True
            messages.append(replace(message, parts=parts) if changed else message)

        rendered = ctx.deps.context_map.render()
        if rendered:
            final_request = messages[-1]
            assert isinstance(final_request, ModelRequest)
            messages[-1] = replace(
                final_request,
                parts=[
                    *final_request.parts,
                    UserPromptPart(
                        content=[TextContent(rendered, metadata=_CONTEXT_MAP_METADATA)]
                    ),
                ],
            )
        return replace(request_context, messages=messages)

    return hooks


def build_agent(
    deps: Deps,
    *,
    model: str | Model | None = None,
    assembly: Sequence[PromptBlock] | None = None,
) -> Agent[Deps, str]:
    """Assemble the primary agent from generic harness capabilities + event hooks.

    ``model`` defaults to the configured Azure OpenAI deployment. Pass a model string
    (e.g. ``'test'``) or a ``Model`` instance to override — tests use this.

    ``assembly`` defaults to :func:`default_assembly` (soul → state → tool_policy →
    tool_budget → truncation). Pass a different ordered list of prompt blocks to adapt the
    system prompt — e.g. a future goal-loop variant supplies its own assembly. One
    agent-construction path, one control flow; the prompt adapts via data.
    """
    if model is None:
        model = default_model()

    from pydantic_ai.capabilities import AbstractCapability  # noqa: PLC0415
    from pydantic_ai_harness import FileSystem, Shell  # noqa: PLC0415

    from .control import circuit_breaker_hooks, stop_signal_hooks  # noqa: PLC0415
    from .skills import SkillCatalog  # noqa: PLC0415

    capabilities: list[AbstractCapability[Deps]] = [
        FileSystem(root_dir=deps.workspace),
        Shell(cwd=deps.workspace),
        _event_replay_hooks(),
        _context_map_hooks(),
        _event_hooks(),
        enforcement_hooks(deps.tool_policy),
        stop_signal_hooks(),
        circuit_breaker_hooks(),
    ]
    # The skill catalog is a deferred capability — skip it entirely when no skills were
    # discovered, so an empty workspace doesn't advertise a pointless ``load_capability``.
    if not deps.skills.is_empty():
        capabilities.append(SkillCatalog(deps.skills))

    agent: Agent[Deps, str] = Agent(
        model,
        name="deverino",
        deps_type=Deps,
        capabilities=capabilities,
    )

    # Compose the system prompt from ordered data-driven blocks (soul → state → policy).
    register_prompt_blocks(agent, assembly if assembly is not None else default_assembly())

    return agent


__all__ = ["DEFAULT_MODEL", "build_agent"]
