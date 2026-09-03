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

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities.hooks import Hooks
from pydantic_ai.exceptions import ToolFailed, ToolRetryError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    TextContent,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.usage import RunUsage

from .config import settings
from .deps import Deps
from .events import AssistantResponded, SessionStarted, ToolCalled, ToolReturned
from .events.base import _truncate
from .prompts import default_assembly, enforcement_hooks, register_prompt_blocks
from .prompts.blocks import PromptBlock

if TYPE_CHECKING:
    from pydantic_ai.models.instrumented import InstrumentationSettings

_CONTEXT_MAP_METADATA = "corvid_harness.context_map"


def _azure_deployment(provider: str) -> str:
    """The deployment an ``azure*`` provider targets on the one configured Azure resource.

    ``azure-deepseek`` differs from ``azure`` only in the deployment name — endpoint, key,
    and API version are shared. Both the label and the model are derived from here so they
    cannot disagree about which deployment is in play.
    """
    if provider == "azure-deepseek":
        return settings.azure_deepseek_deployment
    return settings.azure_openai_deployment


def model_label(provider: str) -> str:
    """The display name for a provider's configured model.

    A label only. ``azure:<deployment>`` is not a usable model string here — inferring it
    would construct a bare ``AzureProvider`` that reads ``AZURE_OPENAI_ENDPOINT``, while this
    repo configures ``AZURE_OPENAI_BASE_URL``. Use :func:`build_model` to get a real model.
    """
    if provider.startswith("azure"):
        return f"azure:{_azure_deployment(provider)}"
    return settings.anthropic_model or "anthropic"


# The default model is selected by ``settings.provider`` (``azure`` or ``anthropic``).
# Pass ``model`` to ``build_agent`` (e.g. ``'test'``) to override; tests do this.
default_model_name = model_label(settings.provider)
DEFAULT_MODEL = default_model_name

# The system prompt is composed from data-driven blocks (Feature 5, Seam A) registered
# in :func:`build_agent` via :func:`register_prompt_blocks`; there is no inline
# ``instructions`` string. See :mod:`corvid_harness.prompts.blocks`.


def _session_id(ctx: RunContext[Deps]) -> str:
    return ctx.run_id or ""


def _event_hooks() -> Hooks:
    """Build agent lifecycle hooks and publish agent events."""
    hooks = Hooks()

    @hooks.on.before_tool_validate(tools=["paper_memory"])
    async def normalize_paper_memory_empty_args(
        ctx: RunContext[Deps], *, call: ToolCallPart, tool_def, args
    ):
        # Some providers emit the documented no-argument lookup as the malformed raw
        # string `{}""`, which fails JSON validation and burns the retry budget before
        # the skill runs. Reinterpret only that exact form as the empty object it means.
        if args == '{}""':
            return "{}"
        return args

    @hooks.on.before_run
    async def on_before_run(ctx: RunContext[Deps]) -> None:
        await ctx.deps.bus.publish(
            SessionStarted(session_id=_session_id(ctx), prompt=str(ctx.prompt or ""))
        )

    @hooks.on.before_tool_execute
    async def on_before_tool(ctx: RunContext[Deps], *, call: ToolCallPart, tool_def, args):
        await ctx.deps.bus.publish(
            ToolCalled(
                session_id=_session_id(ctx),
                tool_name=call.tool_name,
                args=json.dumps(args, default=str, sort_keys=True),
            )
        )
        return args

    @hooks.on.after_tool_execute
    async def on_after_tool(ctx: RunContext[Deps], *, call: ToolCallPart, tool_def, args, result):
        await ctx.deps.bus.publish(
            ToolReturned(
                session_id=_session_id(ctx),
                tool_name=call.tool_name,
                result=_truncate(str(result)),
            )
        )
        return result

    @hooks.on.tool_execute
    async def on_retryable_tool_error(
        ctx: RunContext[Deps], *, call: ToolCallPart, tool_def, args, handler
    ):
        try:
            return await handler(args)
        except ToolRetryError as error:
            await ctx.deps.bus.publish(
                ToolReturned(
                    session_id=_session_id(ctx),
                    tool_name=call.tool_name,
                    result=_truncate(str(error)),
                    failed=True,
                )
            )
            raise ToolFailed(str(error)) from error

    @hooks.on.tool_execute_error
    async def on_tool_error(
        ctx: RunContext[Deps], *, call: ToolCallPart, tool_def, args, error: Exception
    ):
        await ctx.deps.bus.publish(
            ToolReturned(
                session_id=_session_id(ctx),
                tool_name=call.tool_name,
                result=_truncate(str(error)),
                failed=True,
            )
        )
        raise error

    @hooks.on.after_run
    async def on_after_run(ctx: RunContext[Deps], *, result):
        await ctx.deps.bus.publish(
            AssistantResponded(session_id=_session_id(ctx), output=str(result.output))
        )
        return result

    return hooks


def azure_model(deployment: str | None = None) -> Model:
    """Build an Azure model from configured settings (endpoint/key/version/deployment).

    ``deployment`` overrides ``azure_openai_deployment`` so a second deployment on the same
    resource (``azure-deepseek``) reuses this one endpoint/credential path. ``AzureProvider``
    picks the model profile from the deployment name, so a ``deepseek*`` deployment gets the
    DeepSeek profile without a separate provider class.
    """
    from pydantic_ai.models.openai import OpenAIChatModel  # noqa: PLC0415
    from pydantic_ai.providers.azure import AzureProvider  # noqa: PLC0415

    provider = AzureProvider(
        azure_endpoint=settings.azure_openai_base_url,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version or None,
    )
    return OpenAIChatModel(deployment or settings.azure_openai_deployment, provider=provider)


def anthropic_model() -> Model:
    """Build the Anthropic model from configured settings (api_key/model)."""
    from pydantic_ai.models.anthropic import AnthropicModel  # noqa: PLC0415
    from pydantic_ai.providers.anthropic import AnthropicProvider  # noqa: PLC0415

    provider = AnthropicProvider(api_key=settings.anthropic_api_key or None)
    return AnthropicModel(settings.anthropic_model, provider=provider)


def configured_providers() -> list[str]:
    """Providers whose credentials are present, in fixed order.

    The TUI's model selector offers exactly these. Resolution is deterministic and does no
    network work, so an unconfigured provider is never offered rather than failing mid-run.
    """
    providers = []
    if settings.azure_openai_base_url and settings.azure_openai_api_key:
        providers.append("azure")
        if settings.azure_deepseek_deployment:
            providers.append("azure-deepseek")
    if settings.anthropic_api_key:
        providers.append("anthropic")
    return providers


def build_model(provider: str) -> Model:
    """Build the model for ``provider``. Dispatches at call time so callers can patch it."""
    if provider == "anthropic":
        return anthropic_model()
    return azure_model(_azure_deployment(provider))


def default_model() -> Model:
    """Return the configured provider's model (selected by ``settings.provider``)."""
    return build_model(settings.provider)


def _user_turn_index(messages: list[ModelMessage]) -> int:
    """Index of the last request carrying a user prompt, else the last message.

    The context map is anchored there rather than at ``messages[-1]``: after a tool call
    the final request holds only tool returns, and appending the map to it made the map the
    newest user turn — the model then answered *it* ("Context map received…") instead of the
    question. The fallback covers a history trimmed of its user prompt.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, ModelRequest) and any(
            isinstance(part, UserPromptPart) for part in message.parts
        ):
            return index
    return len(messages) - 1


def is_compact_command(prompt: str) -> bool:
    """Return whether ``prompt`` is frontend-local manual compaction input."""
    stripped = prompt.strip()
    return stripped == "/compact" or stripped.startswith("/compact ")


def compact_focus(prompt: str) -> str | None:
    """Return the optional focus from a recognised manual compaction command."""
    return prompt.strip().removeprefix("/compact").strip() or None


def without_context_map(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Remove transient workspace-map content from persisted conversation messages."""
    cleaned: list[ModelMessage] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            cleaned.append(message)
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
                if not (isinstance(item, TextContent) and item.metadata == _CONTEXT_MAP_METADATA)
            ]
            if len(content) == len(part.content):
                parts.append(part)
            elif content:
                parts.append(replace(part, content=content))
                changed = True
            else:
                changed = True
        cleaned.append(replace(message, parts=parts) if changed else message)
    return cleaned


async def compact_history(
    messages: list[ModelMessage],
    *,
    model: Model | str,
    focus: str | None,
    usage: RunUsage,
) -> list[ModelMessage]:
    """Summarize a completed session history through the harness manual API."""
    from pydantic_ai_harness.compaction import (  # noqa: PLC0415
        SummarizingCompaction,
        compact_now,
    )

    strategy = SummarizingCompaction(
        max_messages=1,
        keep_messages=settings.history_compaction_keep_messages,
        model=None,
        incremental=True,
    )
    return await compact_now(
        strategy,
        without_context_map(messages),
        model=model,
        focus=focus,
        usage=usage,
    )


def _context_map_injection_hooks() -> Hooks:
    """Inject the current workspace map into each model request, and nothing else.

    Refresh used to live here as an ``after_run`` handler. It is a session concern, not a
    model-loop concern — it must run once per *turn*, after every ``after_run`` hook has
    published, and the turn must not be reported complete until it finishes. None of that
    is expressible from inside the run it would extend, so
    :class:`corvid_harness.session.SessionCoordinator` owns it now
    (``docs/20260821-session-coordinator-design.md``). Replay moved there for the same
    reason: it is a once-per-process concern that a per-run hook could only re-check.

    Injection stays here because it is exactly a model-loop concern: it rewrites the
    request the primary agent is about to send.
    """
    hooks = Hooks()

    @hooks.on.before_model_request
    async def inject(
        ctx: RunContext[Deps], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        messages = without_context_map(list(request_context.messages))

        rendered = ctx.deps.context_map.render()
        if rendered:
            index = _user_turn_index(messages)
            anchor = messages[index]
            assert isinstance(anchor, ModelRequest)
            messages[index] = replace(
                anchor,
                parts=[
                    *anchor.parts,
                    UserPromptPart(content=[TextContent(rendered, metadata=_CONTEXT_MAP_METADATA)]),
                ],
            )
        return replace(request_context, messages=messages)

    return hooks


def build_agent(
    deps: Deps,
    *,
    model: str | Model | None = None,
    assembly: Sequence[PromptBlock] | None = None,
    include_shell: bool = True,
    instrumentation: InstrumentationSettings | None = None,
) -> Agent[Deps, str]:
    """Assemble the primary agent from generic harness capabilities + event hooks.

    ``model`` defaults to the configured Azure OpenAI deployment. Pass a model string
    (e.g. ``'test'``) or a ``Model`` instance to override — tests use this.

    ``assembly`` defaults to :func:`default_assembly` (soul → state → tool_policy →
    tool_budget → truncation). Pass a different ordered list of prompt blocks to adapt the
    system prompt — e.g. a future goal-loop variant supplies its own assembly. ``include_shell``
    preserves the production Shell capability by default; evaluation runs set it to ``False``.
    ``instrumentation`` adds local OpenTelemetry spans when supplied. One agent-construction path,
    one control flow; the prompt adapts via data.
    """
    if model is None:
        model = default_model()

    from pydantic_ai.capabilities import AbstractCapability, Instrumentation  # noqa: PLC0415
    from pydantic_ai_harness import FileSystem, Shell  # noqa: PLC0415
    from pydantic_ai_harness.compaction import (  # noqa: PLC0415
        ClearToolResults,
        SummarizingCompaction,
        TieredCompaction,
    )

    from .control import circuit_breaker_hooks, stop_signal_hooks  # noqa: PLC0415
    from .delegation import delegation_capability  # noqa: PLC0415
    from .skills import SkillCatalog  # noqa: PLC0415

    history_compaction = TieredCompaction(
        tiers=[
            ClearToolResults(
                max_messages=1,
                keep_pairs=settings.history_compaction_keep_tool_pairs,
            ),
            SummarizingCompaction(
                max_messages=1,
                keep_messages=settings.history_compaction_keep_messages,
                model=None,
                incremental=True,
            ),
        ],
        target_fraction=settings.history_compaction_target_fraction,
        fallback_context_window=settings.history_compaction_fallback_context_window,
    )
    capabilities: list[AbstractCapability[Deps]] = [
        FileSystem(root_dir=deps.workspace),
    ]
    if include_shell:
        capabilities.append(Shell(cwd=deps.workspace))
    capabilities.extend(
        [
            _context_map_injection_hooks(),
            history_compaction,
            _event_hooks(),
            enforcement_hooks(deps.tool_policy),
            stop_signal_hooks(),
            circuit_breaker_hooks(),
        ]
    )
    # The skill catalog is a deferred capability — skip it entirely when no skills were
    # discovered, so an empty workspace doesn't advertise a pointless ``load_capability``.
    if not deps.skills.is_empty():
        capabilities.append(SkillCatalog(deps.skills))
    # ``SubAgents.get_toolset()`` already returns ``None`` on an empty roster, so this needs no
    # ``is_empty()`` guard of its own.
    capabilities.append(delegation_capability(deps.workspace))
    if instrumentation is not None:
        capabilities.append(Instrumentation(settings=instrumentation))

    agent: Agent[Deps, str] = Agent(
        model,
        name="corvid-harness",
        deps_type=Deps,
        capabilities=capabilities,
        retries={"tools": deps.run_control.max_retries},
    )

    # Compose the system prompt from ordered data-driven blocks (soul → state → policy).
    register_prompt_blocks(agent, assembly if assembly is not None else default_assembly())

    return agent


__all__ = [
    "DEFAULT_MODEL",
    "build_agent",
    "build_model",
    "compact_focus",
    "compact_history",
    "configured_providers",
    "is_compact_command",
    "model_label",
]
