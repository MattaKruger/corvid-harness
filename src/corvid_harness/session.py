"""Process-local ownership of one conversation session.

The frontends used to own message history, turn sequencing, and post-run derived work —
the REPL through ``agent.run_sync()`` and the TUI through ``TurnRunner`` plus its own
``self.history``. Two adapters meant two copies of the same lifecycle, and the primary
agent's hooks carried what neither adapter could reach: event replay and context-map
refresh, both of which are session concerns rather than model-loop concerns.

:class:`SessionCoordinator` is the one owner. It replays the log once, serializes turns,
streams normalized :data:`SessionEvent` values, and runs context-map refresh *after* a
successful primary result but *before* reporting completion. ``build_agent()`` keeps only
primary-agent behavior: lifecycle event publication, context-map injection, and tool
enforcement.

State that must survive a process still lives in the append-only log; the coordinator holds
only process-local control state. See ``docs/20260821-session-coordinator-design.md``.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from pydantic_ai import (
    Agent,
    CancellationToken,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    RunCancelled,
    TextPartDelta,
    ThinkingPartDelta,
    ToolReturnPart,
)
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, TextPart, ThinkingPart
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage, UsageLimits

from .agent import compact_history
from .config import usage_limits
from .consolidation import MAX_LLM_REQUESTS_PER_PASS
from .control import RunPaused
from .deps import Deps

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProseStarted:
    content: str


@dataclass(frozen=True, slots=True)
class ProseDelta:
    content: str


@dataclass(frozen=True, slots=True)
class ThinkingChanged:
    text: str


@dataclass(frozen=True, slots=True)
class ToolCallStarted:
    name: str
    args: object
    # Correlates the call with its result so the TUI can recolour the call in place.
    call_id: str = ""


@dataclass(frozen=True, slots=True)
class ToolResultReceived:
    name: str | None
    content: object
    call_id: str = ""
    # ``True`` unless the call returned cleanly. ``ToolReturnPart.outcome`` covers
    # ``failed``/``denied``/``interrupted``; anything that is not a ``ToolReturnPart``
    # is a retry prompt, which is a failure by construction.
    failed: bool = False


@dataclass(frozen=True, slots=True)
class DerivedRefreshStarted:
    name: Literal["context_map", "dreaming"]


@dataclass(frozen=True, slots=True)
class DerivedRefreshFinished:
    name: Literal["context_map", "dreaming"]


@dataclass(frozen=True, slots=True)
class DerivedRefreshFailed:
    name: Literal["context_map", "dreaming"]
    error_type: str


@dataclass(frozen=True, slots=True)
class TurnCompleted:
    history: list[ModelMessage]
    output: str
    usage: RunUsage


@dataclass(frozen=True, slots=True)
class TurnPaused:
    pause: RunPaused


@dataclass(frozen=True, slots=True)
class TurnExhausted:
    error: UsageLimitExceeded


@dataclass(frozen=True, slots=True)
class TurnCancelled:
    pass


@dataclass(frozen=True, slots=True)
class TurnModelFailed:
    message: str


type SessionEvent = (
    ProseStarted
    | ProseDelta
    | ThinkingChanged
    | ToolCallStarted
    | ToolResultReceived
    | DerivedRefreshStarted
    | DerivedRefreshFinished
    | DerivedRefreshFailed
    | TurnCompleted
    | TurnPaused
    | TurnExhausted
    | TurnCancelled
    | TurnModelFailed
)


@dataclass(frozen=True, slots=True)
class CompactionResult:
    history: list[ModelMessage]
    usage: RunUsage
    changed: bool


class SessionCoordinator:
    """The sole caller of primary agent runs for one process-local conversation.

    Construction is cheap and does no I/O: the log replay it needs happens on the first
    operation, because ``__init__`` is synchronous and the frontends build the coordinator
    outside an event loop.
    """

    def __init__(
        self,
        agent: Agent[Deps, str],
        deps: Deps,
        *,
        session_id: str | None = None,
        limits: UsageLimits | None = None,
    ) -> None:
        self._agent = agent
        self._deps = deps
        # A stable conversation id, unlike ``ctx.run_id`` which changes each turn, so durable
        # blackboard records survive the conversation (docs/20260815-memory-scope-and-provenance.md §1).
        self._session_id = session_id or str(uuid.uuid4())
        self._deps.blackboard.set_session(self._session_id)
        self._limits = limits if limits is not None else usage_limits()
        self._history: list[ModelMessage] = []
        self._turn_lock = asyncio.Lock()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def limits(self) -> UsageLimits:
        """The budget every turn is run under. The TUI status line renders its ceiling."""
        return self._limits

    @property
    def history(self) -> list[ModelMessage]:
        """The last committed history. A copy — callers render it, they do not own it."""
        return list(self._history)

    async def run_turn(
        self,
        prompt: str,
        *,
        model: Model | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> AsyncIterator[SessionEvent]:
        """Run one primary turn, then its derived refresh, then report completion.

        History is committed only when the run reached an end node, so a paused, exhausted,
        cancelled, or failed turn leaves the previous history in force and skips refresh.
        """
        async with self._turn_lock:
            # Idempotent on the bus, so this is a no-op after the first turn.
            await self._deps.bus.replay()
            result = None
            run_model: Model | None = None
            try:
                async with self._agent.iter(
                    prompt,
                    deps=self._deps,
                    message_history=list(self._history),
                    usage_limits=self._limits,
                    model=model,
                    cancellation_token=cancellation_token,
                ) as run:
                    think = ""
                    async for node in run:
                        if Agent.is_model_request_node(node):
                            async with node.stream(run.ctx) as request_stream:
                                async for event in request_stream:
                                    if isinstance(event, PartStartEvent):
                                        part = event.part
                                        if isinstance(part, TextPart):
                                            yield ProseStarted(part.content)
                                        elif isinstance(part, ThinkingPart):
                                            think = part.content
                                            yield ThinkingChanged(think)
                                    elif isinstance(event, PartDeltaEvent):
                                        delta = event.delta
                                        if isinstance(delta, TextPartDelta):
                                            content = delta.content_delta or ""
                                            if content:
                                                yield ProseDelta(content)
                                        elif isinstance(delta, ThinkingPartDelta):
                                            think += delta.content_delta or ""
                                            yield ThinkingChanged(think)
                                    elif isinstance(event, FinalResultEvent):
                                        pass
                        elif Agent.is_call_tools_node(node):
                            async with node.stream(run.ctx) as tool_stream:
                                async for event in tool_stream:
                                    if isinstance(event, FunctionToolCallEvent):
                                        part = event.part
                                        yield ToolCallStarted(
                                            part.tool_name, part.args, part.tool_call_id
                                        )
                                    elif isinstance(event, FunctionToolResultEvent):
                                        part = event.part
                                        yield ToolResultReceived(
                                            part.tool_name,
                                            part.content,
                                            part.tool_call_id,
                                            not isinstance(part, ToolReturnPart)
                                            or part.outcome != "success",
                                        )
                        elif Agent.is_end_node(node):
                            result = run.result
                            # The model the run actually used — an ``override`` or a per-turn
                            # selection, neither of which is ``self._agent.model``. It lives on
                            # the graph deps, not on ``run.ctx``.
                            run_model = run.ctx.deps.model
            except RunPaused as pause:
                yield TurnPaused(pause)
                return
            except UsageLimitExceeded as exhausted:
                yield TurnExhausted(exhausted)
                return
            except RunCancelled:
                yield TurnCancelled()
                return
            except UnexpectedModelBehavior as error:
                yield TurnModelFailed(error.message)
                return

            if result is None:
                return
            self._history = result.all_messages()
            # Outside the ``iter`` context so every ``after_run`` hook has published first:
            # the derived event must follow ``AssistantResponded`` in the log, and the nested
            # stages must not spend the primary run's request budget.
            if run_model is not None:
                yield DerivedRefreshStarted("context_map")
                try:
                    await self._deps.context_map.refresh(run_model, self._session_id)
                except Exception as error:  # noqa: BLE001 — a bad map never discards a good turn
                    _log.exception("context map refresh failed; using the last good map")
                    yield DerivedRefreshFailed("context_map", type(error).__name__)
                else:
                    yield DerivedRefreshFinished("context_map")

            # Dreaming consolidation — same fail-open pattern.
            if run_model is not None:
                yield DerivedRefreshStarted("dreaming")
                try:
                    report = await self._deps.consolidator.consolidate(
                        model=run_model,
                        session_id=self._session_id,
                        usage_limits=UsageLimits(request_limit=MAX_LLM_REQUESTS_PER_PASS),
                    )
                    if report.actions_taken:
                        _log.info("dreaming: %s", report.summary())
                except Exception as error:  # noqa: BLE001 — a failed pass never discards a turn
                    _log.exception("dreaming consolidation failed; continuing without it")
                    yield DerivedRefreshFailed("dreaming", type(error).__name__)
                else:
                    yield DerivedRefreshFinished("dreaming")

            yield TurnCompleted(list(self._history), str(result.output), result.usage)

    async def compact(
        self,
        focus: str | None,
        *,
        model: Model | str | None = None,
    ) -> CompactionResult:
        """Summarize the committed history in place through the harness manual API.

        ``model`` is supplied per call because the frontend owns model selection. Failure
        raises — history is replaced only after the summary lands.
        """
        await self._deps.bus.replay()
        active = model if model is not None else self._agent.model
        if active is None:
            raise RuntimeError("no active model")
        usage = RunUsage()
        compacted = await compact_history(
            list(self._history),
            model=active,
            focus=focus,
            usage=usage,
        )
        self._history = compacted
        return CompactionResult(list(compacted), usage, bool(usage.requests))


__all__ = [
    "CompactionResult",
    "DerivedRefreshFailed",
    "DerivedRefreshFinished",
    "DerivedRefreshStarted",
    "ProseDelta",
    "ProseStarted",
    "SessionCoordinator",
    "SessionEvent",
    "ThinkingChanged",
    "ToolCallStarted",
    "ToolResultReceived",
    "TurnCancelled",
    "TurnCompleted",
    "TurnExhausted",
    "TurnModelFailed",
    "TurnPaused",
]
