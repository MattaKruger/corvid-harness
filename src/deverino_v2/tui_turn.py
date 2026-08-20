"""Framework-free translation of one Pydantic AI turn into TUI events."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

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
)
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, TextPart, ThinkingPart
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage, UsageLimits

from .control import RunPaused
from .deps import Deps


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


@dataclass(frozen=True, slots=True)
class ToolResultReceived:
    name: str | None
    content: object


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


type TurnEvent = (
    ProseStarted
    | ProseDelta
    | ThinkingChanged
    | ToolCallStarted
    | ToolResultReceived
    | TurnCompleted
    | TurnPaused
    | TurnExhausted
    | TurnCancelled
    | TurnModelFailed
)


class TurnRunner:
    def __init__(self, agent: Agent[Deps, str], deps: Deps, limits: UsageLimits) -> None:
        self._agent = agent
        self._deps = deps
        self._limits = limits

    async def run(
        self,
        *,
        prompt: str,
        history: Sequence[ModelMessage],
        model: Model | None,
        cancellation_token: CancellationToken,
    ) -> AsyncIterator[TurnEvent]:
        try:
            async with self._agent.iter(
                prompt,
                deps=self._deps,
                message_history=list(history),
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
                                    yield ToolCallStarted(part.tool_name, part.args)
                                elif isinstance(event, FunctionToolResultEvent):
                                    part = event.part
                                    yield ToolResultReceived(part.tool_name, part.content)
                    elif Agent.is_end_node(node):
                        result = run.result
                        if result is not None:
                            yield TurnCompleted(
                                result.all_messages(), str(result.output), result.usage
                            )
        except RunPaused as pause:
            yield TurnPaused(pause)
        except UsageLimitExceeded as exhausted:
            yield TurnExhausted(exhausted)
        except RunCancelled:
            yield TurnCancelled()
        except UnexpectedModelBehavior as error:
            yield TurnModelFailed(error.message)


__all__ = [
    "ProseDelta",
    "ProseStarted",
    "ThinkingChanged",
    "ToolCallStarted",
    "ToolResultReceived",
    "TurnCancelled",
    "TurnCompleted",
    "TurnEvent",
    "TurnExhausted",
    "TurnModelFailed",
    "TurnPaused",
    "TurnRunner",
]
