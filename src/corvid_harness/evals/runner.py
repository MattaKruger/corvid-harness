"""Run evaluation cases against isolated agent dependencies."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import ProxyTracerProvider
from pydantic_ai.models.instrumented import InstrumentationSettings

from ..agent import build_agent, build_model
from ..deps import make_deps
from ..events import EventStore, ToolCalled
from .models import EvalEvent, EvalInput, EvalTurn

EvalTask = Callable[[EvalInput], Awaitable[EvalTurn]]


def _parse_tool_arguments(raw: str) -> dict[str, object] | None:
    """Decode bounded tool-call arguments for evaluation projections."""
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def configure_tracing() -> None:
    """Install the SDK provider needed by pydantic-evals span evaluators."""
    if isinstance(trace.get_tracer_provider(), ProxyTracerProvider):
        trace.set_tracer_provider(TracerProvider())


def _fixture_source(fixtures_root: Path, fixture: str) -> Path:
    root = fixtures_root.resolve()
    requested = Path(fixture)
    if requested.is_absolute():
        raise ValueError("fixture path must be relative to the fixture root")

    source = (root / requested).resolve()
    if not source.is_relative_to(root):
        raise ValueError("fixture path must stay within the fixture root")
    if not source.is_dir():
        raise ValueError(f"fixture directory does not exist: {fixture}")
    return source


def make_eval_task(provider: str, fixtures_root: Path) -> EvalTask:
    """Build a task callable for ``Dataset.evaluate`` with per-case isolation."""

    async def run_case(inputs: EvalInput) -> EvalTurn:
        with TemporaryDirectory(prefix="corvid-harness-eval-") as temporary_directory:
            workspace = Path(temporary_directory)
            if inputs.fixture is not None:
                copytree(
                    _fixture_source(fixtures_root, inputs.fixture), workspace, dirs_exist_ok=True
                )

            event_store = EventStore()
            deps = make_deps(workspace, event_store=event_store)
            agent = build_agent(
                deps,
                model=build_model(provider),
                include_shell=False,
                instrumentation=InstrumentationSettings(include_content=True),
            )
            result = await agent.run(inputs.prompt, deps=deps)
            events = await event_store.read()

        return EvalTurn(
            output=result.output,
            events=[
                EvalEvent(
                    type=type(envelope.event).__name__,
                    tool_name=getattr(envelope.event, "tool_name", None),
                    arguments=(
                        _parse_tool_arguments(envelope.event.args)
                        if isinstance(envelope.event, ToolCalled)
                        else None
                    ),
                    result=getattr(envelope.event, "result", None),
                    failed=getattr(envelope.event, "failed", None),
                )
                for envelope in events
            ],
        )

    return run_case


__all__ = ["EvalTask", "configure_tracing", "make_eval_task"]
