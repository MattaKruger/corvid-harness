"""Command-line entry point for context-map Distiller evaluation datasets."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

from pydantic_evals import Dataset

from ..agent import configured_providers
from ..config import settings
from .cli import _report_passed
from .context_map_models import ContextMapEvalInput, ContextMapEvalTurn
from .context_map_runner import make_context_map_eval_task
from .evaluators import HasObservation, NoObservationWithKey
from .runner import configure_tracing


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the context-map Distiller from a YAML dataset."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--provider", default=settings.provider)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--pipeline", choices=["monolithic", "cartographer"])
    parser.add_argument(
        "--show-error-stacktrace",
        action="store_true",
        help="Print chained stacktraces for failed evaluation cases.",
    )
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    """Evaluate one context-map dataset and return a shell-compatible status code."""
    args = _parser().parse_args(argv)
    if args.repeat < 1:
        raise ValueError("--repeat must be at least 1")

    providers = configured_providers()
    if args.provider not in providers:
        raise ValueError(
            f"provider {args.provider!r} is not configured; "
            f"available providers: {', '.join(providers) or 'none'}"
        )

    configure_tracing()
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        args.dataset, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    task = make_context_map_eval_task(args.provider)

    async def evaluate_case(inputs: ContextMapEvalInput) -> ContextMapEvalTurn:
        if args.pipeline is not None:
            inputs = inputs.model_copy(update={"pipeline": args.pipeline})
        return await task(inputs)

    report = asyncio.run(
        dataset.evaluate(
            evaluate_case,
            max_concurrency=1,
            repeat=args.repeat,
            progress=True,
        )
    )
    report.print(
        include_reasons=True,
        include_output=True,
        include_error_stacktrace=args.show_error_stacktrace,
    )
    return 0 if _report_passed(report) else 1


def main() -> None:
    """Run the context-map Distiller evaluation CLI."""
    raise SystemExit(run())


__all__ = ["main", "run"]
