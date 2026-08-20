"""Command-line entry point for provider-backed evaluation datasets."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

from pydantic_evals import Dataset

from ..agent import configured_providers
from ..config import settings
from .evaluators import EventSequence, NormalizedArgumentCorrectness, ToolReturnMatchesCall
from .models import EvalInput, EvalTurn
from .runner import configure_tracing, make_eval_task


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Deverino agent turns from a YAML dataset."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--provider", default=settings.provider)
    parser.add_argument("--repeat", type=int, default=1)
    return parser


def _report_passed(report) -> bool:
    return not report.failures and all(
        not case.evaluator_failures and all(result.value for result in case.assertions.values())
        for case in report.cases
    )


def run(argv: Sequence[str] | None = None) -> int:
    """Evaluate one dataset and return a shell-compatible status code."""
    args = _parser().parse_args(argv)
    if args.repeat < 1:
        raise ValueError("--repeat must be at least 1")

    providers = configured_providers()
    if args.provider not in providers:
        raise ValueError(
            f"provider {args.provider!r} is not configured; available providers: {', '.join(providers) or 'none'}"
        )

    configure_tracing()
    dataset = Dataset[EvalInput, EvalTurn, None].from_file(
        args.dataset, custom_evaluator_types=[
            EventSequence,
            NormalizedArgumentCorrectness,
            ToolReturnMatchesCall,
        ]
    )
    report = asyncio.run(
        dataset.evaluate(
            make_eval_task(args.provider, args.dataset.parent.parent / "fixtures"),
            max_concurrency=1,
            repeat=args.repeat,
            progress=True,
        )
    )
    report.print(include_reasons=True, include_output=True)
    return 0 if _report_passed(report) else 1


def main() -> None:
    """Run the developer evaluation CLI."""
    raise SystemExit(run())


__all__ = ["main", "run"]
