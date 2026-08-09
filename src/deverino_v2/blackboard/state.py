"""The durable ``StatePayload`` — compact, readable context derived from the log.

Kept from the old harness (resolved decision #5): the typed sections
(summary/notes/decisions/next_actions/open_questions/constraints/changelog/facts)
stay as structured sections, not a collapsed free-form blob. This matches the
``build_state_context`` rendering and the SOUL "STATE is compact durable context"
framing.

The difference from the old harness: a :class:`StatePayload` is never mutated in
place with ``version++``/``dirty``. It is a *projection* — the :class:`StateRepo`
folds :class:`~deverino_v2.events.StateAppended`/:class:`~deverino_v2.events.FactSet`/
:class:`~deverino_v2.events.SummarySet` events into this value and rebuilds it
from the event log on restart.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

StateSection = Literal[
    "notes",
    "decisions",
    "next_actions",
    "open_questions",
    "constraints",
    "changelog",
]

_LIST_SECTIONS: tuple[StateSection, ...] = (
    "notes",
    "decisions",
    "next_actions",
    "open_questions",
    "constraints",
    "changelog",
)


@dataclass(frozen=True, slots=True)
class StatePayload:
    """Durable session context — typed sections + a facts dict.

    Frozen and structurally composed: :meth:`append` / :meth:`set_fact` /
    :meth:`set_summary` return new values, so the projection folds events into a
    fresh value each time (no in-place mutation).
    """

    summary: str = ""
    notes: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    changelog: list[str] = field(default_factory=list)
    facts: dict[str, str] = field(default_factory=dict)

    def append(self, section: StateSection, text: str) -> StatePayload:
        """Return a new payload with ``text`` appended to ``section``."""
        if section not in _LIST_SECTIONS:
            msg = f"unknown state section: {section!r}"
            raise ValueError(msg)
        return replace(self, **{section: [*getattr(self, section), text]})

    def set_fact(self, key: str, value: str) -> StatePayload:
        return replace(self, facts={**self.facts, key: value})

    def set_summary(self, summary: str) -> StatePayload:
        return replace(self, summary=summary)

    def is_empty(self) -> bool:
        return not (
            self.summary
            or self.notes
            or self.decisions
            or self.next_actions
            or self.open_questions
            or self.constraints
            or self.changelog
            or self.facts
        )

    def to_markdown(self) -> str:
        """Render as the compact durable STATE block the model sees.

        Mirrors the old ``build_state_context`` idea: section headings, one bullet
        per entry, a facts list. Empty sections are omitted to stay compact.
        """
        lines: list[str] = []
        if self.summary:
            lines += [self.summary, ""]
        lines += _section_md("Notes", self.notes)
        lines += _section_md("Decisions", self.decisions)
        lines += _section_md("Next Actions", self.next_actions)
        lines += _section_md("Open Questions", self.open_questions)
        lines += _section_md("Constraints", self.constraints)
        lines += _section_md("Changelog", self.changelog)
        if self.facts:
            lines += ["Facts:"]
            for key, value in self.facts.items():
                lines.append(f"- {key}: {value}")
        return "\n".join(lines).strip()


def _section_md(title: str, items: list[str]) -> list[str]:
    if not items:
        return []
    out = [f"{title}:"]
    for item in items:
        out.append(f"- {item}")
    out.append("")
    return out


__all__ = ["StatePayload", "StateSection"]
