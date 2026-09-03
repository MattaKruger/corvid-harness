"""Data-driven system-prompt composition + tool-policy enforcement (Feature 5).

Two seams, kept apart (the rewrite doc folded them under one feature):

- **Composition as data** (:mod:`corvid_harness.prompts.blocks`): an ordered list of
  :class:`PromptBlock` registered onto the agent as pydantic-ai system prompts. Replaces the
  old ACDL ``S:`` block.
- **Enforcement as hooks** (:mod:`corvid_harness.prompts.enforcement`): a :class:`ToolPolicy`
  enforced via the ``tool_execute`` wrap hook. Replaces the never-run turn-loop grammar.
"""

from __future__ import annotations

from .blocks import (
    DynamicBlock,
    PromptBlock,
    StaticBlock,
    default_assembly,
    register_prompt_blocks,
    soul_text,
    state_block,
)
from .enforcement import ToolPolicy, enforcement_hooks

__all__ = [
    "DynamicBlock",
    "PromptBlock",
    "StaticBlock",
    "ToolPolicy",
    "default_assembly",
    "enforcement_hooks",
    "register_prompt_blocks",
    "soul_text",
    "state_block",
]
