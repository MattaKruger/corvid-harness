"""Record workspace findings for autonomous dispute resolution.

When the agent investigates a dispute and finds it false, resolved, or confirmed,
this skill records the finding in the workspace state. The distiller automatically
incorporates the evidence into the context map for future turns.
"""

from .skill import execute

__all__ = ["execute"]
