"""The write boundary.

``publish(event)`` is the **only** code path that records an event: it appends to the
store (assigning an offset) and then dispatches the envelope to subscribers in
subscription order, all under a lock so concurrent publishes can't interleave offsets or
dispatch. No code writes events bypassing the bus (rewrite doc, Feature 1).

Subscribers are async callables receiving an :class:`EventEnvelope`. Awaiting them in
order gives read-your-writes consistency: after ``publish`` returns, every projection that
subscribed before it has already seen the event.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from .base import BaseEvent, EventEnvelope

# A subscriber may be sync (returns None) or async (returns an awaitable). Sync
# handlers run inline; async ones are awaited. This matches the doc's "dispatches to
# sync handlers and async subscribers".
Subscriber = Callable[[EventEnvelope], Awaitable[None] | None]


# The store backing the bus is duck-typed: the in-memory ``EventStore`` and the
# SQL adapter share the async append/read interface. Typed as ``Any`` to avoid
# importing the Protocol from ``blackboard`` (a dependency direction we keep one
# way: ``blackboard`` depends on ``events``, not the reverse).
_Store = Any


class EventBus:
    def __init__(self, store: _Store, workspace_key: str) -> None:
        if not workspace_key:
            raise ValueError("workspace key is required")
        self._store = store
        self._workspace_key = workspace_key
        self._subscribers: list[Subscriber] = []
        self._lock = asyncio.Lock()
        self._replayed = False
        self._replay_error: BaseException | None = None

    def subscribe(self, handler: Subscriber) -> None:
        """Register an async subscriber. Called in order on every published envelope."""
        self._subscribers.append(handler)

    async def publish(self, event: BaseEvent) -> EventEnvelope:
        """Append ``event`` to the log and dispatch the envelope to all subscribers.

        Both sync and async subscribers are supported (rewrite doc: "dispatches to sync
        handlers and async subscribers"). Sync handlers run inline; async ones are awaited.
        """
        async with self._lock:
            if event.workspace_key and event.workspace_key != self._workspace_key:
                raise ValueError(
                    f"event workspace {event.workspace_key!r} does not match "
                    f"bus workspace {self._workspace_key!r}"
                )
            if not event.workspace_key:
                event = event.model_copy(update={"workspace_key": self._workspace_key})
            envelope = await self._store.append(event)
            await self._dispatch(envelope)
        return envelope

    async def replay(self) -> None:
        """Dispatch the persisted log once to every subscriber."""
        if self._replayed:
            return
        if self._replay_error is not None:
            raise RuntimeError("previous event replay failed") from self._replay_error
        async with self._lock:
            if self._replayed:
                return
            if self._replay_error is not None:
                raise RuntimeError("previous event replay failed") from self._replay_error
            envelopes = await self._store.read()
            try:
                for envelope in envelopes:
                    if envelope.event.workspace_key == self._workspace_key:
                        await self._dispatch(envelope)
            except BaseException as exc:
                self._replay_error = exc
                raise
            self._replayed = True

    async def _dispatch(self, envelope: EventEnvelope) -> None:
        for handler in self._subscribers:
            result = handler(envelope)
            if asyncio.iscoroutine(result):
                await result

    @property
    def store(self) -> _Store:
        return self._store

    @property
    def workspace_key(self) -> str:
        """The sole workspace identity accepted by this bus."""
        return self._workspace_key


__all__ = ["EventBus", "Subscriber"]
