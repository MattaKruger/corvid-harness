# Feature 2 — Blackboard domain contract

**Status:** 2a implemented; 2b PEEK storage pending
**Date:** 2026-08-09

> **Storage redesign:** The authoritative SQL storage and rollout design is
> [`20260809-sql-blackboard-redesign.md`](20260809-sql-blackboard-redesign.md).
> PostgreSQL persists the event log; SQLite is a fast adapter-test dialect.
> Blackboard projections are process-local in this phase, and cross-process
> projection freshness is deferred to the shared-projector phase.

This document retains the Feature 2 domain contracts. Storage schema, replay,
migration, testing, and rollout decisions live only in the redesign document.

## Purpose

The blackboard is the typed, event-derived home for durable state and shared
memory. Live session metadata remains on `Deps.state`. This replaces the old harness's SQLModel god object,
dynamic permission proxy, parallel context-map event stream, in-place mutation,
state proposals, and message-history snapshots.

The production baseline is PostgreSQL 18. CI and local contract verification use
the official `postgres:18-alpine` image so minor fixes arrive without an implicit
major-version upgrade.

The event log is the source of truth. Writers publish typed events through
`EventBus`; repositories project those events into queryable process-local
state. Pydantic AI continues to own conversational message history.

## Domain boundaries

Feature 2a owns:

- `StateRepo` for durable typed context;
- `MemoryRepo` for shared latest-wins memory;
- one `Blackboard` facade exposed through `Deps`;
- typed per-repository permission views for skills.

Feature 2b will add storage seams for document sources, chunks, context maps,
and embeddings. The PEEK Distiller, Cartographer, embedder, retrieval, and
materializer logic remains Feature 3 work.

The following remain explicit non-goals:

- a second event hierarchy or bridge for context-map events;
- state proposals or two-phase approval;
- persisted conversation-message blobs;
- in-place projection mutation followed by side-effect events;
- a dynamic `__getattr__` permission proxy;
- a monolithic blackboard database API.

## Event contracts

All blackboard events extend the existing immutable `BaseEvent` hierarchy and
use its registry and payload limits.

- `MemoryWritten(session_id, key, payload)` records a memory write.
- `StateAppended(session_id, section, text)` appends to a list-valued state
  section.
- `FactSet(session_id, key, value)` sets one durable fact.
- `SummarySet(session_id, summary)` replaces the durable summary.

Future PEEK signals belong to the same hierarchy. Bulk document content and
embeddings do not belong in event payloads; their owning feature will persist
them separately and publish only small signal events.

## Repository semantics

### Memory

Memory is scoped by conversation and key. Every write appends an event, so the
log retains history; the projection exposes the latest value for each
`(session_id, key)`. Reads return `None` for an unknown key and list only the
current conversation's keys.

### Durable state

`StatePayload` remains a frozen typed value with these sections:

- `summary`;
- `notes`;
- `decisions`;
- `next_actions`;
- `open_questions`;
- `constraints`;
- `changelog`;
- `facts`.

`StateAppended` accepts only list-valued sections. `SummarySet` and `FactSet`
own their dedicated fields. The prompt state block renders this payload; no
version or dirty flag is part of the domain contract.

### Sessions

The blackboard conversation ID is set once by the REPL or TUI and remains stable
across model runs. It is deliberately distinct from Pydantic AI's per-run ID.
Repositories apply all events internally but expose reads and writes using the
current conversation ID.

## Permission contract

Skills receive explicit repository views, not the unrestricted facade. Each
repository supports `none`, `read`, or `read_write` permission:

- missing or unknown permission values deny access;
- `read` exposes only reader methods;
- `read_write` exposes reader and writer methods;
- denied repository access raises `PermissionError`;
- write permission is checked at the writer boundary.

`SkillPermissions.from_mapping()` parses the per-repository manifest mapping.
Legacy coarse `blackboard` or `workspace` keys do not grant access.

`delegate_task` may write its result to a permitted memory key. Permission
denial does not discard the completed delegated result.

## Dependency contract

`Deps` exposes one `blackboard: Blackboard` field. The facade owns the memory and
state projections and subscribes them to the same `EventBus` used by
`SessionState` and `RunControl`.

`SkillContext` carries the permitted blackboard view derived from the selected
skill's manifest. No skill constructs repositories or persistence adapters.

## Future PEEK storage contract

Feature 2b may add focused `DocsRepo` and `ContextMapRepo` interfaces for bulk
content. Those repositories must keep these boundaries:

- document sources and chunks are keyed by stable source identifiers;
- context maps and embeddings are owned by their focused repositories;
- bulk writes publish small events on the existing event log;
- permission views remain explicit and per repository;
- no PEEK orchestration logic is introduced in the storage layer.
