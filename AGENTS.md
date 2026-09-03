# Repository Guidelines

## Project Structure & Module Organization

Application code lives in `src/corvid_harness/`. Keep domain code in its existing package: `events/` owns the append-only event spine, `blackboard/` owns repository interfaces and in-memory projections, `storage/` owns SQLAlchemy/Alembic persistence, `skills/` owns discovery and bundled skills, and `control/` owns run safeguards. Tests mirror these areas in `tests/test_*.py`. Architecture decisions and phased designs live in `docs/`. `corvid-harness/` is the workspace runtime directory — logs and local scratch — and is gitignored in full, so nothing placed there is tracked; bundled skills that ship with the harness live in `src/corvid_harness/skills/system_skills/`.

## Build, Test, and Development Commands

- `uv sync` installs locked runtime and development dependencies.
- `uv run pytest -q` runs the full test suite without model-provider credentials.
- `uv run pytest tests/test_events.py -q` runs one focused module while iterating.
- `uv run ruff check .` checks imports and Python style.
- `uv run ty check src` runs the default static type checker on application code.
- `uv run corvid-harness` starts the interactive REPL; `uv run corvid-harness-tui` starts the Textual interface.
- `DATABASE_URL=... uv run alembic -c src/corvid_harness/storage/migrations/alembic.ini upgrade head` applies blackboard migrations.

## Coding Style & Naming Conventions

Use Python 3.14 features, four-space indentation, type annotations, and concise module docstrings. Follow standard Python naming: `snake_case` for modules and functions, `PascalCase` for classes, and `UPPER_CASE` for constants. Prefer frozen dataclasses or Pydantic models for state. Reuse existing interfaces and dependency injection through `Deps`; avoid parallel construction paths or speculative abstractions.

## Testing Guidelines

Pytest and `pytest-asyncio` are configured with automatic async mode. Name files `test_<area>.py` and tests `test_<behavior>`. Add the smallest regression test at the public interface affected by a change. Use `FunctionModel` for agent tests so tools run only when explicitly scripted. Run the focused test first, then the full suite and Ruff before opening a pull request.

## Architecture Rules

Publish events only through `EventBus`; the append-only log is the source of truth and projections are derived state. Add dependencies in `make_deps()` and inject them through `Deps`. Keep database schema changes in Alembic migrations and ORM mappings synchronized.

## Commits, Pull Requests & Configuration

Use short imperative subjects such as `Add Postgres storage fixture`, matching the existing history. Keep one concern per commit. Pull requests should explain intent, list verification commands, link relevant design docs or issues, and call out schema or configuration changes. Copy `.env.example` to `.env`; never commit credentials, local databases, logs, or generated caches.
