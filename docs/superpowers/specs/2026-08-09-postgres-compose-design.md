# PostgreSQL Compose Design

## Goal

Provide a single-command local PostgreSQL 18 database for Corvid Harness development
and storage contract testing.

## Design

Add `compose.yaml` with one `postgres` service:

- official `postgres:18-alpine` image;
- database, user, and password defaults of `corvid-harness`;
- host port `${POSTGRES_PORT:-55432}` mapped to PostgreSQL port `5432`;
- named volume mounted at `/var/lib/postgresql`, the PostgreSQL 18 image's
  version-aware data root;
- `pg_isready` health check using the configured user and database;
- restart policy `unless-stopped`.

Update `.env.example` so its sample `DATABASE_URL` matches the Compose defaults.
Developers still apply Alembic migrations explicitly before starting Corvid Harness.

## Commands

```bash
docker compose up -d postgres
DATABASE_URL=postgresql+asyncpg://corvid_harness:corvid_harness@localhost:55432/corvid_harness \
  uv run alembic -c src/corvid_harness/storage/migrations/alembic.ini upgrade head
docker compose down
```

`docker compose down` preserves the named volume. Developers may explicitly use
`docker compose down --volumes` when they want to discard local database data.

## Scope

The Compose project does not containerize Corvid Harness, run migrations automatically,
add a database UI, or introduce new application dependencies.

## Verification

- `docker compose config` validates the file.
- Start the service and wait for its health check.
- Run `tests/test_postgres_storage.py` through `TEST_DATABASE_URL`.
- Stop the service without deleting its named volume.
