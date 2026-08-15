# Deverino development commands.
# Run `just --list` to see the available recipes.

set dotenv-load

# Install the project and development dependencies.
sync:
    uv sync --dev

# Run the complete local validation suite.
check: format-check lint type-check test

# Run the test suite.
test:
    uv run pytest -q

# Run one test module or test expression: just test-one tests/test_events.py -q
_test_target := "tests/test_events.py"
test-one target=_test_target *args:
    uv run pytest {{target}} {{args}}

# Check Python style and imports without modifying files.
lint:
    uv run ruff check .

# Run static type checking on application code.
type-check:
    uv run ty check src

# Format Python files.
format:
    uv run ruff format .

# Verify formatting without modifying files.
format-check:
    uv run ruff format --check .

# Start the interactive agent REPL.
run:
    uv run deverino-v2

# Start the Textual interface.
tui:
    uv run deverino-tui

# Start PostgreSQL.
postgres-up:
    docker compose up -d postgres

# The log is the source of truth and the projection is derived from it, so superseded
# records are still in here even though a search result filters them out. "offset" is
# quoted because it is reserved in PostgreSQL.
# Show every agent-memory event straight from the log.
memories:
    docker compose exec -T postgres psql -U deverino -c "select \"offset\", type, payload->>'kind' as kind, payload->>'content' as content, payload->>'scope' as scope from events where type like 'memory_%' order by \"offset\";"

# Start Vespa.
vespa-up:
    docker compose up -d vespa

# Start PostgreSQL and Vespa.
services-up:
    docker compose up -d postgres vespa

# Stop PostgreSQL and Vespa.
services-down:
    docker compose down

# Follow logs for one Compose service: just logs postgres
logs service:
    docker compose logs -f {{service}}

# Deploy the Vespa application package.
vespa-deploy:
    uv run python -m deverino_v2.vespa.deploy

# Ingest papers from arXiv: just ingest "cat:cs.IR" 100
ingest query="cat:cs.IR" limit="100":
    uv run deverino-ingest --query '{{query}}' --limit {{limit}}

# Ingest PDFs from a local directory: just ingest-pdfs deverino/papers
ingest-pdfs pdf_dir:
    uv run deverino-ingest --pdf-dir '{{pdf_dir}}'

# Create an evaluation candidate pool for manual labelling.
eval-pool:
    uv run python evaluation/run.py --pool

# Score retrieval against evaluation judgements.
eval:
    uv run python evaluation/run.py
